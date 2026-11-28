//! Command-line interface: index, search, serve, bench.

use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};

use crate::indexer::SearchableIndex;
use crate::postings::DEFAULT_BLOCK_SIZE;
use crate::reorder::ReorderStrategy;
use crate::{api, bench, indexer, searcher, storage, usagelog};

/// CLI-facing document reordering choice.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum ReorderArg {
    /// Keep input order.
    None,
    /// Sort documents by their external id (clusters paths/URLs).
    Path,
    /// Recursive graph bisection (best compression, slower indexing).
    Bp,
    /// Recursive graph bisection on the GPU (Metal/Vulkan via wgpu);
    /// requires a binary built with `--features gpu`.
    BpGpu,
}

impl From<ReorderArg> for ReorderStrategy {
    fn from(arg: ReorderArg) -> Self {
        match arg {
            ReorderArg::None => ReorderStrategy::None,
            ReorderArg::Path => ReorderStrategy::Path,
            ReorderArg::Bp => ReorderStrategy::Bp,
            ReorderArg::BpGpu => ReorderStrategy::BpGpu,
        }
    }
}
pub use crate::query::{
    require_semantic, FusionArgs,
    run_ranked, FusionArg, PqMode, RankMode, RankedHit, RankedRun, SearchOpts,
};
#[cfg(feature = "semantic")]
pub use crate::query::run_ranked_with;

#[derive(Parser)]
#[command(
    name = "high-performance-search-engine",
    version = env!("HIPS_BUILD_VERSION"),
    about = "MVP search engine: BM25 over an inverted index with exact Block-Max WAND"
)]
struct Cli {
    /// Print progress, device, timing, score and stats lines. Off by
    /// default so agent-driven calls do not fill their context with them.
    #[arg(short, long, global = true)]
    verbose: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build HNSW routing for existing large embedded segments, without
    /// re-encoding. Small segments keep exact scans. Readers should reopen
    /// their index after this command completes.
    BuildAnn {
        #[arg(long)]
        index: PathBuf,
    },
    /// Build an index from a JSONL file of documents.
    Index {
        /// Input JSONL file ({"id": ..., "title": ..., "body": ...} per line).
        #[arg(long)]
        input: PathBuf,
        /// Output index directory.
        #[arg(long)]
        out: PathBuf,
        /// Document reordering strategy (doc_id assignment for compression).
        #[arg(long, value_enum, default_value_t = ReorderArg::None)]
        reorder: ReorderArg,
        /// Weight of title terms (1 = no extra weight). With --code this
        /// applies to the path, parent and symbol fields of BM25F.
        #[arg(long, default_value_t = 2)]
        title_weight: u32,
        /// External (sharded, spill-to-disk) build for corpora larger than
        /// memory. Streams the input ("-" reads stdin), writes the index
        /// directly to disk. Incompatible with --reorder.
        #[arg(long)]
        external: bool,
        /// Code-oriented tokenizer: keep full identifiers and also split
        /// camelCase / snake_case / dotted paths into components.
        #[arg(long)]
        code: bool,
        /// Also write CodeRankEmbed vectors into the same index directory,
        /// keyed by the inverted index's internal doc_ids (needs
        /// `--features semantic`).
        #[arg(long)]
        embed: bool,
        /// IVF cluster count (0 = ~2√N). Built next to embeddings when
        /// `--embed` is set. Cluster lists use the same compressed
        /// posting-block format as BM25.
        #[arg(long, default_value_t = 0)]
        ivf_clusters: usize,
    },
    /// Index a source tree for code search: walk the repo (honouring
    /// .gitignore), split files into declaration-sized chunks that keep
    /// their line numbers, and build a hybrid index.
    IndexRepo {
        /// Repository root (default: the current directory).
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Index directory. Defaults to a per-repo directory under the
        /// user cache, so the repository itself is never written to.
        #[arg(long)]
        index: Option<PathBuf>,
        /// Skip embeddings and build a lexical-only index (no model
        /// download, seconds instead of minutes).
        #[arg(long)]
        lexical: bool,
        /// BM25F weight for each of path, parent and symbol (body weight 1).
        #[arg(long, default_value_t = 2)]
        title_weight: u32,
        /// IVF cluster count (0 = ~2\u{221a}N).
        #[arg(long, default_value_t = 0)]
        ivf_clusters: usize,
        /// Retrain the IVF/PQ quantizer instead of reusing the trained one.
        /// A normal rebuild reuses it, which is what makes small edits fast.
        #[arg(long)]
        retrain: bool,
        /// Legacy single-index layout: every rebuild reprocesses the whole
        /// tree. The default is segmented — edits append a segment and
        /// tombstone stale chunks, so reindex cost tracks the edit.
        #[arg(long)]
        single: bool,
    },
    /// Generate a CodeSearchNet-style eval set from a source tree: each
    /// documented declaration becomes (query = its doc comment, relevant
    /// doc = the code with the comment stripped). Writes corpus.jsonl,
    /// queries.tsv, qrels.tsv, queries.txt into --out.
    EvalGen {
        /// Repository root to mine.
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Output directory for the eval files.
        #[arg(long)]
        out: PathBuf,
        /// Maximum queries to emit (0 = all documented declarations).
        #[arg(long, default_value_t = 0)]
        max_queries: usize,
        /// Minimum words in a doc comment for it to become a query;
        /// one-liners like "Returns x." carry no retrieval signal.
        #[arg(long, default_value_t = 6)]
        min_words: usize,
    },
    /// Run the Model Context Protocol server over stdio, exposing code
    /// search to an MCP client such as Claude Code.
    Mcp {
        /// Repository root. Default: the git work tree enclosing the
        /// current directory (MCP clients start the server in the project
        /// directory), else the current directory itself.
        #[arg(long)]
        root: Option<PathBuf>,
        /// Index directory (default: per-repo directory under the user cache).
        #[arg(long)]
        index: Option<PathBuf>,
        /// Lexical-only: no embeddings, no model download.
        #[arg(long)]
        lexical: bool,
        /// Rebuild at startup even if an index already exists.
        #[arg(long)]
        rebuild: bool,
        /// Do not watch the tree; the index only changes on `reindex`.
        #[arg(long)]
        no_watch: bool,
        /// Legacy single-index layout (see `index-repo --single`).
        #[arg(long)]
        single: bool,
        /// Default number of results per search.
        #[arg(long, default_value_t = 15)]
        top_k: usize,
#[command(flatten)]
        knobs: FusionArgs,
    },
    /// Search an index from the command line (Block-Max WAND).
    Search {
        /// Index directory. Defaults to the index built for `--root`, so a
        /// repository indexed with `index-repo` needs no path here.
        #[arg(long)]
        index: Option<PathBuf>,
        /// Repository whose index to search (default: current directory).
        #[arg(long)]
        root: Option<PathBuf>,
        /// Query string.
        #[arg(long)]
        query: String,
        /// Number of results to return.
        #[arg(long, default_value_t = 15)]
        top_k: usize,
        /// Render each result title as a clickable terminal hyperlink using
        /// this URL template. `{id}` and `{title}` are substituted (title is
        /// percent-encoded). E.g. for Wikipedia:
        /// `--url 'https://en.wikipedia.org/?curid={id}'`.
        #[arg(long)]
        url: Option<String>,
        /// Ranking mode: embedding-first hybrid (default: encoder over all
        /// vectors + BM25 helper), lexical BM25, BM25-then-rerank, or
        /// encoder-only. Use lambdamart for learned hybrid reranking (top 50).
        /// Hybrid falls back to BM25 (with a note) when the
        /// index has no embeddings or encoder initialization fails. Explicit
        /// semantic/rerank/lambdamart modes fail if semantic execution is unavailable.
        #[arg(long, value_enum, default_value_t = RankMode::Hybrid)]
        mode: RankMode,
        /// Also accepted as an alias for `--mode hybrid`.
        #[arg(long)]
        hybrid: bool,
        /// Alias for `--mode bm25`: lexical only, no encoder. Agents carry
        /// the flag over from `index-repo --lexical`, so accept it here too.
        #[arg(long, conflicts_with = "hybrid")]
        lexical: bool,
        /// Emit results as one JSON object per line: {"id","path","start","end","name","score"}.
        #[arg(long)]
        json: bool,
#[command(flatten)]
        knobs: FusionArgs,
    },
    /// Precompute CodeRankEmbed vectors for an existing index (needs
    /// `--features semantic`). Writes `<index>/embeddings.bin`.
    Embed {
        /// Index directory (must already contain a lexical index).
        #[arg(long)]
        index: PathBuf,
        /// Same JSONL used to build the index (`id` / `title` / `body`).
        #[arg(long)]
        input: PathBuf,
    },
    /// Retrieval-quality eval on a labeled code-search query set.
    EvalCode {
        #[arg(long)]
        index: PathBuf,
        /// TSV: query_id <tab> query text.
        #[arg(long)]
        queries: PathBuf,
        /// TREC qrels: query_id 0 doc_id relevance.
        #[arg(long)]
        qrels: PathBuf,
        #[arg(long, default_value_t = 10)]
        top_k: usize,
#[command(flatten)]
        knobs: FusionArgs,
    },
    /// Interactive query prompt: load the index once, then type queries and
    /// see results + per-query latency live. `\bench N` repeats the last
    /// query N times and reports latency percentiles.
    Repl {
        /// Index directory. Defaults to the index built for `--root`.
        #[arg(long)]
        index: Option<PathBuf>,
        /// Repository whose index to open (default: current directory).
        #[arg(long)]
        root: Option<PathBuf>,
        /// Number of results to return per query.
        #[arg(long, default_value_t = 15)]
        top_k: usize,
        /// Clickable-link URL template; see `search --url`.
        #[arg(long)]
        url: Option<String>,
    },
    /// Serve the HTTP search API.
    Serve {
        /// Index directory.
        #[arg(long)]
        index: PathBuf,
        /// Listen address.
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
    },
    /// Add documents from a JSONL file to a segmented index (creates the
    /// index if the directory is empty).
    Add {
        /// Segmented index directory.
        #[arg(long)]
        index: PathBuf,
        /// Input JSONL file.
        #[arg(long)]
        input: PathBuf,
        /// BM25F-lite title boost (used when creating a new index).
        #[arg(long, default_value_t = 2)]
        title_weight: u32,
        /// Change-detecting mode: skip documents whose content is
        /// unchanged, replace changed ones, add new ones.
        #[arg(long)]
        upsert: bool,
    },
    /// Tombstone a document by external id in a segmented index.
    Delete {
        /// Segmented index directory.
        #[arg(long)]
        index: PathBuf,
        /// External document id to delete.
        #[arg(long)]
        id: String,
    },
    /// Compact a segmented index: merge all segments, dropping tombstones.
    Merge {
        /// Segmented index directory.
        #[arg(long)]
        index: PathBuf,
    },
    /// Migrate a v3 index to the current format in place.
    Migrate {
        /// Index directory.
        #[arg(long)]
        index: PathBuf,
    },
    /// Keep a repository's index fresh: build it if missing, then rebuild
    /// after every burst of edits until stopped (Ctrl-C). One watcher per
    /// repository; a second start is refused. `session start` runs this
    /// detached for agent sessions.
    Watch {
        /// Repository root (default: the current directory).
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Lexical-only index: no encoder, no model download.
        #[arg(long)]
        lexical: bool,
        /// Exit once no live session lease remains (after the grace
        /// period). Without this the watcher runs until stopped.
        #[arg(long)]
        leased: bool,
        /// Seconds to linger after the last lease is released.
        #[arg(long, default_value_t = crate::daemon::DEFAULT_GRACE_SECS)]
        grace_secs: u64,
        /// Idle seconds before the encoder is unloaded to free memory.
        #[arg(long, default_value_t = crate::daemon::DEFAULT_UNLOAD_SECS)]
        unload_secs: u64,
        /// BM25F weight for path, parent and symbol when creating the index.
        #[arg(long, default_value_t = 2)]
        title_weight: u32,
        /// Stop the running watcher for `--root` instead of starting one.
        #[arg(long)]
        stop: bool,
    },
    /// Agent-session lifecycle for the background watcher. `start` takes a
    /// lease and launches the watcher if none runs; `end` releases the
    /// lease (the watcher exits after the last one); `list` shows leases.
    /// Meant for editor/agent hooks: the Claude Code plugin calls `start`
    /// on SessionStart and `end` on SessionEnd.
    Session {
        #[command(subcommand)]
        action: SessionAction,
    },
    /// Show how hips cuts one file into chunks: the grammar used, each
    /// chunk's lines, kind, name and parent. `--sexp` prints the parse
    /// tree, for writing `tree-sitters/<language>.scm` queries.
    Chunks {
        /// File to chunk.
        #[arg(long)]
        file: PathBuf,
        /// Print the tree-sitter parse tree instead of the chunks.
        #[arg(long)]
        sexp: bool,
    },
    /// Index and watcher status for a repository: what is indexed, whether
    /// a watcher is running, and which sessions hold it.
    Status {
        /// Repository root (default: the current directory).
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Emit one JSON object instead of text.
        #[arg(long)]
        json: bool,
    },
    /// Benchmark queries against an index.
    Bench {
        /// Index directory.
        #[arg(long)]
        index: PathBuf,
        /// Text file with one query per line.
        #[arg(long)]
        queries: PathBuf,
        /// Number of results per query.
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        #[arg(long, value_enum, default_value_t = RankMode::Bm25)]
        mode: RankMode,
        #[arg(long)]
        hybrid: bool,
#[command(flatten)]
        knobs: FusionArgs,
        /// Repeat the hybrid timing sweep over these candidate counts
        /// (comma-separated). Empty means just `--semantic-candidates`.
        #[arg(long, default_value = "")]
        candidate_sweep: String,
    },
}

#[derive(Subcommand)]
enum SessionAction {
    /// Take a lease for a session and ensure the watcher runs. Watches the
    /// enclosing git work tree of `--root`; outside a git repository it
    /// does nothing unless `--any-dir` is given.
    Start {
        /// Directory the session was opened in (default: current directory).
        #[arg(long)]
        root: Option<PathBuf>,
        /// Session id (default: taken from `--hook` input).
        #[arg(long)]
        id: Option<String>,
        /// Pid of the agent process; the lease is dropped when it exits.
        /// Default: the parent process (the shell or agent that ran this).
        #[arg(long)]
        pid: Option<u32>,
        /// Read a Claude Code hook payload from stdin (`session_id`, `cwd`)
        /// and answer with hook JSON. Never fails the hook.
        #[arg(long)]
        hook: bool,
        /// Lexical-only index for this repository's watcher.
        #[arg(long)]
        lexical: bool,
        /// Watch even outside a git repository.
        #[arg(long)]
        any_dir: bool,
        #[arg(long, default_value_t = crate::daemon::DEFAULT_GRACE_SECS)]
        grace_secs: u64,
        #[arg(long, default_value_t = crate::daemon::DEFAULT_UNLOAD_SECS)]
        unload_secs: u64,
    },
    /// Release a session's lease.
    End {
        #[arg(long)]
        root: Option<PathBuf>,
        #[arg(long)]
        id: Option<String>,
        /// Read the session id and cwd from a Claude Code hook payload.
        #[arg(long)]
        hook: bool,
    },
    /// List the sessions leasing a repository's watcher.
    List {
        #[arg(long, default_value = ".")]
        root: PathBuf,
    },
}

pub fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    crate::verbosity::set(cli.verbose);
    match cli.command {
        Command::BuildAnn { index } => {
            let built = crate::hnsw::build_segments(&index)?;
            println!("built HNSW graphs for {built} segments; reopen readers to use them");
            Ok(())
        }
        Command::Index {
            input,
            out,
            reorder,
            title_weight,
            external,
            code,
            embed,
            ivf_clusters,
        } => cmd_index(
            &input,
            &out,
            reorder.into(),
            title_weight,
            external,
            code,
            embed,
            ivf_clusters,
        ),
        Command::IndexRepo {
            root,
            index,
            lexical,
            title_weight,
            ivf_clusters,
            retrain,
            single,
        } => cmd_index_repo(
            &root,
            index.as_deref(),
            !lexical,
            title_weight,
            ivf_clusters,
            retrain,
            !single,
        ),
        Command::EvalGen {
            root,
            out,
            max_queries,
            min_words,
        } => cmd_eval_gen(&root, &out, max_queries, min_words),
        Command::Mcp {
            root,
            index,
            lexical,
            rebuild,
            no_watch,
            single,
            top_k,
            knobs,
        } => cmd_mcp(
            &root.unwrap_or_else(|| {
                crate::daemon::project_root(Path::new("."))
                    .unwrap_or_else(|| PathBuf::from("."))
            }),
            index.as_deref(),
            !lexical,
            rebuild,
            !no_watch,
            !single,
            top_k,
            knobs.to_opts(RankMode::Hybrid),
        ),
        Command::Search {
            index,
            root,
            query,
            top_k,
            url,
            mode,
            hybrid,
            lexical,
            json,
            knobs,
        } => cmd_search(
            &resolve_index(index.as_deref(), root.as_deref())?,
            root.as_deref(),
            &query,
            top_k,
            url.as_deref(),
            json,
            knobs.to_opts(if hybrid {
                RankMode::Hybrid
            } else if lexical {
                RankMode::Bm25
            } else {
                mode
            }),
        ),
        Command::Embed { index, input } => cmd_embed(&index, &input),
        Command::EvalCode {
            index,
            queries,
            qrels,
            top_k,
            knobs,
        } => cmd_eval_code(
            &index,
            &queries,
            &qrels,
            top_k,
            knobs.to_opts(RankMode::Hybrid),
        ),
        Command::Repl {
            index,
            root,
            top_k,
            url,
        } => cmd_repl(
            &resolve_index(index.as_deref(), root.as_deref())?,
            top_k,
            url.as_deref(),
        ),
        Command::Serve { index, addr } => cmd_serve(&index, &addr),
        Command::Add {
            index,
            input,
            title_weight,
            upsert,
        } => cmd_add(&index, &input, title_weight, upsert),
        Command::Delete { index, id } => cmd_delete(&index, &id),
        Command::Merge { index } => cmd_merge(&index),
        Command::Migrate { index } => {
            let start = Instant::now();
            let terms = crate::migrate::migrate_v3_to_v4(&index)?;
            println!(
                "migrated {terms} terms to v4 in {:.2}s",
                start.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Command::Watch {
            root,
            lexical,
            leased,
            grace_secs,
            unload_secs,
            title_weight,
            stop,
        } => cmd_watch(&root, !lexical, leased, grace_secs, unload_secs, title_weight, stop),
        Command::Session { action } => cmd_session(action),
        Command::Chunks { file, sexp } => cmd_chunks(&file, sexp),
        Command::Status { root, json } => cmd_status(&root, json),
        Command::Bench {
            index,
            queries,
            top_k,
            mode,
            hybrid,
            knobs,
            candidate_sweep,
        } => cmd_bench(
            &index,
            &queries,
            top_k,
            knobs.to_opts(if hybrid { RankMode::Hybrid } else { mode }),
            &candidate_sweep,
        ),
    }
}


fn cmd_add(index_dir: &Path, input: &Path, title_weight: u32, upsert: bool) -> anyhow::Result<()> {
    use crate::segments::SegmentedWriter;
    let start = Instant::now();
    let text =
        fs::read_to_string(input).with_context(|| format!("failed to read {}", input.display()))?;
    let docs = indexer::parse_jsonl(&text)?;
    let mut writer = SegmentedWriter::open_or_create(index_dir, true, title_weight)?;
    if upsert {
        let (added, updated, unchanged) = writer.upsert_documents(&docs)?;
        println!(
            "upserted in {:.2}s: {added} added, {updated} updated, {unchanged} unchanged",
            start.elapsed().as_secs_f64()
        );
    } else {
        let name = writer.add_documents(&docs)?;
        println!(
            "added {} docs as segment {name} in {:.2}s",
            docs.len(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn cmd_delete(index_dir: &Path, id: &str) -> anyhow::Result<()> {
    use crate::segments::SegmentedWriter;
    let mut writer = SegmentedWriter::open_or_create(index_dir, true, 2)?;
    if writer.delete_document(id)? {
        println!("tombstoned {id:?}");
    } else {
        println!("{id:?} not found (or already deleted)");
    }
    Ok(())
}

fn cmd_merge(index_dir: &Path) -> anyhow::Result<()> {
    use crate::segments::SegmentedWriter;
    let start = Instant::now();
    let mut writer = SegmentedWriter::open_or_create(index_dir, true, 2)?;
    writer.merge_all()?;
    println!("merged in {:.2}s", start.elapsed().as_secs_f64());
    Ok(())
}

fn cmd_index(
    input: &Path,
    out: &Path,
    reorder: ReorderStrategy,
    title_weight: u32,
    external: bool,
    code: bool,
    embed: bool,
    ivf_clusters: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        reorder != ReorderStrategy::BpGpu || cfg!(feature = "gpu"),
        "this binary was built without GPU support; rebuild with `cargo build --release --features gpu`"
    );
    if external {
        anyhow::ensure!(
            reorder == ReorderStrategy::None,
            "--external assigns doc_ids while streaming; document reordering is not supported"
        );
        anyhow::ensure!(
            !code,
            "--code is not supported with --external in this prototype"
        );
        anyhow::ensure!(!embed, "--embed is not supported with --external");
        return cmd_index_external(input, out, title_weight);
    }
    if embed {
        require_semantic()?;
    }
    let start = Instant::now();
    // Streamed: raw text and parsed documents never accumulate beyond one
    // chunk, so peak memory tracks the index being built, not the input.
    let mut index = indexer::build_index_from_jsonl_ex(
        input,
        true,
        title_weight,
        DEFAULT_BLOCK_SIZE,
        reorder,
        code,
        embed,
    )?;
    let embed_texts = index.take_embed_texts();
    let built = start.elapsed();
    let size = storage::save_index(&index, out)?;

    let postings = index.total_postings();
    println!(
        "indexed {} docs, {} terms, {} postings in {:.2}s (build {:.2}s + save {:.2}s, reorder: {:?})",
        index.num_docs(),
        index.num_terms(),
        postings,
        start.elapsed().as_secs_f64(),
        built.as_secs_f64(),
        (start.elapsed() - built).as_secs_f64(),
        reorder
    );
    if code {
        println!("tokenizer: code (full identifiers + camelCase/snake_case/dotted splits)");
    }
    println!("avg doc len: {:.1} tokens", index.avg_doc_len());
    println!(
        "index written to {} ({} bytes, {:.2} bytes/posting incl. metadata)",
        out.display(),
        size,
        size as f64 / postings.max(1) as f64
    );
    if embed {
        let texts = embed_texts.context("internal error: embed texts were dropped")?;
        let lens: Vec<u32> = index.docs().iter().map(|d| d.doc_len).collect();
        cmd_write_embeddings(out, &texts, &lens, ivf_clusters)?;
    } else {
        remove_stale_vector_sidecars(out);
    }
    Ok(())
}

/// Rebuilding an index in place renumbers doc_ids; vector sidecars from a
/// previous --embed build would map stale rows onto the new ids
/// (undetectably when the doc count happens to match). Remove them rather
/// than serve wrong scores; `embed` recreates them.
fn remove_stale_vector_sidecars(out: &Path) {
    let mut removed = Vec::new();
    for name in ["embeddings.bin", "ivf.bin", "pq.bin", "keys.bin"] {
        if fs::remove_file(out.join(name)).is_ok() {
            removed.push(name);
        }
    }
    if !removed.is_empty() {
        println!(
            "removed stale vector sidecars from previous embedded build: {} \
             (rerun with --embed to rebuild them)",
            removed.join(", ")
        );
    }
}

fn cmd_index_external(input: &Path, out: &Path, title_weight: u32) -> anyhow::Result<()> {
    use crate::external;
    use crate::postings::DEFAULT_BLOCK_SIZE as BS;
    let start = Instant::now();
    let stats = if input.as_os_str() == "-" {
        let stdin = std::io::stdin();
        let mut lock = stdin.lock();
        external::build_index_external(
            &mut lock,
            out,
            true,
            title_weight,
            BS,
            external::DEFAULT_SPILL_BUDGET,
        )?
    } else {
        let file =
            fs::File::open(input).with_context(|| format!("failed to read {}", input.display()))?;
        let mut reader = std::io::BufReader::with_capacity(1 << 20, file);
        external::build_index_external(
            &mut reader,
            out,
            true,
            title_weight,
            BS,
            external::DEFAULT_SPILL_BUDGET,
        )?
    };
    remove_stale_vector_sidecars(out);
    println!(
        "indexed {} docs, {} terms, {} postings in {:.2}s (external build)",
        stats.num_docs,
        stats.num_terms,
        stats.num_postings,
        start.elapsed().as_secs_f64(),
    );
    println!(
        "  stream+tokenize+spill: {:.2}s ({} shards)  merge+compress: {:.2}s",
        stats.stream_secs, stats.num_shards, stats.merge_secs
    );
    println!(
        "index written to {} ({} bytes, {:.2} bytes/posting incl. metadata)",
        out.display(),
        stats.index_bytes,
        stats.index_bytes as f64 / stats.num_postings.max(1) as f64
    );
    Ok(())
}

/// Percent-encode a string for use in a URL path/query (RFC 3986
/// unreserved set kept verbatim, everything else `%XX`).
fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Render `text` as a clickable link to `url`, adapting to the terminal:
///
/// - non-TTY (piped/redirected): plain `text`, no escapes.
/// - Apple Terminal.app: ignores OSC 8 hyperlinks, but auto-linkifies a
///   *visible* URL on Cmd+click — so show the URL, dimmed, after the title.
/// - everything else (iTerm2, kitty, wezterm, VS Code, ...): an OSC 8
///   hyperlink on an underlined title — clickable, and visibly a link.
fn link(url: &str, text: &str) -> String {
    use std::io::IsTerminal;
    if !std::io::stdout().is_terminal() {
        return text.to_string();
    }
    if std::env::var("TERM_PROGRAM").as_deref() == Ok("Apple_Terminal") {
        // Dim the URL so the title stays prominent; Cmd+click opens it.
        format!("{text}  \x1b[2m{url}\x1b[0m")
    } else {
        // \x1b[4m / \x1b[24m = underline on/off, inside the OSC 8 link.
        format!("\x1b]8;;{url}\x1b\\\x1b[4m{text}\x1b[24m\x1b]8;;\x1b\\")
    }
}

/// Build a result URL from a `--url` template (`{id}` / `{title}`).
fn result_url(template: &str, id: &str, title: &str) -> String {
    template
        .replace("{id}", &percent_encode(id))
        .replace("{title}", &percent_encode(title))
}

/// Render a result title, clickable if a URL template is given.
fn render_title(url_template: Option<&str>, id: &str, title: &str) -> String {
    match url_template {
        Some(t) => link(&result_url(t, id, title), title),
        None => title.to_string(),
    }
}

/// Hybrid retrieval needs the `semantic` feature. Rather than refusing to
/// run, a binary built without it degrades to lexical search and says so:
/// BM25 over the code tokenizer is still useful on its own.
fn embed_or_degrade(embed: bool) -> bool {
    if embed && !cfg!(feature = "semantic") {
        eprintln!(
            "warning: this binary was built without CodeRankEmbed, so search will be \
             lexical (BM25) only.\n         For hybrid search, reinstall with \
             `cargo install --path . --features semantic`."
        );
        return false;
    }
    embed
}

/// Resolve which index directory to open.
///
/// An explicit `--index` wins. Otherwise the per-repo index for `--root`
/// (default: the working directory) is used, which is where `index-repo`
/// puts it — so callers never have to know the cache path.
fn resolve_index(index: Option<&Path>, root: Option<&Path>) -> anyhow::Result<PathBuf> {
    if let Some(dir) = index {
        return Ok(dir.to_path_buf());
    }
    let root = root.unwrap_or_else(|| Path::new("."));
    let dir = crate::codeindex::default_index_dir(root);
    if crate::daemon::index_exists(&dir) {
        return Ok(dir);
    }
    // An agent launched in a subdirectory of an indexed repository: the
    // watcher indexes the git work tree, so look upwards before giving up.
    if let Some((_, ancestor)) = crate::codeindex::find_ancestor_index(root) {
        return Ok(ancestor);
    }
    // A watcher may be building this very index right now.
    if let Some(status) = crate::daemon::wait_for_idle(&dir, std::time::Duration::from_secs(10))
    {
        if crate::daemon::index_exists(&dir) {
            return Ok(dir);
        }
        anyhow::bail!(
            "the background watcher (pid {}) is still building the index for {}; retry in a moment{}",
            status.pid,
            root.display(),
            status
                .last_error
                .as_deref()
                .map(|e| format!(" (last error: {e})"))
                .unwrap_or_default()
        );
    }
    anyhow::bail!(
        "no index for {} yet — build one with `hips index-repo --root {}`",
        root.display(),
        root.display()
    )
}

/// Build (or rebuild) a code-search index for a source tree.
fn cmd_index_repo(
    root: &Path,
    index: Option<&Path>,
    embed: bool,
    title_weight: u32,
    ivf_clusters: usize,
    retrain: bool,
    segmented: bool,
) -> anyhow::Result<()> {
    let index_dir = match index {
        Some(dir) => dir.to_path_buf(),
        None => crate::codeindex::default_index_dir(root),
    };
    let opts = crate::codeindex::BuildOpts {
        embed: embed_or_degrade(embed),
        title_weight,
        reorder: ReorderStrategy::None,
        ivf_clusters,
        retrain,
        segmented,
        quiet: !crate::verbosity::verbose(),
    };
    let indexer = crate::codeindex::RepoIndexer::new(root, &index_dir, opts)?;
    let manifest = indexer.build()?;
    if !crate::verbosity::verbose() {
        println!(
            "indexed {} chunks from {} files in {:.1}s ({})",
            manifest.num_docs,
            manifest.num_files,
            manifest.build_secs,
            if manifest.embedded {
                format!("{} embedded, {} cached", manifest.encoded, manifest.cached)
            } else {
                "lexical only".to_string()
            }
        );
        return Ok(());
    }
    println!(
        "indexed {} chunks from {} files in {:.2}s",
        manifest.num_docs, manifest.num_files, manifest.build_secs
    );
    println!("index: {}", index_dir.display());
    if manifest.embedded {
        println!(
            "embeddings: {} encoded, {} reused from cache",
            manifest.encoded, manifest.cached
        );
    } else {
        // The degrade warning already explains a missing-feature build; only
        // suggest hybrid when this binary could actually do it.
        if cfg!(feature = "semantic") {
            println!("mode: lexical only (drop --lexical for hybrid search)");
        } else {
            println!("mode: lexical only");
        }
    }
    println!(
        "search it: hips search --root {} --query '...'{}",
        root.display(),
        if manifest.embedded { " --mode hybrid" } else { "" }
    );
    Ok(())
}

/// Mine a source tree for (doc comment, code) pairs and write an eval set.
fn cmd_eval_gen(
    root: &Path,
    out: &Path,
    max_queries: usize,
    min_words: usize,
) -> anyhow::Result<()> {
    let chunks = crate::repo::collect_chunks(root)?;
    anyhow::ensure!(!chunks.is_empty(), "no source chunks under {}", root.display());
    fs::create_dir_all(out)?;

    let mut corpus = String::new();
    let mut queries_tsv = String::new();
    let mut queries_txt = String::new();
    let mut qrels = String::new();
    let mut n_queries = 0usize;
    for chunk in &chunks {
        let id = chunk.id();
        let title = chunk.title();
        // Every chunk goes into the corpus; documented ones are indexed
        // with the doc comment stripped so queries cannot match their own
        // text, mirroring CodeSearchNet's docstring-removal protocol.
        // Only named declarations become queries: whole-file chunks of
        // config or markdown start with comments too, but "THIS FILE IS
        // AUTOMATICALLY GENERATED" is not a retrieval query.
        let split = chunk
            .name
            .as_ref()
            .and_then(|_| crate::repo::split_doc_comment(&chunk.body));
        let body = split.as_ref().map(|s| s.code.as_str()).unwrap_or(&chunk.body);
        corpus.push_str(&serde_json::to_string(
            &serde_json::json!({"id": id, "title": title, "body": body}),
        )?);
        corpus.push('\n');

        if let Some(split) = split {
            let words = split.doc.split_whitespace().count();
            if words < min_words || (max_queries > 0 && n_queries >= max_queries) {
                continue;
            }
            let qid = format!("q{n_queries}");
            // TSV: tabs/newlines in doc text would corrupt the format.
            let clean = split.doc.replace(['\t', '\n'], " ");
            queries_tsv.push_str(&format!("{qid}\t{clean}\n"));
            queries_txt.push_str(&clean);
            queries_txt.push('\n');
            qrels.push_str(&format!("{qid}\t0\t{id}\t1\n"));
            n_queries += 1;
        }
    }
    anyhow::ensure!(
        n_queries > 0,
        "no documented declarations with >= {min_words}-word summaries found"
    );
    fs::write(out.join("corpus.jsonl"), corpus)?;
    fs::write(out.join("queries.tsv"), queries_tsv)?;
    fs::write(out.join("queries.txt"), queries_txt)?;
    fs::write(out.join("qrels.tsv"), qrels)?;
    println!(
        "eval set: {} corpus chunks, {} queries -> {}",
        chunks.len(),
        n_queries,
        out.display()
    );
    println!(
        "next: hips index --input {}/corpus.jsonl --out <idx> --code --embed",
        out.display()
    );
    println!(
        "then: hips eval-code --index <idx> --queries {}/queries.tsv --qrels {}/qrels.tsv",
        out.display(),
        out.display()
    );
    Ok(())
}

/// Serve code search to an MCP client over stdio.
fn cmd_mcp(
    root: &Path,
    index: Option<&Path>,
    embed: bool,
    rebuild: bool,
    watch: bool,
    segmented: bool,
    top_k: usize,
    search: SearchOpts,
) -> anyhow::Result<()> {
    let root = root.to_path_buf();
    let index_dir = match index {
        Some(dir) => dir.to_path_buf(),
        None => crate::codeindex::default_index_dir(&root),
    };
    let config = crate::mcp::ServerConfig {
        root,
        index_dir,
        build: crate::codeindex::BuildOpts {
            embed: embed_or_degrade(embed),
            title_weight: 2,
            reorder: ReorderStrategy::None,
            ivf_clusters: 0,
            retrain: false,
            segmented,
            // Build progress is useful during the first (slow) index; it
            // goes to stderr, since stdout carries the JSON-RPC frames.
            quiet: false,
        },
        force_rebuild: rebuild,
        watch,
        default_top_k: top_k,
        search,
    };
    let mut server = crate::mcp::Server::start(config)?;
    server.serve()
}

fn cmd_search(
    index_dir: &Path,
    root: Option<&Path>,
    query: &str,
    top_k: usize,
    url_template: Option<&str>,
    json: bool,
    opts: SearchOpts,
) -> anyhow::Result<()> {
    // If the watcher is mid-rebuild after an edit, a search issued right
    // now should see the edit: wait for it before opening. A segmented
    // rebuild tombstones stale chunks before appending their replacements,
    // so reading mid-rebuild can miss both; the bound only guards against
    // a wedged watcher (steady-state rebuilds measure 20-170 ms, a cold
    // encoder 3-5 s).
    crate::daemon::wait_for_idle(index_dir, std::time::Duration::from_secs(20));
    let index = searcher::AnyIndex::open(index_dir)?;
    let mut opts = opts;
    // Ids are `path:start-end` relative to the indexed root. When the
    // caller's `--root` is a subdirectory of it, show paths relative to the
    // caller so the printed location opens from where the caller stands.
    let rebase = id_rebaser(index_dir, root);
    let log = |mode: RankMode,
               took_ms: f64,
               build_pairs: &dyn Fn() -> Vec<(String, usagelog::HitScore)>| {
        if !usagelog::enabled() {
            return;
        }
        let (hits, hit_scores): (Vec<_>, Vec<_>) = build_pairs().into_iter().unzip();
        usagelog::record(&usagelog::UsageEvent {
            ts: usagelog::now_secs(),
            source: "cli",
            agent: usagelog::detect_agent(),
            cwd: usagelog::cwd_string(),
            root: usagelog::path_string(root),
            index_dir: index_dir.to_string_lossy().to_string(),
            query,
            mode: format!("{mode:?}").to_lowercase(),
            top_k,
            path_glob: None,
            n_hits: hits.len(),
            took_ms,
            hits,
            hit_scores: Some(hit_scores),
            scope_matched: None,
            query_cache_hit: None,
            ensure_fresh_ms: None,
        });
    };
    // Hybrid is the default, but it needs an encoder build and stored
    // vectors; fall back to lexical BM25 (with a note) rather than fail.
    let verbose = crate::verbosity::verbose();
    if opts.mode != RankMode::Bm25 && (!cfg!(feature = "semantic") || !index.has_vectors()) {
        let reason = if cfg!(feature = "semantic") {
            "index has no embeddings"
        } else {
            "built without --features semantic"
        };
        anyhow::ensure!(
            opts.mode == RankMode::Hybrid,
            "requested {:?} search cannot proceed: {reason}", opts.mode
        );
        eprintln!("note: {reason} — using lexical BM25 (pass --mode bm25 to silence)");
        opts.mode = RankMode::Bm25;
    }
    // The encoder needs its weights on disk (or a network to fetch them).
    // Offline with an empty cache, degrade to BM25 and say so: that note
    // changes how the caller should read the results.
    #[cfg(feature = "semantic")]
    let embedder = if opts.mode != RankMode::Bm25 {
        match crate::embedder::Embedder::load() {
            Ok(e) => Some(e),
            Err(err) => {
                if opts.mode != RankMode::Hybrid {
                    return Err(err.context(format!("requested {:?} search cannot proceed", opts.mode)));
                }
                eprintln!(
                    "note: CodeRankEmbed unavailable ({err:#}); using lexical BM25 only"
                );
                opts.mode = RankMode::Bm25;
                None
            }
        }
    } else {
        None
    };
    if opts.mode == RankMode::Bm25 {
        let mut outcome = index.search(query, top_k);
        for r in outcome.results.iter_mut() {
            r.id = rebase(&r.id);
        }
        if json {
            print_json(outcome.results.iter().map(|r| (r.id.as_str(), r.title.as_str(), r.score)));
        } else if verbose {
            print_outcome(query, &outcome, url_template);
        } else {
            print_compact(outcome.results.iter().map(|r| (r.id.as_str(), r.title.as_str())));
        }
        log(RankMode::Bm25, outcome.took_ms, &|| {
            outcome
                .results
                .iter()
                .map(|r| {
                    (
                        r.id.clone(),
                        usagelog::HitScore {
                            score: r.score,
                            bm25: Some(r.score),
                            semantic: None,
                        },
                    )
                })
                .collect()
        });
        return Ok(());
    }
    #[cfg(feature = "semantic")]
    let timed = crate::query::run_ranked_with(
        &index,
        embedder.as_ref().expect("encoder loaded above"),
        query,
        top_k,
        &opts,
    ).context("semantic query failed; no results returned")?;
    #[cfg(not(feature = "semantic"))]
    let timed = run_ranked(&index, query, top_k, &opts)?;
    let mut timed = timed;
    for r in timed.results.iter_mut() {
        r.id = rebase(&r.id);
    }
    log(opts.mode, timed.total_ms, &|| {
        timed
            .results
            .iter()
            .map(|r| {
                (
                    r.id.clone(),
                    usagelog::HitScore {
                        score: r.score,
                        bm25: (opts.mode != RankMode::Semantic).then_some(r.bm25),
                        semantic: Some(r.semantic),
                    },
                )
            })
            .collect()
    });
    if json {
        print_json(timed.results.iter().map(|r| (r.id.as_str(), r.title.as_str(), r.score)));
        return Ok(());
    }
    if !verbose {
        print_compact(timed.results.iter().map(|r| (r.id.as_str(), r.title.as_str())));
        return Ok(());
    }
    println!(
        "query: {query:?}  ({:.3} ms  bm25 {:.3} + embed {:.3} + score {:.3})  mode={:?}",
        timed.total_ms, timed.bm25_ms, timed.embed_ms, timed.score_ms, opts.mode
    );
    if timed.results.is_empty() {
        println!("no results");
    }
    for (rank, r) in timed.results.iter().enumerate() {
        println!(
            "{:>3}. {:<12} {:>8.4}  bm25={:>8.4}  sem={:>7.4}  {}",
            rank + 1,
            r.id,
            r.score,
            r.bm25,
            r.semantic,
            render_title(url_template, &r.id, &r.title),
        );
    }
    let s = &timed.stats;
    if let Some(v) = &timed.vector_stats {
        println!("vector candidates: dot_products={} graph_segments={} exact_segments={} graph_fallbacks={}",
            v.distance_computations, v.graph_segments, v.exact_segments, v.graph_fallbacks);
    }
    println!(
        "stats: docs_total={} query_terms={} postings_visited={} docs_scored={} blocks_visited={} blocks_skipped={}",
        s.num_docs_total,
        s.num_query_terms,
        s.num_postings_visited,
        s.num_docs_scored,
        s.num_blocks_visited,
        s.num_blocks_skipped
    );
    Ok(())
}

/// Default search output: one hit per line, location then declaration name.
/// The title is `path::name`; the path is already the id's prefix, so only
/// the name is repeated.
/// A function mapping index ids to ids relative to `root`, for callers
/// standing in a subdirectory of the indexed tree. Identity otherwise.
fn id_rebaser(index_dir: &Path, root: Option<&Path>) -> Box<dyn Fn(&str) -> String> {
    let identity: Box<dyn Fn(&str) -> String> = Box::new(|id: &str| id.to_string());
    let Some(root) = root else {
        return identity;
    };
    let Ok(here) = root.canonicalize() else {
        return identity;
    };
    let Ok(manifest) = crate::codeindex::Manifest::load(index_dir) else {
        return identity;
    };
    let indexed = PathBuf::from(&manifest.root);
    let Ok(sub) = here.strip_prefix(&indexed) else {
        return identity;
    };
    if sub.as_os_str().is_empty() {
        return identity;
    }
    let sub: Vec<String> = sub
        .to_string_lossy()
        .replace('\\', "/")
        .split('/')
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    Box::new(move |id: &str| match crate::repo::parse_id(id) {
        Some((path, start, end)) => format!("{}:{start}-{end}", relative_to(&sub, path)),
        None => id.to_string(),
    })
}

/// `path` (relative to a root) rewritten relative to the subdirectory
/// `from` of that root: drop the shared prefix, climb the rest with `..`.
fn relative_to(from: &[String], path: &str) -> String {
    let parts: Vec<&str> = path.split('/').collect();
    let shared = from
        .iter()
        .zip(parts.iter())
        .take_while(|(a, b)| a.as_str() == **b)
        .count();
    let mut out: Vec<&str> = vec![".."; from.len() - shared];
    out.extend_from_slice(&parts[shared..]);
    out.join("/")
}

fn cmd_watch(
    root: &Path,
    embed: bool,
    leased: bool,
    grace_secs: u64,
    unload_secs: u64,
    title_weight: u32,
    stop: bool,
) -> anyhow::Result<()> {
    if stop {
        // A watcher started for exactly this root wins; otherwise fall back
        // to the enclosing project, which is how session watchers are keyed
        // (see `daemon::session_start`).
        let exact = crate::codeindex::default_index_dir(root);
        let stopped = crate::daemon::stop_watcher(&exact)
            || crate::daemon::project_root(root)
                .map(|project| crate::codeindex::default_index_dir(&project))
                .is_some_and(|dir| dir != exact && crate::daemon::stop_watcher(&dir));
        if stopped {
            println!("stopping the watcher for {}", root.display());
        } else {
            println!("no watcher running for {}", root.display());
        }
        return Ok(());
    }
    crate::daemon::run_watch(
        root,
        crate::daemon::WatchOpts {
            embed: embed_or_degrade(embed),
            leased,
            grace_secs,
            unload_secs,
            title_weight,
        },
    )
}

/// Read a hook payload from stdin (when `--hook`), else nothing.
fn hook_input(hook: bool) -> crate::daemon::HookInput {
    if !hook {
        return crate::daemon::HookInput::default();
    }
    let mut text = String::new();
    let _ = std::io::Read::read_to_string(&mut std::io::stdin(), &mut text);
    crate::daemon::HookInput::parse(&text).unwrap_or_default()
}

/// `session start` under `--hook` must never break the agent's startup:
/// errors go to stderr and the exit code stays 0.
fn hook_guard(hook: bool, result: anyhow::Result<()>) -> anyhow::Result<()> {
    match result {
        Err(e) if hook => {
            eprintln!("hips: {e:#}");
            Ok(())
        }
        other => other,
    }
}

fn cmd_session(action: SessionAction) -> anyhow::Result<()> {
    match action {
        SessionAction::Start {
            root,
            id,
            pid,
            hook,
            lexical,
            any_dir,
            grace_secs,
            unload_secs,
        } => {
            let input = hook_input(hook);
            let cwd = root
                .or_else(|| (!input.cwd.is_empty()).then(|| PathBuf::from(&input.cwd)))
                .unwrap_or_else(|| PathBuf::from("."));
            let session = id
                .or_else(|| (!input.session_id.is_empty()).then(|| input.session_id.clone()));
            let Some(session) = session else {
                return hook_guard(hook, Err(anyhow::anyhow!("no session id: pass --id or --hook")));
            };
            let pid = pid.unwrap_or_else(parent_pid);
            let opts = crate::daemon::StartOpts {
                lexical: lexical || env_flag("HIPS_WATCH_LEXICAL"),
                grace_secs,
                unload_secs,
                any_dir: any_dir || env_flag("HIPS_WATCH_ANY_DIR"),
            };
            let report = match crate::daemon::session_start(&cwd, &session, pid, &opts) {
                Ok(r) => r,
                Err(e) => return hook_guard(hook, Err(e)),
            };
            let Some(report) = report else {
                if !hook {
                    println!(
                        "{} is not inside a git repository; nothing to watch (use --any-dir to force)",
                        cwd.display()
                    );
                }
                return Ok(());
            };
            if hook {
                // Tell the agent the index is handled, so it neither runs
                // `index-repo` nor falls back to grep while it is built.
                let context = if report.index_exists {
                    format!(
                        "[hips] The code index for {} is kept fresh by a background watcher; \
                         search with `hips search --root . --query \"<what the code does>\"`. \
                         Do not run `hips index-repo`.",
                        report.root.display()
                    )
                } else {
                    format!(
                        "[hips] A background watcher is building the code index for {} now; \
                         `hips search --root . --query \"<what the code does>\"` waits for it. \
                         Do not run `hips index-repo`.",
                        report.root.display()
                    )
                };
                println!(
                    "{}",
                    serde_json::json!({
                        "hookSpecificOutput": {
                            "hookEventName": "SessionStart",
                            "additionalContext": context,
                        }
                    })
                );
            } else {
                println!(
                    "watching {} (watcher pid {}, {}; {} session{}; index {})",
                    report.root.display(),
                    report.watcher_pid,
                    if report.spawned { "started" } else { "already running" },
                    report.live_leases,
                    if report.live_leases == 1 { "" } else { "s" },
                    if report.index_exists { "ready" } else { "building" }
                );
            }
            Ok(())
        }
        SessionAction::End { root, id, hook } => {
            let input = hook_input(hook);
            let cwd = root
                .or_else(|| (!input.cwd.is_empty()).then(|| PathBuf::from(&input.cwd)))
                .unwrap_or_else(|| PathBuf::from("."));
            let session = id
                .or_else(|| (!input.session_id.is_empty()).then(|| input.session_id.clone()));
            let Some(session) = session else {
                return hook_guard(hook, Err(anyhow::anyhow!("no session id: pass --id or --hook")));
            };
            let removed = match crate::daemon::session_end(&cwd, &session) {
                Ok(r) => r,
                Err(e) => return hook_guard(hook, Err(e)),
            };
            if !hook {
                println!(
                    "{}",
                    if removed { "lease released" } else { "no lease held" }
                );
            }
            Ok(())
        }
        SessionAction::List { root } => {
            let root = crate::daemon::project_root(&root).unwrap_or(root);
            let state = crate::daemon::state_dir(&crate::codeindex::default_index_dir(&root));
            let leases = crate::daemon::read_leases(&state);
            if leases.is_empty() {
                println!("no sessions lease {}", root.display());
            }
            for l in leases {
                println!(
                    "{:<40} {:<12} pid {:<7} {}",
                    l.session,
                    l.agent,
                    l.pid,
                    if l.pid == 0 || crate::daemon::pid_alive(l.pid) { "live" } else { "dead" }
                );
            }
            Ok(())
        }
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

#[cfg(unix)]
fn parent_pid() -> u32 {
    unsafe { libc::getppid() as u32 }
}

#[cfg(not(unix))]
fn parent_pid() -> u32 {
    0
}

fn cmd_chunks(file: &Path, sexp: bool) -> anyhow::Result<()> {
    let text = fs::read_to_string(file).with_context(|| format!("cannot read {}", file.display()))?;
    let rel = file.to_string_lossy().replace('\\', "/");
    #[cfg(feature = "treesitter")]
    {
        if sexp {
            match crate::treesit::sexp(&rel, &text) {
                Some(tree) => println!("{tree}"),
                None => println!("no grammar for {}", file.display()),
            }
            return Ok(());
        }
        match crate::treesit::explain(&rel, &text) {
            Some((lang, defs)) => {
                println!(
                    "grammar: {lang} ({} definition{})",
                    defs.len(),
                    if defs.len() == 1 { "" } else { "s" }
                );
                if crate::verbosity::verbose() {
                    for d in &defs {
                        println!(
                            "  def {:>5}-{:<5} {:<12} {}{}",
                            d.start_line,
                            d.end_line,
                            d.kind,
                            d.name,
                            if d.doc_line < d.start_line { format!(" (doc from {})", d.doc_line) } else { String::new() }
                        );
                    }
                }
            }
            None => println!("grammar: none (keyword heuristic)"),
        }
    }
    #[cfg(not(feature = "treesitter"))]
    {
        if sexp {
            anyhow::bail!("this binary was built without the `treesitter` feature");
        }
        println!("grammar: none (built without the `treesitter` feature)");
    }
    let chunks = crate::repo::chunk_source(&rel, &text);
    let total_lines = text.lines().count();
    let unnamed = chunks.iter().filter(|c| c.name.is_none()).count();
    println!(
        "{} chunks over {} lines, {} unnamed",
        chunks.len(),
        total_lines,
        unnamed
    );
    for c in &chunks {
        println!(
            "{:>5}-{:<5} {:<10} {}{}",
            c.start_line,
            c.end_line,
            c.kind.as_deref().unwrap_or("-"),
            c.parent.as_deref().map(|p| format!("{p}::")).unwrap_or_default(),
            c.name.as_deref().unwrap_or("-")
        );
    }
    Ok(())
}

fn cmd_status(root: &Path, json: bool) -> anyhow::Result<()> {
    let root = crate::daemon::project_root(root)
        .or_else(|| root.canonicalize().ok())
        .unwrap_or_else(|| root.to_path_buf());
    let index_dir = crate::codeindex::default_index_dir(&root);
    let state = crate::daemon::state_dir(&index_dir);
    let manifest = crate::codeindex::Manifest::load(&index_dir).ok();
    let watcher = crate::daemon::running(&state);
    let leases = crate::daemon::read_leases(&state);
    let now = crate::daemon::now_secs();
    if json {
        println!(
            "{}",
            serde_json::json!({
                "root": root,
                "index_dir": index_dir,
                "index": manifest.as_ref().map(|m| serde_json::json!({
                    "chunks": m.num_docs, "files": m.num_files, "embedded": m.embedded,
                    "build_secs": m.build_secs,
                })),
                "watcher": watcher,
                "sessions": leases,
                "log": crate::daemon::log_path(&state),
            })
        );
        return Ok(());
    }
    println!("root:     {}", root.display());
    match &manifest {
        Some(m) => {
            let age = std::fs::metadata(index_dir.join(crate::codeindex::MANIFEST_FILE))
                .and_then(|md| md.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .map(|d| format!(", updated {} ago", human_secs(d.as_secs())))
                .unwrap_or_default();
            println!(
                "index:    {} chunks from {} files, {}{age}\n          {}",
                m.num_docs,
                m.num_files,
                if m.embedded { "hybrid" } else { "lexical" },
                index_dir.display()
            );
        }
        None => println!("index:    none (hips index-repo --root . or hips session start)"),
    }
    match &watcher {
        Some(w) => {
            println!(
                "watcher:  running, pid {} for {}, {} ({}), {} rebuild{}{}{}{}",
                w.pid,
                human_secs(now.saturating_sub(w.since)),
                w.state,
                if w.leased { "leased" } else { "foreground" },
                w.rebuilds,
                if w.rebuilds == 1 { "" } else { "s" },
                if w.last_rebuild > 0 {
                    format!(
                        ", last {} ago in {:.2}s",
                        human_secs(now.saturating_sub(w.last_rebuild)),
                        w.last_rebuild_secs
                    )
                } else {
                    String::new()
                },
                if w.encoder_loaded { ", encoder loaded" } else { "" },
                w.last_error
                    .as_deref()
                    .map(|e| format!("\n          last error: {e}"))
                    .unwrap_or_default()
            );
            println!("log:      {}", crate::daemon::log_path(&state).display());
        }
        None => println!("watcher:  not running"),
    }
    if leases.is_empty() {
        println!("sessions: none");
    } else {
        println!("sessions: {}", leases.len());
        for l in &leases {
            println!(
                "          {} ({}, pid {}, {}{})",
                l.session,
                l.agent,
                l.pid,
                if l.pid == 0 || crate::daemon::pid_alive(l.pid) { "live" } else { "dead" },
                if l.since > 0 {
                    format!(", {} ago", human_secs(now.saturating_sub(l.since)))
                } else {
                    String::new()
                }
            );
        }
    }
    Ok(())
}

fn human_secs(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s}s"),
        s if s < 3600 => format!("{}m{}s", s / 60, s % 60),
        s if s < 86_400 => format!("{}h{}m", s / 3600, (s % 3600) / 60),
        s => format!("{}d{}h", s / 86_400, (s % 86_400) / 3600),
    }
}

fn print_compact<'a>(hits: impl ExactSizeIterator<Item = (&'a str, &'a str)>) {
    if hits.len() == 0 {
        println!("no results");
        return;
    }
    for (id, title) in hits {
        match title.rsplit_once("::") {
            Some((_, name)) => println!("{id:<28} {name}"),
            None => println!("{id}"),
        }
    }
}

/// `--json`: one object per hit, one per line (JSONL), so a caller can
/// stream or `head` it. Empty output means no results.
fn print_json<'a>(hits: impl Iterator<Item = (&'a str, &'a str, f32)>) {
    for (id, title, score) in hits {
        let (path, start, end) = crate::repo::parse_id(id)
            .map(|(p, s, e)| (p, Some(s), Some(e)))
            .unwrap_or((id, None, None));
        let name = title.rsplit_once("::").map(|(_, n)| n);
        println!(
            "{}",
            serde_json::json!({
                "id": id, "path": path, "start": start, "end": end,
                "name": name, "score": score,
            })
        );
    }
}

fn print_outcome(query: &str, outcome: &searcher::SearchOutcome, url_template: Option<&str>) {
    println!("query: {query:?}  ({:.3} ms)", outcome.took_ms);
    if let Some(corrected) = &outcome.corrected {
        println!("corrected to: {corrected:?}");
    }
    if outcome.results.is_empty() {
        println!("no results");
    }
    for (rank, result) in outcome.results.iter().enumerate() {
        println!(
            "{:>3}. {:<12} {:>8.4}  {}",
            rank + 1,
            result.id,
            result.score,
            render_title(url_template, &result.id, &result.title),
        );
    }
    let s = &outcome.stats;
    println!(
        "stats: docs_total={} query_terms={} postings_visited={} docs_scored={} blocks_visited={} blocks_skipped={}",
        s.num_docs_total,
        s.num_query_terms,
        s.num_postings_visited,
        s.num_docs_scored,
        s.num_blocks_visited,
        s.num_blocks_skipped
    );
}



fn cmd_write_embeddings(
    index_dir: &Path,
    texts: &[String],
    doc_lens: &[u32],
    ivf_clusters: usize,
) -> anyhow::Result<()> {
    require_semantic()?;
    #[cfg(feature = "semantic")]
    {
        let embedder = crate::embedder::Embedder::load_for(crate::embedder::EmbedUse::Index)?;
        let n = texts.len();
        println!(
            "embedding {n} documents with CodeRankEmbed (same doc_ids as postings.bin)..."
        );
        let start = Instant::now();
        let bytes = embedder.embed_index_docs(index_dir, texts)?;
        println!(
            "wrote {} ({} docs, {} bytes, {:.1} KB, {:.2}s)",
            index_dir.join(crate::embeddings::EMBEDDINGS_FILE).display(),
            n,
            bytes,
            bytes as f64 / 1024.0,
            start.elapsed().as_secs_f64()
        );
        let store = crate::embeddings::EmbeddingStore::open(index_dir)?;
        let k = if ivf_clusters == 0 {
            crate::ivf::default_num_clusters(n)
        } else {
            ivf_clusters
        };
        let ivf_bytes = crate::ivf::build_and_write(index_dir, &store, doc_lens, k)?;
        println!(
            "wrote {} ({} clusters, {} bytes, same inverted-file blocks as BM25)",
            index_dir.join(crate::ivf::IVF_FILE).display(),
            k,
            ivf_bytes
        );
        let pq_bytes = crate::pq::build_and_write(index_dir, &store, 16)?;
        println!(
            "wrote {} (PQ M=16, 256 codes/subspace, {} bytes)",
            index_dir.join(crate::pq::PQ_FILE).display(),
            pq_bytes
        );
        let _ = start;
        Ok(())
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = (index_dir, texts, doc_lens, ivf_clusters);
        unreachable!()
    }
}

fn cmd_embed(index_dir: &Path, input: &Path) -> anyhow::Result<()> {
    require_semantic()?;
    #[cfg(feature = "semantic")]
    {
        let index = crate::storage::load_index(index_dir)?;
        let text = fs::read_to_string(input)
            .with_context(|| format!("failed to read {}", input.display()))?;
        let docs = indexer::parse_jsonl(&text)?;
        let mut by_id: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for d in docs {
            by_id.insert(d.id, format!("{}\n{}", d.title, d.body));
        }
        let n = index.num_docs();
        let mut texts = Vec::with_capacity(n);
        for doc_id in 0..n as u32 {
            let summary = index.doc_summary(doc_id);
            texts.push(
                by_id
                    .get(&summary.id)
                    .cloned()
                    .unwrap_or_else(|| format!("{}\n{}", summary.title, summary.id)),
            );
        }
        let lens: Vec<u32> = (0..n as u32).map(|id| index.doc_len(id)).collect();
        cmd_write_embeddings(index_dir, &texts, &lens, 0)
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = (index_dir, input);
        unreachable!()
    }
}

fn cmd_eval_code(
    index_dir: &Path,
    queries_path: &Path,
    qrels_path: &Path,
    top_k: usize,
    opts: SearchOpts,
) -> anyhow::Result<()> {
    let queries = load_query_tsv(queries_path)?;
    let qrels = load_qrels(qrels_path)?;
    let index = searcher::AnyIndex::open(index_dir)?;
    // Lexical-only eval works on any index and needs no model; the
    // semantic modes additionally need embeddings.bin and the encoder.
    let lexical_only = index.embeddings().is_none();
    if !lexical_only {
        require_semantic()?;
    }

    let mut qrel_by_id: std::collections::HashMap<String, Vec<(String, u32)>> =
        std::collections::HashMap::new();
    for (qid, doc, rel) in qrels {
        qrel_by_id.entry(qid).or_default().push((doc, rel));
    }

    let modes: Vec<RankMode> = if lexical_only {
        vec![RankMode::Bm25]
    } else {
        vec![
            RankMode::Bm25,
            RankMode::Semantic,
            RankMode::Rerank,
            RankMode::Hybrid,
        ]
    };
    println!(
        "{:<10} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "mode", "n", "P@1", "R@1", "F1@1", "P@3", "R@3", "F1@3", "P@5", "R@5", "F1@5", "R@10", "MRR"
    );
    #[cfg(feature = "semantic")]
    let embedder = if lexical_only {
        None
    } else {
        Some(crate::embedder::Embedder::load()?)
    };
    for mode in modes {
        let mut ranked: Vec<Vec<String>> = Vec::new();
        let mut rels: Vec<Vec<(String, u32)>> = Vec::new();
        #[cfg_attr(not(feature = "semantic"), allow(unused_variables))]
        let run_opts = SearchOpts { mode, ..opts };
        for (qid, query) in &queries {
            let ids = match mode {
                RankMode::Bm25 => index
                    .search(query, top_k)
                    .results
                    .into_iter()
                    .map(|r| r.id)
                    .collect(),
                _ => {
                    #[cfg(feature = "semantic")]
                    {
                        let embedder = embedder
                            .as_ref()
                            .expect("semantic modes only run with an encoder");
                        run_ranked_with(&index, embedder, query, top_k, &run_opts)?
                            .results
                            .into_iter()
                            .map(|r| r.id)
                            .collect()
                    }
                    #[cfg(not(feature = "semantic"))]
                    Vec::new()
                }
            };
            ranked.push(ids);
            rels.push(qrel_by_id.get(qid).cloned().unwrap_or_default());
        }
        let m = crate::eval::evaluate(&ranked, &rels);
        println!(
            "{:<10} {:>6} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3}",
            format!("{mode:?}").to_lowercase(),
            m.n,
            m.precision_at_1,
            m.recall_at_1,
            m.f1_at_1,
            m.precision_at_3,
            m.recall_at_3,
            m.f1_at_3,
            m.precision_at_5,
            m.recall_at_5,
            m.f1_at_5,
            m.recall_at_10,
            m.mrr
        );
    }
    Ok(())
}

fn load_query_tsv(path: &Path) -> anyhow::Result<Vec<(String, String)>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let (id, q) = l.split_once('\t')?;
            Some((id.to_owned(), q.to_owned()))
        })
        .collect())
}

fn load_qrels(path: &Path) -> anyhow::Result<Vec<(String, String, u32)>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        anyhow::ensure!(
            parts.len() >= 4,
            "qrels line {}: want `qid 0 docid rel`",
            i + 1
        );
        out.push((
            parts[0].to_owned(),
            parts[2].to_owned(),
            parts[3].parse().unwrap_or(0),
        ));
    }
    Ok(out)
}

fn cmd_repl(index_dir: &Path, top_k: usize, url_template: Option<&str>) -> anyhow::Result<()> {
    use std::io::{BufRead, Write};
    use std::time::Instant;

    let load_start = Instant::now();
    let index = searcher::AnyIndex::open(index_dir)?;
    // Hybrid by default when the index has vectors and the binary has the
    // encoder: load the model once here, not per query.
    #[cfg(feature = "semantic")]
    let embedder = if index.has_vectors() {
        Some(crate::embedder::Embedder::load()?)
    } else {
        None
    };
    #[cfg(feature = "semantic")]
    let hybrid = embedder.is_some();
    #[cfg(not(feature = "semantic"))]
    let hybrid = false;
    println!(
        "loaded {} docs, {} bytes in {:.0} ms ({} search)",
        index.num_docs(),
        index.size_bytes(),
        load_start.elapsed().as_secs_f64() * 1000.0,
        if hybrid { "hybrid" } else { "lexical" },
    );
    println!("type a query and press enter; `\\bench N` repeats the last query N times; Ctrl-D to quit\n");

    let stdin = std::io::stdin();
    let mut last_query = String::new();
    print!("search> ");
    std::io::stdout().flush().ok();

    for line in stdin.lock().lines() {
        let line = line?;
        let query = line.trim();

        if let Some(rest) = query.strip_prefix("\\bench") {
            let n: usize = rest.trim().parse().unwrap_or(1000).max(1);
            if last_query.is_empty() {
                println!("(run a query first, then \\bench N)");
            } else {
                #[cfg(feature = "semantic")]
                if let Some(embedder) = &embedder {
                    bench_one_hybrid(&index, embedder, &last_query, top_k, n)?;
                } else {
                    bench_one(&index, &last_query, top_k, n);
                }
                #[cfg(not(feature = "semantic"))]
                bench_one(&index, &last_query, top_k, n);
            }
        } else if query.is_empty() {
            // ignore
        } else {
            last_query = query.to_string();
            #[cfg(feature = "semantic")]
            if let Some(embedder) = &embedder {
                let opts = SearchOpts::default();
                let run = run_ranked_with(&index, embedder, query, top_k, &opts)?;
                for (rank, r) in run.results.iter().enumerate() {
                    println!(
                        "{:>3}. {:>8.3}  bm25={:>8.3}  sem={:>6.3}  {}",
                        rank + 1,
                        r.score,
                        r.bm25,
                        r.semantic,
                        render_title(url_template, &r.id, &r.title),
                    );
                }
                if run.results.is_empty() {
                    println!("(no results)");
                }
                println!(
                    "  {:.3} ms · bm25 {:.3} + embed {:.3} + score {:.3}",
                    run.total_ms, run.bm25_ms, run.embed_ms, run.score_ms,
                );
                print!("\nsearch> ");
                std::io::stdout().flush().ok();
                continue;
            }
            let outcome = index.search(query, top_k);
            if let Some(corrected) = &outcome.corrected {
                println!("corrected to: {corrected:?}");
            }
            for (rank, r) in outcome.results.iter().enumerate() {
                println!(
                    "{:>3}. {:>8.3}  {}",
                    rank + 1,
                    r.score,
                    render_title(url_template, &r.id, &r.title),
                );
            }
            if outcome.results.is_empty() {
                println!("(no results)");
            }
            let s = &outcome.stats;
            println!(
                "  {:.3} ms · {} scored / {} docs · {} blocks skipped",
                outcome.took_ms, s.num_docs_scored, s.num_docs_total, s.num_blocks_skipped,
            );
        }
        print!("\nsearch> ");
        std::io::stdout().flush().ok();
    }
    println!();
    Ok(())
}

/// As [`bench_one`], but through the full hybrid pipeline (encode + BM25
/// + fusion) with the already-loaded encoder.
#[cfg(feature = "semantic")]
fn bench_one_hybrid(
    index: &searcher::AnyIndex,
    embedder: &crate::embedder::Embedder,
    query: &str,
    top_k: usize,
    n: usize,
) -> anyhow::Result<()> {
    use std::time::Instant;
    let opts = SearchOpts::default();
    // Warm-up so model/pipeline caches don't pollute the measured run.
    for _ in 0..(n / 10).max(1) {
        run_ranked_with(index, embedder, query, top_k, &opts)?;
    }
    let mut samples: Vec<f64> = Vec::with_capacity(n);
    let wall = Instant::now();
    for _ in 0..n {
        let t = Instant::now();
        run_ranked_with(index, embedder, query, top_k, &opts)?;
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let total = wall.elapsed().as_secs_f64();
    samples.sort_unstable_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| samples[((p * n as f64) as usize).min(n - 1)];
    let mean = samples.iter().sum::<f64>() / n as f64;
    println!(
        "  {n} hybrid runs of {query:?}: mean {:.3} ms · p50 {:.3} · p95 {:.3} · p99 {:.3} · min {:.3} · {:.0} queries/s",
        mean,
        pct(0.50),
        pct(0.95),
        pct(0.99),
        samples[0],
        n as f64 / total,
    );
    Ok(())
}

/// Repeat one query `n` times and report latency percentiles.
fn bench_one(index: &searcher::AnyIndex, query: &str, top_k: usize, n: usize) {
    use std::time::Instant;
    // Warm-up so page faults don't pollute the measured run.
    for _ in 0..(n / 10).max(1) {
        index.search(query, top_k);
    }
    let mut samples: Vec<f64> = Vec::with_capacity(n);
    let wall = Instant::now();
    for _ in 0..n {
        let t = Instant::now();
        index.search(query, top_k);
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let total = wall.elapsed().as_secs_f64();
    samples.sort_unstable_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| samples[((p * n as f64) as usize).min(n - 1)];
    let mean = samples.iter().sum::<f64>() / n as f64;
    println!(
        "  {n} runs of {query:?}: mean {:.3} ms · p50 {:.3} · p95 {:.3} · p99 {:.3} · min {:.3} · {:.0} queries/s",
        mean,
        pct(0.50),
        pct(0.95),
        pct(0.99),
        samples[0],
        n as f64 / total,
    );
}

fn cmd_serve(index_dir: &Path, addr: &str) -> anyhow::Result<()> {
    let addr: SocketAddr = addr
        .parse()
        .with_context(|| format!("invalid listen address {addr:?}"))?;
    let index = searcher::AnyIndex::open(index_dir)?;
    println!(
        "loaded index: {} docs, {} bytes (memory-mapped)",
        index.num_docs(),
        index.size_bytes()
    );
    let runtime = tokio::runtime::Runtime::new().context("failed to start tokio runtime")?;
    runtime.block_on(api::serve(index, addr))
}

fn cmd_bench(
    index_dir: &Path,
    queries_path: &Path,
    top_k: usize,
    opts: SearchOpts,
    candidate_sweep: &str,
) -> anyhow::Result<()> {
    let text = fs::read_to_string(queries_path)
        .with_context(|| format!("failed to read {}", queries_path.display()))?;
    let queries: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();
    anyhow::ensure!(!queries.is_empty(), "no queries found in file");

    if opts.mode == RankMode::Bm25 {
        let index = searcher::AnyIndex::open(index_dir)?;
        for query in &queries {
            index.search_raw(query, top_k);
        }
        let report = bench::run_any(&index, &queries, top_k);
        bench::print_report_docs(&report, index.num_docs());
        return Ok(());
    }

    require_semantic()?;
    #[cfg(feature = "semantic")]
    {
        let index = searcher::AnyIndex::open(index_dir)?;
        let embedder = crate::embedder::Embedder::load()?;
        let mut counts: Vec<usize> = candidate_sweep
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if counts.is_empty() {
            counts.push(opts.semantic_candidates);
        }
        let emb_bytes = index.embeddings().map(|e| e.size_bytes()).unwrap_or(0);
        println!(
            "hybrid bench: {} queries, lexical index {} bytes, embeddings.bin {} bytes ({:.1} KB), RSS ~{}",
            queries.len(),
            index.size_bytes(),
            emb_bytes,
            emb_bytes as f64 / 1024.0,
            rss_human(),
        );
        for cand in counts {
            let run_opts = SearchOpts {
                semantic_candidates: cand,
                ..opts
            };
            for q in &queries {
                let _ = run_ranked_with(&index, &embedder, q, top_k, &run_opts)?;
            }
            let mut bm25 = Vec::new();
            let mut embed = Vec::new();
            let mut score = Vec::new();
            let mut total = Vec::new();
            for q in &queries {
                let r = run_ranked_with(&index, &embedder, q, top_k, &run_opts)?;
                bm25.push(r.bm25_ms);
                embed.push(r.embed_ms);
                score.push(r.score_ms);
                total.push(r.total_ms);
            }
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
            println!(
                "candidates={:<5}  bm25 {:.3} ms  embed {:.3} ms  score {:.3} ms  total {:.3} ms  (score/embed = {:.4})",
                cand,
                mean(&bm25),
                mean(&embed),
                mean(&score),
                mean(&total),
                mean(&score) / mean(&embed).max(1e-9),
            );
        }
        println!("RSS after bench: {}", rss_human());
        Ok(())
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = (index_dir, queries_path, top_k, opts, candidate_sweep);
        unreachable!()
    }
}

#[allow(dead_code)]
fn rss_human() -> String {
    let kb = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    if kb >= 1024 {
        format!("{:.1} MB", kb as f64 / 1024.0)
    } else {
        format!("{kb} KB")
    }
}

#[cfg(test)]
mod tests {
    use super::relative_to;

    #[test]
    fn rebases_hit_paths_to_the_callers_subdirectory() {
        let from = |s: &str| -> Vec<String> { s.split('/').map(str::to_string).collect() };
        assert_eq!(relative_to(&from("src/deep"), "src/lib.rs"), "../lib.rs");
        assert_eq!(relative_to(&from("src/deep"), "src/deep/x.rs"), "x.rs");
        assert_eq!(relative_to(&from("src"), "docs/a.md"), "../docs/a.md");
        assert_eq!(relative_to(&[], "src/lib.rs"), "src/lib.rs");
    }
}
