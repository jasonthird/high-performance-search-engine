//! Repository indexing: turn a source tree into a searchable index directory,
//! rebuilding cheaply when files change.
//!
//! Segmented builds encode changed chunks into a new immutable segment.
//! Each segment's vector and key sidecars are complete before publication;
//! CodeRankEmbed inference is reused through the content-keyed embedding cache.
//!
//! Single-layout builds use a sibling staging directory. Segmented builds
//! retain a recovery marker until the repository inventory is committed,
//! and reconcile interrupted publications against the live segment rows.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use serde::{Deserialize, Serialize};

use crate::indexer::{self, InputDoc};
use crate::postings::DEFAULT_BLOCK_SIZE;
use crate::reorder::ReorderStrategy;
use crate::{repo, storage};

/// Written next to the index so `index_status` can describe what is loaded.
pub const MANIFEST_FILE: &str = "repo.json";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// Absolute path of the indexed source tree.
    pub root: String,
    pub num_docs: usize,
    pub num_files: usize,
    /// Whether `embeddings.bin` was built, i.e. hybrid search is available.
    pub embedded: bool,
    pub build_secs: f64,
    /// Chunks encoded on this build, and chunks served from the cache.
    pub encoded: usize,
    pub cached: usize,
    /// Fingerprint of the walked file list (path, size, mtime) the index
    /// was built from. A rebuild that walks to the same fingerprint skips
    /// tokenizing, embedding, and installing entirely.
    #[serde(default)]
    pub tree_fingerprint: u64,
    /// Per-file state for segmented (incremental) indexes: which chunk ids
    /// each file produced, so an edit can tombstone exactly the stale ids.
    /// Empty for single-index (rebuild-the-world) layouts.
    #[serde(default)]
    pub files: Vec<FileRecord>,
    /// Which chunker produced the chunks (see [`CHUNKER_VERSION`]). A
    /// build by a different chunker re-chunks every file, since file
    /// fingerprints alone would call the old boundaries current.
    #[serde(default)]
    pub chunker: u32,
    /// The embedding recipe (`embedder::embedding_recipe`) of the vectors;
    /// `None` for lexical indexes and for ones built before it was recorded
    /// (which only the default recipe produced). A different recipe forces
    /// every vector to be re-encoded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embedding_recipe: Option<u64>,
}

/// Bumped whenever chunk boundaries or names can change for unchanged
/// files: 1 was the keyword heuristic, 2 added tree-sitter grammars, 3/4
/// added heading-aware prose chunks, byte-bounded windows for files with
/// no declarations, folded `impl` headers and merged bodyless one-liners;
/// 5/6 stopped emitting code-mode stopword identifiers (`self`, `return`)
/// as postings, so every segment of an index uses one tokenizer policy.
pub const CHUNKER_VERSION: u32 = if cfg!(feature = "treesitter") { 6 } else { 5 };

impl Manifest {
    /// A manifest for an index that does not exist yet: what the MCP server
    /// reports between the handshake and the first search that builds it.
    pub fn pending(root: &Path, embedded: bool) -> Self {
        Self {
            root: root.to_string_lossy().to_string(),
            num_docs: 0,
            num_files: 0,
            embedded,
            build_secs: 0.0,
            encoded: 0,
            cached: 0,
            tree_fingerprint: 0,
            files: Vec::new(),
            chunker: CHUNKER_VERSION,
            embedding_recipe: None,
        }
    }
}

/// One indexed file's identity and the chunk ids it produced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub path: String,
    pub len: u64,
    pub mtime_ns: u128,
    pub chunk_ids: Vec<String>,
    /// Chunked by the heuristic only because the file's grammar failed to
    /// load; re-chunked once the grammar is available again.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub grammar_fallback: bool,
}

impl Manifest {
    pub fn load(index_dir: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(index_dir.join(MANIFEST_FILE))
            .with_context(|| format!("no {MANIFEST_FILE} in {}", index_dir.display()))?;
        Ok(serde_json::from_str(&text)?)
    }

    fn save(&self, index_dir: &Path) -> anyhow::Result<()> {
        let text = serde_json::to_string_pretty(self)?;
        let temporary = index_dir.join("repo.json.tmp");
        std::fs::write(&temporary, text).context("write repository inventory")?;
        std::fs::rename(&temporary, index_dir.join(MANIFEST_FILE))
            .context("publish repository inventory")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct BuildOpts {
    /// Build embeddings + IVF + PQ so `--mode hybrid` works.
    pub embed: bool,
    pub title_weight: u32,
    pub reorder: ReorderStrategy,
    /// 0 = the IVF default of ~2√N.
    pub ivf_clusters: usize,
    /// Retrain the IVF/PQ quantizer even if the installed one still fits.
    pub retrain: bool,
    /// Segmented layout: edits tombstone stale chunks and append a new
    /// segment instead of rebuilding the whole index, making reindex cost
    /// O(changed) rather than O(corpus). Semantic scoring is exact
    /// brute-force per segment (no IVF/PQ).
    pub segmented: bool,
    /// Print progress to stderr (off for the MCP server, whose stdout is the
    /// protocol channel).
    pub quiet: bool,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self {
            embed: true,
            title_weight: 2,
            reorder: ReorderStrategy::None,
            ivf_clusters: 0,
            retrain: false,
            segmented: true,
            quiet: false,
        }
    }
}

/// Segments accumulated before a compaction merge. Each segment adds one
/// brute-force scan and one BM25 pass per query, so this bounds per-query
/// overhead while keeping merges rare.
pub const MAX_SEGMENTS: usize = 12;

/// How long a rebuild waits for another writer to release the index. An
/// incremental rebuild takes well under this; a full first build of a
/// large repository can exceed it, in which case the caller is told who
/// holds the lock.
const WRITER_WAIT: std::time::Duration = std::time::Duration::from_secs(120);

/// `keys.bin`: one embcache key (u64 LE) per doc_id, per segment.
pub fn write_keys(seg_dir: &Path, keys: &[u64]) -> anyhow::Result<()> {
    let mut bytes = Vec::with_capacity(keys.len() * 8);
    for key in keys {
        bytes.extend_from_slice(&key.to_le_bytes());
    }
    std::fs::write(seg_dir.join("keys.bin"), bytes)?;
    Ok(())
}

pub fn read_keys(seg_dir: &Path) -> anyhow::Result<Vec<u64>> {
    let bytes = std::fs::read(seg_dir.join("keys.bin"))
        .with_context(|| format!("no keys.bin in {}", seg_dir.display()))?;
    anyhow::ensure!(bytes.len().is_multiple_of(8), "truncated keys.bin in {}", seg_dir.display());
    Ok(bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Phase timing for rebuilds, printed when `CSEARCH_TIMING=1`.
///
/// Rebuild latency is the whole point of the incremental path, so it is
/// worth being able to see where a slow rebuild went without a profiler.
pub struct PhaseTimer {
    on: bool,
    last: Instant,
}

impl PhaseTimer {
    pub fn new() -> Self {
        Self {
            on: std::env::var_os("CSEARCH_TIMING").is_some_and(|v| v == "1"),
            last: Instant::now(),
        }
    }

    /// Record the time since the previous mark under `name`.
    pub fn mark(&mut self, name: &str) {
        if self.on {
            eprintln!("  [timing] {name:<12} {:.3}s", self.last.elapsed().as_secs_f64());
        }
        self.last = Instant::now();
    }
}

impl Default for PhaseTimer {
    fn default() -> Self {
        Self::new()
    }
}

/// Where a repo's index lives by default: under the user's cache directory,
/// keyed by the absolute path, so indexing a codebase never writes into it.
pub fn default_index_dir(root: &Path) -> PathBuf {
    let abs = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let h = crate::hash::fnv1a(abs.to_string_lossy().as_bytes());
    let name = abs
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "repo".to_string());
    cache_root().join(format!("{name}-{h:016x}"))
}

/// The nearest ancestor of `root` (excluding `root` itself) that has an
/// index, as `(ancestor, index_dir)`. Lets a caller in a subdirectory of an
/// indexed repository search without naming the repository.
pub fn find_ancestor_index(root: &Path) -> Option<(PathBuf, PathBuf)> {
    let abs = root.canonicalize().ok()?;
    let mut dir = abs.parent();
    while let Some(d) = dir {
        let index = default_index_dir(d);
        if crate::daemon::index_exists(&index) {
            return Some((d.to_path_buf(), index));
        }
        dir = d.parent();
    }
    None
}

#[cfg(feature = "treesitter")]
fn grammar_fallback(rel: &str) -> bool {
    crate::treesit::grammar_fallback(rel)
}
#[cfg(not(feature = "treesitter"))]
fn grammar_fallback(_rel: &str) -> bool {
    false
}
#[cfg(feature = "treesitter")]
fn grammar_available(rel: &str) -> bool {
    crate::treesit::grammar_available(rel)
}
#[cfg(not(feature = "treesitter"))]
fn grammar_available(_rel: &str) -> bool {
    false
}

pub(crate) fn cache_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("CSEARCH_CACHE_DIR") {
        return PathBuf::from(dir);
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("csearch")
}

/// Trained IVF centroids and PQ codebooks read back from an existing index.
#[cfg(feature = "semantic")]
struct TrainedQuantizer {
    k: usize,
    dim: usize,
    centroids: Vec<f32>,
    m: usize,
    sub: usize,
    ks_used: usize,
    codebooks: Vec<f32>,
}

/// Builds (and rebuilds) the index for one source tree.
///
/// The encoder is loaded once and reused across rebuilds — model load and
/// GPU pipeline compilation cost far more than a typical incremental
/// rebuild does.
/// One step of a build, for clients that show progress (the MCP server
/// forwards these as `notifications/progress`). `done`/`total` count the
/// phase's own units; `total == 0` means indeterminate.
#[derive(Debug, Clone)]
pub struct Progress {
    pub phase: &'static str,
    pub done: usize,
    pub total: usize,
    pub message: String,
}

pub type ProgressSink = std::sync::Arc<dyn Fn(&Progress) + Send + Sync>;

pub struct RepoIndexer {
    root: PathBuf,
    index_dir: PathBuf,
    opts: BuildOpts,
    progress: Option<ProgressSink>,
    /// Loaded on first use and kept for the process lifetime. Lazy because a
    /// rebuild that changed nothing needs no encoder at all — and model load
    /// plus GPU pipeline compilation costs about a second, which would
    /// otherwise dominate an incremental rebuild.
    #[cfg(feature = "semantic")]
    embedder: std::cell::OnceCell<crate::embedder::Embedder>,
    #[cfg(feature = "semantic")]
    recipe: std::cell::OnceCell<(u64, bool)>,
}

impl RepoIndexer {
    pub fn new(root: &Path, index_dir: &Path, opts: BuildOpts) -> anyhow::Result<Self> {
        let root = root
            .canonicalize()
            .with_context(|| format!("cannot open {}", root.display()))?;
        if opts.embed {
            crate::query::require_semantic()?;
        }
        Ok(Self {
            root,
            index_dir: index_dir.to_path_buf(),
            opts,
            progress: None,
            #[cfg(feature = "semantic")]
            embedder: std::cell::OnceCell::new(),
            #[cfg(feature = "semantic")]
            recipe: std::cell::OnceCell::new(),
        })
    }

    /// The embedding recipe vectors are encoded under, and whether it is the
    /// default one (see `embedder::embedding_recipe`).
    #[cfg(feature = "semantic")]
    fn recipe(&self) -> anyhow::Result<(u64, bool)> {
        if let Some(r) = self.recipe.get() {
            return Ok(*r);
        }
        let r = crate::embedder::embedding_recipe()?;
        let _ = self.recipe.set(r);
        Ok(r)
    }

    /// The recipe to record in `repo.json`: none for a lexical index.
    fn manifest_recipe(&self) -> Option<u64> {
        #[cfg(feature = "semantic")]
        if self.opts.embed {
            return self.recipe().ok().map(|(r, _)| r);
        }
        None
    }

    /// The installed index's vectors were encoded under another recipe
    /// (a different model or `HPS_EMBED_MAX_SEQ`), so none can be kept.
    fn recipe_changed(&self) -> bool {
        #[cfg(feature = "semantic")]
        if self.opts.embed {
            let Ok(prev) = Manifest::load(&self.index_dir) else { return false };
            if !prev.embedded {
                return false;
            }
            // Unknown here (model unavailable): the encoder load reports it.
            let Ok((current, is_default)) = self.recipe() else { return false };
            return match prev.embedding_recipe {
                Some(r) => r != current,
                None => !is_default,
            };
        }
        false
    }

    /// The content cache for the current recipe.
    #[cfg(feature = "semantic")]
    fn load_cache(&self) -> anyhow::Result<crate::embcache::EmbedCache> {
        let (recipe, is_default) = self.recipe()?;
        Ok(crate::embcache::EmbedCache::load(
            &self.index_dir,
            crate::embeddings::CODERANK_DIM,
            recipe,
            is_default,
        ))
    }

    /// Receive build progress until replaced or cleared.
    pub fn set_progress(&mut self, sink: Option<ProgressSink>) {
        self.progress = sink;
    }

    fn report(&self, phase: &'static str, done: usize, total: usize, message: impl FnOnce() -> String) {
        if let Some(sink) = &self.progress {
            sink(&Progress { phase, done, total, message: message() });
        }
    }

    /// Load the encoder now rather than on the first cache miss. The MCP
    /// server calls this at startup so that the first edit-then-search does
    /// not pay for model load on top of the rebuild.
    #[cfg(feature = "semantic")]
    pub fn preload_embedder(&self) -> anyhow::Result<()> {
        if self.opts.embed {
            self.embedder()?;
        }
        Ok(())
    }

    #[cfg(not(feature = "semantic"))]
    pub fn preload_embedder(&self) -> anyhow::Result<()> {
        Ok(())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Point this indexer at another repository root and index directory while
    /// keeping any already-loaded encoder resident (useful for multi-snapshot
    /// benchmarks that want identical production indexing without reloading
    /// weights on every snapshot).
    ///
    /// Contract: `index_dir` must either be empty/fresh (no `repo.json`) or
    /// belong to the same canonical `root` so incremental stat reuse cannot
    /// inherit another repository's chunks.
    pub fn retarget(&mut self, root: &Path, index_dir: &Path) -> anyhow::Result<()> {
        let canon = root
            .canonicalize()
            .with_context(|| format!("cannot open {}", root.display()))?;
        let manifest_path = index_dir.join(MANIFEST_FILE);
        match std::fs::read_to_string(&manifest_path) {
            Ok(text) => {
                let existing: Manifest = serde_json::from_str(&text).with_context(|| {
                    format!(
                        "retarget refused: unreadable or malformed {}",
                        manifest_path.display()
                    )
                })?;
                let existing_canon = Path::new(&existing.root)
                    .canonicalize()
                    .unwrap_or_else(|_| PathBuf::from(&existing.root));
                if existing_canon != canon {
                    anyhow::bail!(
                        "retarget refused: {} holds an index for {}, not {}",
                        index_dir.display(),
                        existing.root,
                        canon.display()
                    );
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(anyhow::Error::new(e).context(format!(
                    "retarget refused: unreadable or malformed {}",
                    manifest_path.display()
                )));
            }
        }
        self.root = canon;
        self.index_dir = index_dir.to_path_buf();
        Ok(())
    }

    /// Whether the encoder is resident. The watcher uses this to decide
    /// when an idle process is holding the model's memory for nothing.
    pub fn encoder_loaded(&self) -> bool {
        #[cfg(feature = "semantic")]
        {
            self.embedder.get().is_some()
        }
        #[cfg(not(feature = "semantic"))]
        {
            false
        }
    }

    /// Read-only runtime inspection; unlike `embedder`, this never initializes it.
    pub fn encoder_diagnostics(&self) -> serde_json::Value {
        #[cfg(feature = "semantic")]
        if let Some(encoder) = self.embedder.get() {
            return encoder.diagnostics();
        }
        serde_json::json!({"state": if cfg!(feature = "semantic") { "not_loaded" } else { "not_compiled" }})
    }

    pub fn query_cached(&self, query: &str) -> bool {
        #[cfg(feature = "semantic")]
        { self.embedder.get().is_some_and(|e| e.query_cached(query)) }
        #[cfg(not(feature = "semantic"))]
        { let _ = query; false }
    }

    /// Drop the encoder; the next rebuild that needs it reloads it (about
    /// a second). Frees the model's memory in a long-idle watcher.
    pub fn unload_embedder(&mut self) {
        #[cfg(feature = "semantic")]
        {
            self.embedder.take();
        }
    }

    pub fn index_dir(&self) -> &Path {
        &self.index_dir
    }

    /// The encoder loaded for indexing, reused for query encoding so the
    /// server does not hold two copies of the model.
    #[cfg(feature = "semantic")]
    pub fn embedder(&self) -> anyhow::Result<&crate::embedder::Embedder> {
        if let Some(loaded) = self.embedder.get() {
            return Ok(loaded);
        }
        self.log("loading CodeRankEmbed...".to_string());
        let loaded = crate::embedder::Embedder::load_for(crate::embedder::EmbedUse::Index)?;
        Ok(self.embedder.get_or_init(|| loaded))
    }

    /// Walk, chunk, index, embed, and atomically install the result.
    pub fn build(&self) -> anyhow::Result<Manifest> {
        self.build_with(self.opts.retrain)
    }

    /// A prior writer stopped before publishing the repository inventory.
    pub fn recovery_pending(&self) -> bool {
        self.index_dir.join("build.pending").exists()
    }

    fn invalid_embedding_ids(&self) -> anyhow::Result<Vec<String>> {
        if !self.opts.embed || !self.index_dir.join("repo.json").exists() {
            return Ok(Vec::new());
        }
        let index = crate::searcher::AnyIndex::open(&self.index_dir)?;
        if self.recipe_changed() {
            self.log("embedding recipe changed (model or token cap): re-encoding every chunk".to_string());
            return Ok(index.live_ids());
        }
        Ok(index.invalid_embedding_ids())
    }

    /// As [`Self::build`], but forcing the IVF/PQ quantizer to be retrained.
    /// Worth doing after the tree has changed substantially; a normal
    /// rebuild reuses it.
    pub fn build_with(&self, retrain: bool) -> anyhow::Result<Manifest> {
        // Outside the index directory so layout changes cannot replace the lock.
        let _build_lock = wait_for_file_lock(&sibling(&self.index_dir, ".rebuild.lock"))?;
        if self.opts.segmented {
            return self.build_segmented();
        }
        let start = Instant::now();
        let mut timer = PhaseTimer::new();
        self.report("scanning", 0, 0, || "Scanning files".into());
        let files = repo::walk(&self.root)?;
        timer.mark("walk");
        // Byte-identical tree: nothing downstream can change, so the only
        // cost of an up-to-date `index-repo` is the walk itself.
        let tree_fingerprint = repo::fingerprint(&files);
        // An index that no longer opens (truncated meta.bin, an older format)
        // is exactly what this staged rebuild replaces: treat a failed probe
        // as "repair needed" instead of aborting the one path that fixes it.
        let repair = self.invalid_embedding_ids().map_or(true, |ids| !ids.is_empty());
        if !retrain && !repair {
            if let Ok(existing) = Manifest::load(&self.index_dir) {
                if existing.tree_fingerprint == tree_fingerprint
                    && existing.tree_fingerprint != 0
                    && existing.embedded == self.opts.embed
                    && existing.chunker == CHUNKER_VERSION
                    // A lexical build skips the embedding probe above, so
                    // check here that the installed index still opens.
                    && !crate::segments::is_segmented(&self.index_dir)
                    && crate::searcher::AnyIndex::open(&self.index_dir)
                        .is_ok_and(|i| i.as_single().is_some_and(|disk| disk.fields().is_some()))
                {
                    self.log(format!(
                        "index up to date ({} chunks, fingerprint unchanged)",
                        existing.num_docs
                    ));
                    return Ok(existing);
                }
            }
        }
        self.report("chunking", 0, files.len(), || format!("Reading {} files", files.len()));
        let docs = repo::docs_from_chunks(repo::chunk_files(&files)?)?;
        timer.mark("chunk");
        anyhow::ensure!(
            !docs.is_empty(),
            "no indexable source files under {} (checked {} extensions)",
            self.root.display(),
            repo::SOURCE_EXTS.len()
        );
        self.log(format!(
            "indexing {} chunks from {} files in {}",
            docs.len(),
            files.len(),
            self.root.display()
        ));

        let staging = self.staging_dir();
        if staging.exists() {
            std::fs::remove_dir_all(&staging).ok();
        }
        std::fs::create_dir_all(&staging)
            .with_context(|| format!("cannot create {}", staging.display()))?;

        let (mut index, embed_texts) = self.build_lexical(&docs)?;
        timer.mark("tokenize");
        storage::save_index(&index, &staging)?;
        timer.mark("save");
        // `save_index` needs the built index; doc_lens are read back for IVF.
        let doc_lens: Vec<u32> = index.docs().iter().map(|d| d.doc_len).collect();
        let _ = &mut index;

        let (encoded, cached) = match embed_texts {
            Some(texts) => self.build_embeddings(&staging, &texts, &doc_lens, retrain || repair)?,
            None => (0, 0),
        };
        timer.mark("embed");

        let manifest = Manifest {
            root: self.root.to_string_lossy().to_string(),
            num_docs: docs.len(),
            num_files: files.len(),
            embedded: self.opts.embed,
            build_secs: start.elapsed().as_secs_f64(),
            encoded,
            cached,
            tree_fingerprint,
            files: Vec::new(),
            chunker: CHUNKER_VERSION,
            embedding_recipe: self.manifest_recipe(),
        };
        manifest.save(&staging)?;
        self.install(&staging)?;
        timer.mark("install");
        self.log(format!(
            "index ready in {:.2}s ({} chunks, {} encoded, {} from cache)",
            manifest.build_secs, manifest.num_docs, encoded, cached
        ));
        Ok(manifest)
    }

    /// Incremental segmented build: diff the tree against the manifest's
    /// per-file records, tombstone stale chunks, append changed/new chunks
    /// as one segment, and embed only that segment.
    ///
    /// Unlike the single-index path this never touches unchanged segments,
    /// so cost tracks the edit, not the corpus. Vector search runs exact
    /// brute-force per segment (no IVF/PQ — see the README measurements;
    /// exact scoring wins on both recall and simplicity at repo scale).
    fn build_segmented(&self) -> anyhow::Result<Manifest> {
        use std::collections::{HashMap, HashSet};

        let start = Instant::now();
        let mut timer = PhaseTimer::new();
        // Read the inventory and live rows under the same writer lock used
        // for publication; a queued rebuild must not diff an older snapshot.
        if self.index_dir.join("meta.bin").exists()
            && !crate::segments::is_segmented(&self.index_dir) {
            return self.migrate_to_segments();
        }
        let mut writer = self.open_writer_waiting(WRITER_WAIT)?;
        self.report("scanning", 0, 0, || "Scanning files".into());
        let files = repo::walk(&self.root)?;
        timer.mark("walk");
        let tree_fingerprint = repo::fingerprint(&files);
        let previous = Manifest::load(&self.index_dir).ok();
        let segments = if crate::segments::is_segmented(&self.index_dir) {
            Some(crate::segments::SegmentedIndex::open(&self.index_dir)?)
        } else { None };
        let merge_pending = segments.as_ref().is_some_and(|s| s.num_segments() > MAX_SEGMENTS);
        let mut live_ids = HashSet::new();
        if let Some(index) = &segments {
            for si in 0..index.num_segments() {
                for id in 0..index.num_docs_in(si) {
                    if index.is_live(si, id) { live_ids.insert(index.doc_summary_in(si, id).id); }
                }
            }
        }
        let recorded_ids: HashSet<String> = previous.as_ref().into_iter()
            .flat_map(|m| &m.files).flat_map(|f| f.chunk_ids.iter().cloned()).collect();
        let reconcile_files: HashSet<String> = live_ids.symmetric_difference(&recorded_ids)
            .filter_map(|id| repo::parse_id(id).map(|(path, _, _)| path.to_owned())).collect();
        if !reconcile_files.is_empty() {
            self.log(format!("reconciling {} files after an incomplete index publication", reconcile_files.len()));
        }
        let repair_ids = self.invalid_embedding_ids()?;
        let repair_files: HashSet<&str> = repair_ids.iter()
            .filter_map(|id| repo::parse_id(id).map(|(path, _, _)| path)).collect();
        if !repair_ids.is_empty() {
            self.log(format!("repairing {} invalid or missing document embeddings in {} files", repair_ids.len(), repair_files.len()));
        }
        let rechunk = previous.as_ref().is_some_and(|p| p.chunker != CHUNKER_VERSION);
        if rechunk {
            self.log("chunker changed: re-chunking every file".to_string());
        }
        // Files chunked heuristically because their grammar was unavailable
        // (offline, say): re-chunk them once it loads.
        let regrammar: HashSet<&str> = previous
            .as_ref()
            .map(|p| {
                p.files
                    .iter()
                    .filter(|f| f.grammar_fallback && grammar_available(&f.path))
                    .map(|f| f.path.as_str())
                    .collect()
            })
            .unwrap_or_default();
        if !regrammar.is_empty() {
            self.log(format!("grammar now available: re-chunking {} files", regrammar.len()));
        }
        if let Some(prev) = &previous {
            if prev.tree_fingerprint == tree_fingerprint
                && prev.tree_fingerprint != 0
                && prev.embedded == self.opts.embed
                && !rechunk
                && regrammar.is_empty()
                && repair_ids.is_empty()
                && !merge_pending
                && reconcile_files.is_empty()
                && !self.recovery_pending()
            {
                self.log(format!(
                    "index up to date ({} chunks, fingerprint unchanged)",
                    prev.num_docs
                ));
                return Ok(prev.clone());
            }
        }
        let prev_files: HashMap<&str, &FileRecord> = previous
            .as_ref()
            .map(|m| m.files.iter().map(|f| (f.path.as_str(), f)).collect())
            .unwrap_or_default();

        // Diff by (len, mtime): identical identity means identical content
        // for our purposes (same contract as the tree fingerprint).
        let mut changed: Vec<&repo::SourceFile> = Vec::new();
        let mut records: Vec<FileRecord> = Vec::new();
        let current: HashSet<&str> = files.iter().map(|f| f.rel.as_str()).collect();
        for file in &files {
            match prev_files.get(file.rel.as_str()) {
                Some(prev) if !rechunk && !regrammar.contains(file.rel.as_str()) && !repair_files.contains(file.rel.as_str()) && !reconcile_files.contains(&file.rel) && prev.len == file.len && prev.mtime_ns == file.mtime_ns => {
                    records.push((*prev).clone());
                }
                _ => changed.push(file),
            }
        }
        timer.mark("diff");

        // Chunk only the changed files.
        let changed_files: Vec<repo::SourceFile> = changed.iter().map(|f| (*f).clone()).collect();
        self.report("chunking", 0, changed_files.len(), || {
            format!("Reading {} new or changed files (of {})", changed_files.len(), files.len())
        });
        let chunks = repo::chunk_files(&changed_files)?;
        let mut docs_by_file: HashMap<String, Vec<crate::indexer::InputDoc>> = HashMap::new();
        for chunk in chunks {
            let path = chunk.path.clone();
            docs_by_file.entry(path).or_default().push(chunk.into_doc());
        }
        timer.mark("chunk");

        // Retain this marker on every error. A restarted MCP must retry even
        // when no new filesystem event arrives and all remaining vectors are valid.
        std::fs::write(self.index_dir.join("build.pending"), b"segmented build in progress\n")
            .context("record pending index publication")?;
        // 1. Tombstone chunks that no longer exist: every id a removed file
        //    had, and every id of a changed file that its new chunking no
        //    longer produces (line shifts rename ids).
        // Force a replacement even when the source text and chunk ID are
        // unchanged; ordinary upsert would otherwise retain the corrupt row.
        let mut stale: Vec<String> = repair_ids.clone();
        let mut upserts: Vec<crate::indexer::InputDoc> = Vec::new();
        let changed_paths: HashSet<&str> = changed_files.iter().map(|f| f.rel.as_str()).collect();
        let new_ids: HashSet<&str> = docs_by_file.values().flatten().map(|d| d.id.as_str()).collect();
        for id in &live_ids {
            if let Some((path, _, _)) = repo::parse_id(id) {
                if !current.contains(path) || (changed_paths.contains(path) && !new_ids.contains(id.as_str())) {
                    stale.push(id.clone());
                }
            }
        }
        drop(new_ids);
        for file in &changed_files {
            let new_docs = docs_by_file.remove(&file.rel).unwrap_or_default();
            records.push(FileRecord {
                path: file.rel.clone(),
                len: file.len,
                mtime_ns: file.mtime_ns,
                chunk_ids: new_docs.iter().map(|d| d.id.clone()).collect(),
                grammar_fallback: grammar_fallback(&file.rel),
            });
            upserts.extend(new_docs);
        }
        // Encode the replacement before publishing it or deleting old rows.
        // An encoder/cache failure leaves the previous index readable.
        let (mut encoded, mut cached) = (0, 0);
        let (outcome, deleted) = writer.upsert_documents_prepared(&upserts, &stale, |dir, docs| {
            if self.opts.embed { (encoded, cached) = self.embed_segment(dir, docs)?; }
            Ok(())
        })?;
        timer.mark("prepare-and-publish");

        // 4. Merge when the segment count gets silly. Embeddings for the
        //    merged segment come from the content cache via keys — no
        //    re-encoding.
        let seg_count = crate::segments::SegmentedIndex::open(&self.index_dir)
            .map(|s| s.num_segments())
            .unwrap_or(0);
        if seg_count > MAX_SEGMENTS {
            self.log(format!("merging {seg_count} segments"));
            self.merge_segments(&mut writer)?;
        }
        timer.mark("merge");

        let index = crate::segments::SegmentedIndex::open(&self.index_dir)?;
        let manifest = Manifest {
            root: self.root.to_string_lossy().to_string(),
            num_docs: index.num_docs_live() as usize,
            num_files: files.len(),
            embedded: self.opts.embed,
            build_secs: start.elapsed().as_secs_f64(),
            encoded,
            cached,
            tree_fingerprint,
            files: records,
            chunker: CHUNKER_VERSION,
            embedding_recipe: self.manifest_recipe(),
        };
        manifest.save(&self.index_dir)?;
        std::fs::remove_file(self.index_dir.join("build.pending"))
            .context("finish index publication")?;
        self.log(format!(
            "segmented index ready in {:.2}s ({} live chunks, {} upserted, {} tombstoned, {} encoded, {} from cache)",
            manifest.build_secs,
            manifest.num_docs,
            outcome.added + outcome.updated,
            deleted,
            encoded,
            cached
        ));
        Ok(manifest)
    }

    /// Cache-first encode: hash each text, encode only the cache misses in
    /// batches of `batch`, and return `(keys, vectors, encoded, cached)`.
    /// The cache is updated in memory; the caller decides when to save it.
    #[cfg(feature = "semantic")]
    fn encode_cached(
        &self,
        cache: &mut crate::embcache::EmbedCache,
        texts: &[String],
        batch: usize,
        progress: bool,
    ) -> anyhow::Result<(Vec<u64>, Vec<Vec<f32>>, usize, usize)> {
        let keys: Vec<u64> = texts.iter().map(|t| crate::embcache::key_for(t)).collect();
        let misses = cache.unique_misses(&keys);
        let encoded = misses.len();
        let cached = texts.len() - encoded;
        if encoded > 0 {
            self.log(format!(
                "encoding {encoded} unique chunks ({cached} rows reused from cache or duplicates)"
            ));
            if !self.encoder_loaded() {
                self.report("model", 0, 0, || {
                    "Loading the CodeRankEmbed model (the first run downloads 274 MB)".into()
                });
            }
            let embedder = self.embedder()?;
            let mut done = 0usize;
            self.report("encoding", 0, encoded, || format!("Embedding {encoded} chunks"));
            // Give token-aware scheduling a larger, bounded lookahead window;
            // smaller when someone is watching progress.
            let window = if self.progress.is_some() { batch.max(1024) } else { batch.max(4096) };
            for chunk in misses.chunks(window) {
                let refs: Vec<&str> = chunk.iter().map(|&i| texts[i].as_str()).collect();
                let vectors = embedder.embed_docs(&refs)?;
                for (&i, vector) in chunk.iter().zip(vectors.iter()) {
                    cache.insert(keys[i], vector);
                }
                done += chunk.len();
                self.report("encoding", done, encoded, || format!("Embedding chunks: {done} / {encoded}"));
                if progress && !self.opts.quiet && (done.is_multiple_of(512) || done == encoded) {
                    eprintln!("  encoded {done}/{encoded}");
                }
            }
        }
        let mut vectors = Vec::with_capacity(texts.len());
        for (i, key) in keys.iter().enumerate() {
            let vector = cache
                .get(*key)
                .with_context(|| format!("embedding missing for chunk {i}"))?;
            vectors.push(vector);
        }
        Ok((keys, vectors, encoded, cached))
    }

    /// Encode one segment's documents (cache-first) and write its
    /// `embeddings.bin` plus `keys.bin` (the embcache key per doc, in
    /// doc_id order) so a later merge can rebuild vectors without the
    /// encoder.
    #[cfg(feature = "semantic")]
    fn embed_segment(
        &self,
        seg_dir: &Path,
        docs: &[crate::indexer::InputDoc],
    ) -> anyhow::Result<(usize, usize)> {
        use crate::embeddings::CODERANK_DIM;

        let texts: Vec<String> = docs
            .iter()
            .map(|d| format!("{}\n{}", d.title, d.body))
            .collect();
        let mut cache = self.load_cache()?;
        let (keys, vectors, encoded, cached) = self.encode_cached(&mut cache, &texts, 256, false)?;
        crate::embeddings::write_f16(seg_dir, CODERANK_DIM as u32, &vectors)?;
        write_keys(seg_dir, &keys)?;
        crate::hnsw::build_if_large(seg_dir)?;
        // NOTE: the cache is *not* pruned here — stale entries are trimmed
        // at merge time, when the set of live keys is enumerated anyway.
        cache.save(&self.index_dir)?;
        Ok((encoded, cached))
    }

    #[cfg(not(feature = "semantic"))]
    fn embed_segment(
        &self,
        _seg_dir: &Path,
        _docs: &[crate::indexer::InputDoc],
    ) -> anyhow::Result<(usize, usize)> {
        anyhow::bail!("this binary was built without CodeRankEmbed")
    }

    /// Prepare a complete migration next to the index, then publish its segment
    /// manifest last. Until that rename, the original single layout is intact.
    /// Keep the live directory (and daemon/lock files) at the same inode.
    fn migrate_to_segments(&self) -> anyhow::Result<Manifest> {
        let _writer_lock = wait_for_file_lock(&self.index_dir.join("writer.lock"))?;
        let parent = self.index_dir.parent().filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let staging = tempfile::Builder::new().prefix(".hips-migration-").tempdir_in(parent)?;
        let cache = self.index_dir.join(crate::embcache::CACHE_FILE);
        if cache.is_file() {
            std::fs::copy(&cache, staging.path().join(crate::embcache::CACHE_FILE))?;
        }
        let staged = RepoIndexer::new(&self.root, staging.path(), self.opts.clone())?;
        let manifest = staged.build_segmented()?;
        let index = crate::segments::SegmentedIndex::open(staging.path())?;
        // All source reads, encoding, and sidecar preparation succeeded before
        // any live artifact changes. Old files remain available on publication errors.
        std::fs::write(self.index_dir.join("build.pending"), b"migration publication in progress\n")?;
        for name in index.segment_names() {
            let dest = self.index_dir.join(&name);
            // Only unpublished remnants of an earlier failed migration can
            // have these names: this directory still has the single layout.
            if dest.exists() { std::fs::remove_dir_all(&dest)?; }
            std::fs::rename(staging.path().join(&name), &dest)?;
        }
        let staged_cache = staging.path().join(crate::embcache::CACHE_FILE);
        if staged_cache.exists() { std::fs::rename(staged_cache, &cache)?; }
        std::fs::rename(staging.path().join("manifest.bin"), self.index_dir.join("manifest.bin"))?;
        manifest.save(&self.index_dir)?;
        for name in ["meta.bin", "docs.bin", "postings.bin", "ids.bin", "hashes.bin",
            "embeddings.bin", "ivf.bin", "pq.bin", "keys.bin"] {
            let _ = std::fs::remove_file(self.index_dir.join(name));
        }
        std::fs::remove_file(self.index_dir.join("build.pending"))?;
        Ok(manifest)
    }

    /// Merge all segments, then rebuild the merged segment's embeddings
    /// from the content cache: each merged doc's external id maps back to
    /// its embcache key via the pre-merge `keys.bin` sidecars.
    fn merge_segments(&self, writer: &mut crate::segments::SegmentedWriter) -> anyhow::Result<()> {
        use std::collections::HashMap;

        // Capture id -> key before the merge invalidates segment dirs.
        let mut key_of: HashMap<String, u64> = HashMap::new();
        if self.opts.embed {
            let pre = crate::segments::SegmentedIndex::open(&self.index_dir)?;
            #[cfg(feature = "semantic")]
            let mut cache = self.load_cache()?;
            #[cfg(feature = "semantic")]
            let mut cache_changed = false;
            for (si, name) in pre.segment_names().iter().enumerate() {
                let live: Vec<u32> = (0..pre.num_docs_in(si)).filter(|&id| pre.is_live(si, id)).collect();
                // Interrupted encoding can leave both sidecars absent. Repair
                // replaces those rows; a fully retired segment needs no keys.
                if live.is_empty() { continue; }
                let dir = self.index_dir.join(name);
                let keys = read_keys(&dir)?;
                anyhow::ensure!(keys.len() == pre.num_docs_in(si) as usize,
                    "keys.bin row count mismatch in {}; repair live rows before merge", dir.display());
                #[cfg(feature = "semantic")]
                if live.iter().any(|&id| !cache.contains(keys[id as usize])) {
                    // Cache eviction must not fail *after* merge has replaced
                    // the source segments. Recover from their validated vectors.
                    let store = crate::embeddings::EmbeddingStore::open(&dir)?;
                    anyhow::ensure!(store.dim() as usize == crate::embeddings::CODERANK_DIM,
                        "wrong embedding dimension in {}", dir.display());
                    store.validate_live(|id| pre.is_live(si, id))?;
                    let mut row = vec![0.0; crate::embeddings::CODERANK_DIM];
                    for &id in &live {
                        let key = keys[id as usize];
                        if !cache.contains(key) {
                            store.copy_f32(id, &mut row);
                            cache.insert(key, &row);
                            cache_changed = true;
                        }
                    }
                }
                for doc_id in live {
                    key_of.insert(pre.doc_summary_in(si, doc_id).id, keys[doc_id as usize]);
                }
            }
            #[cfg(feature = "semantic")]
            if cache_changed { cache.save(&self.index_dir)?; }
        }
        writer.merge_all_prepared(|seg_dir| {
            if !self.opts.embed { return Ok(()); }
            use crate::indexer::SearchableIndex;
            let post = crate::storage::load_index(seg_dir)?;
            let mut keys = Vec::with_capacity(post.num_docs());
            for doc_id in 0..post.num_docs() {
                let id = post.doc_summary(doc_id as u32).id;
                keys.push(*key_of.get(&id)
                    .with_context(|| format!("no cached key for merged doc {id}"))?);
            }
            self.rebuild_segment_vectors(seg_dir, &keys)
        })
    }

    #[cfg(feature = "semantic")]
    fn rebuild_segment_vectors(&self, seg_dir: &Path, keys: &[u64]) -> anyhow::Result<()> {
        use std::collections::HashSet;

        use crate::embeddings::CODERANK_DIM;

        let mut cache = self.load_cache()?;
        let mut vectors = Vec::with_capacity(keys.len());
        for key in keys {
            vectors.push(
                cache
                    .get(*key)
                    .context("merged doc's vector missing from embcache")?,
            );
        }
        crate::embeddings::write_f16(seg_dir, CODERANK_DIM as u32, &vectors)?;
        write_keys(seg_dir, keys)?;
        crate::hnsw::build_if_large(seg_dir)?;
        // The merged segment is the whole corpus: prune the cache to it.
        let live: HashSet<u64> = keys.iter().copied().collect();
        cache.retain_keys(&live);
        cache.save(&self.index_dir)?;
        Ok(())
    }

    #[cfg(not(feature = "semantic"))]
    fn rebuild_segment_vectors(&self, _seg_dir: &Path, _keys: &[u64]) -> anyhow::Result<()> {
        Ok(())
    }

    fn build_lexical(
        &self,
        docs: &[InputDoc],
    ) -> anyhow::Result<(indexer::Index, Option<Vec<String>>)> {
        let mut builder = indexer::IndexBuilder::new(
            true,
            self.opts.title_weight,
            DEFAULT_BLOCK_SIZE,
            self.opts.reorder,
        );
        builder.set_code_mode(true);
        builder.set_keep_embed_text(self.opts.embed);
        // Chunked so tokenization parallelizes without holding every
        // intermediate token vector at once.
        for chunk in docs.chunks(4096) {
            builder.add_documents(chunk);
        }
        let mut index = builder.finish();
        let texts = index.take_embed_texts();
        Ok((index, texts))
    }

    /// Encode only cache misses, then write `embeddings.bin` in doc_id order
    /// plus the IVF and PQ sidecars. Returns (encoded, served-from-cache).
    ///
    /// The sidecars are the reason a naive rebuild is slow: k-means for IVF
    /// and 16 x 256-centroid k-means for PQ cost ~1 s even on a small repo,
    /// and neither depends on which chunk changed. So a rebuild **reuses the
    /// trained quantizer** and only quantizes chunks whose text changed —
    /// everything else comes back from the cache. Training happens on the
    /// first build, and again only when the corpus has drifted far enough
    /// that the old centroids no longer describe it.
    #[cfg(feature = "semantic")]
    fn build_embeddings(
        &self,
        staging: &Path,
        texts: &[String],
        doc_lens: &[u32],
        retrain: bool,
    ) -> anyhow::Result<(usize, usize)> {
        use std::collections::HashSet;

        use crate::embeddings::CODERANK_DIM;

        // The cache lives with the installed index, not the staging dir, so
        // it survives across rebuilds.
        let mut cache = self.load_cache()?;
        let (keys, vectors, encoded, cached) = self.encode_cached(&mut cache, texts, 64, true)?;
        let n = texts.len();

        let mut timer = PhaseTimer::new();
        crate::embeddings::write_f16(staging, CODERANK_DIM as u32, &vectors)?;
        let store = crate::embeddings::EmbeddingStore::open(staging)?;
        timer.mark("write_vecs");

        match self.reusable_quantizer(n, retrain) {
            Some(q) => self.quantize_incrementally(staging, doc_lens, &keys, &vectors, &mut cache, q)?,
            None => self.train_quantizer(staging, &store, doc_lens, &keys, &mut cache)?,
        }

        timer.mark("quantize");

        // Trim vectors for chunks that no longer exist, then stage the cache
        // so it is installed together with the index it describes.
        let live: HashSet<u64> = keys.into_iter().collect();
        cache.retain_keys(&live);
        cache.save(staging)?;
        timer.mark("save_cache");
        Ok((encoded, cached))
    }

    /// The trained quantizer from the installed index, if it is still a
    /// reasonable fit for a corpus of `n` chunks.
    ///
    /// Centroids stay usable as the tree is edited — this is the same
    /// train-once/add-many contract a vector index normally offers. They are
    /// only discarded when the corpus size has moved far enough that the
    /// cluster count itself is wrong.
    #[cfg(feature = "semantic")]
    fn reusable_quantizer(&self, n: usize, retrain: bool) -> Option<TrainedQuantizer> {
        if retrain {
            return None;
        }
        let (k, dim, centroids) = crate::ivf::read_centroids(&self.index_dir)?;
        let (m, sub, ks_used, codebooks) = crate::pq::read_codebooks(&self.index_dir)?;
        if dim != crate::embeddings::CODERANK_DIM || k == 0 || k > n {
            return None;
        }
        // Retrain once the ideal cluster count has drifted by more than 2x
        // in either direction: past that, list lengths are badly unbalanced.
        let ideal = crate::ivf::default_num_clusters(n);
        if ideal > k.saturating_mul(2) || k > ideal.saturating_mul(2) {
            return None;
        }
        Some(TrainedQuantizer {
            k,
            dim,
            centroids,
            m,
            sub,
            ks_used,
            codebooks,
        })
    }

    /// Reuse trained centroids and codebooks: quantize only the chunks whose
    /// quantization is not already cached, then rewrite the sidecars.
    #[cfg(feature = "semantic")]
    fn quantize_incrementally(
        &self,
        staging: &Path,
        doc_lens: &[u32],
        keys: &[u64],
        vectors: &[Vec<f32>],
        cache: &mut crate::embcache::EmbedCache,
        q: TrainedQuantizer,
    ) -> anyhow::Result<()> {
        use rayon::prelude::*;

        let n = keys.len();
        cache.set_quantizer(crate::embcache::quantizer_id(&q.centroids, &q.codebooks), q.m);

        let mut assignment = vec![0u32; n];
        let mut codes = vec![0u8; n * q.m];
        let mut fresh: Vec<usize> = Vec::new();
        for i in 0..n {
            match cache.get_quant(keys[i]) {
                Some((cluster, cached)) => {
                    assignment[i] = cluster;
                    codes[i * q.m..(i + 1) * q.m].copy_from_slice(cached);
                }
                None => fresh.push(i),
            }
        }

        // Each fresh chunk costs one pass over the centroids plus one over
        // the codebooks — microseconds, against ~1 s to retrain both.
        let computed: Vec<(usize, u32, Vec<u8>)> = fresh
            .par_iter()
            .map(|&i| {
                let vector = &vectors[i];
                let cluster = crate::ivf::assign_one(&q.centroids, q.k, q.dim, vector);
                let mut code = vec![0u8; q.m];
                crate::pq::encode_one(&q.codebooks, q.m, q.sub, q.ks_used, vector, &mut code);
                (i, cluster, code)
            })
            .collect();
        for (i, cluster, code) in computed {
            assignment[i] = cluster;
            codes[i * q.m..(i + 1) * q.m].copy_from_slice(&code);
            cache.set_quant(keys[i], cluster, &code);
        }

        crate::ivf::write_with_centroids(
            staging,
            doc_lens,
            &q.centroids,
            &assignment,
            n,
            q.dim,
            q.k,
        )?;
        crate::pq::write_with_codebooks(staging, &q.codebooks, &codes, n, q.m, q.sub, q.ks_used)?;
        self.log(format!(
            "quantizer reused: {} of {n} chunks needed clustering",
            fresh.len()
        ));
        Ok(())
    }

    /// Train IVF centroids and PQ codebooks from scratch, then seed the
    /// cache with the quantization they produced so the next rebuild can
    /// take the incremental path.
    #[cfg(feature = "semantic")]
    fn train_quantizer(
        &self,
        staging: &Path,
        store: &crate::embeddings::EmbeddingStore,
        doc_lens: &[u32],
        keys: &[u64],
        cache: &mut crate::embcache::EmbedCache,
    ) -> anyhow::Result<()> {
        let n = keys.len();
        let k = if self.opts.ivf_clusters == 0 {
            crate::ivf::default_num_clusters(n)
        } else {
            self.opts.ivf_clusters
        };
        self.log(format!("training quantizer over {n} chunks ({k} clusters)"));
        crate::ivf::build_and_write(staging, store, doc_lens, k)?;
        crate::pq::build_and_write(staging, store, 16)?;

        // Read back what was just written rather than recomputing it.
        let ivf = crate::ivf::IvfIndex::open(staging)?;
        let pq = crate::pq::PqIndex::open(staging)?;
        let (_, _, centroids) =
            crate::ivf::read_centroids(staging).context("centroids missing after training")?;
        let (m, _, _, codebooks) =
            crate::pq::read_codebooks(staging).context("codebooks missing after training")?;
        cache.set_quantizer(crate::embcache::quantizer_id(&centroids, &codebooks), m);
        for (doc_id, &key) in keys.iter().enumerate() {
            cache.set_quant(key, ivf.cluster_of(doc_id as u32), pq.codes_of(doc_id as u32));
        }
        Ok(())
    }

    #[cfg(not(feature = "semantic"))]
    fn build_embeddings(
        &self,
        _staging: &Path,
        _texts: &[String],
        _doc_lens: &[u32],
        _retrain: bool,
    ) -> anyhow::Result<(usize, usize)> {
        anyhow::bail!("this binary was built without CodeRankEmbed")
    }

    /// Swap the staged directory into place. The old index is moved aside
    /// first so the window where no index exists is a single rename.
    fn install(&self, staging: &Path) -> anyhow::Result<()> {
        if let Some(parent) = self.index_dir.parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let retired = self.retired_dir();
        std::fs::remove_dir_all(&retired).ok();
        let had_old = self.index_dir.exists();
        if had_old {
            std::fs::rename(&self.index_dir, &retired).with_context(|| {
                format!("cannot retire old index at {}", self.index_dir.display())
            })?;
        }
        match std::fs::rename(staging, &self.index_dir) {
            Ok(()) => {
                std::fs::remove_dir_all(&retired).ok();
                Ok(())
            }
            Err(e) => {
                // Put the old index back rather than leaving nothing behind.
                if had_old {
                    std::fs::rename(&retired, &self.index_dir).ok();
                }
                Err(e).with_context(|| format!("cannot install {}", self.index_dir.display()))
            }
        }
    }

    /// Open the segmented writer, retrying while another process holds
    /// `writer.lock`, for up to `max`.
    fn open_writer_waiting(
        &self,
        max: std::time::Duration,
    ) -> anyhow::Result<crate::segments::SegmentedWriter> {
        let deadline = Instant::now() + max;
        let mut waited = false;
        loop {
            match crate::segments::SegmentedWriter::open_or_create_ex(
                &self.index_dir,
                true,
                self.opts.title_weight,
                true, // code tokenizer, matching the single-index repo path
            ) {
                Ok(w) => return Ok(w),
                Err(e) if e.is::<crate::segments::LockedByAnotherWriter>()
                    && Instant::now() < deadline =>
                {
                    if !waited {
                        self.log("index is being written by another process; waiting".to_string());
                        waited = true;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(200));
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn staging_dir(&self) -> PathBuf {
        sibling(&self.index_dir, ".building")
    }

    fn retired_dir(&self) -> PathBuf {
        sibling(&self.index_dir, ".old")
    }

    fn log(&self, msg: String) {
        if !self.opts.quiet {
            eprintln!("{msg}");
        }
    }
}

fn wait_for_file_lock(path: &Path) -> anyhow::Result<std::fs::File> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    let deadline = Instant::now() + WRITER_WAIT;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline =>
                std::thread::sleep(std::time::Duration::from_millis(100)),
            Err(e) => anyhow::bail!("cannot lock {}: {e}", path.display()),
        }
    }
}

fn sibling(dir: &Path, suffix: &str) -> PathBuf {
    let mut name = dir.file_name().unwrap_or_default().to_os_string();
    name.push(suffix);
    match dir.parent() {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_inventory_write_preserves_previous_manifest() {
        let temp = tempfile::tempdir().unwrap();
        let mut manifest = Manifest::pending(temp.path(), false);
        manifest.save(temp.path()).unwrap();
        let original = std::fs::read(temp.path().join(MANIFEST_FILE)).unwrap();
        std::fs::create_dir(temp.path().join("repo.json.tmp")).unwrap();
        manifest.num_docs = 7;
        assert!(manifest.save(temp.path()).is_err());
        assert_eq!(std::fs::read(temp.path().join(MANIFEST_FILE)).unwrap(), original);
        std::fs::remove_dir(temp.path().join("repo.json.tmp")).unwrap();
        manifest.save(temp.path()).unwrap();
        assert_eq!(Manifest::load(temp.path()).unwrap().num_docs, 7);
    }

    #[test]
    fn index_dir_is_stable_and_outside_the_repo() {
        let root = Path::new(".");
        let a = default_index_dir(root);
        let b = default_index_dir(root);
        assert_eq!(a, b);
        let abs = root.canonicalize().unwrap();
        assert!(!a.starts_with(&abs), "{} is inside the repo", a.display());
    }

    #[test]
    fn lexical_build_indexes_this_repo_src() {
        let dir = std::env::temp_dir().join(format!("hpse-repoidx-{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        let opts = BuildOpts {
            embed: false,
            quiet: true,
            ..Default::default()
        };
        let indexer = RepoIndexer::new(Path::new("src"), &dir, opts).unwrap();
        let manifest = indexer.build().unwrap();
        assert!(manifest.num_files > 5, "{manifest:?}");
        assert!(manifest.num_docs > manifest.num_files, "{manifest:?}");
        assert!(!manifest.embedded);

        let index = crate::searcher::AnyIndex::open(&dir).unwrap();
        let hits = index.search("block max wand pivot", 5);
        assert!(!hits.results.is_empty());
        // Ids must be openable locations.
        let (path, start, end) = repo::parse_id(&hits.results[0].id).unwrap();
        assert!(path.ends_with(".rs"), "{path}");
        assert!(start <= end);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(all(test, feature = "semantic"))]
mod merge_recovery_tests {
    use super::*;

    #[test]
    fn merge_ignores_missing_sidecars_on_retired_segments() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("repo");
        std::fs::create_dir(&root).unwrap();
        let indexer = RepoIndexer::new(&root, &temp.path().join("index"), BuildOpts {
            embed: true, segmented: true, quiet: true, ..Default::default()
        }).unwrap();
        let mut writer = indexer.open_writer_waiting(WRITER_WAIT).unwrap();
        let old = InputDoc { id: "old.toml:1-1".into(), title: "old".into(), body: "old permission".into() };
        writer.upsert_documents_full(&[old.clone()]).unwrap();
        writer.delete_documents(&[old.id]).unwrap();
        let doc = InputDoc { id: "live.toml:1-1".into(), title: "live".into(), body: "permission validation".into() };
        let segment = writer.upsert_documents_full(&[doc.clone()]).unwrap().new_segment.unwrap().0;
        let key = crate::embcache::key_for(&format!("{}\n{}", doc.title, doc.body));
        let mut vector = vec![0.0; crate::embeddings::CODERANK_DIM];
        vector[0] = 1.0;
        let mut cache = indexer.load_cache().unwrap();
        cache.insert(key, &vector);
        cache.save(&indexer.index_dir).unwrap();
        indexer.embed_segment(&indexer.index_dir.join(segment), &[doc.clone()]).unwrap();
        // A lost cache entry must be recovered before destructive compaction.
        std::fs::remove_file(indexer.index_dir.join(crate::embcache::CACHE_FILE)).unwrap();
        indexer.merge_segments(&mut writer).unwrap();
        let merged = crate::segments::SegmentedIndex::open(&indexer.index_dir).unwrap();
        assert_eq!(merged.num_segments(), 1);
        assert_eq!(merged.num_docs_live(), 1);
        assert_eq!(merged.doc_summary_in(0, 0).id, doc.id);
        let dir = indexer.index_dir.join(&merged.segment_names()[0]);
        assert_eq!(read_keys(&dir).unwrap(), vec![key]);
        crate::embeddings::EmbeddingStore::open(&dir).unwrap().validate_live(|_| true).unwrap();
    }

    fn seeded_index(temp: &Path) -> RepoIndexer {
        let root = temp.join("repo");
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("permission.toml"), "permission_validation = true\n").unwrap();
        let dir = temp.join("index");
        RepoIndexer::new(&root, &dir, BuildOpts {
            embed: false, segmented: true, quiet: true, ..Default::default()
        }).unwrap().build().unwrap();
        let indexer = RepoIndexer::new(&root, &dir, BuildOpts {
            embed: true, segmented: true, quiet: true, ..Default::default()
        }).unwrap();
        let docs = repo::docs_from_chunks(repo::chunk_files(&repo::walk(&root).unwrap()).unwrap()).unwrap();
        let mut cache = indexer.load_cache().unwrap();
        let mut vector = vec![0.0; crate::embeddings::CODERANK_DIM]; vector[0] = 1.0;
        for doc in &docs {
            cache.insert(crate::embcache::key_for(&format!("{}\n{}", doc.title, doc.body)), &vector);
        }
        cache.save(&dir).unwrap();
        let index = crate::segments::SegmentedIndex::open(&dir).unwrap();
        indexer.embed_segment(&dir.join(&index.segment_names()[0]), &docs).unwrap();
        let mut manifest = Manifest::load(&dir).unwrap();
        manifest.embedded = true;
        manifest.save(&dir).unwrap();
        indexer
    }

    #[test]
    fn repairs_missing_and_truncated_live_keys_without_source_edits() {
        for damaged in [None, Some(vec![0; 7]), Some(Vec::new())] {
            let temp = tempfile::tempdir().unwrap();
            let indexer = seeded_index(temp.path());
            let index = crate::segments::SegmentedIndex::open(&indexer.index_dir).unwrap();
            let keys = indexer.index_dir.join(&index.segment_names()[0]).join("keys.bin");
            match damaged {
                None => std::fs::remove_file(&keys).unwrap(),
                Some(bytes) => std::fs::write(&keys, bytes).unwrap(),
            }
            assert_eq!(indexer.invalid_embedding_ids().unwrap().len(), 1);
            let repaired = indexer.build().unwrap();
            assert_eq!(repaired.num_docs, 1);
            assert_eq!(repaired.encoded, 0, "reuse the valid cached vector");
            assert_eq!(repaired.cached, 1);
            assert!(indexer.invalid_embedding_ids().unwrap().is_empty());
            assert!(!indexer.encoder_loaded(), "repair should not need a model");
        }
    }

    #[test]
    fn reconciles_segments_ahead_of_the_file_manifest_after_interruption() {
        for (add_orphans, delete_recorded) in [(true, false), (false, true), (true, true)] {
            let temp = tempfile::tempdir().unwrap();
            let indexer = seeded_index(temp.path());
            let manifest = Manifest::load(&indexer.index_dir).unwrap();
            let expected = manifest.files[0].chunk_ids.clone();
            {
                let mut writer = indexer.open_writer_waiting(WRITER_WAIT).unwrap();
                if delete_recorded { writer.delete_documents(&expected).unwrap(); }
                if add_orphans {
                    let docs = vec![
                        InputDoc { id: "permission.toml:1-7".into(), title: "outdated chunk".into(), body: "old permission".into() },
                        InputDoc { id: "removed.toml:1-1".into(), title: "removed file".into(), body: "old permission".into() },
                    ];
                    let name = writer.upsert_documents_full(&docs).unwrap().new_segment.unwrap().0;
                    let mut cache = indexer.load_cache().unwrap();
                    let mut vector = vec![0.0; crate::embeddings::CODERANK_DIM]; vector[0] = 1.0;
                    for doc in &docs {
                        cache.insert(crate::embcache::key_for(&format!("{}\n{}", doc.title, doc.body)), &vector);
                    }
                    cache.save(&indexer.index_dir).unwrap();
                    indexer.embed_segment(&indexer.index_dir.join(name), &docs).unwrap();
                }
                // Simulate interruption before repo.json records these mutations.
            }
            assert!(indexer.invalid_embedding_ids().unwrap().is_empty());
            let rebuilt = indexer.build().unwrap();
            assert_eq!(rebuilt.num_docs, 1);
            let index = crate::segments::SegmentedIndex::open(&indexer.index_dir).unwrap();
            let mut live = Vec::new();
            for si in 0..index.num_segments() {
                for id in 0..index.num_docs_in(si) {
                    if index.is_live(si, id) { live.push(index.doc_summary_in(si, id).id); }
                }
            }
            assert_eq!(live, expected);
            assert!(!indexer.encoder_loaded(), "reconciliation should reuse valid cached vectors");
        }
    }

    #[test]
    fn unchanged_source_still_compacts_pending_retired_segments() {
        let temp = tempfile::tempdir().unwrap();
        let indexer = seeded_index(temp.path());
        {
            let mut writer = indexer.open_writer_waiting(WRITER_WAIT).unwrap();
            for i in 0..MAX_SEGMENTS {
                let doc = InputDoc { id: format!("retired-{i}.toml:1-1"), title: "retired".into(), body: "old".into() };
                writer.upsert_documents_full(&[doc.clone()]).unwrap();
                writer.delete_documents(&[doc.id]).unwrap();
            }
        }
        assert!(indexer.invalid_embedding_ids().unwrap().is_empty());
        indexer.build().unwrap();
        let index = crate::segments::SegmentedIndex::open(&indexer.index_dir).unwrap();
        assert_eq!(index.num_segments(), 1);
        assert_eq!(index.num_docs_live(), 1);
        assert!(!indexer.encoder_loaded());
    }

    #[test]
    fn retarget_refuses_malformed_manifest() {
        let temp = tempfile::tempdir().unwrap();
        let root_a = temp.path().join("repo_a");
        let root_b = temp.path().join("repo_b");
        let idx_dir = temp.path().join("idx");
        std::fs::create_dir_all(&root_a).unwrap();
        std::fs::create_dir_all(&root_b).unwrap();
        std::fs::create_dir_all(&idx_dir).unwrap();
        std::fs::write(idx_dir.join(MANIFEST_FILE), "{ not valid json").unwrap();

        let mut indexer = RepoIndexer::new(&root_a, &temp.path().join("idx_a"), BuildOpts::default()).unwrap();
        let err = indexer.retarget(&root_b, &idx_dir).unwrap_err();
        assert!(
            err.to_string().contains("unreadable or malformed"),
            "unexpected error: {err}"
        );

        #[cfg(unix)]
        {
            let loop_dir = temp.path().join("idx_loop");
            std::fs::create_dir_all(&loop_dir).unwrap();
            let link = loop_dir.join(MANIFEST_FILE);
            std::os::unix::fs::symlink(&link, &link).unwrap();
            let err = indexer.retarget(&root_b, &loop_dir).unwrap_err();
            assert!(
                err.to_string().contains("unreadable or malformed"),
                "symlink loop must be refused, got: {err}"
            );
        }
    }

}
