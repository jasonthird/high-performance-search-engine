//! Production-faithful Stage-1 retrieval benchmark worker.
//!
//! Unlike `examples/static_query.rs` (which indexes pre-chunked 80-line JSONL
//! into a single unsegmented exact-vector index), this worker runs the **exact**
//! production `hips` pipeline on every repository snapshot:
//!   `repo::walk` -> tree-sitter `chunk_files` (`path::parent::name` titles,
//!   prose/docs/config included) -> segmented `RepoIndexer::build()` ->
//!   per-segment HNSW (`ef=128`) + shared content-keyed `embcache.bin`.
//!
//! For each query (with optional `path_glob` scope), it encodes the query once
//! and evaluates 5 Stage-1 variants side by side:
//!   - `bm25`          : exact scoped Block-Max WAND (top-50)
//!   - `semantic_hnsw` : production segmented HNSW (`ef=128`, top-50)
//!   - `semantic_exact`: exact FP16 SIMD scan (`exact_vectors=true`, top-50)
//!   - `hybrid_hnsw`   : production default segmented HNSW + weighted alpha=0.15 (top-50)
//!   - `hybrid_exact`  : exact FP16 scan + weighted alpha=0.15 (top-50)
//!
//! Protocol: JSON lines on stdin, JSON lines on stdout.
//! Request:
//!   {"task": "...", "root": "/abs/snapshot/dir", "index_dir": "/abs/idx",
//!    "queries": [{"id": "...", "mode": "...", "query": "...", "path_glob": null}]}
//!
//! ```sh
//! cargo build --release --offline --features semantic --example stage1_bench
//! ```

#[cfg(not(feature = "semantic"))]
fn main() {
    eprintln!("build with --features semantic");
    std::process::exit(1);
}

#[cfg(feature = "semantic")]
fn main() -> anyhow::Result<()> {
    use std::io::{self, BufRead, Write};
    use std::path::PathBuf;
    use std::time::Instant;

    use anyhow::Context;
    use high_performance_search_engine::codeindex::{BuildOpts, RepoIndexer};
    use high_performance_search_engine::query::{
        self, PqMode, QueryEncoder, RankMode, SearchOpts,
    };
    use high_performance_search_engine::searcher::AnyIndex;

    struct Fixed<'a>(&'a [f32]);
    impl QueryEncoder for Fixed<'_> {
        fn embed_query(&self, _: &str) -> anyhow::Result<Vec<f32>> {
            Ok(self.0.to_vec())
        }
        fn cheap_query(&self, _: &str) -> bool {
            true
        }
    }

    let pool_depth: usize = std::env::args()
        .skip_while(|a| a != "--depth")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(50);
    let run_ablations = std::env::args().any(|a| a == "--ablate");
    let run_s15 = std::env::args().any(|a| a == "--s15")
        || std::env::var_os("HIPS_BENCH_S15")
            .is_some_and(|v| !v.is_empty() && v != "0");
    let run_fusion = std::env::args().any(|a| a == "--fusion-bench")
        || std::env::var_os("HIPS_BENCH_FUSION")
            .is_some_and(|v| !v.is_empty() && v != "0");
    let run_ltr_trace = std::env::args().any(|a| a == "--ltr-trace")
        || std::env::var_os("HIPS_BENCH_LTR_TRACE")
            .is_some_and(|v| !v.is_empty() && v != "0");

    let mut build_opts = BuildOpts::default();
    build_opts.quiet = true;
    build_opts.segmented = true;
    build_opts.embed = true;

    let mut indexer: Option<RepoIndexer> = None;
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: serde_json::Value = serde_json::from_str(&line)?;
        let task = req["task"].as_str().context("missing task")?;
        let root = PathBuf::from(req["root"].as_str().context("missing root")?);
        let index_dir = PathBuf::from(req["index_dir"].as_str().context("missing index_dir")?);
        let cache_dir = req["cache_dir"]
            .as_str()
            .map(PathBuf::from)
            .unwrap_or_else(|| index_dir.clone());
        let queries = req["queries"].as_array().context("missing queries")?;
        let refs: Vec<String> = req["refs"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        std::fs::create_dir_all(&index_dir)?;
        std::fs::create_dir_all(&cache_dir)?;
        // Move shared embcache.bin into the fresh per-snapshot index_dir so
        // identical chunks across snapshots reuse vectors without touching
        // any populated index or writer.lock.
        let shared_cache = cache_dir.join("embcache.bin");
        let local_cache = index_dir.join("embcache.bin");
        if cache_dir != index_dir && shared_cache.exists() {
            // A local copy can only be a leftover from an aborted run; the
            // shared cache is the up-to-date one, so it wins (renaming the
            // leftover back afterwards would overwrite the shared cache).
            let _ = std::fs::remove_file(&local_cache);
            std::fs::rename(&shared_cache, &local_cache)?;
        }

        let t_index = Instant::now();
        let build_res = (|| {
            let idxer = match indexer.as_mut() {
                Some(existing) => {
                    existing.retarget(&root, &index_dir)?;
                    existing
                }
                None => {
                    let fresh = RepoIndexer::new(&root, &index_dir, build_opts.clone())?;
                    fresh.preload_embedder()?;
                    indexer.insert(fresh)
                }
            };
            idxer.build()
        })();
        // Always return updated embcache.bin to cache_dir, even if setup or
        // the build failed.
        if cache_dir != index_dir && local_cache.exists() {
            let _ = std::fs::rename(&local_cache, &shared_cache);
        }
        let manifest = build_res?;
        let index_ms = t_index.elapsed().as_secs_f64() * 1e3;

        let indexed_paths: std::collections::HashSet<&str> =
            manifest.files.iter().map(|f| f.path.as_str()).collect();
        let refs_indexed = refs
            .iter()
            .filter(|r| indexed_paths.contains(r.as_str()))
            .count();

        let index = AnyIndex::open(&index_dir)?;
        let embedder = indexer.as_ref().expect("set up before the build").embedder()?;

        let mut results = Vec::with_capacity(queries.len());
        for item in queries {
            let qid = item["id"].as_str().context("missing query id")?;
            let mode = item["mode"].as_str().unwrap_or("unknown");
            let qtext = item["query"].as_str().context("missing query text")?;
            let path_glob = item["path_glob"].as_str();
            let q_depth = item["top_k"]
                .as_u64()
                .map(|v| v as usize)
                .unwrap_or(pool_depth);

            let scope = path_glob.map(|glob| index.scope_for_glob(glob).0);
            let scope_matched = scope.as_ref().map(|s| s.matched());

            // Mirror MCP empty-scope short-circuit (src/mcp.rs:582).
            if scope_matched == Some(0) {
                let empty = serde_json::json!({
                    "hits": [],
                    "scores": [],
                    "total_ms": 0.0,
                    "bm25_ms": 0.0,
                    "score_ms": 0.0,
                    "vector_stats": null,
                });
                let mut entry = serde_json::json!({
                    "id": qid,
                    "mode": mode,
                    "path_glob": path_glob,
                    "scope_matched": 0,
                    "encode_ms": 0.0,
                    "bm25": {"hits": [], "scores": [], "total_ms": 0.0},
                    "semantic_hnsw": empty,
                    "semantic_exact": empty,
                    "hybrid_hnsw": empty,
                    "hybrid_exact": empty,
                });
                let map = entry.as_object_mut().unwrap();
                if run_ablations {
                    for name in [
                        "t1_cap1",
                        "t1_sym06",
                        "t2_boil_cap1",
                        "t2_alpha25_sym06_cap1",
                        "t2_alpha25_sym06_boil_cap1",
                        "w2_a25_sym06_2nd05_cap1",
                        "prod_defaults",
                    ] {
                        map.entry(name.to_owned()).or_insert_with(|| empty.clone());
                    }
                }
                if run_s15 {
                    for name in ["tier1_defaults", "s15_i18n", "s15_cleanq", "prod_defaults"] {
                        map.entry(name.to_owned()).or_insert_with(|| empty.clone());
                    }
                }
                if run_fusion {
                    for name in [
                        "prod_defaults",
                        "rrf_k60",
                        "rrf_k20",
                        "wrrf_k60_a35",
                        "wrrf_k20_a35",
                        "wrrf_k60_a25",
                        "sat_a25_k10",
                        "sat_a30_k10",
                    ] {
                        map.entry(name.to_owned()).or_insert_with(|| empty.clone());
                    }
                }
                if run_ltr_trace {
                    let ltr_depth = high_performance_search_engine::ltr::LTR_DEFAULT_POOL_DEPTH;
                    map.entry("prod_defaults".to_owned()).or_insert_with(|| empty.clone());
                    let empty_trace = |pool_kind: String| {
                        serde_json::json!({
                            "version": high_performance_search_engine::ltr::LTR_FEATURE_VERSION,
                            "pool_kind": pool_kind,
                            "rows": [],
                            "overflow": [],
                            "extract_ms": 0.0,
                        })
                    };
                    map.insert("ltr_prod50".to_owned(), empty_trace(format!("prod_{ltr_depth}")));
                    map.insert("ltr_union".to_owned(), empty_trace(format!("prod_{ltr_depth}_u_rrf_30")));
                }
                results.push(entry);
                continue;
            }

            let t_enc = Instant::now();
            let qvec = embedder.embed_query(qtext)?;
            let encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
            let cleaned_q = query::strip_query_boilerplate(qtext);
            let clean_changed = cleaned_q.as_ref() != qtext;
            let (qvec_clean, encode_clean_ms) = if clean_changed {
                let t_enc_clean = Instant::now();
                let v = embedder.embed_query(cleaned_q.as_ref())?;
                (Some(v), t_enc_clean.elapsed().as_secs_f64() * 1e3)
            } else {
                (None, encode_ms)
            };

            let t_bm25 = Instant::now();
            let bm25_run = index.search_scoped(qtext, q_depth, scope.as_deref());
            let bm25_total_ms = t_bm25.elapsed().as_secs_f64() * 1e3;
            let bm25_hits: Vec<_> = bm25_run.results.iter().map(|r| r.id.clone()).collect();
            let bm25_scores: Vec<_> = bm25_run.results.iter().map(|r| r.score).collect();

            let run_opts = |opts: SearchOpts| -> anyhow::Result<serde_json::Value> {
                let active_vec = if opts.clean_query_boilerplate {
                    qvec_clean.as_deref().unwrap_or(&qvec)
                } else {
                    &qvec
                };
                let run = query::run_ranked_scoped(
                    &index,
                    &Fixed(active_vec),
                    qtext,
                    q_depth,
                    &opts,
                    scope.as_deref(),
                )?;
                let hits: Vec<_> = run.results.iter().map(|r| r.id.clone()).collect();
                let scores: Vec<_> = run.results.iter().map(|r| (r.score, r.bm25, r.semantic)).collect();
                let vstats = run.vector_stats.map(|v| {
                    serde_json::json!({
                        "distance_computations": v.distance_computations,
                        "graph_segments": v.graph_segments,
                        "exact_segments": v.exact_segments,
                        "graph_fallbacks": v.graph_fallbacks,
                    })
                });
                Ok(serde_json::json!({
                    "hits": hits,
                    "scores": scores,
                    "total_ms": run.total_ms,
                    "bm25_ms": run.bm25_ms,
                    "score_ms": run.score_ms,
                    "vector_stats": vstats,
                }))
            };

            // Legacy pre-Tier-1 baseline so benchmarks always compare old vs new defaults directly.
            let base_opt = |mode: RankMode, exact_vectors: bool| SearchOpts {
                mode,
                alpha: 0.15,
                pq: PqMode::Off,
                exact_vectors,
                max_per_file: 0,
                symbol_boost: 0.0,
                demote_boilerplate: false,
                demote_localized_docs: false,
                clean_query_boilerplate: false,
                second_chunk_boost: 0.0,
                ..SearchOpts::default()
            };

            let semantic_hnsw = run_opts(base_opt(RankMode::Semantic, false))?;
            let semantic_exact = run_opts(base_opt(RankMode::Semantic, true))?;
            let hybrid_hnsw = run_opts(base_opt(RankMode::Hybrid, false))?;
            let hybrid_exact = run_opts(base_opt(RankMode::Hybrid, true))?;

            let mut entry = serde_json::json!({
                "id": qid,
                "mode": mode,
                "path_glob": path_glob,
                "scope_matched": scope_matched,
                "encode_ms": encode_ms,
                "encode_clean_ms": encode_clean_ms,
                "clean_changed": clean_changed,
                "bm25": {
                    "hits": bm25_hits,
                    "scores": bm25_scores,
                    "total_ms": bm25_total_ms,
                },
                "semantic_hnsw": semantic_hnsw,
                "semantic_exact": semantic_exact,
                "hybrid_hnsw": hybrid_hnsw,
                "hybrid_exact": hybrid_exact,
            });

            if run_ablations || run_s15 || run_fusion || run_ltr_trace {
                let b = base_opt(RankMode::Hybrid, false);
                let prod = SearchOpts { pq: PqMode::Off, ..SearchOpts::default() };
                let map = entry.as_object_mut().unwrap();
                if run_ablations {
                    let ablations: &[(&str, SearchOpts)] = &[
                        ("t1_cap1", SearchOpts { max_per_file: 1, ..b }),
                        ("t1_sym06", SearchOpts { symbol_boost: 0.06, ..b }),
                        (
                            "t2_boil_cap1",
                            SearchOpts { demote_boilerplate: true, max_per_file: 1, ..b },
                        ),
                        (
                            "t2_alpha25_sym06_cap1",
                            SearchOpts { alpha: 0.25, symbol_boost: 0.06, max_per_file: 1, ..b },
                        ),
                        (
                            "t2_alpha25_sym06_boil_cap1",
                            SearchOpts {
                                alpha: 0.25,
                                symbol_boost: 0.06,
                                demote_boilerplate: true,
                                max_per_file: 1,
                                ..b
                            },
                        ),
                        (
                            "w2_a25_sym06_2nd05_cap1",
                            SearchOpts {
                                alpha: 0.25,
                                symbol_boost: 0.06,
                                second_chunk_boost: 0.05,
                                max_per_file: 1,
                                ..b
                            },
                        ),
                        ("prod_defaults", prod),
                    ];
                    for &(name, opts) in ablations {
                        if !map.contains_key(name) {
                            map.insert(name.to_owned(), run_opts(opts)?);
                        }
                    }
                }
                if run_s15 {
                    let tier1 = SearchOpts {
                        demote_localized_docs: false,
                        clean_query_boilerplate: false,
                        ..prod
                    };
                    let s15: &[(&str, SearchOpts)] = &[
                        ("tier1_defaults", tier1),
                        ("s15_i18n", SearchOpts { demote_localized_docs: true, ..tier1 }),
                        ("s15_cleanq", SearchOpts { clean_query_boilerplate: true, ..tier1 }),
                        ("prod_defaults", prod),
                    ];
                    for &(name, opts) in s15 {
                        if !map.contains_key(name) {
                            map.insert(name.to_owned(), run_opts(opts)?);
                        }
                    }
                }
                if run_fusion {
                    let fvars: &[(&str, SearchOpts)] = &[
                        ("prod_defaults", prod),
                        ("rrf_k60", SearchOpts { fusion: query::FusionArg::Rrf, rrf_k: 60.0, ..prod }),
                        ("rrf_k20", SearchOpts { fusion: query::FusionArg::Rrf, rrf_k: 20.0, ..prod }),
                        ("wrrf_k60_a35", SearchOpts { fusion: query::FusionArg::WeightedRrf, rrf_k: 60.0, alpha: 0.35, ..prod }),
                        ("wrrf_k20_a35", SearchOpts { fusion: query::FusionArg::WeightedRrf, rrf_k: 20.0, alpha: 0.35, ..prod }),
                        ("wrrf_k60_a25", SearchOpts { fusion: query::FusionArg::WeightedRrf, rrf_k: 60.0, alpha: 0.25, ..prod }),
                        ("sat_a25_k10", SearchOpts { fusion: query::FusionArg::Saturated, alpha: 0.25, bm25_k: 10.0, ..prod }),
                        ("sat_a30_k10", SearchOpts { fusion: query::FusionArg::Saturated, alpha: 0.30, bm25_k: 10.0, ..prod }),
                    ];
                    for &(name, opts) in fvars {
                        if !map.contains_key(name) {
                            map.insert(name.to_owned(), run_opts(opts)?);
                        }
                    }
                }
                if run_ltr_trace {
                    if !map.contains_key("prod_defaults") {
                        map.insert("prod_defaults".to_owned(), run_opts(prod)?);
                    }
                    let active_vec = qvec_clean.as_deref().unwrap_or(&qvec);
                    let ltr_depth = high_performance_search_engine::ltr::LTR_DEFAULT_POOL_DEPTH;
                    let tr_prod = query::run_ltr_trace_scoped(
                        &index,
                        &Fixed(active_vec),
                        qtext,
                        q_depth,
                        ltr_depth,
                        0,
                        &prod,
                        scope.as_deref(),
                    )?;
                    let tr_union = query::run_ltr_trace_scoped(
                        &index,
                        &Fixed(active_vec),
                        qtext,
                        q_depth,
                        ltr_depth,
                        30,
                        &prod,
                        scope.as_deref(),
                    )?;
                    map.insert("ltr_prod50".to_owned(), serde_json::to_value(&tr_prod)?);
                    map.insert("ltr_union".to_owned(), serde_json::to_value(&tr_union)?);
                }
            }

            results.push(entry);
        }

        let mut payload = serde_json::json!({
            "task": task,
            "num_docs": manifest.num_docs,
            "num_files": manifest.num_files,
            "refs_total": refs.len(),
            "refs_indexed": refs_indexed,
            "encoded": manifest.encoded,
            "cached": manifest.cached,
            "index_ms": index_ms,
            "chunker": manifest.chunker,
            "results": results,
        });
        if run_ltr_trace {
            let obj = payload.as_object_mut().unwrap();
            obj.insert(
                "ltr_version".to_owned(),
                serde_json::json!(high_performance_search_engine::ltr::LTR_FEATURE_VERSION),
            );
            obj.insert(
                "ltr_feature_names".to_owned(),
                serde_json::json!(high_performance_search_engine::ltr::FEATURE_NAMES.as_slice()),
            );
            obj.insert(
                "ltr_monotone_constraints".to_owned(),
                serde_json::json!(high_performance_search_engine::ltr::MONOTONE_CONSTRAINTS.as_slice()),
            );
        }
        writeln!(stdout, "{payload}")?;
        stdout.flush()?;
    }
    Ok(())
}
