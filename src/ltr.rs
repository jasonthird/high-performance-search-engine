//! Canonical Stage-2A Learning-to-Rank (LambdaMART) feature extraction.
//!
//! Single source of truth shared between offline trace export (`stage1_bench`)
//! and production serving so training and inference compute identical `f32`
//! features over the exact Stage-1/Stage-1.5 candidate pool (zero train/serve
//! skew, zero filesystem reads, zero benchmark-only domain flags).
//!
//! ## Candidate Pool & Output Contract
//! - Stage-2A is strictly a **unique-file reranker** for `RankMode::Hybrid`
//!   with `opts.max_per_file == 1`, operating over a fixed internal scoring
//!   depth (`LTR_DEFAULT_POOL_DEPTH = 50`, independent of caller `top_k`) so
//!   pool-normalized features (`*_zscore`, `*_norm`, `pool_frac_code`) never
//!   shift with caller `top_k`.
//! - Each primary file is represented by its Stage-1.5 winning chunk (exact
//!   bit-for-bit parity with `query::materialize_and_postprocess`).
//! - Subsequent chunks from already-seen files are preserved in exact
//!   Stage-1.5 backfill order inside [`LtrTrace::overflow`], so serving can
//!   reproduce production's duplicate-chunk backfill whenever unique files
//!   `< top_k`.
//! - When `rrf_union_expand > 0`, up to `rrf_union_expand` additional unseen
//!   files from the already-computed Stage-1 union are admitted in descending
//!   order of each file's best `rrf_k60` chunk (tie-broken by `id asc`).
//!   Because pool normalization runs over the full selected pool, the pool
//!   policy (`pool_kind`) is part of the versioned model contract.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::eval::chunk_path;
use crate::hybrid::DetailedHit;
use crate::query::{self, RankedHit, SearchOpts};
use crate::searcher::{AnyIndex, IndexKind};

/// Bump whenever feature order, definitions, or candidate-pool semantics change.
/// - v1: Initial 36-feature schema.
/// - v2: Shared bit-exact `Stage15Context`, `LtrTrace::overflow` backfill,
///   `file_chunk_cnt_*` capped at `MAX_FILE_CHUNK_COUNT` (3), and semantic
///   pool stats restricted to candidates with a live semantic store.
/// - v3: Expand by each remaining file’s best RRF chunk, not its Stage-1.5 winner.
pub const LTR_FEATURE_VERSION: u32 = 3;

/// Number of canonical `f32` features per candidate row.
pub const NUM_FEATURES: usize = 36;

/// Fixed internal Stage-2A unique-file scoring depth (decoupled from caller `top_k`).
pub const LTR_DEFAULT_POOL_DEPTH: usize = 50;

/// Cap on per-file chunk corroboration counts so multi-chunk corroboration
/// (2–3 matching chunks) helps while 5,000-line files (`CHANGELOG.md`,
/// `release-notes.md`, giant boilerplate modules) cannot accrue an unbounded
/// file-size bonus on long prose queries.
pub const MAX_FILE_CHUNK_COUNT: u32 = 3;

/// Cap on unique indexed query terms queried via postings lookup (ordered by
/// descending corpus IDF so long issue bodies keep their rarest technical terms).
/// Note: `tok_cov_frac` and `tok_cov_idf` are normalized over these retained
/// terms, and `tok_cov_all_hit` checks `matched_terms >= min(n_retained, 6)`.
pub const MAX_POSTING_TERMS: usize = 24;

/// Exact ordered feature names matching [`LtrRow::features`].
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    // Group 1: Stage-1 & Stage-1.5 exact signals (0..11)
    "stage15_score",
    "weighted_score",
    "symbol_bonus",
    "second_chunk_bonus",
    "demotion_penalty",
    "bm25_log",
    "bm25_norm",
    "bm25_sat10",
    "bm25_zscore",
    "bm25_ratio_max",
    "has_bm25",
    // Group 2: Semantic & rank-fusion agreement (11..21)
    "sem_raw",
    "sem_zscore",
    "sem_gap_max",
    "in_sem_pool",
    "bm25_inv_rank60",
    "sem_inv_rank60",
    "rrf_k60",
    "rrf_k20",
    "in_both_lists",
    "bm25_x_sem",
    // Group 3: Capped multi-chunk corroboration from Stage-1 union (21..23)
    "file_chunk_cnt_bm25",
    "file_chunk_cnt_total",
    // Group 4: Index-native postings term coverage & AST/title/path overlap (23..30)
    "tok_cov_frac",
    "tok_cov_idf",
    "tok_cov_all_hit",
    "title_tok_cov_frac",
    "title_idf_cov",
    "path_tok_overlap_frac",
    "path_substr_match",
    // Group 5: Query-level regime gates (unconstrained 0) (30..33)
    "q_tok_cnt_log",
    "q_bm25_top12_ratio",
    "q_sem_std",
    // Group 6: Pool-code-fraction-gated role guards (zero benchmark flags) (33..36)
    "gated_unreq_test",
    "gated_unreq_docs_dir",
    "gated_unreq_example",
];

/// LightGBM `monotone_constraints` aligned 1-for-1 with [`FEATURE_NAMES`].
/// `+1` = higher is strictly better, `-1` = higher is strictly worse, `0` = query gate.
pub const MONOTONE_CONSTRAINTS: [i8; NUM_FEATURES] = [
    // Group 1
    1, 1, 1, 1, -1, 1, 1, 1, 1, 1, 1, // Group 2
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, // Group 3
    1, 1, // Group 4
    1, 1, 1, 1, 1, 1, 1, // Group 5 (query-level gates)
    0, 0, 0, // Group 6 (role guards)
    -1, -1, -1,
];

/// Canonical `f64` query-length-adaptive Stage-1.5 residual prior shared
/// bit-for-bit between LightGBM `init_score` training and Rust serving.
///
/// `prior = (stage15_score as f64) * init_scale * (1.0 + len_alpha * max(0.0, q_tok_cnt_log - len_thresh))`
#[inline]
pub fn stage15_prior(
    stage15_score: f32,
    q_tok_cnt_log: f32,
    init_scale: f64,
    len_alpha: f64,
    len_thresh: f64,
) -> f64 {
    let s15 = if stage15_score.is_finite() {
        stage15_score as f64
    } else {
        0.0
    };
    let qlog = if q_tok_cnt_log.is_finite() {
        q_tok_cnt_log as f64
    } else {
        0.0
    };
    let excess = (qlog - len_thresh).max(0.0);
    let scale = init_scale * (1.0 + len_alpha * excess);
    canonicalize_score(s15 * scale)
}

/// Canonicalize an `f64` ranking score for deterministic cross-language tie
/// breaking (`-0.0 -> +0.0`, non-finite -> `f64::NEG_INFINITY`).
#[inline]
pub fn canonicalize_score(score: f64) -> f64 {
    if !score.is_finite() {
        f64::NEG_INFINITY
    } else if score == 0.0 {
        0.0
    } else {
        score
    }
}

/// One candidate row in a Stage-2A LTR feature matrix.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtrRow {
    pub segment: usize,
    pub doc_id: u32,
    pub id: String,
    pub title: String,
    pub stage15_score: f32,
    pub bm25: f32,
    pub semantic: f32,
    pub bm25_rank: u32,
    pub sem_rank: u32,
    pub has_sem_store: bool,
    pub features: Vec<f32>,
}

/// Complete versioned feature trace for one query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LtrTrace {
    pub version: u32,
    pub pool_kind: String,
    pub rows: Vec<LtrRow>,
    /// Exact production Stage-1.5 overflow chunks (duplicate chunks from
    /// already-seen files in exact Stage-1.5 order) preserved outside the
    /// unique-file scorer so serving reproduces `diversify_by_file` backfill
    /// when `rows.len() < top_k`.
    pub overflow: Vec<RankedHit>,
    pub extract_ms: f64,
}

/// Strictly sorted code file extensions (lowercase, without leading dot).
const CODE_EXTS: &[&str] = &[
    "bash", "c", "cc", "cjs", "clj", "cpp", "cs", "cxx", "dart", "ex", "exs", "go", "h", "hpp",
    "hs", "java", "js", "jsx", "kt", "kts", "lua", "m", "mjs", "ml", "mli", "mm", "php", "proto",
    "py", "r", "rb", "rs", "scala", "sh", "sol", "sql", "svelte", "swift", "ts", "tsx", "vue",
    "zig", "zsh",
];

const TEST_QUERY_TOKENS: &[&str] = &[
    "assert", "fixture", "mock", "pytest", "spec", "specs", "test", "testing", "tests", "unittest",
];

const DOC_QUERY_TOKENS: &[&str] = &[
    "doc",
    "docs",
    "documentation",
    "guide",
    "markdown",
    "mkdocs",
    "readme",
    "sphinx",
    "tutorial",
];

const EXAMPLE_QUERY_TOKENS: &[&str] = &[
    "benchmark",
    "benchmarks",
    "demo",
    "example",
    "examples",
    "sample",
    "samples",
    "script",
    "scripts",
];

#[inline]
fn is_code_ext(path: &str) -> bool {
    let fname = path.rsplit('/').next().unwrap_or(path);
    let Some((_, ext)) = fname.rsplit_once('.') else {
        return false;
    };
    if ext.is_empty() || ext.len() > 8 || !ext.is_ascii() {
        return false;
    }
    let low = ext.to_ascii_lowercase();
    CODE_EXTS.binary_search(&low.as_str()).is_ok()
}

#[inline]
fn is_test_path(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    let mut parts = low.split('/').peekable();
    while let Some(seg) = parts.next() {
        if parts.peek().is_some() {
            if matches!(
                seg,
                "test"
                    | "tests"
                    | "__tests__"
                    | "spec"
                    | "specs"
                    | "testing"
                    | "testdata"
                    | "fixtures"
            ) {
                return true;
            }
        } else if seg.starts_with("test_")
            || seg.starts_with("tests.")
            || seg.ends_with("_test.py")
            || seg.ends_with("_test.go")
            || seg.ends_with("_test.rs")
            || seg.contains(".test.")
            || seg.contains(".spec.")
        {
            return true;
        }
    }
    false
}

#[inline]
fn is_docs_dir(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    let mut parts = low.split('/').peekable();
    while let Some(seg) = parts.next() {
        if parts.peek().is_some()
            && matches!(
                seg,
                "docs"
                    | "doc"
                    | "documentation"
                    | "guide"
                    | "guides"
                    | "tutorial"
                    | "tutorials"
                    | "website"
                    | "site"
            )
        {
            return true;
        }
    }
    false
}

#[inline]
fn is_example_path(path: &str) -> bool {
    let low = path.to_ascii_lowercase();
    let mut parts = low.split('/').peekable();
    while let Some(seg) = parts.next() {
        if parts.peek().is_some()
            && matches!(
                seg,
                "examples"
                    | "example"
                    | "samples"
                    | "sample"
                    | "demo"
                    | "demos"
                    | "benchmarks"
                    | "benchmark"
                    | "bench"
                    | "scripts"
                    | "tools"
            )
        {
            return true;
        }
    }
    false
}

#[inline]
fn query_has_any_token(q_low: &str, sorted_vocab: &[&str]) -> bool {
    q_low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| !tok.is_empty() && sorted_vocab.binary_search(&tok).is_ok())
}

#[inline]
fn doc_summary_for(index: &AnyIndex, segment: usize, doc_id: u32) -> crate::indexer::DocSummary {
    use crate::indexer::SearchableIndex as _;
    match index.kind() {
        IndexKind::Single(disk) => disk.doc_summary(doc_id),
        IndexKind::Segmented(seg) => seg.doc_summary_in(segment, doc_id),
    }
}

/// Internal per-chunk Stage-1.5 annotated candidate before file deduplication.
struct AnnotatedChunk {
    segment: usize,
    doc_id: u32,
    id: String,
    title: String,
    weighted_score: f32,
    stage15_score: f32,
    bm25: f32,
    semantic: f32,
    bm25_rank: u32,
    sem_rank: u32,
    has_sem_store: bool,
    symbol_bonus: f32,
    demotion_penalty: f32,
    second_chunk_bonus: f32,
    file_chunk_cnt_pool: u32,
    file_chunk_cnt_bm25: u32,
}

#[inline]
fn rrf_score(bm25_rank: u32, sem_rank: u32, k: f32) -> f32 {
    let scale = k + 1.0;
    let mut s = 0.0f32;
    if bm25_rank > 0 {
        s += 0.5 * scale / (k + bm25_rank as f32);
    }
    if sem_rank > 0 {
        s += 0.5 * scale / (k + sem_rank as f32);
    }
    s.min(1.0)
}

/// Extract canonical Stage-2A LTR features directly from the Stage-1 detailed
/// fusion union and the live index.
///
/// - `top_n`: primary Stage-1.5 unique-file budget (e.g., `50`).
/// - `rrf_union_expand`: if `> 0`, additionally admits up to this many unseen
///   files from the already-computed Stage-1 union ranked by their best
///   chunk's `rrf_k60` score (tie-broken by `id asc`).
/// - Any non-live or out-of-range coordinates in `detailed_hits` are skipped
///   safely without panicking.
pub fn extract_ltr_trace(
    index: &AnyIndex,
    effective_query: &str,
    detailed_hits: Vec<DetailedHit>,
    opts: &SearchOpts,
    top_n: usize,
    rrf_union_expand: usize,
) -> LtrTrace {
    let started = Instant::now();
    let pool_kind = if rrf_union_expand == 0 {
        format!("prod_{top_n}")
    } else {
        format!("prod_{top_n}_u_rrf_{rrf_union_expand}")
    };
    if top_n == 0 || detailed_hits.is_empty() {
        return LtrTrace {
            version: LTR_FEATURE_VERSION,
            pool_kind,
            rows: Vec::new(),
            overflow: Vec::new(),
            extract_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // Shared Stage-1.5 context: guarantees bit-for-bit (`to_bits()`) parity
    // with `query::materialize_and_postprocess`.
    let ctx = query::Stage15Context::from_opts(effective_query, opts);
    let q_low = effective_query.to_ascii_lowercase();
    let path_overlap_terms = query::extract_path_terms_crate(effective_query);

    // Step 1: Filter to live coordinates, materialize summaries, and apply the
    // exact shared Stage-1.5 per-chunk delta.
    let mut chunks: Vec<AnnotatedChunk> = Vec::with_capacity(detailed_hits.len());
    for h in detailed_hits {
        if !index.is_live_coord(h.segment, h.doc_id) {
            continue;
        }
        let summary = doc_summary_for(index, h.segment, h.doc_id);
        let tmp_hit = RankedHit {
            id: summary.id.clone(),
            title: summary.title.clone(),
            score: h.score,
            bm25: h.bm25,
            semantic: h.semantic,
        };
        let d = ctx.chunk_delta(&tmp_hit);
        let mut stage15_score = h.score;
        if d.total_delta != 0.0 {
            stage15_score += d.total_delta;
        }
        chunks.push(AnnotatedChunk {
            segment: h.segment,
            doc_id: h.doc_id,
            id: summary.id,
            title: summary.title,
            weighted_score: h.score,
            stage15_score,
            bm25: h.bm25,
            semantic: h.semantic,
            bm25_rank: h.bm25_rank,
            sem_rank: h.sem_rank,
            has_sem_store: h.has_sem_store,
            symbol_bonus: d.symbol_bonus,
            demotion_penalty: d.demotion_penalty,
            second_chunk_bonus: 0.0,
            file_chunk_cnt_pool: 0,
            file_chunk_cnt_bm25: 0,
        });
    }

    if chunks.is_empty() {
        return LtrTrace {
            version: LTR_FEATURE_VERSION,
            pool_kind,
            rows: Vec::new(),
            overflow: Vec::new(),
            extract_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // Step 2: Compute per-file chunk counts and exact Stage-1.5 second-chunk
    // corroboration over the Stage-1 union (matching `materialize_and_postprocess`
    // lines 1480-1516, including skipping non-finite scores).
    let mut file_counts: HashMap<String, (u32, u32)> = HashMap::with_capacity(chunks.len());
    for c in &chunks {
        let p = chunk_path(&c.id);
        let has_b = u32::from(c.bm25.is_finite() && c.bm25 > 0.0);
        if let Some(entry) = file_counts.get_mut(p) {
            entry.0 += 1;
            entry.1 += has_b;
        } else {
            file_counts.insert(p.to_owned(), (1, has_b));
        }
    }

    if ctx.do_second && chunks.len() > 1 {
        let bonuses: Vec<(usize, f32)> = {
            let mut per_file: HashMap<&str, (usize, f32, f32)> =
                HashMap::with_capacity(chunks.len());
            for (i, c) in chunks.iter().enumerate() {
                if !c.stage15_score.is_finite() {
                    continue;
                }
                let p = chunk_path(&c.id);
                if let Some(entry) = per_file.get_mut(p) {
                    if c.stage15_score > entry.1
                        || (c.stage15_score == entry.1
                            && c.id.as_str() < chunks[entry.0].id.as_str())
                    {
                        entry.2 = entry.1;
                        entry.1 = c.stage15_score;
                        entry.0 = i;
                    } else if c.stage15_score > entry.2 {
                        entry.2 = c.stage15_score;
                    }
                } else {
                    per_file.insert(p, (i, c.stage15_score, 0.0));
                }
            }
            per_file
                .into_values()
                .filter_map(|(best_idx, _, second)| {
                    (second > 0.0).then_some((best_idx, ctx.second_chunk_boost * second))
                })
                .collect()
        };
        for (best_idx, bonus) in bonuses {
            chunks[best_idx].second_chunk_bonus = bonus;
            chunks[best_idx].stage15_score += bonus;
        }
    }

    // Step 3: Exact Stage-1.5 ordering & file deduplication + overflow capture.
    // Match `materialize_and_postprocess`: re-sort by `(score desc, id asc)`
    // whenever any score-modifying rule is active, otherwise preserve Stage-1
    // input order on score ties.
    if ctx.modifies_scores() {
        chunks.sort_by(|a, b| {
            b.stage15_score
                .total_cmp(&a.stage15_score)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let mut seen_files: HashSet<String> = HashSet::with_capacity(chunks.len());
    let mut file_winners: Vec<usize> = Vec::with_capacity(chunks.len());
    let mut overflow_indices: Vec<usize> = Vec::new();
    for (i, c) in chunks.iter_mut().enumerate() {
        let p = chunk_path(&c.id);
        if let Some(&(cnt_pool, cnt_bm25)) = file_counts.get(p) {
            c.file_chunk_cnt_pool = cnt_pool;
            c.file_chunk_cnt_bm25 = cnt_bm25;
        }
        if seen_files.contains(p) {
            overflow_indices.push(i);
        } else {
            seen_files.insert(p.to_owned());
            file_winners.push(i);
        }
    }

    // Preserve exact Stage-1.5 overflow backfill hits (truncated to `top_n`).
    let overflow: Vec<RankedHit> = overflow_indices
        .into_iter()
        .take(top_n)
        .map(|idx| {
            let c = &chunks[idx];
            RankedHit {
                id: c.id.clone(),
                title: c.title.clone(),
                score: c.stage15_score,
                bm25: c.bm25,
                semantic: c.semantic,
            }
        })
        .collect();

    // Primary Stage-1.5 unique-file budget + optional RRF-60 union expansion.
    let mut selected: Vec<usize> = file_winners.iter().copied().take(top_n).collect();
    if rrf_union_expand > 0 && file_winners.len() > top_n {
        // Rank every chunk (not just each file's Stage-1.5 winner) by RRF:
        // under RRF a different chunk of a file can be its best one. Then
        // add files not yet selected, each by its best RRF chunk.
        let mut seen: HashSet<&str> = selected
            .iter()
            .map(|&i| chunk_path(&chunks[i].id))
            .collect();
        let mut rrf_order: Vec<usize> = (0..chunks.len()).collect();
        rrf_order.sort_by(|&a, &b| {
            let ra = rrf_score(chunks[a].bm25_rank, chunks[a].sem_rank, 60.0);
            let rb = rrf_score(chunks[b].bm25_rank, chunks[b].sem_rank, 60.0);
            rb.total_cmp(&ra)
                .then_with(|| chunks[a].id.cmp(&chunks[b].id))
        });
        let mut added = 0usize;
        for idx in rrf_order {
            if added >= rrf_union_expand {
                break;
            }
            if seen.insert(chunk_path(&chunks[idx].id)) {
                selected.push(idx);
                added += 1;
            }
        }
    }

    // A chunk the RRF union promoted into the rows must not also come back
    // through the overflow backfill.
    let overflow = {
        let selected_ids: HashSet<&str> = selected.iter().map(|&i| chunks[i].id.as_str()).collect();
        let mut overflow = overflow;
        overflow.retain(|h| !selected_ids.contains(h.id.as_str()));
        overflow
    };

    let n = selected.len();
    if n == 0 {
        return LtrTrace {
            version: LTR_FEATURE_VERSION,
            pool_kind,
            rows: Vec::new(),
            overflow,
            extract_ms: started.elapsed().as_secs_f64() * 1000.0,
        };
    }

    // Step 4: Pool-level normalization statistics (deterministic `f64` sums).
    // Semantic stats (`s_max`, `s_mean`, `s_std`) are accumulated ONLY over
    // candidates backed by a live semantic store so missing-store segments
    // never inject synthetic `0.0` cosines into pool statistics.
    let mut b_lo = f32::INFINITY;
    let mut b_hi = 0.0f32;
    let mut b_second = 0.0f32;
    let mut b_sum = 0.0f64;
    let mut s_max = f32::NEG_INFINITY;
    let mut s_sum = 0.0f64;
    let mut s_cnt = 0usize;
    let mut code_ext_cnt = 0usize;

    for &idx in &selected {
        let c = &chunks[idx];
        let b = if c.bm25.is_finite() && c.bm25 > 0.0 {
            c.bm25
        } else {
            0.0
        };
        if b > 0.0 {
            if b < b_lo {
                b_lo = b;
            }
            if b >= b_hi {
                b_second = b_hi;
                b_hi = b;
            } else if b > b_second {
                b_second = b;
            }
        }
        b_sum += b as f64;
        if c.has_sem_store && c.semantic.is_finite() {
            if c.semantic > s_max {
                s_max = c.semantic;
            }
            s_sum += c.semantic as f64;
            s_cnt += 1;
        }
        if is_code_ext(chunk_path(&c.id)) {
            code_ext_cnt += 1;
        }
    }
    if !b_lo.is_finite() {
        b_lo = 0.0;
    }
    if !s_max.is_finite() {
        s_max = 0.0;
    }
    let b_span = b_hi - b_lo;
    let b_mean = b_sum / n as f64;
    let s_mean = if s_cnt > 0 { s_sum / s_cnt as f64 } else { 0.0 };
    let mut b_var = 0.0f64;
    let mut s_var = 0.0f64;
    for &idx in &selected {
        let c = &chunks[idx];
        let b = if c.bm25.is_finite() && c.bm25 > 0.0 {
            c.bm25 as f64
        } else {
            0.0
        };
        let db = b - b_mean;
        b_var += db * db;
        if c.has_sem_store && c.semantic.is_finite() {
            let ds = c.semantic as f64 - s_mean;
            s_var += ds * ds;
        }
    }
    let b_std = (b_var / n as f64).sqrt() + 1e-6;
    let s_std = if s_cnt > 0 {
        (s_var / s_cnt as f64).sqrt() + 1e-6
    } else {
        1e-6
    };
    let q_bm25_top12_ratio = if b_hi > 0.0 {
        (b_hi / (b_second + 1e-3)).min(10.0)
    } else {
        0.0
    };
    let pool_frac_code = code_ext_cnt as f32 / n as f32;
    let gate_code_roles = pool_frac_code >= 0.35;

    // Step 5: Exact index-native postings term coverage & corpus IDF.
    let all_q_terms = index.tokenize_query_unique(effective_query);
    let q_tok_cnt_log = ((all_q_terms.len() as f32) + 1.0).ln();
    let mut terms_with_idf: Vec<(String, f32)> = all_q_terms
        .into_iter()
        .map(|t| {
            let idf = index.global_term_idf(&t);
            (t, idf)
        })
        .filter(|(_, idf)| idf.is_finite() && *idf > 0.0)
        .collect();
    // Deterministic highest-IDF ordering before capping at MAX_POSTING_TERMS.
    terms_with_idf.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    terms_with_idf.truncate(MAX_POSTING_TERMS);

    let total_q_idf: f64 = terms_with_idf.iter().map(|(_, idf)| *idf as f64).sum();
    let n_q_terms = terms_with_idf.len();
    let doc_coords: Vec<(usize, u32)> = selected
        .iter()
        .map(|&idx| (chunks[idx].segment, chunks[idx].doc_id))
        .collect();
    let postings_cov = index.query_term_coverage(&terms_with_idf, &doc_coords);

    let q_mentions_test = query_has_any_token(&q_low, TEST_QUERY_TOKENS);
    let q_mentions_doc = query_has_any_token(&q_low, DOC_QUERY_TOKENS);
    let q_mentions_example = query_has_any_token(&q_low, EXAMPLE_QUERY_TOKENS);

    // Step 6: Assemble the ordered 36-element `f32` feature vector per candidate.
    let mut rows = Vec::with_capacity(n);
    for (pos, &idx) in selected.iter().enumerate() {
        let c = &chunks[idx];
        let path = chunk_path(&c.id);
        let path_low = path.to_ascii_lowercase();
        let fname_low = path_low.rsplit('/').next().unwrap_or(&path_low);

        let b = if c.bm25.is_finite() && c.bm25 > 0.0 {
            c.bm25
        } else {
            0.0
        };
        let b_norm = if b <= 0.0 {
            0.0
        } else if b_span <= f32::EPSILON {
            1.0
        } else {
            (b - b_lo) / b_span
        };
        let b_log = (b + 1.0).ln();
        let b_sat10 = if b > 0.0 { b / (b + 10.0) } else { 0.0 };
        let b_z = ((b as f64 - b_mean) / b_std) as f32;
        let b_ratio_max = if b_hi > 0.0 { b / b_hi } else { 0.0 };
        let has_bm25 = if b > 0.0 { 1.0f32 } else { 0.0f32 };

        let has_valid_sem = c.has_sem_store && c.semantic.is_finite();
        let sem = if has_valid_sem { c.semantic } else { 0.0 };
        let sem_z = if has_valid_sem {
            ((c.semantic as f64 - s_mean) / s_std) as f32
        } else {
            0.0
        };
        let sem_gap_max = if has_valid_sem {
            c.semantic - s_max
        } else {
            -1.0
        };
        let in_sem_pool = if c.sem_rank > 0 { 1.0f32 } else { 0.0f32 };

        let inv_b60 = if c.bm25_rank > 0 {
            61.0 / (60.0 + c.bm25_rank as f32)
        } else {
            0.0
        };
        let inv_s60 = if c.sem_rank > 0 {
            61.0 / (60.0 + c.sem_rank as f32)
        } else {
            0.0
        };
        let rrf60 = rrf_score(c.bm25_rank, c.sem_rank, 60.0);
        let rrf20 = rrf_score(c.bm25_rank, c.sem_rank, 20.0);
        let in_both = if c.bm25_rank > 0 && c.sem_rank > 0 {
            1.0f32
        } else {
            0.0f32
        };
        let bm25_x_sem = b_norm * sem.max(0.0);

        // Cap per-file chunk corroboration at MAX_FILE_CHUNK_COUNT (3) to avoid
        // giant-file length bias while preserving genuine 2-3 chunk corroboration.
        let file_cnt_bm25 = (c.file_chunk_cnt_bm25.min(MAX_FILE_CHUNK_COUNT) as f32 + 1.0).ln();
        let file_cnt_total = (c.file_chunk_cnt_pool.min(MAX_FILE_CHUNK_COUNT) as f32 + 1.0).ln();

        // Exact postings term coverage (over the retained `terms_with_idf`).
        let (matched_terms, matched_idf_sum) = postings_cov[pos];
        let tok_cov_frac = if n_q_terms > 0 {
            matched_terms as f32 / n_q_terms as f32
        } else {
            0.0
        };
        let tok_cov_idf = if total_q_idf > 1e-9 {
            (matched_idf_sum / total_q_idf) as f32
        } else {
            0.0
        };
        let tok_cov_all_hit = if n_q_terms > 0 && (matched_terms as usize) >= n_q_terms.min(6) {
            1.0f32
        } else {
            0.0f32
        };

        // Exact title/AST coverage using the index's own tokenizer.
        let title_tokens: HashSet<String> =
            index.tokenize_query_unique(&c.title).into_iter().collect();
        let mut title_hits = 0usize;
        let mut title_idf_sum = 0.0f64;
        for (term, idf) in &terms_with_idf {
            if title_tokens.contains(term) {
                title_hits += 1;
                title_idf_sum += *idf as f64;
            }
        }
        let title_tok_cov_frac = if n_q_terms > 0 {
            title_hits as f32 / n_q_terms as f32
        } else {
            0.0
        };
        let title_idf_cov = if total_q_idf > 1e-9 {
            (title_idf_sum / total_q_idf) as f32
        } else {
            0.0
        };

        let tmp_hit = RankedHit {
            id: c.id.clone(),
            title: c.title.clone(),
            score: c.stage15_score,
            bm25: c.bm25,
            semantic: c.semantic,
        };
        let path_tok_overlap_frac = if !path_overlap_terms.is_empty() {
            query::path_bonus_for_crate(&tmp_hit, &path_overlap_terms, 1.0)
        } else {
            0.0
        };
        let path_substr_match =
            if fname_low.len() >= 3 && (q_low.contains(fname_low) || q_low.contains(&path_low)) {
                1.0f32
            } else {
                0.0f32
            };

        let gated_unreq_test = if gate_code_roles && !q_mentions_test && is_test_path(path) {
            1.0f32
        } else {
            0.0f32
        };
        let gated_unreq_docs_dir = if gate_code_roles && !q_mentions_doc && is_docs_dir(path) {
            1.0f32
        } else {
            0.0f32
        };
        let gated_unreq_example = if gate_code_roles && !q_mentions_example && is_example_path(path)
        {
            1.0f32
        } else {
            0.0f32
        };

        let stage15_safe = if c.stage15_score.is_finite() {
            c.stage15_score
        } else {
            0.0
        };
        let weighted_safe = if c.weighted_score.is_finite() {
            c.weighted_score
        } else {
            0.0
        };

        let feats = vec![
            stage15_safe,
            weighted_safe,
            c.symbol_bonus,
            c.second_chunk_bonus,
            c.demotion_penalty,
            b_log,
            b_norm,
            b_sat10,
            b_z,
            b_ratio_max,
            has_bm25,
            sem,
            sem_z,
            sem_gap_max,
            in_sem_pool,
            inv_b60,
            inv_s60,
            rrf60,
            rrf20,
            in_both,
            bm25_x_sem,
            file_cnt_bm25,
            file_cnt_total,
            tok_cov_frac,
            tok_cov_idf,
            tok_cov_all_hit,
            title_tok_cov_frac,
            title_idf_cov,
            path_tok_overlap_frac,
            path_substr_match,
            q_tok_cnt_log,
            q_bm25_top12_ratio,
            s_std as f32,
            gated_unreq_test,
            gated_unreq_docs_dir,
            gated_unreq_example,
        ];
        debug_assert_eq!(feats.len(), NUM_FEATURES);

        rows.push(LtrRow {
            segment: c.segment,
            doc_id: c.doc_id,
            id: c.id.clone(),
            title: c.title.clone(),
            stage15_score: stage15_safe,
            bm25: b,
            semantic: sem,
            bm25_rank: c.bm25_rank,
            sem_rank: c.sem_rank,
            has_sem_store: c.has_sem_store,
            features: feats,
        });
    }

    LtrTrace {
        version: LTR_FEATURE_VERSION,
        pool_kind,
        rows,
        overflow,
        extract_ms: started.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(feature = "semantic")]
#[path = "ltr_model.rs"]
mod model;

#[cfg(feature = "semantic")]
pub(crate) const MODEL_EXPANSION: usize = model::EXPANSION;

#[cfg(feature = "semantic")]
const _: () = {
    assert!(model::VERSION == LTR_FEATURE_VERSION);
    assert!(model::DEPTH == LTR_DEFAULT_POOL_DEPTH);
};

/// Numeric LightGBM trees in preorder. The left child follows its parent.
#[cfg(feature = "semantic")]
enum Node {
    Split(usize, usize, f64),
    Leaf(f64),
}

#[cfg(feature = "semantic")]
fn predict(features: &[f32]) -> f64 {
    // The count comes from the same cleaned, deduplicated token list used
    // during training. Recover it from ln(1 + count) without tokenizing again.
    let qlog = f64::from(features[model::QUERY_LOG]);
    let restricted = qlog.exp_m1().round() > model::MAX_FULL_RERANK_TERMS as f64;
    if restricted && !model::ROLES.iter().any(|&i| features[i] > 0.0) {
        return f64::from(features[0]);
    }
    let mut delta = 0.0;
    for &root in model::ROOTS {
        let mut i = root;
        loop {
            match model::NODES[i] {
                Node::Split(feature, right, threshold) => {
                    i = if f64::from(features[feature]) <= threshold {
                        i + 1
                    } else {
                        right
                    };
                }
                Node::Leaf(value) => {
                    delta += value;
                    break;
                }
            }
        }
    }
    // The booster only predicts the residual. On longer queries, keep
    // hybrid scores and apply negative adjustments in the same score units.
    let scale = stage15_prior(
        1.0,
        features[model::QUERY_LOG],
        model::INIT_SCALE,
        model::LEN_ALPHA,
        model::LEN_THRESH,
    );
    let base = f64::from(features[0]);
    canonicalize_score(if restricted {
        base + delta.min(0.0) / scale
    } else {
        base * scale + delta
    })
}

#[cfg(feature = "semantic")]
pub(crate) fn rerank(trace: LtrTrace, top_k: usize) -> Vec<RankedHit> {
    let mut scored: Vec<_> = trace
        .rows
        .into_iter()
        .map(|row| (predict(&row.features), row))
        .collect();
    scored.sort_unstable_by(|(sa, a), (sb, b)| sb.total_cmp(sa).then_with(|| a.id.cmp(&b.id)));
    scored
        .into_iter()
        .map(|(score, row)| RankedHit {
            id: row.id,
            title: row.title,
            score: score as f32,
            bm25: row.bm25,
            semantic: row.semantic,
        })
        .chain(trace.overflow)
        .take(top_k)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::{build_index_weighted_ex, InputDoc};
    use crate::postings::DEFAULT_BLOCK_SIZE;
    use crate::reorder::ReorderStrategy;
    use crate::storage::save_index;

    #[test]
    #[cfg(feature = "semantic")]
    fn bundled_model_matches_lightgbm() {
        assert_eq!(FEATURE_NAMES, model::FEATURES);
        let mut rows = Vec::new();
        for (i, &expected) in model::EXPECTED.iter().enumerate() {
            let mut x = [0.0; NUM_FEATURES];
            for (j, f) in x.iter_mut().enumerate() {
                *f = (((i * 37 + j * 17 + i * j) % 113) as f32 - 10.0) / 64.0;
            }
            x[model::QUERY_LOG] = if i < 32 { 11.0_f32.ln() } else { 12.0_f32.ln() };
            for (j, role) in model::ROLES.iter().enumerate() {
                x[*role] = if i % 4 == j + 1 { 1.0 } else { 0.0 };
            }
            assert_eq!(predict(&x).to_bits(), expected.to_bits(), "sample {i}");
            rows.push(LtrRow {
                segment: 0,
                doc_id: i as u32,
                id: format!("{i:02}"),
                title: String::new(),
                stage15_score: x[0],
                bm25: 0.0,
                semantic: 0.0,
                bm25_rank: 0,
                sem_rank: 0,
                has_sem_store: true,
                features: x.to_vec(),
            });
        }
        let mut expected: Vec<_> = (0..rows.len()).collect();
        expected.sort_by(|&a, &b| model::EXPECTED[b].total_cmp(&model::EXPECTED[a]));
        let mut trace = LtrTrace {
            version: LTR_FEATURE_VERSION,
            pool_kind: "golden".into(),
            rows,
            overflow: Vec::new(),
            extract_ms: 0.0,
        };
        let hits = rerank(trace.clone(), LTR_DEFAULT_POOL_DEPTH);
        for (hit, &idx) in hits.iter().zip(&expected) {
            assert_eq!(hit.id, format!("{idx:02}"));
        }
        // Equal scores break ties by external ID regardless of input order.
        trace.rows.truncate(2);
        trace.rows[1].features = trace.rows[0].features.clone();
        trace.rows.reverse();
        assert_eq!(rerank(trace, 1)[0].id, "00");
    }

    #[test]
    #[cfg(feature = "semantic")]
    fn longer_queries_only_demote_unrequested_roles() {
        let mut x = [0.0; NUM_FEATURES];
        x[0] = 0.4;
        x[model::QUERY_LOG] = 11.0_f32.ln(); // ten terms
        assert_ne!(predict(&x), f64::from(x[0]));
        for n in [11, 19, 20, 100] {
            x[model::QUERY_LOG] = (n as f32 + 1.0).ln();
            let baseline = f64::from(x[0]);
            assert_eq!(predict(&x), baseline);
            for role in model::ROLES {
                x[role] = 1.0;
                assert!(predict(&x) <= baseline);
                x[role] = 0.0;
            }
        }
    }

    #[cfg(feature = "semantic")]
    fn assert_learned_search(index: &AnyIndex, enc: &impl query::QueryEncoder, segmented: bool) {
        let opts = SearchOpts {
            mode: query::RankMode::LambdaMart,
            ..Default::default()
        };
        let run = |q, k, opt: &SearchOpts, scope: Option<&crate::scope::DocScope>| {
            query::run_ranked_scoped(index, enc, q, k, opt, scope)
        };
        let q = "Router dispatch";
        assert!(run(q, 0, &opts, None).unwrap().results.is_empty());
        assert!(run(q, 51, &opts, None).is_err());
        assert!(run(
            q,
            3,
            &SearchOpts {
                max_per_file: 2,
                ..opts
            },
            None
        )
        .is_err());
        assert!(run(
            q,
            3,
            &SearchOpts {
                fusion: query::FusionArg::Rrf,
                ..opts
            },
            None
        )
        .is_err());
        let all = run(q, 50, &opts, None).unwrap();
        assert_eq!(all.vector_stats.is_some(), segmented);
        assert_eq!(all.stats.num_docs_total, index.num_docs() as usize);
        assert!(all.results.iter().all(|r| r.score.is_finite()));
        let one = run(q, 1, &opts, None).unwrap();
        assert_eq!(one.results[0].id, all.results[0].id);
        assert_eq!(one.results[0].score, all.results[0].score);
        let (scope, _) = index.scope_for_glob("src/**/*.rs");
        let restricted = run(q, 10, &opts, Some(&scope)).unwrap();
        assert!(!restricted.results.is_empty());
        assert!(restricted.results.iter().all(|r| r.id.starts_with("src/")));
        let (empty, _) = index.scope_for_glob("nonexistent/**");
        assert!(run(q, 10, &opts, Some(&empty)).unwrap().results.is_empty());

        let long = "tests docs examples Router dispatch lookup token handler route table application request response endpoint exception crashes when processing invalid client input after connection closes suddenly";
        assert!(index.tokenize_query_unique(long).len() >= 20);
        let hybrid = run(long, 50, &SearchOpts::default(), None).unwrap();
        let guarded = run(long, 50, &opts, None).unwrap();
        assert_eq!(
            serde_json::to_value(guarded.results).unwrap(),
            serde_json::to_value(hybrid.results).unwrap()
        );
        let trace = query::run_ltr_trace_scoped(
            index,
            enc,
            q,
            50,
            LTR_DEFAULT_POOL_DEPTH,
            MODEL_EXPANSION,
            &SearchOpts::default(),
            None,
        )
        .unwrap();
        let mut rows = trace.rows;
        rows.sort_by(|a, b| {
            predict(&b.features)
                .total_cmp(&predict(&a.features))
                .then(a.id.cmp(&b.id))
        });
        assert_eq!(all.results.len(), rows.len() + trace.overflow.len());
        for (r, hit) in rows.iter().zip(&all.results) {
            assert_eq!(hit.id, r.id);
            assert_eq!(hit.score, predict(&r.features) as f32);
        }
        for (r, hit) in trace.overflow.iter().zip(&all.results[rows.len()..]) {
            assert_eq!(hit.id, r.id);
            assert_eq!(hit.score, r.score);
        }
    }

    #[test]
    fn feature_metadata_arrays_match_length_and_sorted_tables() {
        assert_eq!(FEATURE_NAMES.len(), NUM_FEATURES);
        assert_eq!(MONOTONE_CONSTRAINTS.len(), NUM_FEATURES);
        assert!(CODE_EXTS.windows(2).all(|w| w[0] < w[1]));
        assert!(TEST_QUERY_TOKENS.windows(2).all(|w| w[0] < w[1]));
        assert!(DOC_QUERY_TOKENS.windows(2).all(|w| w[0] < w[1]));
        assert!(EXAMPLE_QUERY_TOKENS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn extract_ltr_trace_computes_postings_coverage_caps_counts_and_handles_missing_sem() {
        let dir = tempfile::tempdir().unwrap();
        let docs = vec![
            InputDoc {
                id: "src/router.rs:10-40".into(),
                title: "src/router.rs::Router::dispatch".into(),
                body: "pub fn dispatch(req: Request) -> Response { route_table.lookup(req) }"
                    .into(),
            },
            InputDoc {
                id: "src/router.rs:50-80".into(),
                title: "src/router.rs::Router::add_route".into(),
                body: "pub fn add_route(&mut self, path: &str) { dispatch_hook() }".into(),
            },
            InputDoc {
                id: "src/router.rs:90-120".into(),
                title: "src/router.rs::Router::remove_route".into(),
                body: "pub fn remove_route(&mut self) { dispatch_cleanup() }".into(),
            },
            InputDoc {
                id: "src/router.rs:130-160".into(),
                title: "src/router.rs::Router::reset".into(),
                body: "pub fn reset(&mut self) { dispatch_reset() }".into(),
            },
            InputDoc {
                id: "src/router.rs:170-200".into(),
                title: "src/router.rs::Router::clear".into(),
                body: "pub fn clear(&mut self) { dispatch_clear() }".into(),
            },
            InputDoc {
                id: "tests/test_router.rs:1-25".into(),
                title: "tests/test_router.rs::test_dispatch".into(),
                body: "fn test_dispatch() { assert_eq!(dispatch(req), ok); }".into(),
            },
            InputDoc {
                id: "docs/guide/routing.md:1-20".into(),
                title: "docs/guide/routing.md".into(),
                body: "How routing dispatch works in production.".into(),
            },
        ];
        let mem = build_index_weighted_ex(
            &docs,
            false,
            1,
            DEFAULT_BLOCK_SIZE,
            ReorderStrategy::None,
            true,
        );
        save_index(&mem, dir.path()).unwrap();
        let index = AnyIndex::open(dir.path()).unwrap();

        let detailed = vec![
            DetailedHit {
                segment: 0,
                doc_id: 0,
                score: 0.72,
                bm25: 12.0,
                semantic: -0.20, // real negative cosine!
                bm25_rank: 1,
                sem_rank: 1,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 1,
                score: 0.50,
                bm25: 5.0,
                semantic: -0.35,
                bm25_rank: 3,
                sem_rank: 3,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 2,
                score: 0.40,
                bm25: 4.0,
                semantic: -0.40,
                bm25_rank: 4,
                sem_rank: 4,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 3,
                score: 0.35,
                bm25: 3.0,
                semantic: -0.45,
                bm25_rank: 5,
                sem_rank: 5,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 4,
                score: 0.30,
                bm25: 2.0,
                semantic: -0.50,
                bm25_rank: 6,
                sem_rank: 6,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 5,
                score: 0.68,
                bm25: 10.0,
                semantic: -0.30,
                bm25_rank: 2,
                sem_rank: 2,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 6,
                score: 0.45,
                bm25: 4.0,
                semantic: 0.0,
                bm25_rank: 7,
                sem_rank: 0,
                has_sem_store: false, // missing semantic store must NOT outrank negative cosines!
            },
            DetailedHit {
                segment: 0,
                doc_id: 999, // out-of-range coordinate must be ignored without panic!
                score: 0.99,
                bm25: 99.0,
                semantic: 0.99,
                bm25_rank: 1,
                sem_rank: 1,
                has_sem_store: true,
            },
        ];

        let opts = SearchOpts::default();
        let trace = extract_ltr_trace(
            &index,
            "Router dispatch route_table",
            detailed,
            &opts,
            10,
            0,
        );
        assert_eq!(trace.version, LTR_FEATURE_VERSION);
        assert_eq!(trace.pool_kind, "prod_10");
        assert_eq!(trace.rows.len(), 3); // 3 unique files
        assert_eq!(trace.overflow.len(), 4); // 4 overflow chunks from src/router.rs

        for r in &trace.rows {
            assert_eq!(r.features.len(), NUM_FEATURES);
            assert!(
                r.features.iter().all(|x| x.is_finite()),
                "non-finite feature in {}",
                r.id
            );
        }

        let router = trace
            .rows
            .iter()
            .find(|r| r.id == "src/router.rs:10-40")
            .unwrap();
        let test_row = trace
            .rows
            .iter()
            .find(|r| r.id == "tests/test_router.rs:1-25")
            .unwrap();
        let doc_row = trace
            .rows
            .iter()
            .find(|r| r.id == "docs/guide/routing.md:1-20")
            .unwrap();

        let idx_of = |name: &str| FEATURE_NAMES.iter().position(|&n| n == name).unwrap();
        // `src/router.rs` had 5 chunks -> capped at MAX_FILE_CHUNK_COUNT (3) => ln(4).
        let expected_cap = (MAX_FILE_CHUNK_COUNT as f32 + 1.0).ln();
        assert_eq!(
            router.features[idx_of("file_chunk_cnt_total")].to_bits(),
            expected_cap.to_bits()
        );
        assert_eq!(
            router.features[idx_of("file_chunk_cnt_bm25")].to_bits(),
            expected_cap.to_bits()
        );
        assert!(router.features[idx_of("symbol_bonus")] > 0.0);
        assert!(router.features[idx_of("second_chunk_bonus")] > 0.0);
        assert!(router.features[idx_of("tok_cov_idf")] > test_row.features[idx_of("tok_cov_idf")]);
        assert_eq!(router.features[idx_of("tok_cov_all_hit")], 1.0);
        assert!(router.features[idx_of("title_idf_cov")] > 0.0);
        assert_eq!(router.features[idx_of("gated_unreq_test")], 0.0);
        assert_eq!(test_row.features[idx_of("gated_unreq_test")], 1.0);
        assert_eq!(doc_row.features[idx_of("gated_unreq_docs_dir")], 1.0);
        // Missing-store row must NOT pollute `s_max` (router's sem_gap_max must be 0.0,
        // NOT -0.20!) and missing-store row gets `sem_gap_max = -1.0`.
        assert_eq!(router.features[idx_of("sem_gap_max")], 0.0);
        assert_eq!(doc_row.features[idx_of("sem_raw")], 0.0);
        assert_eq!(doc_row.features[idx_of("sem_zscore")], 0.0);
        assert_eq!(doc_row.features[idx_of("sem_gap_max")], -1.0);
        assert_eq!(doc_row.features[idx_of("in_sem_pool")], 0.0);
    }

    #[test]
    fn prose_corpus_disables_code_role_gating_without_benchmark_flag() {
        let dir = tempfile::tempdir().unwrap();
        let docs = vec![
            InputDoc {
                id: "docs/test_claim_1.md:1-5".into(),
                title: "Vitamin D study".into(),
                body: "Vitamin D reduces inflammation in randomized trials.".into(),
            },
            InputDoc {
                id: "docs/claim_2.md:1-5".into(),
                title: "Calcium trial".into(),
                body: "Calcium intake affects bone mineral density.".into(),
            },
        ];
        let mem = build_index_weighted_ex(
            &docs,
            false,
            1,
            DEFAULT_BLOCK_SIZE,
            ReorderStrategy::None,
            false,
        );
        save_index(&mem, dir.path()).unwrap();
        let index = AnyIndex::open(dir.path()).unwrap();

        let detailed = vec![
            DetailedHit {
                segment: 0,
                doc_id: 0,
                score: 0.8,
                bm25: 9.0,
                semantic: 0.7,
                bm25_rank: 1,
                sem_rank: 1,
                has_sem_store: true,
            },
            DetailedHit {
                segment: 0,
                doc_id: 1,
                score: 0.4,
                bm25: 2.0,
                semantic: 0.4,
                bm25_rank: 2,
                sem_rank: 2,
                has_sem_store: true,
            },
        ];
        let trace = extract_ltr_trace(
            &index,
            "vitamin inflammation",
            detailed,
            &SearchOpts::default(),
            10,
            0,
        );
        let idx_of = |name: &str| FEATURE_NAMES.iter().position(|&n| n == name).unwrap();
        for r in &trace.rows {
            assert_eq!(r.features[idx_of("gated_unreq_test")], 0.0);
            assert_eq!(r.features[idx_of("gated_unreq_docs_dir")], 0.0);
            assert_eq!(r.features[idx_of("gated_unreq_example")], 0.0);
        }
    }

    #[test]
    fn stage15_prior_and_canonicalize_score_handle_edge_cases() {
        assert_eq!(canonicalize_score(-0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(canonicalize_score(f64::NAN), f64::NEG_INFINITY);
        // Short query (q_tok_cnt_log <= 2.5): exact init_scale * stage15_score
        let p_short = stage15_prior(0.5, 2.0, 5.0, 2.0, 2.5);
        assert_eq!(p_short.to_bits(), (2.5f64).to_bits());
        // Long query (q_tok_cnt_log = 3.5 -> excess = 1.0): scale = 5 * (1 + 2 * 1) = 15
        let p_long = stage15_prior(0.5, 3.5, 5.0, 2.0, 2.5);
        assert_eq!(p_long.to_bits(), (7.5f64).to_bits());
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn run_ltr_trace_prod50_matches_production_bit_for_bit_including_backfill_and_guards() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingVec {
            vec: Vec<f32>,
            calls: AtomicUsize,
        }
        impl query::QueryEncoder for CountingVec {
            fn embed_query(&self, _query: &str) -> anyhow::Result<Vec<f32>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                Ok(self.vec.clone())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let docs = vec![
            InputDoc {
                id: "src/api/router.rs:10-40".into(),
                title: "src/api/router.rs::Router::dispatch".into(),
                body: "pub fn dispatch(req: Request) -> Response { route_table.lookup(req) }"
                    .into(),
            },
            InputDoc {
                id: "src/api/router.rs:50-80".into(),
                title: "src/api/router.rs::Router::add_route".into(),
                body: "pub fn add_route(&mut self, path: &str) { dispatch_hook() }".into(),
            },
            InputDoc {
                id: "CHANGELOG.md:1-15".into(),
                title: "CHANGELOG.md".into(),
                body: "Fixed api Router dispatch table bug in v1.2".into(),
            },
            InputDoc {
                id: "docs/ja/router.md:1-15".into(),
                title: "docs/ja/router.md".into(),
                body: "api Router dispatch guide in Japanese".into(),
            },
        ];
        let mem = build_index_weighted_ex(
            &docs,
            false,
            1,
            DEFAULT_BLOCK_SIZE,
            ReorderStrategy::None,
            true,
        );
        save_index(&mem, dir.path()).unwrap();
        let mut v0 = vec![1.0f32, 0.1, 0.0, 0.0];
        let mut v1 = vec![0.8f32, 0.4, 0.0, 0.0];
        let mut v2 = vec![0.9f32, 0.2, 0.0, 0.0];
        let mut v3 = vec![0.95f32, 0.05, 0.0, 0.0];
        for v in [&mut v0, &mut v1, &mut v2, &mut v3] {
            crate::embeddings::l2_normalize(v);
        }
        crate::embeddings::write_f16(dir.path(), 4, &[v0, v1, v2, v3]).unwrap();

        let index = AnyIndex::open(dir.path()).unwrap();
        let enc = CountingVec {
            vec: vec![1.0, 0.0, 0.0, 0.0],
            calls: AtomicUsize::new(0),
        };
        let opts = SearchOpts::default();

        // 1. `top_n == 0` must validate stores and return empty WITHOUT calling encoder.
        let zero_trace =
            query::run_ltr_trace_scoped(&index, &enc, "Router", 10, 0, 0, &opts, None).unwrap();
        assert!(zero_trace.rows.is_empty());
        assert!(zero_trace.overflow.is_empty());
        assert_eq!(enc.calls.load(Ordering::SeqCst), 0);

        assert_learned_search(&index, &enc, false);

        // 2. Non-Hybrid or max_per_file != 1 must be rejected explicitly.
        let mut bad_mode = opts.clone();
        bad_mode.mode = query::RankMode::Rerank;
        assert!(
            query::run_ltr_trace_scoped(&index, &enc, "Router", 10, 10, 0, &bad_mode, None)
                .is_err()
        );
        let mut bad_cap = opts.clone();
        bad_cap.max_per_file = 0;
        assert!(
            query::run_ltr_trace_scoped(&index, &enc, "Router", 10, 10, 0, &bad_cap, None).is_err()
        );

        // 3. Bit-for-bit (`to_bits()`) parity on BOTH identifier query (`Router dispatch`)
        // AND lowercase path-token query (`api`, where `has_symbol_boost_terms` is false)
        // AND score-preserving mode (`demote=false, boosts=0`), including full backfill!
        let mut score_preserving = opts.clone();
        score_preserving.symbol_boost = 0.0;
        score_preserving.path_boost = 0.0;
        score_preserving.second_chunk_boost = 0.0;
        score_preserving.demote_boilerplate = false;
        score_preserving.demote_localized_docs = false;

        for (q, test_opts) in [
            ("Router dispatch", &opts),
            ("api", &opts),
            ("Router dispatch", &score_preserving),
        ] {
            let prod = query::run_ranked_scoped(&index, &enc, q, 10, test_opts, None).unwrap();
            let trace =
                query::run_ltr_trace_scoped(&index, &enc, q, 10, 10, 0, test_opts, None).unwrap();

            // Reassemble unique rows + overflow backfill up to top_k=10: must match
            // `prod.results` 100% in IDs AND `to_bits()` scores!
            let mut combined: Vec<(String, f32)> = trace
                .rows
                .iter()
                .map(|r| (r.id.clone(), r.stage15_score))
                .collect();
            for ov in &trace.overflow {
                if combined.len() >= 10 {
                    break;
                }
                combined.push((ov.id.clone(), ov.score));
            }
            assert_eq!(combined.len(), prod.results.len(), "len mismatch for q={q}");
            for ((tid, tscore), hit) in combined.iter().zip(prod.results.iter()) {
                assert_eq!(tid, &hit.id, "id mismatch for q={q}");
                assert_eq!(
                    tscore.to_bits(),
                    hit.score.to_bits(),
                    "bit-level score mismatch for q={q} id={tid}: {tscore} vs {}",
                    hit.score
                );
            }
        }

        // 4. Empty scope parity: both production and trace return empty cleanly.
        let (empty_scope, _) = index.scope_for_glob("nonexistent/**");
        assert_eq!(empty_scope.matched(), 0);
        let prod_empty = query::run_ranked_scoped(
            &index,
            &enc,
            "Router dispatch",
            10,
            &opts,
            Some(&empty_scope),
        )
        .unwrap();
        let trace_empty = query::run_ltr_trace_scoped(
            &index,
            &enc,
            "Router dispatch",
            10,
            10,
            0,
            &opts,
            Some(&empty_scope),
        )
        .unwrap();
        assert!(prod_empty.results.is_empty());
        assert!(trace_empty.rows.is_empty());
        assert!(trace_empty.overflow.is_empty());
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn run_ltr_trace_segmented_matches_production_bit_for_bit_including_tombstones() {
        use crate::segments::{SegmentedIndex, SegmentedWriter};

        struct FixedVec(Vec<f32>);
        impl query::QueryEncoder for FixedVec {
            fn embed_query(&self, _query: &str) -> anyhow::Result<Vec<f32>> {
                Ok(self.0.clone())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let mut w = SegmentedWriter::open_or_create_ex(dir.path(), false, 1, true).unwrap();
        let mut v0 = vec![1.0f32, 0.1, 0.0, 0.0];
        let mut v1 = vec![0.8f32, 0.4, 0.0, 0.0];
        let mut v2 = vec![0.9f32, 0.2, 0.0, 0.0];
        let mut v3 = vec![0.95f32, 0.05, 0.0, 0.0];
        for v in [&mut v0, &mut v1, &mut v2, &mut v3] {
            crate::embeddings::l2_normalize(v);
        }
        let seg0 = w
            .add_documents(&[
                InputDoc {
                    id: "src/api/router.rs:10-40".into(),
                    title: "src/api/router.rs::Router::dispatch".into(),
                    body: "pub fn dispatch(req: Request) { route_table.lookup(req) }".into(),
                },
                InputDoc {
                    id: "src/api/router.rs:50-80".into(),
                    title: "src/api/router.rs::Router::add_route".into(),
                    body: "pub fn add_route() { dispatch_hook() }".into(),
                },
                InputDoc {
                    id: "src/deleted.rs:1-10".into(),
                    title: "src/deleted.rs::old_dispatch".into(),
                    body: "pub fn old_dispatch() { route_table.lookup(req) }".into(),
                },
            ])
            .unwrap();
        crate::embeddings::write_f16(&dir.path().join(&seg0), 4, &[v0, v1, v2]).unwrap();

        // Second segment adds a boilerplate doc (with embeddings), then we
        // tombstone `src/deleted.rs:1-10` in seg0.
        let seg1 = w
            .add_documents(&[InputDoc {
                id: "CHANGELOG.md:1-15".into(),
                title: "CHANGELOG.md".into(),
                body: "Fixed api Router dispatch bug".into(),
            }])
            .unwrap();
        crate::embeddings::write_f16(&dir.path().join(&seg1), 4, &[v3]).unwrap();
        // Third segment intentionally has NO embeddings (partial vector store!).
        let _seg2 = w
            .add_documents(&[InputDoc {
                id: "src/no_vec.rs:1-10".into(),
                title: "src/no_vec.rs::no_vec_dispatch".into(),
                body: "pub fn no_vec_dispatch() { route_table.lookup(req) }".into(),
            }])
            .unwrap();
        assert_eq!(w.delete_document("src/deleted.rs:1-10").unwrap(), true);
        drop(w);

        let seg_idx = SegmentedIndex::open(dir.path()).unwrap();
        assert!(!seg_idx.is_live(0, 2)); // tombstoned doc!
        let index = AnyIndex::open(dir.path()).unwrap();

        // Direct `query_term_coverage` on tombstoned doc (0, 2) must return (0, 0.0).
        let cov = index.query_term_coverage(&[("dispatch".to_string(), 1.5)], &[(0, 0), (0, 2)]);
        assert_eq!(cov[0].0, 1);
        assert_eq!(cov[1].0, 0);
        assert_eq!(cov[1].1, 0.0);

        let enc = FixedVec(vec![1.0, 0.0, 0.0, 0.0]);
        let opts = SearchOpts::default();
        assert_learned_search(&index, &enc, true);
        for q in ["Router dispatch", "api"] {
            let prod = query::run_ranked_scoped(&index, &enc, q, 10, &opts, None).unwrap();
            let trace =
                query::run_ltr_trace_scoped(&index, &enc, q, 10, 10, 0, &opts, None).unwrap();
            let mut combined: Vec<(String, f32)> = trace
                .rows
                .iter()
                .map(|r| (r.id.clone(), r.stage15_score))
                .collect();
            for ov in &trace.overflow {
                if combined.len() >= 10 {
                    break;
                }
                combined.push((ov.id.clone(), ov.score));
            }
            assert_eq!(
                combined.len(),
                prod.results.len(),
                "seg len mismatch for q={q}"
            );
            for ((tid, tscore), hit) in combined.iter().zip(prod.results.iter()) {
                assert_eq!(tid, &hit.id);
                assert_eq!(tscore.to_bits(), hit.score.to_bits());
            }
        }

        // Scope covering ONLY the vectorless segment (`src/no_vec.rs`): must
        // match production bit-for-bit and keep every feature finite!
        let (no_vec_scope, _) = index.scope_for_glob("src/no_vec.rs");
        assert_eq!(no_vec_scope.matched(), 1);
        let prod_nv = query::run_ranked_scoped(
            &index,
            &enc,
            "no_vec_dispatch",
            10,
            &opts,
            Some(&no_vec_scope),
        )
        .unwrap();
        let trace_nv = query::run_ltr_trace_scoped(
            &index,
            &enc,
            "no_vec_dispatch",
            10,
            10,
            0,
            &opts,
            Some(&no_vec_scope),
        )
        .unwrap();
        assert_eq!(trace_nv.rows.len(), prod_nv.results.len());
        assert_eq!(trace_nv.rows[0].id, prod_nv.results[0].id);
        assert_eq!(
            trace_nv.rows[0].stage15_score.to_bits(),
            prod_nv.results[0].score.to_bits()
        );
        assert!(!trace_nv.rows[0].has_sem_store);
        assert!(trace_nv.rows[0].features.iter().all(|x| x.is_finite()));
    }
}
