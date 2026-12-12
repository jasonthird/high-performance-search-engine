//! The retrieval engine facade: ranked (hybrid/semantic) query
//! execution over either index layout.
//!
//! This module owns the query-time orchestration — `SearchOpts`,
//! `RankMode`, and the `run_ranked*` pipeline — so the CLI, the MCP
//! server, and the HTTP API all call the same engine instead of each
//! other. `cli` re-exports these names for backward compatibility.

#[cfg(feature = "semantic")]
use std::time::Instant;

#[cfg(feature = "semantic")]
use anyhow::Context;
use clap::ValueEnum;

use crate::searcher;
#[cfg(feature = "semantic")]
use crate::scope::DocScope;

/// Query encoders share the document model's vector space. Static word lookups
/// are experimental approximations, not exact query-cache entries.
#[cfg(feature = "semantic")]
pub trait QueryEncoder {
    fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>>;
    fn query_cached(&self, _query: &str) -> bool {
        false
    }
    fn cheap_query(&self, query: &str) -> bool {
        self.query_cached(query)
    }
}

#[cfg(feature = "semantic")]
impl QueryEncoder for crate::embedder::Embedder {
    fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
        self.embed_query(query)
    }
    fn query_cached(&self, query: &str) -> bool {
        self.query_cached(query)
    }
}

#[cfg(feature = "semantic")]
impl QueryEncoder for crate::static_query::StaticQueryEncoder {
    fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
        Ok(self.approximate(query)?.vector)
    }
    // Lookup has no inference to overlap with a helper thread. This is not an
    // exact cached model prediction; the method only controls scheduling.
    fn cheap_query(&self, _query: &str) -> bool {
        true
    }
}

// Fusion defaults (weighted, alpha 0.15) come from two eval sets over 31k
// real code chunks (examples in `eval-gen`): R@10 on natural-language
// doc-comment queries / on identifier queries —
//   bm25 .255/.976   semantic .716/.974   rrf hybrid .569/.975
//   weighted alpha=.15 hybrid: .696/.993 — best on identifiers, within 3%
// of pure semantic on NL, and keeps a lexical anchor for text the encoder
// cannot see (string literals, config files, tails of >512-token chunks).

/// Whether ADC scoring is used. `Auto` currently uses exact FP16 scoring;
/// forced PQ is retained for experiments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PqMode {
    Auto,
    Off,
    /// Use ADC regardless of candidate count (benchmarking).
    Force,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum FusionArg {
    Weighted,
    Saturated,
    Rrf,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum RankMode {
    Bm25,
    /// Encoder retrieves over all vectors; BM25 is a helper on the same doc_ids.
    Hybrid,
    /// Old retrieve-then-rerank: cosine only on BM25 candidates.
    Rerank,
    Semantic,
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct SearchOpts {
    pub mode: RankMode,
    pub semantic_candidates: usize,
    pub fusion: FusionArg,
    pub alpha: f32,
    pub bm25_k: f32,
    pub rrf_k: f32,
    pub nprobe: usize,
    pub pq: PqMode,
    pub ann_ef: usize,
    pub exact_vectors: bool,
    /// Strip conversational/agent filler words on the BM25 query leg only
    /// (zero reindex; CodeRankEmbed still sees the full query).
    pub filter_bm25_fillers: bool,
    /// Max chunks kept per unique file in pass 1 before backfilling to `top_k`
    /// (`0` = unlimited / disabled).
    pub max_per_file: usize,
    /// Zero-cost exact AST symbol / file-stem boost applied on fused candidates
    /// (`0.0` = disabled).
    pub symbol_boost: f32,
    /// Zero-cost multi-token path-segment overlap boost applied on fused
    /// candidates (`0.0` = disabled).
    pub path_boost: f32,
    /// Gently demote metadata/changelog boilerplate files (`CHANGELOG*`,
    /// `CONTRIBUTING*`, `LICENSE*`, `.github/*_TEMPLATE*`) unless the query
    /// explicitly mentions them.
    pub demote_boilerplate: bool,
    /// Multi-chunk file corroboration boost (`0.0` = disabled): when
    /// `max_per_file == 1`, adds `second_chunk_boost * second_best_score` to
    /// the winning chunk of files with >= 2 high-scoring chunks in the pool.
    pub second_chunk_boost: f32,
}

/// Pick exact FP16 scoring unless PQ is explicitly forced for experiments.
/// The exhaustive-vector override also disables forced PQ.
#[cfg(feature = "semantic")]
fn choose_pq<'a>(
    index: &'a searcher::AnyIndex,
    opts: &SearchOpts,
    top_k: usize,
) -> Option<&'a crate::pq::PqIndex> {
    if opts.exact_vectors {
        return None;
    }
    let pq = index.pq()?;
    match opts.pq {
        PqMode::Off => None,
        PqMode::Force => Some(pq),
        // Measured on 31k chunks of real code (examples/pq_tradeoff.rs):
        // IVF-only semantic recall@10 was 0.677, IVF+PQ collapsed it to
        // 0.143 — this PQ quantizes raw vectors (not residuals), and the
        // reconstruction error swamps the score differences that matter.
        // Meanwhile exact scoring of all 31k vectors costs ~16 ms with the
        // vectorized f16 path. So ADC is never chosen automatically; it
        // remains available via Force for benchmarks and future
        // residual-quantization work.
        PqMode::Auto => {
            let _ = top_k;
            None
        }
    }
}

#[cfg(feature = "semantic")]
fn fusion_from(opts: &SearchOpts) -> crate::hybrid::Fusion {
    match opts.fusion {
        FusionArg::Weighted => crate::hybrid::Fusion::weighted(opts.alpha),
        FusionArg::Saturated => crate::hybrid::Fusion::saturated(opts.alpha, opts.bm25_k),
        FusionArg::Rrf => crate::hybrid::Fusion::rrf(opts.rrf_k),
    }
}

/// Conversational/agent filler words that pollute BM25 queries without carrying
/// code signal. Stripped ONLY from the BM25 query leg (zero reindex; the neural
/// encoder still receives the full natural-language query).
const BM25_AGENT_FILLERS: &[&str] = &[
    "about", "after", "all", "also", "any", "before", "being", "between", "can", "class", "code",
    "could", "did", "do", "does", "during", "each", "file", "files", "find", "from", "function",
    "functions", "handle", "handles", "handling", "has", "have", "how", "implement",
    "implementation", "implemented", "implements", "just", "like", "logic", "make", "makes",
    "method", "methods", "more", "most", "only", "other", "over", "search", "should", "some",
    "than", "through", "under", "use", "used", "using", "very", "what", "when", "where", "which",
    "who", "why", "work", "works", "would",
];

/// Remove agent filler words from a BM25 query string, preserving code tokens
/// and falling back to the original query if nothing survives.
pub fn strip_bm25_fillers(query: &str) -> String {
    let kept: Vec<&str> = query
        .split_whitespace()
        .filter(|tok| {
            // Preserve explicit call syntax (e.g. `find()`), qualified/snake/camel identifiers.
            if tok.contains("()") {
                return true;
            }
            let trimmed = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
            if trimmed.is_empty() {
                return false;
            }
            if trimmed.contains('_')
                || trimmed.contains('.')
                || trimmed.contains(':')
                || trimmed.chars().skip(1).any(|c| c.is_uppercase())
            {
                return true;
            }
            let lower = trimmed.to_ascii_lowercase();
            BM25_AGENT_FILLERS.binary_search(&lower.as_str()).is_err()
        })
        .collect();
    if kept.is_empty() {
        query.to_owned()
    } else {
        kept.join(" ")
    }
}

fn extract_symbol_terms(query: &str) -> Vec<&str> {
    let mut exact_terms: Vec<&str> = Vec::new();
    for raw in query.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let char_len = raw.chars().count();
        if char_len < 3 {
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        if BM25_AGENT_FILLERS.binary_search(&lower.as_str()).is_ok() {
            continue;
        }
        let is_code_like = raw.contains('_')
            || raw.chars().skip(1).any(|c| c.is_uppercase())
            || raw.chars().all(|c| c.is_uppercase() || c == '_' || c.is_ascii_digit());
        if is_code_like || char_len >= 4 {
            exact_terms.push(raw);
        }
    }
    exact_terms
}

#[inline]
fn symbol_bonus_for(hit: &RankedHit, exact_terms: &[&str], boost: f32) -> f32 {
    let path = crate::eval::chunk_path(&hit.id);
    let stem = path
        .rsplit('/')
        .next()
        .unwrap_or(path)
        .split('.')
        .next()
        .unwrap_or("");
    // Title format is `path::parent::name`, `path::name`, or `path`.
    let sym = hit.title.rsplit("::").next().unwrap_or("");
    let has_sym = hit.title.contains("::");
    let mut bonus = 0.0f32;
    for &ex in exact_terms {
        if has_sym && sym == ex {
            bonus = bonus.max(boost);
        } else if has_sym && sym.eq_ignore_ascii_case(ex) {
            bonus = bonus.max(boost * 0.65);
        } else if !stem.is_empty() && stem.eq_ignore_ascii_case(ex) {
            bonus = bonus.max(boost * 0.55);
        }
    }
    bonus
}

#[cfg(feature = "semantic")]
fn has_symbol_boost_terms(query: &str) -> bool {
    !extract_symbol_terms(query).is_empty()
}

/// Apply zero-cost exact AST symbol-name / file-stem boost over fused candidates
/// using each candidate's `title` (`path::parent::name`) and `id` (`path:start-end`).
pub fn apply_symbol_boost(query: &str, results: &mut [RankedHit], boost: f32) {
    if !boost.is_finite() || boost <= 0.0 || results.is_empty() {
        return;
    }
    let exact_terms = extract_symbol_terms(query);
    if exact_terms.is_empty() {
        return;
    }

    let mut changed = false;
    for hit in results.iter_mut() {
        let bonus = symbol_bonus_for(hit, &exact_terms, boost);
        if bonus > 0.0 {
            hit.score += bonus;
            changed = true;
        }
    }
    if changed {
        results.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    }
}

fn extract_path_terms(query: &str) -> Vec<&str> {
    let mut q_terms: Vec<&str> = Vec::new();
    for raw in query.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.chars().count() < 3 {
            continue;
        }
        let lower = raw.to_ascii_lowercase();
        if BM25_AGENT_FILLERS.binary_search(&lower.as_str()).is_ok() {
            continue;
        }
        if !q_terms.iter().any(|t| t.eq_ignore_ascii_case(raw)) {
            q_terms.push(raw);
        }
    }
    q_terms
}

#[inline]
fn path_bonus_for(hit: &RankedHit, q_terms: &[&str], boost: f32) -> f32 {
    let denom = q_terms.len().min(6) as f32;
    let path = crate::eval::chunk_path(&hit.id);
    let mut matched = 0usize;
    for &qt in q_terms {
        let found = path
            .split(|c: char| !c.is_alphanumeric())
            .any(|seg| !seg.is_empty() && seg.eq_ignore_ascii_case(qt));
        if found {
            matched += 1;
        }
    }
    if matched > 0 {
        boost * (matched as f32 / denom).min(1.0)
    } else {
        0.0
    }
}

/// Apply zero-cost path-segment overlap boost over fused candidates.
/// Scores each candidate by the fraction of distinctive query tokens matching
/// normalized path components (directories + filename stem) or AST parent/symbol.
pub fn apply_path_boost(query: &str, results: &mut [RankedHit], boost: f32) {
    if !boost.is_finite() || boost <= 0.0 || results.is_empty() {
        return;
    }
    let q_terms = extract_path_terms(query);
    if q_terms.is_empty() {
        return;
    }
    let mut changed = false;
    for hit in results.iter_mut() {
        let bonus = path_bonus_for(hit, &q_terms, boost);
        if bonus > 0.0 {
            hit.score += bonus;
            changed = true;
        }
    }
    if changed {
        results.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    }
}

fn query_wants_meta(query: &str) -> bool {
    let q_low = query.to_ascii_lowercase();
    q_low.contains("changelog")
        || q_low.contains("release note")
        || q_low.contains("history")
        || q_low.contains("contributing")
        || q_low.contains("license")
        || q_low.contains("code of conduct")
        || q_low.contains("issue_template")
        || q_low.contains("pull_request_template")
}

#[inline]
fn starts_with_ignore_ascii_case(hay: &str, prefix: &str) -> bool {
    hay.len() >= prefix.len()
        && hay
            .as_bytes()
            .get(..prefix.len())
            .is_some_and(|b| b.eq_ignore_ascii_case(prefix.as_bytes()))
}

#[inline]
fn is_boilerplate_path(path: &str) -> bool {
    let fname = path.rsplit('/').next().unwrap_or(path);
    if starts_with_ignore_ascii_case(fname, "changelog")
        || starts_with_ignore_ascii_case(fname, "changes.")
        || fname.eq_ignore_ascii_case("changes")
        || starts_with_ignore_ascii_case(fname, "history.")
        || fname.eq_ignore_ascii_case("history")
        || starts_with_ignore_ascii_case(fname, "contributing")
        || starts_with_ignore_ascii_case(fname, "license")
        || starts_with_ignore_ascii_case(fname, "code_of_conduct")
    {
        return true;
    }
    if path.contains(".github") || path.contains(".GITHUB") {
        let low = path.to_ascii_lowercase();
        return low.contains(".github/issue_template")
            || low.contains(".github/pull_request_template");
    }
    false
}

/// Demote repository metadata/changelog boilerplate files when the query does
/// not explicitly ask for changelogs, licenses, or contribution templates.
pub fn apply_boilerplate_demotion(query: &str, results: &mut [RankedHit]) {
    if results.is_empty() || query_wants_meta(query) {
        return;
    }
    let mut changed = false;
    for hit in results.iter_mut() {
        let path = crate::eval::chunk_path(&hit.id);
        if is_boilerplate_path(path) {
            hit.score -= 0.12;
            changed = true;
        }
    }
    if changed {
        results.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    }
}

/// Two-pass file-diversity ordering: keeps at most `max_per_file` highest-scoring
/// chunks per unique file in pass 1, then backfills remaining slots from skipped
/// chunks if pass 1 produced fewer than `top_k` hits (preserving narrow-scope recall).
pub fn diversify_by_file(results: Vec<RankedHit>, max_per_file: usize, top_k: usize) -> Vec<RankedHit> {
    if top_k == 0 {
        return Vec::new();
    }
    if max_per_file == 0 || results.len() <= 1 {
        let mut out = results;
        out.truncate(top_k);
        return out;
    }
    let mut counts: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::with_capacity(top_k.min(results.len()));
    let mut primary_idx = Vec::with_capacity(top_k.min(results.len()));
    let mut overflow_idx = Vec::new();
    for (i, hit) in results.iter().enumerate() {
        let path = crate::eval::chunk_path(&hit.id);
        let c = counts.entry(path).or_insert(0);
        if *c < max_per_file {
            *c += 1;
            primary_idx.push(i);
            if primary_idx.len() >= top_k {
                break;
            }
        } else {
            overflow_idx.push(i);
        }
    }
    if primary_idx.len() < top_k {
        let need = top_k - primary_idx.len();
        primary_idx.extend(overflow_idx.into_iter().take(need));
    }
    let mut slots: Vec<Option<RankedHit>> = results.into_iter().map(Some).collect();
    primary_idx
        .into_iter()
        .filter_map(|i| slots[i].take())
        .collect()
}

/// Exact `top_k`-th highest post-processed score among `max_per_file`-capped
/// slots currently materialized in `results`, or `None` if fewer than `top_k`
/// capped slots exist (or any score is non-finite).
#[cfg(feature = "semantic")]
fn compute_capped_kth_score(
    results: &[RankedHit],
    max_per_file: usize,
    top_k: usize,
) -> Option<f32> {
    if top_k == 0 || results.len() < top_k {
        return None;
    }
    let mut scores: Vec<f32> = if max_per_file == 0 {
        let mut v = Vec::with_capacity(results.len());
        for h in results {
            if !h.score.is_finite() {
                return None;
            }
            v.push(h.score);
        }
        v
    } else if max_per_file == 1 {
        let mut by_file: std::collections::HashMap<&str, f32> =
            std::collections::HashMap::with_capacity(results.len());
        for h in results {
            if !h.score.is_finite() {
                return None;
            }
            let p = crate::eval::chunk_path(&h.id);
            by_file
                .entry(p)
                .and_modify(|s| {
                    if h.score > *s {
                        *s = h.score;
                    }
                })
                .or_insert(h.score);
        }
        if by_file.len() < top_k {
            return None;
        }
        by_file.into_values().collect()
    } else {
        let mut by_file: std::collections::HashMap<&str, Vec<f32>> =
            std::collections::HashMap::with_capacity(results.len());
        for h in results {
            if !h.score.is_finite() {
                return None;
            }
            by_file
                .entry(crate::eval::chunk_path(&h.id))
                .or_default()
                .push(h.score);
        }
        let mut v = Vec::with_capacity(results.len());
        for mut fs in by_file.into_values() {
            if fs.len() > max_per_file {
                fs.select_nth_unstable_by(max_per_file - 1, |a, b| b.total_cmp(a));
                fs.truncate(max_per_file);
            }
            v.extend(fs);
        }
        if v.len() < top_k {
            return None;
        }
        v
    };
    let nth = top_k - 1;
    scores.select_nth_unstable_by(nth, |a, b| b.total_cmp(a));
    Some(scores[nth])
}

/// Materialize doc summaries and apply boosts/demotion/file-diversity with exact
/// early stopping: since `raw_hits` is sorted descending by raw fused score and
/// no unmaterialized hit can gain more than `max_pos_boost`, we stop reading
/// doc summaries as soon as `top_k` capped slots beat every remaining candidate.
#[cfg(feature = "semantic")]
fn materialize_and_postprocess<H>(
    raw_hits: Vec<H>,
    top_k: usize,
    query: &str,
    opts: &SearchOpts,
    apply_boost: bool,
    apply_path: bool,
    mut raw_score: impl FnMut(&H) -> f32,
    mut to_ranked: impl FnMut(H) -> RankedHit,
) -> Vec<RankedHit> {
    if top_k == 0 || raw_hits.is_empty() {
        return Vec::new();
    }
    let sym_terms = if apply_boost {
        extract_symbol_terms(query)
    } else {
        Vec::new()
    };
    let path_terms = if apply_path {
        extract_path_terms(query)
    } else {
        Vec::new()
    };
    let do_boil = opts.demote_boilerplate && !query_wants_meta(query);
    let do_sym = !sym_terms.is_empty();
    let do_path = !path_terms.is_empty();
    let do_second = opts.max_per_file == 1
        && opts.second_chunk_boost.is_finite()
        && opts.second_chunk_boost > 0.0;

    if !do_sym && !do_path && !do_boil && !do_second {
        if opts.max_per_file == 0 {
            return raw_hits.into_iter().take(top_k).map(to_ranked).collect();
        }
        // Score-preserving streaming diversity: stop immediately once `top_k`
        // primary-capped hits are collected (zero wasted doc_summary reads).
        let mut counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::with_capacity(top_k.min(raw_hits.len()));
        let mut primary = Vec::with_capacity(top_k.min(raw_hits.len()));
        let mut overflow = Vec::new();
        for h in raw_hits {
            let hit = to_ranked(h);
            let path = crate::eval::chunk_path(&hit.id);
            let c = if let Some(c) = counts.get_mut(path) {
                c
            } else {
                counts.entry(path.to_owned()).or_insert(0)
            };
            if *c < opts.max_per_file {
                *c += 1;
                primary.push(hit);
                if primary.len() >= top_k {
                    return primary;
                }
            } else {
                overflow.push(hit);
            }
        }
        if primary.len() < top_k {
            let need = top_k - primary.len();
            primary.extend(overflow.into_iter().take(need));
        }
        return primary;
    }

    let max_pos_boost = (if do_sym { opts.symbol_boost } else { 0.0 })
        + (if do_path { opts.path_boost } else { 0.0 });
    let mut results = Vec::with_capacity(raw_hits.len().min(top_k.saturating_mul(2).max(32)));
    let mut threshold: Option<f32> = None;
    let mut next_check = top_k;
    let mut any_changed = false;

    for h in raw_hits {
        let rs = raw_score(&h);
        if !do_second {
            if let Some(thresh) = threshold {
                if rs.is_finite() && rs + max_pos_boost + 1e-5 < thresh {
                    break;
                }
            }
        }
        let mut hit = to_ranked(h);
        let mut delta = 0.0f32;
        if do_sym {
            delta += symbol_bonus_for(&hit, &sym_terms, opts.symbol_boost);
        }
        if do_path {
            delta += path_bonus_for(&hit, &path_terms, opts.path_boost);
        }
        if do_boil && is_boilerplate_path(crate::eval::chunk_path(&hit.id)) {
            delta -= 0.12;
        }
        if delta != 0.0 {
            hit.score += delta;
            any_changed = true;
        }
        results.push(hit);
        if !do_second && results.len() >= next_check {
            threshold = compute_capped_kth_score(&results, opts.max_per_file, top_k);
            // Exponential backoff once a valid threshold exists so we compute
            // the capped k-th score at most 1-2 times per query instead of
            // rebuilding a HashMap every 16 hits.
            next_check = if threshold.is_some() {
                results.len().saturating_add(results.len().max(64))
            } else {
                results.len().saturating_add(top_k.max(32))
            };
        }
    }

    if do_second && results.len() > 1 {
        // Track (best_idx, best_score, second_best_score) per file without String
        // allocations so files with >= 2 strong chunks receive a damped
        // corroboration bonus before cap=1 selection.
        let bonuses: Vec<(usize, f32)> = {
            let mut per_file: std::collections::HashMap<&str, (usize, f32, f32)> =
                std::collections::HashMap::with_capacity(results.len());
            for (i, h) in results.iter().enumerate() {
                if !h.score.is_finite() {
                    continue;
                }
                let p = crate::eval::chunk_path(&h.id);
                if let Some(entry) = per_file.get_mut(p) {
                    if h.score > entry.1
                        || (h.score == entry.1 && h.id.as_str() < results[entry.0].id.as_str())
                    {
                        entry.2 = entry.1;
                        entry.1 = h.score;
                        entry.0 = i;
                    } else if h.score > entry.2 {
                        entry.2 = h.score;
                    }
                } else {
                    per_file.insert(p, (i, h.score, 0.0));
                }
            }
            per_file
                .into_values()
                .filter_map(|(best_idx, _, second)| {
                    (second > 0.0).then_some((best_idx, opts.second_chunk_boost * second))
                })
                .collect()
        };
        for (best_idx, bonus) in bonuses {
            results[best_idx].score += bonus;
            any_changed = true;
        }
    }

    if any_changed {
        results.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    }
    if opts.max_per_file > 0 {
        diversify_by_file(results, opts.max_per_file, top_k)
    } else {
        results.truncate(top_k);
        results
    }
}

pub struct RankedHit {
    pub id: String,
    pub title: String,
    pub score: f32,
    pub bm25: f32,
    pub semantic: f32,
}

pub struct RankedRun {
    pub results: Vec<RankedHit>,
    pub stats: crate::block_max_wand::SearchStats,
    pub bm25_ms: f64,
    pub embed_ms: f64,
    pub score_ms: f64,
    /// Candidate-generation work (segmented vector path only).
    pub vector_stats: Option<crate::hybrid::VectorSearchStats>,
    pub total_ms: f64,
}

pub fn require_semantic() -> anyhow::Result<()> {
    if cfg!(feature = "semantic") {
        Ok(())
    } else {
        anyhow::bail!(
            "this binary was built without CodeRankEmbed; rebuild with `cargo build --release --features semantic`"
        )
    }
}

pub fn run_ranked(
    index: &searcher::AnyIndex,
    query: &str,
    top_k: usize,
    opts: &SearchOpts,
) -> anyhow::Result<RankedRun> {
    require_semantic()?;
    #[cfg(feature = "semantic")]
    {
        let embedder = crate::embedder::Embedder::load()?;
        run_ranked_with(index, &embedder, query, top_k, opts)
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = (index, query, top_k, opts);
        unreachable!("require_semantic already returned")
    }
}

/// Query embed and BM25 do not depend on each other. Encode on this
/// thread (the GPU context stays where the model was warmed up) and run WAND on a
/// helper thread; IVF/fusion still wait for the vector.
#[cfg(feature = "semantic")]
fn embed_and_bm25<I: crate::indexer::SearchableIndex + ?Sized>(
    disk: &I,
    embedder: &dyn QueryEncoder,
    query: &str,
    bm25_query: &str,
    k: usize,
) -> anyhow::Result<(
    Vec<f32>,
    Vec<crate::block_max_wand::SearchHit>,
    crate::block_max_wand::SearchStats,
    f64,
    f64,
)> {
    if embedder.cheap_query(query) {
        // Cached vectors and static lookups have no inference to overlap.
        // Keep lexical work here instead of paying for a short-lived helper.
        let t_embed = Instant::now();
        let qvec = embedder.embed_query(query)?;
        let embed_ms = t_embed.elapsed().as_secs_f64() * 1000.0;
        let (hits, stats, bm25_ms) = searcher::search_hits(disk, bm25_query, k);
        return Ok((qvec, hits, stats, bm25_ms, embed_ms));
    }
    std::thread::scope(|s| {
        let bm25 = s.spawn(|| searcher::search_hits(disk, bm25_query, k));
        let t_embed = Instant::now();
        let qvec = embedder.embed_query(query)?;
        let embed_ms = t_embed.elapsed().as_secs_f64() * 1000.0;
        let (hits, stats, bm25_ms) = bm25
            .join()
            .map_err(|_| anyhow::anyhow!("BM25 helper thread panicked"))?;
        Ok((qvec, hits, stats, bm25_ms, embed_ms))
    })
}

#[cfg(feature = "semantic")]
pub fn run_ranked_with(
    index: &searcher::AnyIndex,
    embedder: &dyn QueryEncoder,
    query: &str,
    top_k: usize,
    opts: &SearchOpts,
) -> anyhow::Result<RankedRun> {
    run_ranked_scoped(index, embedder, query, top_k, opts, None)
}

/// As [`run_ranked_with`], restricted to a [`DocScope`] built by
/// [`searcher::AnyIndex::scope`] on this same index. The scope is applied
/// inside BM25 and the vector pool, so the fused top-k is exact within the
/// scope and score normalization sees in-scope candidates only.
#[cfg(feature = "semantic")]
pub fn run_ranked_scoped(
    index: &searcher::AnyIndex,
    embedder: &dyn QueryEncoder,
    query: &str,
    top_k: usize,
    opts: &SearchOpts,
    scope: Option<&DocScope>,
) -> anyhow::Result<RankedRun> {
    use crate::hybrid;
    use crate::indexer::SearchableIndex as _;
    if index.as_single().is_none() {
        return run_ranked_segmented(index, embedder, query, top_k, opts, scope);
    }
    let embeddings = index
        .embeddings()
        .context("no embeddings.bin — run `embed --index ... --input ...` first")?;
    embeddings.validate_live(|_| true)?;
    let disk = index
        .as_single()
        .context("hybrid/semantic modes currently support a single (non-segmented) index")?;
    let scoped = scope.map(|s| crate::scope::Scoped {
        inner: disk,
        allowed: s.segment_bits(0),
    });
    let accept = scope.map(|s| move |doc: u32| s.contains(0, doc));
    let accept_ref: Option<&dyn Fn(u32) -> bool> = accept.as_ref().map(|f| f as &dyn Fn(u32) -> bool);
    let bm25_index: &dyn crate::indexer::SearchableIndex = match &scoped {
        Some(view) => view,
        None => disk,
    };

    let total = Instant::now();
    if top_k == 0 {
        return Ok(RankedRun {
            results: Vec::new(),
            stats: crate::block_max_wand::SearchStats {
                num_docs_total: disk.num_docs(),
                ..Default::default()
            },
            bm25_ms: 0.0,
            embed_ms: 0.0,
            score_ms: 0.0,
            vector_stats: None,
            total_ms: total.elapsed().as_secs_f64() * 1000.0,
        });
    }
    let bm25_query_owned;
    let bm25_query = if opts.filter_bm25_fillers {
        bm25_query_owned = strip_bm25_fillers(query);
        bm25_query_owned.as_str()
    } else {
        query
    };
    let apply_boost = opts.symbol_boost.is_finite()
        && opts.symbol_boost > 0.0
        && has_symbol_boost_terms(query);
    let apply_path = opts.path_boost.is_finite()
        && opts.path_boost > 0.0
        && has_symbol_boost_terms(query);
    let post_process = opts.max_per_file > 0
        || apply_boost
        || apply_path
        || opts.demote_boilerplate
        || (opts.second_chunk_boost.is_finite() && opts.second_chunk_boost > 0.0);
    let fuse_k = if post_process { usize::MAX } else { top_k };

    let (hits, stats, bm25_ms, embed_ms, score_ms) = match opts.mode {
        RankMode::Bm25 => unreachable!(),
        RankMode::Hybrid => {
            let pool = opts.semantic_candidates.max(top_k);
            let (qvec, bm25_hits, stats, bm25_ms, embed_ms) =
                embed_and_bm25(bm25_index, embedder, query, bm25_query, pool)?;
            let t_score = Instant::now();
            let fused = hybrid::merge_retrieve_ivf_filtered(
                &bm25_hits,
                embeddings,
                &qvec,
                fusion_from(opts),
                fuse_k,
                pool,
                if opts.exact_vectors {
                    None
                } else {
                    index.ivf()
                },
                opts.nprobe,
                choose_pq(index, opts, top_k),
                accept_ref,
            );
            let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
            (fused, stats, bm25_ms, embed_ms, score_ms)
        }
        RankMode::Rerank => {
            let candidates = opts.semantic_candidates.max(top_k);
            let (qvec, bm25_hits, stats, bm25_ms, embed_ms) =
                embed_and_bm25(bm25_index, embedder, query, bm25_query, candidates)?;
            let t_score = Instant::now();
            let fused = hybrid::rerank(&bm25_hits, embeddings, &qvec, fusion_from(opts), fuse_k);
            let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
            (fused, stats, bm25_ms, embed_ms, score_ms)
        }
        RankMode::Semantic => {
            let t_embed = Instant::now();
            let qvec = embedder.embed_query(query)?;
            let embed_ms = t_embed.elapsed().as_secs_f64() * 1000.0;
            let t_score = Instant::now();
            let sem_k = if post_process {
                opts.semantic_candidates.max(top_k)
            } else {
                top_k
            };
            let fused = hybrid::semantic_pool_filtered(
                embeddings,
                &qvec,
                sem_k,
                if opts.exact_vectors {
                    None
                } else {
                    index.ivf()
                },
                opts.nprobe,
                choose_pq(index, opts, top_k),
                accept_ref,
            );
            let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
            (
                fused,
                crate::block_max_wand::SearchStats {
                    num_docs_total: disk.num_docs(),
                    ..Default::default()
                },
                0.0,
                embed_ms,
                score_ms,
            )
        }
    };
    let results = materialize_and_postprocess(
        hits,
        top_k,
        query,
        opts,
        apply_boost,
        apply_path,
        |h| h.score,
        |h| {
            let s = disk.doc_summary(h.doc_id);
            RankedHit {
                id: s.id,
                title: s.title,
                score: h.score,
                bm25: h.bm25,
                semantic: h.semantic,
            }
        },
    );
    Ok(RankedRun {
        results,
        stats,
        bm25_ms,
        embed_ms,
        score_ms,
        vector_stats: None,
        total_ms: total.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Ranked retrieval over a segmented index: BM25 across segments plus an
/// graph-routed semantic pool (exact scans for segments without graphs or on
/// explicit request), fused like the single-index path. No segmented IVF/PQ.
#[cfg(feature = "semantic")]
fn run_ranked_segmented(
    index: &searcher::AnyIndex,
    embedder: &dyn QueryEncoder,
    query: &str,
    top_k: usize,
    opts: &SearchOpts,
    scope: Option<&DocScope>,
) -> anyhow::Result<RankedRun> {
    use crate::hybrid;

    let seg = match index.kind() {
        searcher::IndexKind::Segmented(seg) => seg,
        searcher::IndexKind::Single(_) => unreachable!("caller checked"),
    };
    let stores = index
        .segment_stores()
        .context("segmented index has no embeddings; rebuild with --segmented (not --lexical)")?;

    for (si, store) in stores.stores.iter().enumerate() {
        if let Some(store) = store {
            store.validate_live(|id| seg.is_live(si, id))?;
        }
    }
    let total = Instant::now();
    if top_k == 0 {
        return Ok(RankedRun {
            results: Vec::new(),
            stats: crate::block_max_wand::SearchStats {
                num_docs_total: index.num_docs() as usize,
                ..Default::default()
            },
            bm25_ms: 0.0,
            embed_ms: 0.0,
            score_ms: 0.0,
            vector_stats: None,
            total_ms: total.elapsed().as_secs_f64() * 1000.0,
        });
    }
    let pool = opts.semantic_candidates.max(top_k);

    let bm25_query_owned;
    let bm25_query = if opts.filter_bm25_fillers {
        bm25_query_owned = strip_bm25_fillers(query);
        bm25_query_owned.as_str()
    } else {
        query
    };

    let lexical = || {
        let t = Instant::now();
        let (hits, stats) = if opts.mode == RankMode::Semantic {
            (Vec::new(), crate::block_max_wand::SearchStats::default())
        } else {
            seg.search_hits_raw_scoped(bm25_query, pool, scope)
        };
        (hits, stats, t.elapsed().as_secs_f64() * 1000.0)
    };
    let encode = || -> anyhow::Result<_> {
        let t = Instant::now();
        let qvec = embedder.embed_query(query)?;
        Ok((qvec, t.elapsed().as_secs_f64() * 1000.0))
    };
    // Only spawn a helper when there is inference to overlap: neither a cheap
    // lookup nor semantic-only retrieval benefits from creating a BM25 thread.
    let (qvec, bm25_hits, mut stats, embed_ms, bm25_ms) =
        if opts.mode == RankMode::Semantic || embedder.cheap_query(query) {
            let (qvec, embed_ms) = encode()?;
            let (hits, stats, bm25_ms) = lexical();
            (qvec, hits, stats, embed_ms, bm25_ms)
        } else {
            std::thread::scope(|scope| {
                let bm25 = scope.spawn(lexical);
                let (qvec, embed_ms) = encode()?;
                let (hits, stats, bm25_ms) = bm25
                    .join()
                    .map_err(|_| anyhow::anyhow!("BM25 helper thread panicked"))?;
                Ok::<_, anyhow::Error>((qvec, hits, stats, embed_ms, bm25_ms))
            })?
        };

    let t_score = Instant::now();
    let live = |si: usize, doc: u32| {
        seg.is_live(si, doc) && scope.is_none_or(|s| s.contains(si, doc))
    };
    let apply_boost = opts.symbol_boost.is_finite()
        && opts.symbol_boost > 0.0
        && has_symbol_boost_terms(query);
    let apply_path = opts.path_boost.is_finite()
        && opts.path_boost > 0.0
        && has_symbol_boost_terms(query);
    let post_process = opts.max_per_file > 0
        || apply_boost
        || apply_path
        || opts.demote_boilerplate
        || (opts.second_chunk_boost.is_finite() && opts.second_chunk_boost > 0.0);
    // Keep the full union (<= 2*pool) before boost/diversification so candidates
    // promoted by symbol_boost or file diversity are never prematurely dropped.
    let fuse_k = if post_process { usize::MAX } else { top_k };
    let mut vector_stats = None;
    let hits = match opts.mode {
        RankMode::Semantic => {
            let sem_k = if post_process { pool.max(top_k) } else { top_k };
            let (mut sem, work) = hybrid::segmented_semantic_pool_scoped(
                stores,
                &live,
                scope,
                &qvec,
                sem_k,
                opts.ann_ef,
                opts.exact_vectors,
            );
            vector_stats = Some(work);
            sem.truncate(sem_k);
            sem
        }
        RankMode::Rerank => {
            // Cosine only on the BM25 candidates.
            hybrid::segmented_fuse(
                &bm25_hits,
                Vec::new(),
                stores,
                &qvec,
                fusion_from(opts),
                fuse_k,
            )
        }
        _ => {
            let (sem, work) = hybrid::segmented_semantic_pool_scoped(
                stores,
                &live,
                scope,
                &qvec,
                pool,
                opts.ann_ef,
                opts.exact_vectors,
            );
            vector_stats = Some(work);
            hybrid::segmented_fuse(&bm25_hits, sem, stores, &qvec, fusion_from(opts), fuse_k)
        }
    };
    let results = materialize_and_postprocess(
        hits,
        top_k,
        query,
        opts,
        apply_boost,
        apply_path,
        |h| h.score,
        |h| {
            let summary = seg.doc_summary_in(h.segment, h.doc_id);
            RankedHit {
                id: summary.id,
                title: summary.title,
                score: h.score,
                bm25: h.bm25,
                semantic: h.semantic,
            }
        },
    );
    let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
    stats.num_docs_total = index.num_docs() as usize;
    Ok(RankedRun {
        results,
        stats,
        bm25_ms,
        embed_ms,
        score_ms,
        vector_stats,
        total_ms: total.elapsed().as_secs_f64() * 1000.0,
    })
}

/// The retrieval knobs shared by every searching subcommand; flattened
/// into each with `#[command(flatten)]` so adding a knob is one edit.
#[derive(clap::Args, Clone, Copy)]
pub struct FusionArgs {
    /// HNSW search width for segmented vector retrieval (at least the requested
    /// candidate pool). Larger values trade latency for recall.
    #[arg(long, default_value_t = crate::hnsw::DEFAULT_EF)]
    pub ann_ef: usize,
    /// Exhaustive FP16 vector scoring: bypass HNSW and IVF candidate routing.
    #[arg(long)]
    pub exact_vectors: bool,
    /// Pool size: BM25 hits kept as helper, and encoder neighbors kept,
    /// before fusion (`hybrid` / `rerank`).
    #[arg(long, default_value_t = 200)]
    pub semantic_candidates: usize,
    /// Score fusion: min-max weighted mix, or reciprocal rank fusion.
    #[arg(long, value_enum, default_value_t = FusionArg::Weighted)]
    pub fusion: FusionArg,
    /// BM25 weight for `--fusion weighted` (semantic weight is 1-alpha).
    #[arg(long, default_value_t = 0.25)]
    pub alpha: f32,
    /// RRF constant k (Cormack et al.).
    #[arg(long, default_value_t = 60.0)]
    pub rrf_k: f32,
    /// Max chunks kept per unique file in pass 1 before backfilling to `top_k`
    /// (`0` disables per-file diversity capping).
    #[arg(long, default_value_t = 1)]
    pub max_per_file: usize,
    /// Zero-cost exact AST symbol / file-stem boost (`0.0` disables).
    #[arg(long, default_value_t = 0.06)]
    pub symbol_boost: f32,
    /// Multi-chunk file corroboration weight when `max_per_file == 1` (`0.0` disables).
    #[arg(long, default_value_t = 0.05)]
    pub second_chunk_boost: f32,
    /// Disable demotion of unrequested changelog/license/template boilerplate files.
    #[arg(long)]
    pub no_demote_boilerplate: bool,
    /// IVF lists to probe (0 = auto). Encoder retrieval uses the same
    /// inverted-file cluster postings as stored in `ivf.bin`.
    #[arg(long, default_value_t = 0)]
    pub nprobe: usize,
    /// Kept for compatibility: PQ scoring is never auto-selected (measured
    /// recall collapse — see `choose_pq`), so search behaves the same with
    /// or without this flag. `PqMode::Force` remains for benchmarks.
    #[arg(long)]
    pub no_pq: bool,
}

impl Default for SearchOpts {
    /// Production defaults validated across OSS Python issues (129 snapshots, HNSW), real
    /// multi-language usage (dev + holdout + scoped path_glob), BEIR SciFact,
    /// and BEIR NFCorpus:
    /// weighted fusion (alpha 0.25), two-pass per-file diversity cap (1/file
    /// with backfill), exact AST symbol/file-stem boost (0.06), multi-chunk
    /// file corroboration (0.05), and unrequested boilerplate demotion.
    fn default() -> Self {
        Self {
            mode: RankMode::Hybrid,
            semantic_candidates: 200,
            fusion: FusionArg::Weighted,
            alpha: 0.25,
            bm25_k: 10.0,
            rrf_k: 60.0,
            nprobe: 0,
            pq: PqMode::Auto,
            ann_ef: crate::hnsw::DEFAULT_EF,
            exact_vectors: false,
            filter_bm25_fillers: false,
            max_per_file: 1,
            symbol_boost: 0.06,
            path_boost: 0.0,
            demote_boilerplate: true,
            second_chunk_boost: 0.05,
        }
    }
}

impl FusionArgs {
    pub fn to_opts(&self, mode: RankMode) -> SearchOpts {
        SearchOpts {
            mode,
            semantic_candidates: self.semantic_candidates,
            fusion: self.fusion,
            alpha: self.alpha,
            bm25_k: 10.0,
            rrf_k: self.rrf_k,
            nprobe: self.nprobe,
            pq: if self.no_pq {
                PqMode::Off
            } else {
                PqMode::Auto
            },
            ann_ef: self.ann_ef,
            exact_vectors: self.exact_vectors,
            filter_bm25_fillers: false,
            max_per_file: self.max_per_file,
            symbol_boost: self.symbol_boost,
            path_boost: 0.0,
            demote_boilerplate: !self.no_demote_boilerplate,
            second_chunk_boost: self.second_chunk_boost,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filler_list_is_strictly_sorted() {
        assert!(BM25_AGENT_FILLERS.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn strip_bm25_fillers_removes_noise_and_keeps_code_tokens() {
        assert_eq!(
            strip_bm25_fillers("where does hips handle segmented HNSW fusion logic"),
            "hips segmented HNSW fusion"
        );
        // Preserves camelCase/snake_case even if a component looks generic.
        assert_eq!(
            strip_bm25_fillers("how find_files handles getCode"),
            "find_files getCode"
        );
        // Falls back when all tokens are fillers.
        assert_eq!(strip_bm25_fillers("how does code work"), "how does code work");
    }

    #[test]
    fn diversify_by_file_caps_and_backfills() {
        let mk = |id: &str, s: f32| RankedHit {
            id: id.into(),
            title: id.into(),
            score: s,
            bm25: 0.0,
            semantic: s,
        };
        let hits = vec![
            mk("a.rs:1-20", 0.9),
            mk("a.rs:21-40", 0.85),
            mk("a.rs:41-60", 0.80),
            mk("b.rs:1-20", 0.75),
        ];
        // With cap=1 and top_k=3: pass 1 picks a.rs:1-20, b.rs:1-20; pass 2 backfills a.rs:21-40.
        let out = diversify_by_file(hits, 1, 3);
        let ids: Vec<&str> = out.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(ids, vec!["a.rs:1-20", "b.rs:1-20", "a.rs:21-40"]);
    }

    #[test]
    fn symbol_boost_promotes_exact_ast_definition() {
        let mut hits = vec![
            RankedHit {
                id: "tests/test_live.py:1-20".into(),
                title: "tests/test_live.py::test_live".into(),
                score: 0.62,
                bm25: 1.0,
                semantic: 0.6,
            },
            RankedHit {
                id: "rich/live.py:10-80".into(),
                title: "rich/live.py::Live".into(),
                score: 0.59,
                bm25: 0.8,
                semantic: 0.58,
            },
        ];
        apply_symbol_boost("Live", &mut hits, 0.08);
        assert_eq!(hits[0].id, "rich/live.py:10-80");
    }

    #[test]
    fn path_boost_promotes_matching_directory_and_filename_tokens() {
        let mut hits = vec![
            RankedHit {
                id: "src/misc/util.ts:1-20".into(),
                title: "src/misc/util.ts".into(),
                score: 0.62,
                bm25: 1.0,
                semantic: 0.6,
            },
            RankedHit {
                id: "server/src/permissions/routes/me.ts:1-40".into(),
                title: "server/src/permissions/routes/me.ts".into(),
                score: 0.60,
                bm25: 0.9,
                semantic: 0.59,
            },
        ];
        apply_path_boost("permissions routes handler", &mut hits, 0.06);
        assert_eq!(hits[0].id, "server/src/permissions/routes/me.ts:1-40");
    }

    #[test]
    fn boilerplate_demotion_skips_when_query_mentions_changelog() {
        let mk = || {
            vec![
                RankedHit {
                    id: "CHANGELOG.md:10-30".into(),
                    title: "CHANGELOG.md".into(),
                    score: 0.60,
                    bm25: 1.0,
                    semantic: 0.58,
                },
                RankedHit {
                    id: "rich/table.py:1-50".into(),
                    title: "rich/table.py::Table".into(),
                    score: 0.55,
                    bm25: 0.9,
                    semantic: 0.54,
                },
            ]
        };
        let mut h1 = mk();
        apply_boilerplate_demotion("fix table rendering order", &mut h1);
        assert_eq!(h1[0].id, "rich/table.py:1-50");

        let mut h2 = mk();
        apply_boilerplate_demotion("recent changelog entries for table", &mut h2);
        assert_eq!(h2[0].id, "CHANGELOG.md:10-30");
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn materialize_early_stop_matches_bruteforce_and_skips_tail() {
        // Build 120 descending-score candidates spanning multiple files, with
        // boilerplate at the top and a matching symbol deeper in the list.
        let mut raw: Vec<(f32, String, String)> = Vec::new();
        for i in 0..120usize {
            let score = 0.95 - (i as f32) * 0.006;
            let (id, title) = if i < 4 {
                (format!("CHANGELOG.md:{}-{}", i * 10 + 1, i * 10 + 10), "CHANGELOG.md".into())
            } else if i == 11 {
                ("src/router.rs:10-40".into(), "src/router.rs::Router".into())
            } else {
                let f = format!("src/mod_{}.rs", i / 2);
                (format!("{f}:{}-{}", (i % 2) * 20 + 1, (i % 2) * 20 + 19), format!("{f}::fn_{i}"))
            };
            raw.push((score, id, title));
        }
        let query = "Router dispatch";
        let opts = SearchOpts {
            max_per_file: 1,
            symbol_boost: 0.06,
            path_boost: 0.04,
            demote_boilerplate: true,
            second_chunk_boost: 0.0,
            ..SearchOpts::default()
        };
        let top_k = 5;

        // Brute-force reference over all 120 candidates.
        let mut brute: Vec<RankedHit> = raw
            .iter()
            .map(|(s, id, title)| RankedHit {
                id: id.clone(),
                title: title.clone(),
                score: *s,
                bm25: 0.5,
                semantic: *s,
            })
            .collect();
        apply_symbol_boost(query, &mut brute, opts.symbol_boost);
        apply_path_boost(query, &mut brute, opts.path_boost);
        apply_boilerplate_demotion(query, &mut brute);
        let brute = diversify_by_file(brute, opts.max_per_file, top_k);

        let mut materialized = 0usize;
        let fast = materialize_and_postprocess(
            raw,
            top_k,
            query,
            &opts,
            true,
            true,
            |r| r.0,
            |(s, id, title)| {
                materialized += 1;
                RankedHit {
                    id,
                    title,
                    score: s,
                    bm25: 0.5,
                    semantic: s,
                }
            },
        );

        let brute_ids: Vec<&str> = brute.iter().map(|h| h.id.as_str()).collect();
        let fast_ids: Vec<&str> = fast.iter().map(|h| h.id.as_str()).collect();
        assert_eq!(fast_ids, brute_ids);
        for (a, b) in fast.iter().zip(brute.iter()) {
            assert!((a.score - b.score).abs() < 1e-6);
        }
        assert!(
            materialized < 60,
            "expected early stop well below 120, got {materialized}"
        );
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn second_chunk_boost_corroborates_multi_chunk_files_and_skips_demoted_boilerplate() {
        let raw = vec![
            (0.80f32, "CHANGELOG.md:1-10".to_string(), "CHANGELOG.md".to_string()),
            (0.79f32, "CHANGELOG.md:11-20".to_string(), "CHANGELOG.md".to_string()),
            (0.72f32, "src/single.rs:1-20".to_string(), "src/single.rs::one".to_string()),
            (0.70f32, "src/multi.rs:1-20".to_string(), "src/multi.rs::first".to_string()),
            (0.68f32, "src/multi.rs:21-40".to_string(), "src/multi.rs::second".to_string()),
        ];
        let opts = SearchOpts::default();
        let out = materialize_and_postprocess(
            raw,
            3,
            "render layout",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit {
                id,
                title,
                score: s,
                bm25: 0.5,
                semantic: s,
            },
        );
        // src/multi.rs gets 0.70 + 0.05 * 0.68 = 0.734 > 0.72 (src/single.rs),
        // while CHANGELOG.md is demoted by -0.12 before corroboration.
        assert_eq!(out[0].id, "src/multi.rs:1-20");
        assert_eq!(out[1].id, "src/single.rs:1-20");
        assert!((out[0].score - (0.70 + 0.05 * 0.68)).abs() < 1e-6);

        // Tied chunks from the same file must pick the lexicographically smaller id
        // regardless of input layout order.
        let tied = vec![
            (0.70f32, "src/tie.rs:50-60".to_string(), "src/tie.rs::b".to_string()),
            (0.70f32, "src/tie.rs:10-20".to_string(), "src/tie.rs::a".to_string()),
        ];
        let out_tied = materialize_and_postprocess(
            tied,
            1,
            "render layout",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit {
                id,
                title,
                score: s,
                bm25: 0.5,
                semantic: s,
            },
        );
        assert_eq!(out_tied[0].id, "src/tie.rs:10-20");
    }
}
