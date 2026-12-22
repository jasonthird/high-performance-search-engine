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
    WeightedRrf,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum RankMode {
    Bm25,
    /// Encoder retrieves over all vectors; BM25 is a helper on the same doc_ids.
    Hybrid,
    /// Hybrid candidates reranked by the bundled LambdaMART model (top 50).
    #[value(name = "lambdamart")]
    LambdaMart,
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
    /// Demote non-English localized documentation mirrors (`docs/<lang>/`,
    /// `README.<lang>.md`, etc.) on ASCII queries that do not ask for i18n/translations.
    pub demote_localized_docs: bool,
    /// Strip GitHub issue/PR template boilerplate (`<!-- ... -->`, markdown
    /// checklists, screenshot asset URLs) from long queries (>= 180 chars)
    /// before BM25 and query encoding.
    pub clean_query_boilerplate: bool,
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
        FusionArg::WeightedRrf => crate::hybrid::Fusion::weighted_rrf(opts.rrf_k, opts.alpha),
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

fn has_symbol_boost_terms(query: &str) -> bool {
    !extract_symbol_terms(query).is_empty()
}

fn has_path_boost_terms(query: &str) -> bool {
    !extract_path_terms(query).is_empty()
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
        // Query terms keep `_` (`block_max_wand`), so compare against path
        // segments both whole (`block_max_wand`) and split on `_` (`wand`).
        let found = path
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .flat_map(|seg| std::iter::once(seg).chain(seg.split('_')))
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

#[inline]
fn contains_ascii_bounded(hay_low: &str, needle_low: &str) -> bool {
    if needle_low.is_empty() || !needle_low.is_ascii() || hay_low.len() < needle_low.len() {
        return false;
    }
    let bytes = hay_low.as_bytes();
    let mut start = 0usize;
    while let Some(rel) = hay_low[start..].find(needle_low) {
        let pos = start + rel;
        let end = pos + needle_low.len();
        let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        // `needle_low` is pure ASCII, so `pos + 1` is on a char boundary.
        start = pos + 1;
    }
    false
}

fn query_wants_meta(query: &str) -> bool {
    let q_low = query.to_ascii_lowercase();
    if q_low.contains("release note") || q_low.contains("code of conduct") {
        return true;
    }
    if contains_ascii_bounded(&q_low, "issue_template")
        || contains_ascii_bounded(&q_low, "pull_request_template")
    {
        return true;
    }
    q_low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "changelog" | "contributing" | "license" | "licenses" | "history"
            )
        })
}

#[inline]
fn starts_with_ignore_ascii_case(hay: &str, prefix: &str) -> bool {
    hay.len() >= prefix.len()
        && hay
            .as_bytes()
            .get(..prefix.len())
            .is_some_and(|b| b.eq_ignore_ascii_case(prefix.as_bytes()))
}

/// Token-bounded i18n/localization intent words and non-English language names.
/// Strictly sorted for binary search.
const I18N_INTENT_TOKENS: &[&str] = &[
    "afrikaans",
    "albanian",
    "amharic",
    "arabic",
    "armenian",
    "azerbaijani",
    "basque",
    "bengali",
    "bosnian",
    "bulgarian",
    "cantonese",
    "catalan",
    "chinese",
    "croatian",
    "czech",
    "danish",
    "dutch",
    "esperanto",
    "estonian",
    "farsi",
    "finnish",
    "french",
    "galician",
    "georgian",
    "german",
    "greek",
    "gujarati",
    "hebrew",
    "hindi",
    "hungarian",
    "i18n",
    "icelandic",
    "indonesian",
    "italian",
    "japanese",
    "kannada",
    "kazakh",
    "khmer",
    "korean",
    "l10n",
    "latvian",
    "lithuanian",
    "locale",
    "locales",
    "localisation",
    "localise",
    "localised",
    "localising",
    "localization",
    "localizations",
    "localize",
    "localized",
    "localizing",
    "macedonian",
    "malay",
    "malayalam",
    "mandarin",
    "marathi",
    "mongolian",
    "multilingual",
    "nepali",
    "norwegian",
    "persian",
    "polish",
    "portuguese",
    "punjabi",
    "romanian",
    "russian",
    "serbian",
    "sinhala",
    "slovak",
    "slovenian",
    "spanish",
    "swahili",
    "swedish",
    "tagalog",
    "tamil",
    "telugu",
    "thai",
    "translate",
    "translated",
    "translating",
    "translation",
    "translations",
    "translator",
    "turkish",
    "ukrainian",
    "urdu",
    "uzbek",
    "vietnamese",
    "welsh",
    "yiddish",
    "zulu",
];

fn query_wants_i18n(q_low: &str) -> bool {
    q_low
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| !tok.is_empty() && I18N_INTENT_TOKENS.binary_search(&tok).is_ok())
}

/// Common non-English BCP-47 primary language codes (ISO-639-1) used for
/// translated doc trees, excluding codes that collide with common English or
/// technical directory names (e.g. `io`, `os`, `be`, `or`, `as`, `to`, `is`,
/// `so`, `my`, `co`, `ml`, `ms`, `ha`, `sw`, `lb`). Strictly sorted for
/// binary search.
const NON_ENGLISH_LANG_CODES: &[&str] = &[
    "af", "am", "ar", "az", "bg", "bn", "bs", "ca", "cs", "cy", "da", "de", "el", "eo", "es",
    "et", "eu", "fa", "fi", "fo", "fr", "ga", "gd", "gl", "gu", "he", "hi", "hr", "hu",
    "hy", "id", "it", "ja", "jv", "ka", "kk", "km", "kn", "ko", "ku", "ky", "lo", "lt",
    "lv", "mk", "mn", "mr", "mt", "nb", "ne", "nl", "nn", "no", "pa", "pl", "ps",
    "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr", "sv", "ta", "te", "tg", "th", "tk",
    "tl", "tr", "ug", "uk", "ur", "uz", "vi", "yi", "yo", "zh", "zu",
];

#[inline]
fn is_non_english_lang_tag(tag: &str) -> bool {
    if tag.len() < 2 || tag.len() > 15 || !tag.is_ascii() {
        return false;
    }
    let mut parts = tag.split(['-', '_']);
    let primary = match parts.next() {
        Some(p) if p.len() == 2 && p.bytes().all(|b| b.is_ascii_alphabetic()) => p,
        _ => return false,
    };
    // Only BCP-47-shaped subtags: a 4-letter script (`Hans`), a 2-letter
    // region (`BR`) or a 3-digit region (`419`). Anything else is an
    // English compound (`es-modules`, `ms-graph`), not a locale.
    // In order: an optional script, then an optional region.
    let mut seen_script = false;
    let mut seen_region = false;
    for sub in parts {
        let is_script = sub.len() == 4 && sub.bytes().all(|b| b.is_ascii_alphabetic());
        let is_region = (sub.len() == 2 && sub.bytes().all(|b| b.is_ascii_alphabetic()))
            || (sub.len() == 3 && sub.bytes().all(|b| b.is_ascii_digit()));
        if is_script && !seen_script && !seen_region {
            seen_script = true;
        } else if is_region && !seen_region {
            seen_region = true;
        } else {
            return false;
        }
    }
    let low = [
        primary.as_bytes()[0].to_ascii_lowercase(),
        primary.as_bytes()[1].to_ascii_lowercase(),
    ];
    let key = std::str::from_utf8(&low).unwrap_or("");
    NON_ENGLISH_LANG_CODES.binary_search(&key).is_ok()
}

/// Specific localized target cues for a path: the directory prefix + relative
/// path from the doc dir (`docs/ja` and `docs/ja/guide.md`) and/or a localized
/// filename (`README.fr.md`). Both may be present simultaneously (e.g.
/// `docs/ja/README.fr.md`).
pub(crate) struct LocalizedMatch<'a> {
    /// `(dir_prefix, path_from_dir)`, e.g. `("docs/ja", "docs/ja/guide.md")`.
    dir: Option<(&'a str, &'a str)>,
    /// Localized filename itself when `fname` carries a non-English lang tag.
    file: Option<&'a str>,
}

#[inline]
fn localized_doc_match(path: &str) -> Option<LocalizedMatch<'_>> {
    let mut dir = None;
    let mut prev_doc_start: Option<usize> = None;
    let mut offset = 0usize;
    for seg in path.split('/') {
        let seg_start = offset;
        let seg_end = seg_start + seg.len();
        offset = seg_end + 1;
        if let Some(dir_start) = prev_doc_start {
            if is_non_english_lang_tag(seg) {
                dir = Some((&path[dir_start..seg_end], &path[dir_start..]));
                break;
            }
        }
        prev_doc_start = if seg.eq_ignore_ascii_case("docs")
            || seg.eq_ignore_ascii_case("doc")
            || seg.eq_ignore_ascii_case("i18n")
            || seg.eq_ignore_ascii_case("locale")
            || seg.eq_ignore_ascii_case("locales")
        {
            Some(seg_start)
        } else {
            None
        };
    }
    let mut file = None;
    let fname = path.rsplit('/').next().unwrap_or(path);
    if let Some((stem_and_lang, ext)) = fname.rsplit_once('.') {
        if ext.eq_ignore_ascii_case("md")
            || ext.eq_ignore_ascii_case("rst")
            || ext.eq_ignore_ascii_case("txt")
            || ext.eq_ignore_ascii_case("adoc")
        {
            if let Some((stem, lang)) = stem_and_lang.rsplit_once('.') {
                let is_doc_stem = stem.eq_ignore_ascii_case("readme")
                    || stem.eq_ignore_ascii_case("contributing")
                    || stem.eq_ignore_ascii_case("changelog")
                    || stem.eq_ignore_ascii_case("faq")
                    || stem.eq_ignore_ascii_case("license")
                    || stem.eq_ignore_ascii_case("code_of_conduct");
                if is_doc_stem && is_non_english_lang_tag(lang) {
                    file = Some(fname);
                }
            }
        }
    }
    if dir.is_some() || file.is_some() {
        Some(LocalizedMatch { dir, file })
    } else {
        None
    }
}

/// True for translated documentation mirrors (`docs/<lang>/...`, `i18n/<lang>/...`,
/// `README.<lang>.md`) where `<lang>` is a non-English language code.
#[cfg(test)]
#[inline]
pub(crate) fn is_localized_doc_path(path: &str) -> bool {
    localized_doc_match(path).is_some()
}

/// True for characters that may precede a path/filename token in prose/markdown.
#[inline]
fn is_path_left_delim(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '(' | '[' | '{' | '<' | ',' | ';' | ':' | '\'' | '"' | '`' | '/'
        )
}

/// True for characters that may follow a path/filename token in prose/markdown
/// (excludes opening brackets `(`, `[`, `{`, `<` so paths like `docs/ja/[guide].md`
/// are not misread as standalone `docs/ja/` directory references).
#[inline]
fn is_path_right_delim(c: char) -> bool {
    c.is_whitespace()
        || matches!(c, ')' | ']' | '}' | '>' | ',' | ';' | ':' | '\'' | '"' | '`')
}

/// True when `rest` begins at a valid end-of-path boundary (EOF, right
/// delimiter, or sentence-ending punctuation like `.` / `!` / `?` followed by
/// EOF/right delimiter — never `.bak`, `-foo`, `[slug]`, or non-ASCII filename chars).
#[inline]
fn at_path_end_boundary(rest: &str) -> bool {
    let mut chars = rest.chars();
    match chars.next() {
        None => true,
        Some(c) if is_path_right_delim(c) => true,
        Some('.' | '!' | '?') => chars.next().is_none_or(is_path_right_delim),
        _ => false,
    }
}

/// True when `q_low` contains exact ASCII path/filename `needle_low` bounded
/// on the left by start/[`is_path_left_delim`] and on the right by
/// [`at_path_end_boundary`].
#[inline]
fn contains_exact_path(q_low: &str, needle_low: &str) -> bool {
    if needle_low.is_empty() || !needle_low.is_ascii() || q_low.len() < needle_low.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = q_low[start..].find(needle_low) {
        let pos = start + rel;
        let end = pos + needle_low.len();
        let left_ok = q_low[..pos]
            .chars()
            .next_back()
            .is_none_or(is_path_left_delim);
        if left_ok && at_path_end_boundary(&q_low[end..]) {
            return true;
        }
        start = pos + 1;
    }
    false
}

/// True if `q_low` explicitly references the directory `dir_low` itself
/// (e.g. `"docs/ja"` or `"docs/ja/"`), NOT a specific file underneath it
/// (such as `"docs/ja/guide.md"`, `"docs/ja/-guide.md"`, `"docs/ja/[guide].md"`,
/// or `"docs/ja/概要.md"`).
#[inline]
fn contains_standalone_dir_ref(q_low: &str, dir_low: &str) -> bool {
    if dir_low.is_empty() || !dir_low.is_ascii() || q_low.len() < dir_low.len() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = q_low[start..].find(dir_low) {
        let pos = start + rel;
        let end = pos + dir_low.len();
        let left_ok = q_low[..pos]
            .chars()
            .next_back()
            .is_none_or(is_path_left_delim);
        if left_ok {
            let after = &q_low[end..];
            let right_ok = if let Some(after_slash) = after.strip_prefix('/') {
                at_path_end_boundary(after_slash)
            } else {
                at_path_end_boundary(after)
            };
            if right_ok {
                return true;
            }
        }
        start = pos + 1;
    }
    false
}

/// True when the lowercased query explicitly cites this hit's localized
/// filename (e.g. `README.fr.md`, including inside `docs/ja/README.fr.md`),
/// its specific localized path (`docs/ja/guide.md`), or the localized directory
/// itself (`docs/ja` / `docs/ja/`) without naming a different sibling file.
#[inline]
fn query_mentions_localized_target(q_low: &str, m: &LocalizedMatch<'_>) -> bool {
    if let Some(fname) = m.file {
        if fname.is_ascii() && contains_exact_path(q_low, &fname.to_ascii_lowercase()) {
            return true;
        }
    }
    if let Some((dir_prefix, path_from_dir)) = m.dir {
        if path_from_dir.is_ascii()
            && contains_exact_path(q_low, &path_from_dir.to_ascii_lowercase())
        {
            return true;
        }
        if dir_prefix.is_ascii()
            && contains_standalone_dir_ref(q_low, &dir_prefix.to_ascii_lowercase())
        {
            return true;
        }
    }
    false
}

#[inline]
fn fence_opener(trimmed: &str) -> Option<(u8, usize)> {
    let bytes = trimmed.as_bytes();
    let ch = *bytes.first()?;
    if ch != b'`' && ch != b'~' {
        return None;
    }
    let count = bytes.iter().take_while(|&&b| b == ch).count();
    if count < 3 {
        return None;
    }
    // CommonMark: backtick fence info strings cannot contain backticks
    // (avoids mistaking single-line inline code ```` ```foo``` ```` for a fence).
    if ch == b'`' && bytes[count..].contains(&b'`') {
        return None;
    }
    Some((ch, count))
}

#[inline]
fn is_fence_closer(trimmed: &str, ch: u8, min_count: usize) -> bool {
    let bytes = trimmed.as_bytes();
    bytes.len() >= min_count && bytes.iter().all(|&b| b == ch)
}

/// Find the end byte offset (inclusive of closing backticks) of an inline code
/// span opened at `s[0..ticks]`. Searches within the current paragraph (stopping
/// at a blank line `\n\n` or `\r\n\r\n`) so multiline inline code spans are
/// preserved while an unmatched stray backtick never swallows the rest of the text.
#[inline]
fn find_inline_code_end(s: &str, ticks: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = ticks;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let next = i + 1;
            if bytes.get(next) == Some(&b'\n')
                || (bytes.get(next) == Some(&b'\r') && bytes.get(next + 1) == Some(&b'\n'))
            {
                return None;
            }
            i += 1;
        } else if bytes[i] == b'`' {
            let start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            if i - start == ticks {
                return Some(i);
            }
        } else {
            i += 1;
        }
    }
    None
}

#[inline]
fn is_unambiguous_checklist_heading(h_low: &str) -> bool {
    matches!(
        h_low,
        "type of changes"
            | "type of change"
            | "first check"
            | "pr checklist"
            | "pre-flight checklist"
    )
}

#[inline]
fn is_generic_checklist_heading(h_low: &str) -> bool {
    matches!(h_low, "checklist" | "checks" | "prerequisites")
}

#[inline]
fn is_content_template_heading(h_low: &str) -> bool {
    matches!(
        h_low,
        "description"
            | "describe the bug"
            | "to reproduce"
            | "steps to reproduce"
            | "expected behavior"
            | "additional context"
            | "screenshots"
            | "environment"
            | "operating system"
            | "operating system details"
            | "python version"
    )
}

#[inline]
fn is_checkbox_line(trimmed: &str) -> bool {
    trimmed.starts_with("- [ ]")
        || trimmed.starts_with("* [ ]")
        || trimmed.starts_with("- [x]")
        || trimmed.starts_with("- [X]")
        || trimmed.starts_with("* [x]")
        || trimmed.starts_with("* [X]")
}

/// True ONLY for GitHub screenshot upload asset URLs, never repository source
/// links like `https://github.com/org/repo/blob/main/assets/foo.png`:
/// - `https://user-images.githubusercontent.com/...`
/// - `https://github.com/user-attachments/assets/<id>`
/// - `https://github.com/<owner>/<repo>/assets/<numeric-id>/<id>`
#[inline]
fn is_github_screenshot_url(tok: &str) -> bool {
    let t = tok.trim_matches(|c| matches!(c, '(' | ')' | '<' | '>' | ',' | '.'));
    if t.starts_with("https://user-images.githubusercontent.com/") {
        return true;
    }
    if let Some(rest) = t.strip_prefix("https://github.com/") {
        let rest = rest.split(['?', '#']).next().unwrap_or(rest);
        let mut parts = rest.split('/');
        let p0 = parts.next().unwrap_or("");
        let p1 = parts.next().unwrap_or("");
        if p0 == "user-attachments" && p1 == "assets" {
            return parts.next().is_some_and(|id| !id.is_empty()) && parts.next().is_none();
        }
        let p2 = parts.next().unwrap_or("");
        let p3 = parts.next().unwrap_or("");
        let p4 = parts.next().unwrap_or("");
        if !p0.is_empty()
            && !p1.is_empty()
            && p2 == "assets"
            && !p3.is_empty()
            && p3.bytes().all(|b| b.is_ascii_digit())
            && !p4.is_empty()
            && parts.next().is_none()
        {
            return true;
        }
    }
    false
}

/// Strip unambiguous GitHub issue/PR template boilerplate from long queries
/// (`>= 180` bytes): HTML comments, template-section markdown checklists,
/// bare template headings, and screenshot image tags / GitHub asset URLs.
/// Preserves fenced code blocks, inline code spans, user reproduction
/// checklists, and untouched queries verbatim (`Cow::Borrowed`).
pub fn strip_query_boilerplate(query: &str) -> std::borrow::Cow<'_, str> {
    if query.len() < 180 {
        return std::borrow::Cow::Borrowed(query);
    }

    // Pass 1: strip `<!-- ... -->` HTML comments outside fenced code blocks
    // and inline backtick spans (including multiline backtick spans within a
    // paragraph), preserving exact newlines and untouched text.
    let mut no_comments = String::with_capacity(query.len());
    let mut comments_modified = false;
    let mut in_fence: Option<(u8, usize)> = None;
    let mut in_comment = false;
    let mut pending_comment = String::new();
    let mut at_line_start = true;
    let mut cur = query;

    while !cur.is_empty() {
        if in_comment {
            if let Some(end) = cur.find("-->") {
                pending_comment.clear();
                in_comment = false;
                comments_modified = true;
                let after = &cur[end + 3..];
                if !no_comments.is_empty()
                    && !no_comments.ends_with(|c: char| c.is_whitespace())
                    && !after.is_empty()
                    && !after.starts_with(|c: char| c.is_whitespace())
                {
                    no_comments.push(' ');
                }
                at_line_start = no_comments.ends_with('\n');
                cur = after;
            } else {
                pending_comment.push_str(cur);
                cur = "";
            }
            continue;
        }
        if at_line_start {
            let line_end = cur.find('\n').map_or(cur.len(), |i| i + 1);
            let line = &cur[..line_end];
            let trimmed = line.trim();
            if let Some((ch, min_count)) = in_fence {
                no_comments.push_str(line);
                if is_fence_closer(trimmed, ch, min_count) {
                    in_fence = None;
                }
                cur = &cur[line_end..];
                at_line_start = true;
                continue;
            }
            if let Some(opener) = fence_opener(trimmed) {
                in_fence = Some(opener);
                no_comments.push_str(line);
                cur = &cur[line_end..];
                at_line_start = true;
                continue;
            }
        }

        // Scan forward to the next newline, inline backtick, or `<!--`.
        let bytes = cur.as_bytes();
        let mut i = 0usize;
        let mut hit = None;
        while i < bytes.len() {
            match bytes[i] {
                b'\n' => {
                    hit = Some((i, 0u8));
                    break;
                }
                b'`' => {
                    hit = Some((i, 1u8));
                    break;
                }
                b'<' if cur[i..].starts_with("<!--") => {
                    hit = Some((i, 2u8));
                    break;
                }
                _ => i += 1,
            }
        }
        let Some((pos, kind)) = hit else {
            no_comments.push_str(cur);
            break;
        };
        no_comments.push_str(&cur[..pos]);
        cur = &cur[pos..];
        match kind {
            0 => {
                no_comments.push('\n');
                cur = &cur[1..];
                at_line_start = true;
            }
            1 => {
                let ticks = cur.bytes().take_while(|&b| b == b'`').count();
                if let Some(end) = find_inline_code_end(cur, ticks) {
                    no_comments.push_str(&cur[..end]);
                    cur = &cur[end..];
                    at_line_start = no_comments.ends_with('\n');
                } else {
                    no_comments.push_str(&cur[..ticks]);
                    cur = &cur[ticks..];
                    at_line_start = false;
                }
            }
            2 => {
                pending_comment.push_str("<!--");
                in_comment = true;
                cur = &cur[4..];
                at_line_start = false;
            }
            _ => unreachable!(),
        }
    }
    if in_comment {
        // Unclosed comment: keep remaining text intact.
        no_comments.push_str(&pending_comment);
    }

    // Check whether the query contains unambiguous GitHub template scaffolding
    // (HTML comments, explicit PR/issue checklist headings, or content template
    // headings) so a standalone `## Checklist` with user reproduction steps is
    // never stripped.
    let mut has_unambiguous_template_heading = false;
    {
        let mut scan_fence: Option<(u8, usize)> = None;
        for line in no_comments.lines() {
            let t = line.trim();
            if let Some((ch, min_count)) = scan_fence {
                if is_fence_closer(t, ch, min_count) {
                    scan_fence = None;
                }
                continue;
            }
            if let Some(opener) = fence_opener(t) {
                scan_fence = Some(opener);
                continue;
            }
            if t.starts_with('#') {
                let h = t.trim_start_matches('#').trim().to_ascii_lowercase();
                if is_unambiguous_checklist_heading(&h) || is_content_template_heading(&h) {
                    has_unambiguous_template_heading = true;
                    break;
                }
            }
        }
    }
    let has_template_scaffold = comments_modified || has_unambiguous_template_heading;

    // Pass 2: drop bare template headings, template-section checklists, and
    // markdown image / GitHub screenshot URLs outside code fences and single-
    // or multi-line inline backtick spans.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        PreHeading,
        Checklist,
        Content,
    }
    let mut section = Section::PreHeading;
    let mut out = String::with_capacity(no_comments.len());
    let mut modified = comments_modified;
    let mut fence2: Option<(u8, usize)> = None;
    let mut at_line_start2 = true;
    let mut cur2 = no_comments.as_str();

    while !cur2.is_empty() {
        if at_line_start2 {
            let line_end = cur2.find('\n').map_or(cur2.len(), |i| i + 1);
            let line = &cur2[..line_end];
            let trimmed = line.trim();
            if let Some((ch, min_count)) = fence2 {
                out.push_str(line);
                if is_fence_closer(trimmed, ch, min_count) {
                    fence2 = None;
                }
                cur2 = &cur2[line_end..];
                continue;
            }
            if let Some(opener) = fence_opener(trimmed) {
                fence2 = Some(opener);
                out.push_str(line);
                cur2 = &cur2[line_end..];
                continue;
            }
            if trimmed.is_empty() {
                out.push_str(line);
                cur2 = &cur2[line_end..];
                continue;
            }
            if trimmed.starts_with('#') {
                let h = trimmed.trim_start_matches('#').trim().to_ascii_lowercase();
                if is_unambiguous_checklist_heading(&h)
                    || (is_generic_checklist_heading(&h) && has_template_scaffold)
                {
                    section = Section::Checklist;
                    modified = true;
                    cur2 = &cur2[line_end..];
                    continue;
                }
                if is_content_template_heading(&h) {
                    section = Section::Content;
                    modified = true;
                    cur2 = &cur2[line_end..];
                    continue;
                }
                section = Section::Content;
            } else if is_checkbox_line(trimmed) {
                if section == Section::Checklist
                    || (section == Section::PreHeading && has_template_scaffold)
                {
                    modified = true;
                    cur2 = &cur2[line_end..];
                    continue;
                }
            }
            at_line_start2 = false;
        }

        // Scan forward for newline, inline backtick span, markdown image `![`,
        // or `https://` screenshot URL.
        let bytes = cur2.as_bytes();
        let mut i = 0usize;
        let mut hit = None;
        while i < bytes.len() {
            match bytes[i] {
                b'\n' => {
                    hit = Some((i, 0u8));
                    break;
                }
                b'`' => {
                    hit = Some((i, 1u8));
                    break;
                }
                b'!' if bytes.get(i + 1) == Some(&b'[') => {
                    hit = Some((i, 2u8));
                    break;
                }
                b'h' if cur2[i..].starts_with("https://") => {
                    hit = Some((i, 3u8));
                    break;
                }
                _ => i += 1,
            }
        }
        let Some((pos, kind)) = hit else {
            out.push_str(cur2);
            break;
        };
        out.push_str(&cur2[..pos]);
        cur2 = &cur2[pos..];
        match kind {
            0 => {
                out.push('\n');
                cur2 = &cur2[1..];
                at_line_start2 = true;
            }
            1 => {
                let ticks = cur2.bytes().take_while(|&b| b == b'`').count();
                if let Some(end) = find_inline_code_end(cur2, ticks) {
                    out.push_str(&cur2[..end]);
                    cur2 = &cur2[end..];
                    at_line_start2 = out.ends_with('\n');
                } else {
                    out.push_str(&cur2[..ticks]);
                    cur2 = &cur2[ticks..];
                }
            }
            2 => {
                // Markdown image `![alt](url)` on the current line.
                let line_end = cur2.find('\n').unwrap_or(cur2.len());
                let line_slice = &cur2[..line_end];
                let after = &line_slice[2..];
                if let Some(mid) = after.find("](") {
                    let after_mid = &after[mid + 2..];
                    if let Some(end) = after_mid.find(')') {
                        let consumed = 2 + mid + 2 + end + 1;
                        cur2 = &cur2[consumed..];
                        modified = true;
                        continue;
                    }
                }
                out.push_str("![");
                cur2 = &cur2[2..];
            }
            3 => {
                let tok_end = cur2
                    .find(|c: char| {
                        c.is_whitespace() || matches!(c, '`' | '>' | '<' | ')' | ']' | '"' | '\'')
                    })
                    .unwrap_or(cur2.len());
                let tok = &cur2[..tok_end];
                if is_github_screenshot_url(tok) {
                    modified = true;
                } else {
                    out.push_str(tok);
                }
                cur2 = &cur2[tok_end..];
            }
            _ => unreachable!(),
        }
    }

    if !modified {
        return std::borrow::Cow::Borrowed(query);
    }
    let trimmed_out = out.trim();
    if trimmed_out.len() < 16 {
        std::borrow::Cow::Borrowed(query)
    } else if trimmed_out.len() == out.len() {
        std::borrow::Cow::Owned(out)
    } else {
        std::borrow::Cow::Owned(trimmed_out.to_owned())
    }
}

#[inline]
fn is_boilerplate_path(path: &str) -> bool {
    let fname = path.rsplit('/').next().unwrap_or(path);
    // Only documents: `src/history.py`, `pkg/license.go` and
    // `licenseManager.java` share the prefixes but are source code.
    let doc_like = match fname.rsplit_once('.') {
        None => true,
        Some((_, ext)) => ["md", "markdown", "rst", "txt", "adoc", "asciidoc", "org", "rdoc"]
            .iter()
            .any(|d| ext.eq_ignore_ascii_case(d)),
    };
    if doc_like
        && (starts_with_ignore_ascii_case(fname, "changelog")
        || starts_with_ignore_ascii_case(fname, "changes.")
        || fname.eq_ignore_ascii_case("changes")
        || starts_with_ignore_ascii_case(fname, "history.")
        || fname.eq_ignore_ascii_case("history")
        || starts_with_ignore_ascii_case(fname, "contributing")
        || starts_with_ignore_ascii_case(fname, "license")
        || starts_with_ignore_ascii_case(fname, "code_of_conduct"))
    {
        return true;
    }
    if path.contains(".github") || path.contains(".GITHUB") {
        let low = path.to_ascii_lowercase();
        let template_ext = match fname.rsplit_once('.') {
            None => true,
            Some((_, ext)) => ["md", "markdown", "yml", "yaml", "txt"]
                .iter()
                .any(|d| ext.eq_ignore_ascii_case(d)),
        };
        return template_ext
            && (low.contains(".github/issue_template")
                || low.contains(".github/pull_request_template"));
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

/// Shared Stage-1.5 post-processing context used identically by both
/// `materialize_and_postprocess` and `crate::ltr::extract_ltr_trace` so scores
/// match bit-for-bit (`to_bits()`).
pub(crate) struct Stage15Context<'a> {
    pub(crate) sym_terms: Vec<&'a str>,
    pub(crate) path_terms: Vec<&'a str>,
    pub(crate) wants_meta: bool,
    pub(crate) q_low: String,
    pub(crate) do_boil: bool,
    pub(crate) do_i18n: bool,
    pub(crate) do_sym: bool,
    pub(crate) do_path: bool,
    pub(crate) do_second: bool,
    pub(crate) symbol_boost: f32,
    pub(crate) path_boost: f32,
    pub(crate) second_chunk_boost: f32,
}

pub(crate) struct Stage15Delta {
    pub(crate) symbol_bonus: f32,
    #[allow(dead_code)]
    pub(crate) path_bonus: f32,
    pub(crate) demotion_penalty: f32,
    pub(crate) total_delta: f32,
}

impl<'a> Stage15Context<'a> {
    pub(crate) fn new(
        query: &'a str,
        opts: &SearchOpts,
        apply_boost: bool,
        apply_path: bool,
    ) -> Self {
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
        let wants_meta = query_wants_meta(query);
        let q_low = if opts.demote_localized_docs || opts.demote_boilerplate {
            query.to_ascii_lowercase()
        } else {
            String::new()
        };
        let do_boil = opts.demote_boilerplate && !wants_meta;
        let do_i18n =
            opts.demote_localized_docs && query.is_ascii() && !query_wants_i18n(&q_low);
        let do_sym = !sym_terms.is_empty();
        let do_path = !path_terms.is_empty();
        let do_second = opts.max_per_file == 1
            && opts.second_chunk_boost.is_finite()
            && opts.second_chunk_boost > 0.0;
        Self {
            sym_terms,
            path_terms,
            wants_meta,
            q_low,
            do_boil,
            do_i18n,
            do_sym,
            do_path,
            do_second,
            symbol_boost: opts.symbol_boost,
            path_boost: opts.path_boost,
            second_chunk_boost: opts.second_chunk_boost,
        }
    }

    pub(crate) fn from_opts(query: &'a str, opts: &SearchOpts) -> Self {
        let has_sym = has_symbol_boost_terms(query);
        let apply_boost = opts.symbol_boost.is_finite() && opts.symbol_boost > 0.0 && has_sym;
        let apply_path =
            opts.path_boost.is_finite() && opts.path_boost > 0.0 && has_path_boost_terms(query);
        Self::new(query, opts, apply_boost, apply_path)
    }

    #[inline]
    pub(crate) fn modifies_scores(&self) -> bool {
        self.do_sym || self.do_path || self.do_boil || self.do_i18n || self.do_second
    }

    /// Compute the exact per-chunk Stage-1.5 additive delta in `f32` matching
    /// production `materialize_and_postprocess` bit-for-bit.
    #[inline]
    pub(crate) fn chunk_delta(&self, hit: &RankedHit) -> Stage15Delta {
        let mut delta = 0.0f32;
        let symbol_bonus = if self.do_sym {
            let b = symbol_bonus_for(hit, &self.sym_terms, self.symbol_boost);
            delta += b;
            b
        } else {
            0.0
        };
        let path_bonus = if self.do_path {
            let b = path_bonus_for(hit, &self.path_terms, self.path_boost);
            delta += b;
            b
        } else {
            0.0
        };
        let path = crate::eval::chunk_path(&hit.id);
        let is_boil = is_boilerplate_path(path);
        let demote_boil = self.do_boil && is_boil;
        let demote_i18n = if self.do_i18n && !(self.wants_meta && is_boil) {
            localized_doc_match(path)
                .is_some_and(|m| !query_mentions_localized_target(&self.q_low, &m))
        } else {
            false
        };
        let demotion_penalty = if demote_boil || demote_i18n {
            delta -= 0.12;
            0.12f32
        } else {
            0.0f32
        };
        Stage15Delta {
            symbol_bonus,
            path_bonus,
            demotion_penalty,
            total_delta: delta,
        }
    }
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
    let ctx = Stage15Context::new(query, opts, apply_boost, apply_path);
    let do_second = ctx.do_second;

    if !ctx.modifies_scores() {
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

    let max_pos_boost = (if ctx.do_sym { opts.symbol_boost } else { 0.0 })
        + (if ctx.do_path { opts.path_boost } else { 0.0 });
    let mut results = Vec::with_capacity(raw_hits.len().min(top_k.saturating_mul(2).max(32)));
    let mut threshold: Option<f32> = None;
    let mut next_check = top_k;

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
        let d = ctx.chunk_delta(&hit);
        if d.total_delta != 0.0 {
            hit.score += d.total_delta;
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
        }
    }

    // Always sort by `(score desc, id asc)` so early stopping and a full pass
    // share the exact same tie-breaking order even when no hit score changed.
    results.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    if opts.max_per_file > 0 {
        diversify_by_file(results, opts.max_per_file, top_k)
    } else {
        results.truncate(top_k);
        results
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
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
    // Lexical search does not go through the encoder; callers route it to
    // `AnyIndex::search`. Reject it here rather than panic (single layout)
    // or silently run hybrid fusion (segmented layout).
    anyhow::ensure!(
        opts.mode != RankMode::Bm25,
        "run_ranked_scoped needs a hybrid, rerank or semantic mode; use AnyIndex::search for bm25"
    );
    if opts.mode == RankMode::LambdaMart {
        use crate::ltr;
        anyhow::ensure!(
            top_k <= ltr::LTR_DEFAULT_POOL_DEPTH,
            "LambdaMART supports top_k <= 50"
        );
        anyhow::ensure!(
            opts.max_per_file == 1 && opts.semantic_candidates == 200
                && matches!(opts.fusion, FusionArg::Weighted) && opts.alpha == 0.25,
            "LambdaMART requires max_per_file=1, semantic_candidates=200, weighted fusion and alpha=0.25"
        );
        let hybrid = SearchOpts {
            mode: RankMode::Hybrid,
            ..*opts
        };
        let total = Instant::now();
        if top_k == 0 {
            return run_ranked_scoped(index, embedder, query, 0, &hybrid, scope);
        }
        let (trace, mut run) = retrieve_ltr(
            index,
            embedder,
            query,
            top_k,
            ltr::LTR_DEFAULT_POOL_DEPTH,
            ltr::MODEL_EXPANSION,
            &hybrid,
            scope,
        )?;
        let score = Instant::now();
        run.results = ltr::rerank(trace, top_k);
        run.score_ms += score.elapsed().as_secs_f64() * 1000.0;
        run.total_ms = total.elapsed().as_secs_f64() * 1000.0;
        return Ok(run);
    }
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
    let clean_owned;
    let effective_query = if opts.clean_query_boilerplate {
        clean_owned = strip_query_boilerplate(query);
        clean_owned.as_ref()
    } else {
        query
    };
    let bm25_query_owned;
    let bm25_query = if opts.filter_bm25_fillers {
        bm25_query_owned = strip_bm25_fillers(effective_query);
        bm25_query_owned.as_str()
    } else {
        effective_query
    };
    let apply_boost = opts.symbol_boost.is_finite()
        && opts.symbol_boost > 0.0
        && has_symbol_boost_terms(effective_query);
    let apply_path = opts.path_boost.is_finite()
        && opts.path_boost > 0.0
        && has_path_boost_terms(effective_query);
    let post_process = opts.max_per_file > 0
        || apply_boost
        || apply_path
        || opts.demote_boilerplate
        || opts.demote_localized_docs
        || (opts.second_chunk_boost.is_finite() && opts.second_chunk_boost > 0.0);
    let fuse_k = if post_process { usize::MAX } else { top_k };

    let (hits, stats, bm25_ms, embed_ms, score_ms) = match opts.mode {
        RankMode::Bm25 | RankMode::LambdaMart => unreachable!("handled by run_ranked_scoped"),
        RankMode::Hybrid => {
            let pool = opts.semantic_candidates.max(top_k);
            let (qvec, bm25_hits, stats, bm25_ms, embed_ms) =
                embed_and_bm25(bm25_index, embedder, effective_query, bm25_query, pool)?;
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
                embed_and_bm25(bm25_index, embedder, effective_query, bm25_query, candidates)?;
            let t_score = Instant::now();
            let fused = hybrid::rerank(&bm25_hits, embeddings, &qvec, fusion_from(opts), fuse_k);
            let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;
            (fused, stats, bm25_ms, embed_ms, score_ms)
        }
        RankMode::Semantic => {
            let t_embed = Instant::now();
            let qvec = embedder.embed_query(effective_query)?;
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
        effective_query,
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

#[cfg(feature = "semantic")]
fn segmented_candidates(
    seg: &crate::segments::SegmentedIndex,
    embedder: &dyn QueryEncoder,
    effective_query: &str,
    bm25_query: &str,
    pool: usize,
    opts: &SearchOpts,
    scope: Option<&DocScope>,
) -> anyhow::Result<(
    Vec<f32>,
    Vec<(usize, u32, f32)>,
    crate::block_max_wand::SearchStats,
    f64,
    f64,
)> {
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
        let qvec = embedder.embed_query(effective_query)?;
        Ok((qvec, t.elapsed().as_secs_f64() * 1000.0))
    };
    // Only spawn a helper when there is inference to overlap: neither a cheap
    // lookup nor semantic-only retrieval benefits from creating a BM25 thread.
    if opts.mode == RankMode::Semantic || embedder.cheap_query(effective_query) {
        let (qvec, embed_ms) = encode()?;
        let (hits, stats, bm25_ms) = lexical();
        Ok((qvec, hits, stats, embed_ms, bm25_ms))
    } else {
        std::thread::scope(|scope| {
            let bm25 = scope.spawn(lexical);
            let (qvec, embed_ms) = encode()?;
            let (hits, stats, bm25_ms) = bm25
                .join()
                .map_err(|_| anyhow::anyhow!("BM25 helper thread panicked"))?;
            Ok::<_, anyhow::Error>((qvec, hits, stats, embed_ms, bm25_ms))
        })
    }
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

    let clean_owned;
    let effective_query = if opts.clean_query_boilerplate {
        clean_owned = strip_query_boilerplate(query);
        clean_owned.as_ref()
    } else {
        query
    };
    let bm25_query_owned;
    let bm25_query = if opts.filter_bm25_fillers {
        bm25_query_owned = strip_bm25_fillers(effective_query);
        bm25_query_owned.as_str()
    } else {
        effective_query
    };

    let (qvec, bm25_hits, mut stats, embed_ms, bm25_ms) =
        segmented_candidates(seg, embedder, effective_query, bm25_query, pool, opts, scope)?;
    let t_score = Instant::now();
    let live = |si: usize, doc: u32| {
        seg.is_live(si, doc) && scope.is_none_or(|s| s.contains(si, doc))
    };
    let apply_boost = opts.symbol_boost.is_finite()
        && opts.symbol_boost > 0.0
        && has_symbol_boost_terms(effective_query);
    let apply_path = opts.path_boost.is_finite()
        && opts.path_boost > 0.0
        && has_path_boost_terms(effective_query);
    let post_process = opts.max_per_file > 0
        || apply_boost
        || apply_path
        || opts.demote_boilerplate
        || opts.demote_localized_docs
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
            hybrid::segmented_rerank(
                &bm25_hits,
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
        effective_query,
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

pub(crate) fn extract_path_terms_crate(query: &str) -> Vec<&str> {
    extract_path_terms(query)
}

pub(crate) fn path_bonus_for_crate(hit: &RankedHit, q_terms: &[&str], boost: f32) -> f32 {
    path_bonus_for(hit, q_terms, boost)
}

/// Run the exact production Stage-1 `Hybrid` retrieval path (with full live
/// embedding validation) and extract a versioned canonical Stage-2A LTR feature
/// trace (shared 1-for-1 between offline trace export and serving).
///
/// Explicitly restricted to `RankMode::Hybrid` and `opts.max_per_file == 1`
/// (unique-file reranking with exact production overflow backfill preserved in
/// `LtrTrace::overflow`).
#[cfg(feature = "semantic")]
pub fn run_ltr_trace_scoped<E: QueryEncoder>(
    index: &searcher::AnyIndex,
    embedder: &E,
    query: &str,
    serve_top_k: usize,
    top_n: usize,
    rrf_union_expand: usize,
    opts: &SearchOpts,
    scope: Option<&crate::scope::DocScope>,
) -> anyhow::Result<crate::ltr::LtrTrace> {
    Ok(retrieve_ltr(
        index,
        embedder,
        query,
        serve_top_k,
        top_n,
        rrf_union_expand,
        opts,
        scope,
    )?
    .0)
}

// Offline traces and serving share candidate generation, validation and feature extraction.
#[cfg(feature = "semantic")]
fn retrieve_ltr(
    index: &searcher::AnyIndex,
    embedder: &dyn QueryEncoder,
    query: &str,
    serve_top_k: usize,
    top_n: usize,
    rrf_union_expand: usize,
    opts: &SearchOpts,
    scope: Option<&crate::scope::DocScope>,
) -> anyhow::Result<(crate::ltr::LtrTrace, RankedRun)> {
    if opts.mode != RankMode::Hybrid {
        anyhow::bail!(
            "Stage-2A LTR trace/reranking requires RankMode::Hybrid (got {:?})",
            opts.mode
        );
    }
    if opts.max_per_file != 1 {
        anyhow::bail!(
            "Stage-2A LTR trace/reranking requires max_per_file == 1 (got {})",
            opts.max_per_file
        );
    }

    // Validate live embedding stores identically to `run_ranked_scoped` /
    // `run_ranked_segmented` BEFORE returning early on `top_n == 0`.
    match index.kind() {
        searcher::IndexKind::Segmented(seg) => {
            let stores = index.segment_stores().context(
                "segmented index has no embeddings; rebuild with --segmented (not --lexical)",
            )?;
            for (si, store) in stores.stores.iter().enumerate() {
                if let Some(store) = store {
                    store.validate_live(|id| seg.is_live(si, id))?;
                }
            }
        }
        searcher::IndexKind::Single(_) => {
            let embeddings = index
                .embeddings()
                .context("no embeddings.bin — run `embed --index ... --input ...` first")?;
            embeddings.validate_live(|_| true)?;
        }
    }

    let mut run = RankedRun {
        results: Vec::new(),
        stats: crate::block_max_wand::SearchStats {
            num_docs_total: index.num_docs() as usize,
            ..Default::default()
        },
        bm25_ms: 0.0,
        embed_ms: 0.0,
        score_ms: 0.0,
        vector_stats: None,
        total_ms: 0.0,
    };
    if top_n == 0 {
        return Ok((
            crate::ltr::extract_ltr_trace(index, query, Vec::new(), opts, 0, rrf_union_expand),
            run,
        ));
    }

    // Retrieve exactly what serving `serve_top_k` would (run_ranked_scoped
    // pools `semantic_candidates.max(top_k)`), so the traced candidates and
    // their pool-normalized features are the served ones; `top_n` only
    // decides how many of them become rows.
    let pool = opts.semantic_candidates.max(serve_top_k);
    let clean_owned;
    let effective_query = if opts.clean_query_boilerplate {
        clean_owned = strip_query_boilerplate(query);
        clean_owned.as_ref()
    } else {
        query
    };
    let bm25_query_owned;
    let bm25_query = if opts.filter_bm25_fillers {
        bm25_query_owned = strip_bm25_fillers(effective_query);
        bm25_query_owned.as_str()
    } else {
        effective_query
    };

    let score_started;
    let detailed = match index.kind() {
        searcher::IndexKind::Segmented(seg) => {
            let stores = index.segment_stores().expect("validated above");
            let (qvec, bm25_hits, stats, embed_ms, bm25_ms) = segmented_candidates(
                seg,
                embedder,
                effective_query,
                bm25_query,
                pool,
                opts,
                scope,
            )?;
            run.stats = stats;
            run.stats.num_docs_total = index.num_docs() as usize;
            run.embed_ms = embed_ms;
            run.bm25_ms = bm25_ms;
            score_started = Instant::now();
            let live = |si: usize, doc: u32| {
                seg.is_live(si, doc) && scope.is_none_or(|s| s.contains(si, doc))
            };
            let (sem, work) = crate::hybrid::segmented_semantic_pool_scoped(
                stores,
                &live,
                scope,
                &qvec,
                pool,
                opts.ann_ef,
                opts.exact_vectors,
            );
            run.vector_stats = Some(work);
            crate::hybrid::segmented_fuse_detailed(
                &bm25_hits,
                sem,
                stores,
                &qvec,
                fusion_from(opts),
                usize::MAX,
            )
        }
        searcher::IndexKind::Single(disk) => {
            let embeddings = index.embeddings().expect("validated above");
            let scoped = scope.map(|s| crate::scope::Scoped {
                inner: disk.as_ref(),
                allowed: s.segment_bits(0),
            });
            let accept = scope.map(|s| move |doc: u32| s.contains(0, doc));
            let accept_ref: Option<&dyn Fn(u32) -> bool> =
                accept.as_ref().map(|f| f as &dyn Fn(u32) -> bool);
            let bm25_index: &dyn crate::indexer::SearchableIndex = match &scoped {
                Some(view) => view,
                None => disk.as_ref(),
            };
            let (qvec, bm25_hits, stats, bm25_ms, embed_ms) =
                embed_and_bm25(bm25_index, embedder, effective_query, bm25_query, pool)?;
            run.stats = stats;
            run.embed_ms = embed_ms;
            run.bm25_ms = bm25_ms;
            score_started = Instant::now();
            crate::hybrid::merge_retrieve_ivf_filtered_detailed(
                &bm25_hits,
                embeddings,
                &qvec,
                fusion_from(opts),
                usize::MAX,
                pool,
                if opts.exact_vectors {
                    None
                } else {
                    index.ivf()
                },
                opts.nprobe,
                choose_pq(index, opts, serve_top_k),
                accept_ref,
            )
        }
    };

    let trace = crate::ltr::extract_ltr_trace(
        index,
        effective_query,
        detailed,
        opts,
        top_n,
        rrf_union_expand,
    );
    run.score_ms = score_started.elapsed().as_secs_f64() * 1000.0;
    Ok((trace, run))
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
    /// Score fusion: min-max weighted mix, saturating BM25 mix, RRF, or weighted RRF.
    #[arg(long, value_enum, default_value_t = FusionArg::Weighted)]
    pub fusion: FusionArg,
    /// BM25 weight for `weighted`, `saturated`, and `weighted-rrf` fusion (semantic weight is 1-alpha).
    #[arg(long, default_value_t = 0.25)]
    pub alpha: f32,
    /// RRF constant k (Cormack et al.) for `rrf` and `weighted-rrf` (scores normalized onto [0, 1]).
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
    /// Disable demotion of unrequested changelog/license/template boilerplate files (ranked modes only).
    #[arg(long)]
    pub no_demote_boilerplate: bool,
    /// Disable demotion of non-English localized documentation mirrors on ASCII queries (ranked modes only).
    #[arg(long)]
    pub no_demote_localized_docs: bool,
    /// Disable stripping GitHub issue/PR template boilerplate from long queries (ranked modes only).
    #[arg(long)]
    pub no_clean_query_boilerplate: bool,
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
            demote_localized_docs: true,
            clean_query_boilerplate: true,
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
            demote_localized_docs: !self.no_demote_localized_docs,
            clean_query_boilerplate: !self.no_clean_query_boilerplate,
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

    #[test]
    fn localized_doc_path_detection_handles_translations_and_keeps_english() {
        assert!(NON_ENGLISH_LANG_CODES.windows(2).all(|w| w[0] < w[1]));
        assert!(I18N_INTENT_TOKENS.windows(2).all(|w| w[0] < w[1]));
        assert!(is_localized_doc_path("docs/zh/docs/tutorial/security.md"));
        assert!(is_localized_doc_path("docs/zh-hant/docs/index.md"));
        assert!(is_localized_doc_path("docs/zh-Hant-TW/docs/index.md"));
        assert!(is_localized_doc_path("docs/sr-Latn-RS/guide.md"));
        assert!(is_localized_doc_path("docs/af/guide.md"));
        assert!(is_localized_doc_path("docs/nb/guide.md"));
        assert!(is_localized_doc_path("docs/pt-br/guide.md"));
        assert!(is_localized_doc_path("i18n/ja/docusaurus/intro.md"));
        assert!(is_localized_doc_path("README.de-ch.md"));
        assert!(is_localized_doc_path("README.it.md"));
        assert!(is_localized_doc_path("CONTRIBUTING.zh-CN.md"));

        assert!(!is_localized_doc_path("docs/en/docs/tutorial/security.md"));
        assert!(!is_localized_doc_path("docs/source/index.rst"));
        assert!(!is_localized_doc_path("docs/io/streams.md"));
        assert!(!is_localized_doc_path("docs/os/signals.md"));
        assert!(!is_localized_doc_path("docs/be/architecture.md"));
        assert!(!is_localized_doc_path("README.md"));
        assert!(!is_localized_doc_path("src/de/serialize.rs"));
        assert!(!is_localized_doc_path("fastapi/security/oauth2.py"));
        assert!(!is_localized_doc_path("docs/api/v2/auth.md"));
        assert!(!is_localized_doc_path("docs/zh-/broken.md"));
        assert!(!is_localized_doc_path("docs/zh-a-b-c/too_many.md"));

        assert!(!query_wants_i18n("css translate3d transform"));
        assert!(query_wants_i18n("french readme"));
        assert!(query_wants_i18n("i18n translation files"));
        let m_file = localized_doc_match("README.fr.md").unwrap();
        assert!(query_mentions_localized_target("open readme.fr.md", &m_file));
        assert!(!query_mentions_localized_target("open readme.md", &m_file));
        let m_dir = localized_doc_match("docs/ja/guide.md").unwrap();
        assert!(query_mentions_localized_target("update docs/ja/guide.md", &m_dir));
        assert!(query_mentions_localized_target("see docs/ja/guide.md.", &m_dir));
        assert!(query_mentions_localized_target("check docs/ja/", &m_dir));
        assert!(!query_mentions_localized_target("update guide.md", &m_dir));
        assert!(!query_mentions_localized_target("update docs/ja/guide.md.bak", &m_dir));
        // Sibling file under the same localized dir must NOT be exempted by naming another file
        // (including hyphen-prefixed or non-ASCII filenames).
        let m_other = localized_doc_match("docs/ja/other.md").unwrap();
        assert!(!query_mentions_localized_target("update docs/ja/guide.md", &m_other));
        assert!(!query_mentions_localized_target("update docs/ja/-guide.md", &m_other));
        assert!(!query_mentions_localized_target("update docs/ja/[guide].md", &m_other));
        assert!(!query_mentions_localized_target("update docs/ja/概要.md", &m_other));
        // Explicit localized filename inside a localized dir must be exempted.
        let m_nested = localized_doc_match("docs/ja/README.fr.md").unwrap();
        assert!(query_mentions_localized_target("README.fr.md".to_ascii_lowercase().as_str(), &m_nested));
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn localized_demotion_exempts_explicit_targets_meta_and_language_names_without_false_substrings() {
        // Substring false-positive check: `translate3d` must NOT disable i18n demotion.
        assert!(!query_wants_i18n(&"css translate3d transform".to_ascii_lowercase()));
        assert!(query_wants_i18n(&"French README".to_ascii_lowercase()));
        assert!(query_wants_i18n(&"i18n translation files".to_ascii_lowercase()));

        let make = |id: &str, score: f32| (score, id.to_string(), id.to_string());
        let opts = SearchOpts {
            second_chunk_boost: 0.0,
            symbol_boost: 0.0,
            ..SearchOpts::default()
        };

        // Explicit localized filename `README.fr.md` must NOT be demoted.
        let out = materialize_and_postprocess(
            vec![make("README.fr.md:1-10", 0.80), make("README.md:1-10", 0.75)],
            2,
            "README.fr.md",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out[0].id, "README.fr.md:1-10");
        assert!((out[0].score - 0.80).abs() < 1e-6);

        // Explicit localized path `docs/ja/guide.md` must NOT be demoted.
        let out_ja = materialize_and_postprocess(
            vec![make("docs/ja/guide.md:1-10", 0.80), make("docs/en/guide.md:1-10", 0.75)],
            2,
            "update docs/ja/guide.md",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out_ja[0].id, "docs/ja/guide.md:1-10");
        assert!((out_ja[0].score - 0.80).abs() < 1e-6);

        // Language name `"French README"` must NOT demote `README.fr.md`.
        let out_fr = materialize_and_postprocess(
            vec![make("README.fr.md:1-10", 0.80), make("README.md:1-10", 0.75)],
            2,
            "French README",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out_fr[0].id, "README.fr.md:1-10");
        assert!((out_fr[0].score - 0.80).abs() < 1e-6);

        // `query_wants_meta` ("license") must also exempt `LICENSE.fr.md`.
        let out_lic = materialize_and_postprocess(
            vec![make("LICENSE.fr.md:1-10", 0.80), make("src/app.rs:1-10", 0.75)],
            2,
            "license",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out_lic[0].id, "LICENSE.fr.md:1-10");
        assert!((out_lic[0].score - 0.80).abs() < 1e-6);

        // P1 regression: explicit `README.fr.md` must exempt `docs/ja/README.fr.md`,
        // while `docs/ja/guide.md` must exempt `docs/ja/guide.md` without exempting `docs/ja/other.md`.
        let out_nested = materialize_and_postprocess(
            vec![make("docs/ja/README.fr.md:1-10", 0.80), make("README.md:1-10", 0.75)],
            2,
            "README.fr.md",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out_nested[0].id, "docs/ja/README.fr.md:1-10");
        assert!((out_nested[0].score - 0.80).abs() < 1e-6);

        let out_sibling = materialize_and_postprocess(
            vec![make("docs/ja/other.md:1-10", 0.80), make("docs/ja/guide.md:1-10", 0.75)],
            2,
            "update docs/ja/guide.md",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out_sibling[0].id, "docs/ja/guide.md:1-10");
        assert!((out_sibling[0].score - 0.75).abs() < 1e-6);
        assert!((out_sibling[1].score - 0.68).abs() < 1e-6);

        // Unrelated `"CSS translate3d"` MUST still demote `docs/zh/css.md`.
        let out_css = materialize_and_postprocess(
            vec![make("docs/zh/css.md:1-10", 0.80), make("src/style.css:1-10", 0.75)],
            2,
            "CSS translate3d",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out_css[0].id, "src/style.css:1-10");
        assert!((out_css[1].score - 0.68).abs() < 1e-6);
    }

    #[cfg(feature = "semantic")]
    #[test]
    fn early_stop_tie_policy_matches_full_pass_with_demoted_tail() {
        // Codex P2 regression: tied top hits in non-lexical order followed by a
        // demoted tail must produce the exact same winner whether early-stopped or not.
        let raw = vec![
            (0.90f32, "z.rs:1-10".to_string(), "z.rs".to_string()),
            (0.90f32, "a.rs:1-10".to_string(), "a.rs".to_string()),
            (0.50f32, "README.fr.md:1-10".to_string(), "README.fr.md".to_string()),
        ];
        let opts = SearchOpts {
            second_chunk_boost: 0.0,
            symbol_boost: 0.0,
            max_per_file: 1,
            ..SearchOpts::default()
        };
        let out = materialize_and_postprocess(
            raw,
            1,
            "query parser",
            &opts,
            false,
            false,
            |r| r.0,
            |(s, id, title)| RankedHit { id, title, score: s, bm25: 0.5, semantic: s },
        );
        assert_eq!(out[0].id, "a.rs:1-10");
    }

    #[test]
    fn strip_query_boilerplate_cleans_long_github_templates_and_leaves_short_untouched() {
        let short = "Allow tilde in URL highlighter";
        assert!(matches!(
            strip_query_boilerplate(short),
            std::borrow::Cow::Borrowed(s) if s == short
        ));

        let long_issue = "Allow tilde in URL (fixes #3057)\n\
            <!-- Please explain your PR thoroughly -->\n\
            ## Type of changes\n\
            - [X] Bug fix\n\
            - [ ] New feature\n\
            - [ ] Documentation / docstrings\n\
            ### Description\n\
            URLHighlighter fails to match tilde (~) characters in repository URLs like https://example.com/~user/path.\n\
            ![screenshot](https://user-images.githubusercontent.com/123/ac9-dd3-b267.png)\n\
            https://github.com/Textualize/rich/assets/12345/f60cb1bbb2c4\n";
        let cleaned = strip_query_boilerplate(long_issue);
        assert!(cleaned.contains("Allow tilde in URL"));
        assert!(cleaned.contains("URLHighlighter fails to match tilde"));
        assert!(!cleaned.contains("Please explain"));
        assert!(!cleaned.contains("Bug fix"));
        assert!(!cleaned.contains("New feature"));
        assert!(!cleaned.contains("Type of changes"));
        assert!(!cleaned.contains("user-images.githubusercontent.com"));
        assert!(!cleaned.contains("f60cb1bbb2c4"));

        // P1 regression: fenced code blocks and inline code spans must be preserved verbatim.
        let html_parser_issue = "HTML tokenizer fails to close comment nodes when parsing nested markers.\n\
            Inline example: `<!-- keep inline comment -->` and `![alt](https://user-images.githubusercontent.com/1/a.png)`.\n\
            ```html\n\
            <!-- keep fenced comment -->\n\
            - [ ] keep fenced checklist\n\
            ```\n\
            ### To Reproduce\n\
            - [ ] Feed the snippet above into parse_html()\n\
            - [ ] Observe the truncated AST output\n";
        let cleaned_html = strip_query_boilerplate(html_parser_issue);
        assert!(cleaned_html.contains("`<!-- keep inline comment -->`"));
        assert!(cleaned_html.contains("`![alt](https://user-images.githubusercontent.com/1/a.png)`"));
        assert!(cleaned_html.contains("<!-- keep fenced comment -->"));
        assert!(cleaned_html.contains("- [ ] keep fenced checklist"));
        assert!(cleaned_html.contains("- [ ] Feed the snippet above into parse_html()"));
        assert!(cleaned_html.contains("- [ ] Observe the truncated AST output"));

        // P1 regression: multiline inline backtick span with HTML comment + markdown image,
        // standalone `## Checklist` with reproduction steps, GitHub source link under
        // `blob/main/assets/`, and nested non-upload `user-attachments/assets/example/extra`.
        let edge_issue = "Parser bug after <https://example.com>`<div>\n<!-- keep multiline inline -->\n![alt](https://example.com/a.png)\n</div>`.\n\
            See https://github.com/org/repo/blob/main/assets/sample.html and https://github.com/user-attachments/assets/example/extra for input.\n\n\
            ## Checklist\n\
            - [ ] Open https://github.com/org/repo/blob/main/assets/sample.html\n\
            - [ ] Run parser on the multiline inline snippet above\n";
        assert!(edge_issue.len() >= 180);
        assert!(matches!(
            strip_query_boilerplate(edge_issue),
            std::borrow::Cow::Borrowed(s) if s == edge_issue
        ));

        // P1 regression: long query with no template markup returns Cow::Borrowed untouched.
        let plain_long = "Line one of a detailed query describing how the scheduler dispatches tasks across worker threads.\n\n\
            Line two with indentation:\n    let x = compute_next_slot(queue);\n\
            Ensure whitespace and newlines stay verbatim when no template markup exists.\n";
        assert!(plain_long.len() >= 180);
        assert!(matches!(
            strip_query_boilerplate(plain_long),
            std::borrow::Cow::Borrowed(s) if s == plain_long
        ));
    }
}

#[cfg(all(test, feature = "semantic"))]
mod bm25f_bench;
