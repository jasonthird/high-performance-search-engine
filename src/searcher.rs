//! Query execution: tokenize the query the same way documents were indexed,
//! deduplicate the terms, and run an exact dynamic-pruning evaluator —
//! Block-Max WAND for short queries, MaxScore for long ones. Both return
//! provably exact top-k; there is no approximate mode.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use crate::block_max_wand::{self, SearchStats};
use crate::indexer::SearchableIndex;
use crate::maxscore;
use crate::scope::{DocScope, Scoped};
use crate::spell::SpellCorrector;
use crate::tokenizer::Tokenizer;

/// Queries with at least this many unique terms run MaxScore instead of
/// Block-Max WAND: with many cursors the WAND pivot prefix rarely clears
/// the threshold, while MaxScore's essential/non-essential split keeps
/// skipping effective. Both are exact.
const MAXSCORE_MIN_TERMS: usize = 5;

/// Globs whose scopes a handle remembers; an agent's burst rarely uses more.
const SCOPE_CACHE_ENTRIES: usize = 8;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: String,
    pub score: f32,
    pub title: String,
}

#[derive(Debug, Clone)]
pub struct SearchOutcome {
    pub results: Vec<SearchResult>,
    pub stats: SearchStats,
    pub took_ms: f64,
    /// The rewritten query when typo correction changed it, else None.
    pub corrected: Option<String>,
}

/// Tokenize a query and deduplicate terms, preserving first-seen order.
/// Duplicate query terms would otherwise double-count BM25 contributions.
pub fn query_terms<I: SearchableIndex + ?Sized>(index: &I, query: &str) -> Vec<String> {
    let tokenizer = Tokenizer::with_flags(index.remove_stopwords(), index.code_mode());
    let mut seen = std::collections::HashSet::new();
    tokenizer
        .tokenize(query)
        .into_iter()
        .filter(|t| seen.insert(t.clone()))
        .collect()
}

/// The underlying index layout: a single immutable index or a segmented
/// (incrementally updatable) one.
pub enum IndexKind {
    Single(Box<crate::storage::DiskIndex>),
    Segmented(crate::segments::SegmentedIndex),
}

/// A search handle over either layout, with a lazily-built spelling
/// corrector for query-time typo correction.
pub struct AnyIndex {
    kind: IndexKind,
    /// Per-segment embedding stores for a segmented index (None entries
    /// for segments without an embeddings sidecar).
    seg_stores: Option<crate::hybrid::SegmentStores>,
    invalid_key_segments: Vec<bool>,
    /// Built on the first query that contains an unmatched term; clean
    /// workloads never pay for it.
    spell: OnceLock<SpellCorrector>,
    /// File -> doc-id runs, built on the first scoped query (see
    /// [`Self::scope`]); unscoped workloads never pay for it.
    paths: OnceLock<crate::scope::PathIndex>,
    /// Scopes of the globs most recently resolved on this handle, oldest
    /// first (see [`Self::scope_for_glob`]).
    scopes: Mutex<Vec<(String, Arc<DocScope>)>>,
    /// Optional CodeRankEmbed sidecar; hybrid search no-ops without it.
    embeddings: Option<crate::embeddings::EmbeddingStore>,
    /// Optional IVF cluster inverted file (same doc_ids as postings).
    ivf: Option<crate::ivf::IvfIndex>,
    pq: Option<crate::pq::PqIndex>,
}

/// Whether a vector-derived sidecar (IVF, PQ) covers exactly the rows of
/// `embeddings.bin`; warns and rejects it otherwise, and rejects it without
/// a warning when there are no (valid) vectors for it to index.
fn sidecar_rows_match(name: &str, rows: u32, vec_rows: Option<u32>) -> bool {
    match vec_rows {
        None => false,
        Some(expected) if expected != rows => {
            eprintln!(
                "warning: {name} has {rows} rows but embeddings.bin has {expected}; \
                 ignoring stale sidecar (rebuild with --embed)"
            );
            false
        }
        _ => true,
    }
}

impl AnyIndex {
    pub fn open(dir: &std::path::Path) -> anyhow::Result<Self> {
        // A writer can publish a new manifest and delete the segments it
        // retired while we are mid-way through opening the old ones: a
        // missing segment file, or silently missing per-segment vectors.
        // When the manifest changed under us, start over on the new one.
        let stamp = || {
            std::fs::metadata(dir.join(crate::segments::MANIFEST_FILE))
                .ok()
                .map(|m| (m.modified().ok(), m.len()))
        };
        let mut attempt = 0;
        loop {
            let before = stamp();
            let opened = Self::open_once(dir);
            if stamp() == before || attempt == 4 {
                return opened;
            }
            attempt += 1;
        }
    }

    fn open_once(dir: &std::path::Path) -> anyhow::Result<Self> {
        let kind = if crate::segments::is_segmented(dir) {
            IndexKind::Segmented(crate::segments::SegmentedIndex::open(dir)?)
        } else {
            IndexKind::Single(Box::new(crate::storage::load_index(dir)?))
        };
        let embeddings = crate::embeddings::EmbeddingStore::open(dir).ok();
        // A sidecar left behind by an older build maps rows to renumbered
        // doc_ids: silently wrong scores, or panics past the end. Drop it
        // (with a warning) rather than serve stale vectors.
        let embeddings = match (&kind, embeddings) {
            (IndexKind::Single(index), Some(store))
                if store.num_docs() as usize != index.num_docs() =>
            {
                eprintln!(
                    "warning: embeddings.bin has {} rows but the index has {} docs; \
                     ignoring stale vector sidecar (rebuild with --embed)",
                    store.num_docs(),
                    index.num_docs()
                );
                None
            }
            (_, e) => e,
        };
        // IVF and PQ are derived from embeddings.bin and carry their own row
        // counts; a build interrupted between writing the vectors and these
        // sidecars leaves ones that describe an older doc_id space.
        let vec_rows = embeddings.as_ref().map(|e| e.num_docs());
        let ivf = crate::ivf::IvfIndex::open(dir)
            .ok()
            .filter(|ivf| sidecar_rows_match("ivf.bin", ivf.num_docs(), vec_rows));
        let pq = crate::pq::PqIndex::open(dir)
            .ok()
            .filter(|pq| sidecar_rows_match("pq.bin", pq.num_docs(), vec_rows));
        let seg_stores = match &kind {
            IndexKind::Segmented(seg) => {
                let stores = seg
                    .segment_names()
                    .iter()
                    .enumerate()
                    .map(|(si, name)| {
                        let store = crate::embeddings::EmbeddingStore::open(&dir.join(name)).ok()?;
                        if store.num_docs() != seg.num_docs_in(si) {
                            eprintln!(
                                "warning: segment {name} embeddings have {} rows for {} docs; \
                                 ignoring stale vector sidecar",
                                store.num_docs(),
                                seg.num_docs_in(si)
                            );
                            return None;
                        }
                        Some(store)
                    })
                    .collect::<Vec<_>>();
                stores
                    .iter()
                    .any(Option::is_some)
                    .then_some(crate::hybrid::SegmentStores { stores })
            }
            IndexKind::Single(_) => None,
        };
        // Keys are needed for later compaction even when vectors themselves
        // are valid. An interrupted sidecar write must trigger repair too.
        let invalid_key_segments = match &kind {
            IndexKind::Segmented(seg) => seg.segment_names().iter().enumerate().map(|(si, name)| {
                !std::fs::metadata(dir.join(name).join("keys.bin"))
                    .is_ok_and(|m| m.is_file() && m.len() == u64::from(seg.num_docs_in(si)) * 8)
            }).collect(),
            IndexKind::Single(_) => Vec::new(),
        };
        Ok(Self {
            kind,
            seg_stores,
            invalid_key_segments,
            spell: OnceLock::new(),
            paths: OnceLock::new(),
            scopes: Mutex::new(Vec::new()),
            embeddings,
            ivf,
            pq,
        })
    }

    pub fn embeddings(&self) -> Option<&crate::embeddings::EmbeddingStore> {
        self.embeddings.as_ref()
    }

    /// Per-segment embedding stores, present only for segmented indexes
    /// that were built with embeddings.
    pub fn segment_stores(&self) -> Option<&crate::hybrid::SegmentStores> {
        self.seg_stores.as_ref()
    }

    /// IDs whose live vector or merge-key metadata is missing or invalid. The row scan is cached
    /// by each immutable store; lexical callers need not pay for it.
    pub fn invalid_embedding_ids(&self) -> Vec<String> {
        use crate::indexer::SearchableIndex as _;
        match &self.kind {
            IndexKind::Single(disk) => {
                let ids = self.embeddings.as_ref().map(|e| e.invalid_rows().to_vec())
                    .unwrap_or_else(|| (0..disk.num_docs() as u32).collect());
                ids.into_iter().map(|id| disk.doc_summary(id).id).collect()
            }
            IndexKind::Segmented(seg) => {
                let mut ids = Vec::new();
                for si in 0..seg.segment_names().len() {
                    let rows = if self.invalid_key_segments[si] {
                        (0..seg.num_docs_in(si)).collect()
                    } else {
                        self.seg_stores.as_ref().and_then(|s| s.stores[si].as_ref())
                            .map(|s| s.invalid_rows().to_vec())
                            .unwrap_or_else(|| (0..seg.num_docs_in(si)).collect())
                    };
                    ids.extend(rows.into_iter().filter(|&id| seg.is_live(si, id))
                        .map(|id| seg.doc_summary_in(si, id).id));
                }
                ids
            }
        }
    }

    /// Every live document's external id.
    pub fn live_ids(&self) -> Vec<String> {
        use crate::indexer::SearchableIndex as _;
        match &self.kind {
            IndexKind::Single(disk) => {
                (0..disk.num_docs() as u32).map(|id| disk.doc_summary(id).id).collect()
            }
            IndexKind::Segmented(seg) => (0..seg.segment_names().len())
                .flat_map(|si| {
                    (0..seg.num_docs_in(si))
                        .filter(move |&id| seg.is_live(si, id))
                        .map(move |id| seg.doc_summary_in(si, id).id)
                })
                .collect(),
        }
    }

    /// True when some form of vector search is available (single-index
    /// sidecar or per-segment stores).
    pub fn has_vectors(&self) -> bool {
        self.embeddings.is_some() || self.seg_stores.is_some()
    }

    pub fn ivf(&self) -> Option<&crate::ivf::IvfIndex> {
        self.ivf.as_ref()
    }

    pub fn pq(&self) -> Option<&crate::pq::PqIndex> {
        self.pq.as_ref()
    }

    pub fn kind(&self) -> &IndexKind {
        &self.kind
    }

    fn remove_stopwords(&self) -> bool {
        match &self.kind {
            IndexKind::Single(index) => index.remove_stopwords(),
            IndexKind::Segmented(index) => index.remove_stopwords(),
        }
    }

    fn code_mode(&self) -> bool {
        match &self.kind {
            IndexKind::Single(index) => {
                use crate::indexer::SearchableIndex as _;
                index.code_mode()
            }
            IndexKind::Segmented(index) => index.code_mode(),
        }
    }

    /// Global document frequency of a term (0 if it matches nothing).
    pub fn term_df(&self, term: &str) -> u32 {
        match &self.kind {
            IndexKind::Single(index) => index.term_df(term),
            IndexKind::Segmented(index) => index.term_df(term),
        }
    }

    /// Global document frequency accumulated in `u64` (matches production
    /// segmented BM25 IDF accumulation without `u32` overflow).
    pub fn term_df_u64(&self, term: &str) -> u64 {
        match &self.kind {
            IndexKind::Single(index) => index.term_df(term) as u64,
            IndexKind::Segmented(index) => index.term_df_u64(term),
        }
    }

    /// Returns true if `(segment, doc_id)` refers to a valid, live (non-tombstoned)
    /// document in this index.
    pub fn is_live_coord(&self, segment: usize, doc_id: u32) -> bool {
        use crate::indexer::SearchableIndex as _;
        match &self.kind {
            IndexKind::Single(disk) => segment == 0 && (doc_id as usize) < disk.num_docs(),
            IndexKind::Segmented(seg) => seg.is_live(segment, doc_id),
        }
    }

    /// Tokenize `query` with this index's exact indexing flags (`remove_stopwords`,
    /// `code_mode`), deduplicating while preserving first-seen order.
    pub fn tokenize_query_unique(&self, query: &str) -> Vec<String> {
        let tokenizer = Tokenizer::with_flags(self.remove_stopwords(), self.code_mode());
        let mut seen = std::collections::HashSet::new();
        tokenizer
            .tokenize(query)
            .into_iter()
            .filter(|t| seen.insert(t.clone()))
            .collect()
    }

    /// Global BM25 IDF for `term` under this index's live document count.
    /// Returns `0.0` when `num_docs == 0` or `df == 0`.
    pub fn global_term_idf(&self, term: &str) -> f32 {
        let n_docs = self.num_docs() as usize;
        if n_docs == 0 {
            return 0.0;
        }
        let df = self.term_df_u64(term) as usize;
        if df == 0 {
            0.0
        } else {
            crate::bm25::idf(n_docs, df)
        }
    }

    /// Look up exact per-document term presence and IDF coverage over live
    /// `docs` (`(segment, doc_id)`) for `terms_with_idf` using mmap'd postings
    /// lists (zero filesystem reads, deterministic `f64` IDF accumulation).
    /// Non-live (tombstoned) or out-of-range coordinates always return `(0, 0.0)`.
    /// Returns `(matched_term_count, matched_idf_sum)` aligned with `docs`.
    pub fn query_term_coverage(
        &self,
        terms_with_idf: &[(String, f32)],
        docs: &[(usize, u32)],
    ) -> Vec<(u32, f64)> {
        use crate::indexer::SearchableIndex as _;
        let n = docs.len();
        let mut out = vec![(0u32, 0.0f64); n];
        if n == 0 || terms_with_idf.is_empty() {
            return out;
        }
        // Group live candidate indices by segment, sorted ascending by doc_id.
        let mut by_seg: std::collections::BTreeMap<usize, Vec<(u32, usize)>> =
            std::collections::BTreeMap::new();
        for (orig_idx, &(seg, doc_id)) in docs.iter().enumerate() {
            if self.is_live_coord(seg, doc_id) {
                by_seg.entry(seg).or_default().push((doc_id, orig_idx));
            }
        }
        if by_seg.is_empty() {
            return out;
        }
        for list in by_seg.values_mut() {
            list.sort_unstable_by_key(|&(doc_id, _)| doc_id);
        }

        let mut tfs = vec![0u32; n];
        let mut block_buf = Vec::with_capacity(crate::postings::DEFAULT_BLOCK_SIZE);
        for (term, idf) in terms_with_idf {
            tfs.fill(0);
            match &self.kind {
                IndexKind::Single(disk) => {
                    if let Some(sorted) = by_seg.get(&0) {
                        if let Some(tp) = disk.term_postings(term) {
                            tp.lookup_tfs_sorted(sorted, &mut tfs, &mut block_buf);
                        }
                    }
                }
                IndexKind::Segmented(seg) => {
                    for (&si, sorted) in &by_seg {
                        if let Some(tp) = seg.term_postings_in(si, term) {
                            tp.lookup_tfs_sorted(sorted, &mut tfs, &mut block_buf);
                        }
                    }
                }
            }
            let idf64 = *idf as f64;
            for (i, &tf) in tfs.iter().enumerate() {
                if tf > 0 {
                    out[i].0 += 1;
                    out[i].1 += idf64;
                }
            }
        }
        out
    }

    /// The spelling corrector, built from the full vocabulary on first use.
    fn corrector(&self) -> &SpellCorrector {
        self.spell.get_or_init(|| {
            let mut dfs: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
            match &self.kind {
                IndexKind::Single(index) => index.for_each_term(|t, df| {
                    dfs.insert(t.to_owned(), df);
                }),
                // A term recurs once per segment; sum to the global df.
                IndexKind::Segmented(index) => index.for_each_term(|t, df| {
                    *dfs.entry(t.to_owned()).or_insert(0) += df;
                }),
            }
            SpellCorrector::build(dfs)
        })
    }

    pub fn search(&self, query: &str, k: usize) -> SearchOutcome {
        self.search_scoped(query, k, None)
    }

    /// As [`Self::search`], restricted to a [`DocScope`] built by
    /// [`Self::scope`] on this same index: the exact top-k among in-scope
    /// documents, not a global top-k filtered afterwards.
    pub fn search_scoped(&self, query: &str, k: usize, scope: Option<&DocScope>) -> SearchOutcome {
        // Rewrite only terms that match nothing, correcting toward the
        // closest known vocabulary term. Clean queries pay one df lookup
        // per term and never build the corrector.
        let tokenizer = Tokenizer::with_flags(self.remove_stopwords(), self.code_mode());
        let mut terms: Vec<String> = Vec::new();
        for token in tokenizer.tokenize(query) {
            if !terms.contains(&token) {
                terms.push(token);
            }
        }
        let mut rewritten = Vec::with_capacity(terms.len());
        let mut changed = false;
        for term in &terms {
            if self.term_df(term) == 0 {
                if let Some(fix) = self.corrector().correct(term) {
                    rewritten.push(fix.to_owned());
                    changed = true;
                    continue;
                }
            }
            rewritten.push(term.clone());
        }

        if changed {
            let new_query = rewritten.join(" ");
            let mut outcome = self.search_raw_scoped(&new_query, k, scope);
            outcome.corrected = Some(new_query);
            outcome
        } else {
            self.search_raw_scoped(query, k, scope)
        }
    }

    pub(crate) fn search_raw(&self, query: &str, k: usize) -> SearchOutcome {
        self.search_raw_scoped(query, k, None)
    }

    fn search_raw_scoped(&self, query: &str, k: usize, scope: Option<&DocScope>) -> SearchOutcome {
        match (&self.kind, scope) {
            (IndexKind::Single(index), None) => search(index.as_ref(), query, k),
            (IndexKind::Single(index), Some(scope)) => search(
                &Scoped {
                    inner: index.as_ref(),
                    allowed: scope.segment_bits(0),
                },
                query,
                k,
            ),
            (IndexKind::Segmented(index), _) => index.search_scoped(query, k, scope),
        }
    }

    /// The scope of every live document whose path `accept`s. The
    /// predicate sees repo-relative paths such as `src/searcher.rs`.
    ///
    /// The first scoped query on this handle pays one pass over the doc
    /// store to learn where each file's chunks live; every later scope is
    /// one predicate call per file plus bit fills. The evaluators then seek
    /// past hidden documents, so a scoped query does less work than an
    /// unscoped one. The handle is reopened whenever the index changes,
    /// which discards the map with it.
    pub fn scope(&self, accept: &(dyn Fn(&str) -> bool + Sync)) -> DocScope {
        let paths = self.paths.get_or_init(|| match &self.kind {
            IndexKind::Single(index) => {
                use crate::indexer::SearchableIndex as _;
                let n = index.num_docs() as u32;
                crate::scope::PathIndex::build(&[n], &|_, range, f| index.for_each_doc_id_in(range, f))
            }
            IndexKind::Segmented(index) => index.path_index(),
        });
        match &self.kind {
            IndexKind::Single(_) => paths.scope(accept, &|_| &[]),
            IndexKind::Segmented(index) => index.scope_with(paths, accept),
        }
    }

    /// [`Self::scope`] for a path glob (`src/**`, `**/*.{tex,rs}`), resolved
    /// once per handle: an agent's burst of scoped queries repeats one glob,
    /// and matching it against every file is most of a scoped query's
    /// remaining cost. Returns whether the scope was already resolved.
    pub fn scope_for_glob(&self, glob: &str) -> (Arc<DocScope>, bool) {
        let mut cache = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = cache.iter().position(|(g, _)| g == glob) {
            let entry = cache.remove(pos);
            let scope = entry.1.clone();
            cache.push(entry);
            return (scope, true);
        }
        let matches = crate::repo::path_glob_matcher(glob);
        let scope = Arc::new(self.scope(&|path: &str| matches(path)));
        if cache.len() >= SCOPE_CACHE_ENTRIES {
            cache.remove(0);
        }
        cache.push((glob.to_string(), scope.clone()));
        (scope, false)
    }

    pub(crate) fn query_postings(&self, query: &str) -> u64 {
        let tokenizer = Tokenizer::with_flags(self.remove_stopwords(), self.code_mode());
        let terms: std::collections::HashSet<_> = tokenizer.tokenize(query).into_iter().collect();
        terms.iter().map(|t| self.term_df(t) as u64).sum()
    }

    pub fn num_docs(&self) -> u64 {
        match &self.kind {
            IndexKind::Single(index) => {
                use crate::indexer::SearchableIndex as _;
                index.num_docs() as u64
            }
            IndexKind::Segmented(index) => index.num_docs_live(),
        }
    }

    pub fn size_bytes(&self) -> u64 {
        match &self.kind {
            IndexKind::Single(index) => index.size_bytes(),
            IndexKind::Segmented(index) => index.size_bytes(),
        }
    }

    pub fn as_single(&self) -> Option<&crate::storage::DiskIndex> {
        match &self.kind {
            IndexKind::Single(index) => Some(index.as_ref()),
            IndexKind::Segmented(_) => None,
        }
    }
}

/// Exact BM25 top-k as internal doc_ids (used by hybrid reranking).
pub fn search_hits<I: SearchableIndex + ?Sized>(
    index: &I,
    query: &str,
    k: usize,
) -> (Vec<crate::block_max_wand::SearchHit>, SearchStats, f64) {
    let terms = query_terms(index, query);
    let start = Instant::now();
    let (hits, stats) = if terms.len() >= MAXSCORE_MIN_TERMS {
        maxscore::search(index, &terms, k)
    } else {
        block_max_wand::search(index, &terms, k)
    };
    let took_ms = start.elapsed().as_secs_f64() * 1000.0;
    (hits, stats, took_ms)
}

/// Run a query through Block-Max WAND and resolve internal doc_ids to
/// external document metadata.
pub fn search<I: SearchableIndex + ?Sized>(index: &I, query: &str, k: usize) -> SearchOutcome {
    let (hits, stats, took_ms) = search_hits(index, query, k);

    let results = hits
        .into_iter()
        .map(|hit| {
            let summary = index.doc_summary(hit.doc_id);
            SearchResult {
                id: summary.id,
                score: hit.score,
                title: summary.title,
            }
        })
        .collect();

    SearchOutcome {
        results,
        stats,
        took_ms,
        corrected: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::{build_index, Index, InputDoc};
    use crate::postings::DEFAULT_BLOCK_SIZE;
    use crate::reorder::ReorderStrategy;

    fn index() -> Index {
        let docs = vec![
            InputDoc {
                id: "doc-0".into(),
                title: "Cheap pizza in Montreal".into(),
                body: "The best cheap pizza montreal has to offer".into(),
            },
            InputDoc {
                id: "doc-1".into(),
                title: "Sushi guide".into(),
                body: "Fresh sushi downtown".into(),
            },
        ];
        build_index(&docs, true, DEFAULT_BLOCK_SIZE, ReorderStrategy::None)
    }

    #[test]
    fn deduplicates_query_terms() {
        let index = index();
        assert_eq!(
            query_terms(&index, "pizza Pizza PIZZA cheap"),
            vec!["pizza", "cheap"]
        );
    }

    #[test]
    fn resolves_external_ids() {
        let index = index();
        let outcome = search(&index, "cheap pizza montreal", 10);
        assert_eq!(outcome.results.len(), 1);
        assert_eq!(outcome.results[0].id, "doc-0");
        assert_eq!(outcome.results[0].title, "Cheap pizza in Montreal");
        assert!(outcome.results[0].score > 0.0);
        assert_eq!(outcome.stats.num_query_terms, 3);
    }

    #[test]
    fn empty_or_unknown_query_returns_no_results() {
        let index = index();
        assert!(search(&index, "", 10).results.is_empty());
        assert!(search(&index, "zebra unicorn", 10).results.is_empty());
    }
}
