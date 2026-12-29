//! One vector space for words and meaning.
//!
//! Every document is one vector with two blocks: its sparse BM25(F) impacts,
//! stored in the inverted index, and its dense CodeRankEmbed row. A query has
//! the same two blocks (term idfs, query embedding), and the score is their
//! inner product, with the lexical block scaled so that the best lexical
//! match of this query is worth 1:
//!
//! ```text
//! score = (1 - alpha) * cosine + alpha * bm25 / best_bm25
//! ```
//!
//! There are no per-retriever candidate lists to merge: [Lexical] holds the
//! sparse product for every document, and [search] adds the dense product
//! while scanning. Docs: docs/one-vector.md.

use crate::block_max_wand::SearchStats;
use crate::embeddings::EmbeddingStore;
use crate::scope::DocScope;
use crate::searcher::AnyIndex;
use rayon::prelude::*;
use std::collections::HashSet;

/// A scored document, addressed by (segment, segment-local doc_id).
#[derive(Debug, Clone)]
pub struct Hit {
    pub segment: usize,
    pub doc_id: u32,
    pub score: f32,
    pub bm25: f32,
    pub semantic: f32,
    pub has_sem_store: bool,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct VectorSearchStats {
    pub distance_computations: usize,
    pub graph_segments: usize,
    pub exact_segments: usize,
    pub graph_fallbacks: usize,
    /// Segments scanned with lossless pruning, and the vectors it skipped.
    pub ivf_segments: usize,
    pub ivf_skipped: usize,
}

/// A graph search evaluates roughly this many vectors anyway, so a scope that
/// leaves no more documents than this in a segment is scanned exactly.
pub const SMALL_SCOPE_EXACT_LIMIT: usize = 2048;

/// The sparse half of the inner product, for every document.
#[derive(Default)]
pub struct Lexical {
    /// BM25 score by segment and doc_id. An empty segment reads as zeros.
    scores: Vec<Vec<f32>>,
    best: f32,
    pub stats: SearchStats,
}

impl Lexical {
    /// Multiply the query's idf vector with the inverted index. Documents that
    /// are not `live` score 0 and do not influence the scale.
    pub fn score(index: &AnyIndex, query: &str, live: &(dyn Fn(usize, u32) -> bool + Sync)) -> Self {
        use crate::indexer::SearchableIndex as _;
        let avg_doc_len = index.avg_doc_len();
        let terms: Vec<(String, f32)> = index
            .tokenize_query_unique(query)
            .into_iter()
            .map(|t| {
                let idf = index.global_term_idf(&t);
                (t, idf)
            })
            .collect();
        let parts: Vec<_> = (0..index.num_segments())
            .into_par_iter()
            .map(|si| {
                let disk = index.segment(si);
                // Summed in f64 like the pruned evaluators, so both rank alike.
                let mut sums = vec![0f64; disk.num_docs()];
                let mut stats = SearchStats::default();
                let mut buf = Vec::new();
                for (term, idf) in &terms {
                    if let Some(p) = disk.term_postings_with(term, *idf, avg_doc_len) {
                        p.accumulate(|doc| disk.doc_len(doc), &mut sums, &mut buf);
                        stats.num_postings_visited += p.df;
                        stats.num_blocks_visited += p.num_blocks();
                    }
                }
                let mut scores: Vec<f32> = sums.into_iter().map(|s| s as f32).collect();
                let mut best = 0f32;
                for (doc, s) in scores.iter_mut().enumerate() {
                    if *s > 0.0 {
                        if live(si, doc as u32) {
                            stats.num_docs_scored += 1;
                            best = best.max(*s);
                        } else {
                            *s = 0.0;
                        }
                    }
                }
                (scores, best, stats)
            })
            .collect();
        let mut out = Self::default();
        out.stats.num_query_terms = terms.len();
        out.stats.num_docs_total = index.num_docs() as usize;
        for (scores, best, stats) in parts {
            out.scores.push(scores);
            out.best = out.best.max(best);
            out.stats.num_postings_visited += stats.num_postings_visited;
            out.stats.num_blocks_visited += stats.num_blocks_visited;
            out.stats.num_docs_scored += stats.num_docs_scored;
        }
        out
    }

    fn segment(&self, segment: usize) -> &[f32] {
        self.scores.get(segment).map_or(&[], Vec::as_slice)
    }

    /// The best `k` matches of one segment, best first.
    fn top(&self, segment: usize, k: usize) -> Vec<Ranked> {
        let mut rows: Vec<Ranked> = (0u32..)
            .zip(self.segment(segment))
            .filter(|(_, s)| **s > 0.0)
            .map(|(doc, s)| (*s, segment, doc))
            .collect();
        keep_top(&mut rows, k, by_rank);
        rows
    }
}

type Ranked = (f32, usize, u32);

fn by_rank(a: &Ranked, b: &Ranked) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2)))
}

fn by_score(a: &Hit, b: &Hit) -> std::cmp::Ordering {
    by_rank(&(a.score, a.segment, a.doc_id), &(b.score, b.segment, b.doc_id))
}

/// Keep the best `k` rows, sorted: O(n) selection, then a sort of survivors.
fn keep_top<T>(rows: &mut Vec<T>, k: usize, cmp: impl Fn(&T, &T) -> std::cmp::Ordering) {
    if k == 0 {
        rows.clear();
    } else if rows.len() > k {
        rows.select_nth_unstable_by(k - 1, &cmp);
        rows.truncate(k);
    }
    rows.sort_unstable_by(cmp);
}

#[derive(Clone, Copy)]
pub struct Params {
    /// Weight of the lexical block; 0 is purely semantic.
    pub alpha: f32,
    /// How many documents to return.
    pub pool: usize,
    /// HNSW search width.
    pub ef: usize,
    /// Scan every vector, ignoring graphs.
    pub exact: bool,
    /// Skip vectors that provably cannot reach the results, in segments that
    /// have IVF data. Same hits as `exact`; graphs are ignored too.
    pub ivf: bool,
}

/// The best `pool` documents by joint score. `live` decides eligibility
/// (tombstones and scope); `scope` only tells how many documents it leaves.
///
/// Exact, except in segments with an HNSW graph (unless `exact` or `ivf`): there the documents scored are
/// the graph's nearest vectors plus the segment's best lexical matches.
pub fn search(
    stores: &[Option<EmbeddingStore>],
    lexical: &Lexical,
    live: &(dyn Fn(usize, u32) -> bool + Sync),
    scope: Option<&DocScope>,
    query: &[f32],
    p: Params,
) -> (Vec<Hit>, VectorSearchStats) {
    let mut stats = VectorSearchStats::default();
    if p.pool == 0 {
        return (Vec::new(), stats);
    }
    let alpha = if p.alpha.is_finite() { p.alpha.clamp(0.0, 1.0) } else { 0.0 };
    let unit = if lexical.best > 0.0 { alpha / lexical.best } else { 0.0 };
    let hit = |segment: usize, doc_id: u32| {
        let bm25 = lexical.segment(segment).get(doc_id as usize).copied().unwrap_or(0.0);
        let store = stores[segment].as_ref();
        let semantic = store.map_or(0.0, |s| s.cosine(doc_id, query));
        Hit {
            segment,
            doc_id,
            score: (1.0 - alpha) * semantic + unit * bm25,
            bm25,
            semantic,
            has_sem_store: store.is_some(),
        }
    };
    // Top rows of one batch of documents.
    let score = |segment: usize, docs: &mut dyn Iterator<Item = u32>| {
        let mut rows: Vec<Hit> = docs
            .map(|doc| hit(segment, doc))
            .filter(|h| h.has_sem_store || (alpha > 0.0 && h.bm25 > 0.0))
            .collect();
        let scored = if stores[segment].is_some() { rows.len() } else { 0 };
        keep_top(&mut rows, p.pool, by_score);
        (rows, scored)
    };

    let matched = |si: usize| scope.map_or(usize::MAX, |s| s.segment_matched(si));
    let routed: Vec<_> = (0..stores.len())
        .into_par_iter()
        .filter(|&si| !p.exact && !p.ivf && matched(si) > SMALL_SCOPE_EXACT_LIMIT)
        .filter_map(|si| {
            let store = stores[si].as_ref()?;
            let found = store.hnsw()?.search(store, query, p.pool, p.ef, &|id| live(si, id));
            let mut docs: Vec<u32> = found.hits.iter().map(|h| h.doc_id).collect();
            if alpha > 0.0 {
                docs.extend(lexical.top(si, p.pool).iter().map(|r| r.2).filter(|&doc| live(si, doc)));
                docs.sort_unstable();
                docs.dedup();
            }
            Some((si, score(si, &mut docs.into_iter()), found.distance_computations, found.exact_fallback))
        })
        .collect();

    // Documents in batches, highest possible score first. After each batch only
    // those that could still displace a result remain.
    let prune = |si: usize| {
        let bounds = stores[si].as_ref()?.ivf()?.bounds(query);
        let words = lexical.segment(si);
        let mut todo: Vec<(f32, u32)> = (0u32..)
            .zip(bounds)
            .filter(|(doc, _)| live(si, *doc))
            .map(|(doc, cosine)| {
                let bm25 = words.get(doc as usize).copied().unwrap_or(0.0);
                ((1.0 - alpha) * cosine + unit * bm25, doc)
            })
            .collect();
        let (total, mut scored) = (todo.len(), 0);
        let mut rows = Vec::new();
        let mut batch = p.pool.max(1024);
        while !todo.is_empty() {
            let rest = if batch < todo.len() {
                todo.select_nth_unstable_by(batch - 1, |a, b| b.0.total_cmp(&a.0));
                todo.split_off(batch)
            } else {
                Vec::new()
            };
            let parts: Vec<_> =
                todo.par_chunks(512).map(|docs| score(si, &mut docs.iter().map(|d| d.1))).collect();
            for (r, s) in parts {
                rows.extend(r);
                scored += s;
            }
            keep_top(&mut rows, p.pool, by_score);
            // Ties are kept: the scan would break them by position.
            let worst = rows.get(p.pool - 1).map_or(f32::NEG_INFINITY, |h| h.score);
            todo = rest;
            todo.retain(|&(bound, _)| bound >= worst);
            batch *= 2;
        }
        Some((si, (rows, scored), total - scored))
    };
    let pruned: Vec<_> = (0..stores.len())
        .into_par_iter()
        .filter(|&si| p.ivf && !p.exact && matched(si) > 0)
        .filter_map(prune)
        .collect();

    // Parallelism is over fixed-size doc ranges, not segments: after a merge
    // the index is one big segment.
    const SCAN_CHUNK: usize = 4096;
    let done: HashSet<usize> = routed.iter().map(|r| r.0).chain(pruned.iter().map(|r| r.0)).collect();
    let mut ranges = Vec::new();
    for (si, store) in stores.iter().enumerate() {
        if done.contains(&si) || matched(si) == 0 {
            continue;
        }
        stats.exact_segments += usize::from(store.is_some());
        let n = store.as_ref().map_or(lexical.segment(si).len(), |s| s.num_docs() as usize);
        ranges.extend((0..n).step_by(SCAN_CHUNK).map(|at| (si, at as u32..(at + SCAN_CHUNK).min(n) as u32)));
    }
    let mut parts: Vec<_> = ranges
        .into_par_iter()
        .map(|(si, range)| score(si, &mut range.filter(|&doc| live(si, doc))))
        .collect();
    for (_, part, routing, fallback) in routed {
        stats.graph_segments += 1;
        stats.graph_fallbacks += usize::from(fallback);
        stats.distance_computations += routing;
        parts.push(part);
    }
    for (_, part, skipped) in pruned {
        stats.ivf_segments += 1;
        stats.ivf_skipped += skipped;
        parts.push(part);
    }

    let mut rows = Vec::new();
    for (r, scored) in parts {
        rows.extend(r);
        stats.distance_computations += scored;
    }
    keep_top(&mut rows, p.pool, by_score);
    (rows, stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::{l2_normalize, write_f16};
    use crate::hnsw::HnswIndex;

    const ALL: Params = Params { alpha: 0.25, pool: 10, ef: 128, exact: false, ivf: false };

    fn store(vectors: &[Vec<f32>]) -> (tempfile::TempDir, EmbeddingStore) {
        let dir = tempfile::tempdir().unwrap();
        write_f16(dir.path(), vectors[0].len() as u32, vectors).unwrap();
        let store = EmbeddingStore::open(dir.path()).unwrap();
        (dir, store)
    }

    fn lexical(scores: Vec<Vec<f32>>) -> Lexical {
        let best = scores.iter().flatten().copied().fold(0.0, f32::max);
        Lexical { scores, best, ..Lexical::default() }
    }

    /// Deterministic unit vectors.
    fn vectors(n: usize, dim: usize) -> Vec<Vec<f32>> {
        let mut s = 7u64;
        (0..n)
            .map(|_| {
                let mut v: Vec<f32> = (0..dim)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
                    })
                    .collect();
                l2_normalize(&mut v);
                v
            })
            .collect()
    }

    #[test]
    fn score_is_one_inner_product_over_both_blocks() {
        let (_dir, s) = store(&[vec![1.0, 0.0], vec![0.0, 1.0], vec![0.6, 0.8]]);
        // Doc 1 is the best lexical match, doc 2 half as good, doc 0 no match.
        let lex = lexical(vec![vec![0.0, 8.0, 4.0]]);
        let stores = [Some(s)];
        let run = |alpha| search(&stores, &lex, &|_, _| true, None, &[1.0, 0.0], Params { alpha, ..ALL }).0;
        let hits = run(0.25);
        for h in &hits {
            let want = 0.75 * [1.0, 0.0, 0.6][h.doc_id as usize] + 0.25 * [0.0, 1.0, 0.5][h.doc_id as usize];
            assert!((h.score - want).abs() < 1e-3, "{h:?}");
        }
        assert_eq!(hits.iter().map(|h| h.doc_id).collect::<Vec<_>>(), [0, 2, 1]);
        // Either end of alpha is one block alone; bad values fall back to semantic.
        assert_eq!(run(1.0)[0].doc_id, 1);
        for alpha in [0.0, -3.0, f32::NAN] {
            assert!(run(alpha).iter().all(|h| h.score == h.semantic));
        }
        // Without a lexical weight, a document needs a vector to be found.
        let hits = search(&[None], &lex, &|_, _| true, None, &[1.0, 0.0], Params { alpha: 0.0, ..ALL }).0;
        assert!(hits.is_empty());
        assert!(search(&stores, &lex, &|_, _| true, None, &[1.0, 0.0], Params { pool: 0, ..ALL }).0.is_empty());
    }

    #[test]
    fn parallel_scan_matches_an_exhaustive_sort() {
        // Cross the 4096-row boundaries, repeat scores, delete rows, and leave
        // one segment without vectors: only its lexical matches can appear.
        let rows: Vec<Vec<f32>> = (0..9000)
            .map(|i| {
                let mut v = vec![(i % 31) as f32, 1.0];
                l2_normalize(&mut v);
                v
            })
            .collect();
        let (_a, a) = store(&rows);
        let (_b, b) = store(&rows[..5000]);
        let words = |n: usize| (0..n).map(|i| if i % 3 == 0 { (i % 17) as f32 } else { 0.0 }).collect();
        let lex = lexical(vec![words(9000), words(40), words(5000)]);
        let stores = [Some(a), None, Some(b)];
        let live = |si: usize, doc: u32| (doc as usize + si) % 7 != 0;
        let query = [0.6, 0.8];
        let mut expected: Vec<Ranked> = Vec::new();
        for (si, words) in lex.scores.iter().enumerate() {
            for (doc, bm25) in words.iter().enumerate().filter(|(d, _)| live(si, *d as u32)) {
                let cos = stores[si].as_ref().map(|s| s.cosine(doc as u32, &query));
                if cos.is_some() || *bm25 > 0.0 {
                    expected.push((0.75 * cos.unwrap_or(0.0) + 0.25 / lex.best * bm25, si, doc as u32));
                }
            }
        }
        expected.sort_by(by_rank);
        for pool in [1, 10, 200, 4096, 20000] {
            let (hits, stats) = search(&stores, &lex, &live, None, &query, Params { pool, ..ALL });
            let got: Vec<Ranked> = hits.iter().map(|h| (h.score, h.segment, h.doc_id)).collect();
            assert_eq!(got, expected[..pool.min(expected.len())], "pool={pool}");
            assert_eq!((stats.exact_segments, stats.graph_segments), (2, 0));
        }
        assert!(search(&stores, &Lexical::default(), &|_, _| false, None, &query, ALL).0.is_empty());
    }

    #[test]
    fn ivf_returns_exactly_what_the_scan_returns() {
        // Clustered rows with exact duplicates (ties), a second segment
        // without IVF data, deleted rows, and a graph that must be ignored.
        let centers = vectors(12, 32);
        let noise = vectors(6000, 32);
        let rows: Vec<Vec<f32>> = (0..6000)
            .map(|i| {
                let i = i % 5500;
                let mut v: Vec<f32> = centers[i % 12].iter().zip(&noise[i]).map(|(c, n)| c + 0.3 * n).collect();
                l2_normalize(&mut v);
                v
            })
            .collect();
        let (dir, a) = store(&rows);
        crate::ivf::IvfIndex::build(&a).unwrap().save(dir.path()).unwrap();
        HnswIndex::build(&a).unwrap().save(dir.path()).unwrap();
        let (_b, b) = store(&rows[..700]);
        let stores = [Some(EmbeddingStore::open(dir.path()).unwrap()), Some(b)];
        let words = |n: usize| (0..n).map(|i| if i % 5 == 0 { (i % 23) as f32 } else { 0.0 }).collect();
        let lex = lexical(vec![words(6000), words(700)]);
        let live = |si: usize, doc: u32| (doc as usize + si) % 7 != 0;
        let mut skipped = 0;
        for query in [&rows[0], &rows[77], &noise[4], &centers[3]] {
            for alpha in [0.0, 0.25, 0.7, 1.0] {
                for pool in [1, 10, 400, 9000] {
                    let p = Params { alpha, pool, ivf: true, ..ALL };
                    let (fast, work) = search(&stores, &lex, &live, None, query, p);
                    let (scan, _) = search(&stores, &lex, &live, None, query, Params { exact: true, ..p });
                    let key = |h: &Hit| (h.segment, h.doc_id, h.score.to_bits());
                    assert_eq!(fast.iter().map(key).collect::<Vec<_>>(), scan.iter().map(key).collect::<Vec<_>>());
                    assert_eq!((work.ivf_segments, work.exact_segments, work.graph_segments), (1, 1, 0));
                    skipped += work.ivf_skipped;
                }
            }
        }
        assert!(skipped > 0);
    }

    #[test]
    fn graph_segments_score_like_the_scan_and_keep_lexical_matches() {
        let data = vectors(600, 32);
        let (dir, s) = store(&data);
        HnswIndex::build(&s).unwrap().save(dir.path()).unwrap();
        let stores = [Some(EmbeddingStore::open(dir.path()).unwrap()), None];
        let query = &data[5];
        // The strongest lexical match is the vector farthest from the query.
        let far = (0..600).min_by(|&a, &b| s.cosine(a, query).total_cmp(&s.cosine(b, query))).unwrap();
        let mut words = vec![0.0; 600];
        words[far as usize] = 3.0;
        words[7] = 1.0;
        let lex = lexical(vec![words]);
        let live = |_, doc: u32| doc % 5 != 4;
        let p = Params { alpha: 0.6, ..ALL };
        let (graph, routed) = search(&stores, &lex, &live, None, query, p);
        let (scan, exact) = search(&stores, &lex, &live, None, query, Params { exact: true, ..p });
        let rows = |hits: &[Hit]| hits.iter().map(|h| (h.doc_id, h.score)).collect::<Vec<_>>();
        assert_eq!(rows(&graph)[..5], rows(&scan)[..5]);
        assert!(live(0, far) == graph.iter().any(|h| h.doc_id == far));
        assert_eq!((routed.graph_segments, routed.exact_segments), (1, 0));
        assert_eq!((exact.graph_segments, exact.exact_segments), (0, 1));
        assert_eq!(exact.distance_computations, 480);
    }
}
