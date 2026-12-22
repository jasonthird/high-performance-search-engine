//! Shared inverted-index `doc_id`s: BM25 postings and CodeRankEmbed rows.
//!
//! Two query modes, no ANN:
//!
//! - [`rerank`]: lexical first-stage, cosine only on those hits.
//! - [`merge_retrieve`]: cosine over **every** stored vector (embedding is
//!   the retriever), with BM25 as a helper signal on the same doc_ids.

use crate::block_max_wand::SearchHit;
use crate::embeddings::EmbeddingStore;
use crate::ivf::IvfIndex;
use crate::pq::PqIndex;

#[derive(Debug, Clone, Copy)]
pub enum Fusion {
    /// `alpha * norm(bm25) + (1 - alpha) * cosine` (per-query min-max BM25).
    Weighted { alpha: f32 },
    /// `alpha * (bm25 / (bm25 + bm25_k)) + (1 - alpha) * cosine` (saturating
    /// absolute BM25 normalization: weak filler hits stay near 0 while rare
    /// exact identifier hits saturate smoothly toward 1).
    Saturated { alpha: f32, bm25_k: f32 },
    /// Classic Reciprocal Rank Fusion (Cormack et al., 2009), normalized onto
    /// `[0, 1]`: `(k + 1) * (0.5 / (k + bm25_rank) + 0.5 / (k + sem_rank))`.
    /// Multiplying by `(k + 1)` is strictly order-preserving and aligns scores
    /// with `[0, 1]` post-processing boosts and demotions.
    Rrf { k: f32 },
    /// Weighted Reciprocal Rank Fusion onto `[0, 1]`:
    /// `(k + 1) * (alpha / (k + bm25_rank) + (1 - alpha) / (k + sem_rank))`.
    WeightedRrf { k: f32, alpha: f32 },
}

#[inline]
fn sanitize_rrf_k(k: f32) -> f32 {
    if k.is_finite() { k.max(0.0) } else { 60.0 }
}

#[inline]
fn sanitize_alpha(alpha: f32, default: f32) -> f32 {
    if alpha.is_finite() { alpha.clamp(0.0, 1.0) } else { default }
}

#[inline]
fn rrf_params(fusion: Fusion) -> Option<(f32, f32)> {
    match fusion {
        Fusion::Rrf { k } => Some((sanitize_rrf_k(k), 0.5)),
        Fusion::WeightedRrf { k, alpha } => Some((sanitize_rrf_k(k), sanitize_alpha(alpha, 0.5))),
        Fusion::Weighted { .. } | Fusion::Saturated { .. } => None,
    }
}

/// Descending score comparator that puts finite numbers strictly ahead of NaN/±∞.
#[inline]
fn cmp_score_desc(a: f32, b: f32) -> std::cmp::Ordering {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => b.total_cmp(&a),
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (false, false) => std::cmp::Ordering::Equal,
    }
}

impl Fusion {
    pub fn weighted(alpha: f32) -> Self {
        Self::Weighted { alpha: sanitize_alpha(alpha, 0.0) }
    }

    pub fn saturated(alpha: f32, bm25_k: f32) -> Self {
        let a = sanitize_alpha(alpha, 0.0);
        let k = if bm25_k.is_finite() { bm25_k.max(0.1) } else { 10.0 };
        Self::Saturated { alpha: a, bm25_k: k }
    }

    /// Classic unweighted RRF (`alpha = 0.5`), normalized onto `[0, 1]`.
    pub fn rrf(k: f32) -> Self {
        Self::Rrf { k: sanitize_rrf_k(k) }
    }

    /// Weighted RRF with BM25 weight `alpha` and semantic weight `1 - alpha`,
    /// normalized onto `[0, 1]`.
    pub fn weighted_rrf(k: f32, alpha: f32) -> Self {
        Self::WeightedRrf {
            k: sanitize_rrf_k(k),
            alpha: sanitize_alpha(alpha, 0.5),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HybridHit {
    pub doc_id: u32,
    pub score: f32,
    pub bm25: f32,
    pub semantic: f32,
}

/// Rerank BM25 hits with cosine against precomputed document embeddings.
///
/// `query` must be L2-normalized and of length `embeddings.dim()`.
pub fn rerank(
    bm25_hits: &[SearchHit],
    embeddings: &EmbeddingStore,
    query: &[f32],
    fusion: Fusion,
    k: usize,
) -> Vec<HybridHit> {
    if bm25_hits.is_empty() || k == 0 {
        return Vec::new();
    }

    let mut rows: Vec<HybridHit> = bm25_hits
        .iter()
        .map(|h| HybridHit {
            doc_id: h.doc_id,
            score: 0.0,
            bm25: h.score,
            semantic: embeddings.cosine(h.doc_id, query),
        })
        .collect();
    fuse_and_truncate(&mut rows, fusion, k)
}

/// Embedding-first retrieval with BM25 as a helper, same `doc_id`s.
///
/// Takes the top `pool` encoder neighbors over **all** stored vectors
/// (brute-force mmap scan, no ANN) and unions them with the BM25 hit
/// list. Docs the encoder found that WAND never saw still compete.
/// BM25 is a bonus, not a gate.
pub fn merge_retrieve(
    bm25_hits: &[SearchHit],
    embeddings: &EmbeddingStore,
    query: &[f32],
    fusion: Fusion,
    k: usize,
    pool: usize,
) -> Vec<HybridHit> {
    merge_retrieve_ivf(bm25_hits, embeddings, query, fusion, k, pool, None, 0, None)
}

/// Like [`merge_retrieve`], but the encoder side probes IVF cluster lists
/// (the same inverted-file shape as BM25 postings) instead of scanning
/// every vector. `nprobe == 0` uses the index default.
#[allow(clippy::too_many_arguments)]
pub fn merge_retrieve_ivf(
    bm25_hits: &[SearchHit],
    embeddings: &EmbeddingStore,
    query: &[f32],
    fusion: Fusion,
    k: usize,
    pool: usize,
    ivf: Option<&IvfIndex>,
    nprobe: usize,
    pq: Option<&PqIndex>,
) -> Vec<HybridHit> {
    merge_retrieve_ivf_filtered(bm25_hits, embeddings, query, fusion, k, pool, ivf, nprobe, pq, None)
}

/// Full Stage-1 fusion output preserving per-list ranks and store presence for
/// canonical Stage-2A LTR feature extraction without cross-chunk proxies.
#[derive(Debug, Clone)]
pub struct DetailedHit {
    pub segment: usize,
    pub doc_id: u32,
    pub score: f32,
    pub bm25: f32,
    pub semantic: f32,
    pub bm25_rank: u32,
    pub sem_rank: u32,
    pub has_sem_store: bool,
}

/// As [`merge_retrieve_ivf_filtered`], returning full [`DetailedHit`] records
/// with exact 1-based BM25 and semantic list ranks (`0` = absent).
#[allow(clippy::too_many_arguments)]
pub fn merge_retrieve_ivf_filtered_detailed(
    bm25_hits: &[SearchHit],
    embeddings: &EmbeddingStore,
    query: &[f32],
    fusion: Fusion,
    k: usize,
    pool: usize,
    ivf: Option<&IvfIndex>,
    nprobe: usize,
    pq: Option<&PqIndex>,
    accept: Option<&dyn Fn(u32) -> bool>,
) -> Vec<DetailedHit> {
    if k == 0 {
        return Vec::new();
    }
    let sem_pool = if k == usize::MAX { pool } else { pool.max(k) };
    let sem_hits = semantic_pool_filtered(embeddings, query, sem_pool, ivf, nprobe, pq, accept);

    let mut by_id: std::collections::HashMap<u32, (HybridHit, usize, usize)> =
        std::collections::HashMap::new();
    let mut sem_pos = 0usize;
    for h in sem_hits {
        let sr = if h.semantic.is_finite() {
            sem_pos += 1;
            sem_pos
        } else {
            0
        };
        by_id.insert(h.doc_id, (h, 0, sr));
    }
    let mut bm25_pos = 0usize;
    for h in bm25_hits {
        let br = if h.score.is_finite() && h.score > 0.0 {
            bm25_pos += 1;
            bm25_pos
        } else {
            0
        };
        by_id
            .entry(h.doc_id)
            .and_modify(|(row, prev_br, _)| {
                row.bm25 = h.score;
                *prev_br = br;
            })
            .or_insert_with(|| {
                (
                    HybridHit {
                        doc_id: h.doc_id,
                        score: 0.0,
                        bm25: h.score,
                        semantic: embeddings.cosine(h.doc_id, query),
                    },
                    br,
                    0,
                )
            });
    }

    let mut rows: Vec<DetailedHit> = by_id
        .into_values()
        .map(|(hit, br, sr)| DetailedHit {
            segment: 0,
            doc_id: hit.doc_id,
            score: hit.score,
            bm25: hit.bm25,
            semantic: hit.semantic,
            bm25_rank: br as u32,
            sem_rank: sr as u32,
            has_sem_store: true,
        })
        .collect();
    score_detailed_hits(&mut rows, fusion, k);
    rows
}

fn score_detailed_hits(rows: &mut Vec<DetailedHit>, fusion: Fusion, k: usize) {
    if rows.is_empty() {
        return;
    }
    match fusion {
        Fusion::Weighted { alpha } => {
            let alpha = sanitize_alpha(alpha, 0.0);
            let (lo, hi) = min_max(rows.iter().filter(|r| r.bm25 > 0.0).map(|r| r.bm25));
            let span = hi - lo;
            for r in rows.iter_mut() {
                let n = if r.bm25 <= 0.0 {
                    0.0
                } else if span <= f32::EPSILON {
                    1.0
                } else {
                    (r.bm25 - lo) / span
                };
                r.score = alpha * n + (1.0 - alpha) * r.semantic;
            }
        }
        Fusion::Saturated { alpha, bm25_k } => {
            let alpha = sanitize_alpha(alpha, 0.0);
            let bm25_k = if bm25_k.is_finite() { bm25_k.max(0.1) } else { 10.0 };
            for r in rows.iter_mut() {
                let n = if r.bm25 <= 0.0 {
                    0.0
                } else {
                    r.bm25 / (r.bm25 + bm25_k)
                };
                r.score = alpha * n + (1.0 - alpha) * r.semantic;
            }
        }
        Fusion::Rrf { .. } | Fusion::WeightedRrf { .. } => {
            let (rrf_k, alpha) = rrf_params(fusion).unwrap();
            let scale = rrf_k + 1.0;
            let w_b = alpha;
            let w_s = 1.0 - alpha;
            for r in rows.iter_mut() {
                let mut score = 0.0f32;
                if r.sem_rank > 0 {
                    score += w_s * scale / (rrf_k + r.sem_rank as f32);
                }
                if r.bm25_rank > 0 {
                    score += w_b * scale / (rrf_k + r.bm25_rank as f32);
                }
                r.score = score.min(1.0);
            }
        }
    }
    rows.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.segment.cmp(&b.segment))
            .then(a.doc_id.cmp(&b.doc_id))
    });
    rows.truncate(k);
}

/// As [`merge_retrieve_ivf`], with the encoder pool restricted to documents
/// `accept`ed (the query scope). The BM25 hits are expected to be in scope
/// already, so fusion normalizes over in-scope candidates only.
#[allow(clippy::too_many_arguments)]
pub fn merge_retrieve_ivf_filtered(
    bm25_hits: &[SearchHit],
    embeddings: &EmbeddingStore,
    query: &[f32],
    fusion: Fusion,
    k: usize,
    pool: usize,
    ivf: Option<&IvfIndex>,
    nprobe: usize,
    pq: Option<&PqIndex>,
    accept: Option<&dyn Fn(u32) -> bool>,
) -> Vec<HybridHit> {
    if k == 0 {
        return Vec::new();
    }
    // `k == usize::MAX` requests the full fused union for post-processing;
    // keep the caller's configured semantic pool rather than expanding to all vectors.
    let sem_pool = if k == usize::MAX { pool } else { pool.max(k) };
    let sem_hits = semantic_pool_filtered(embeddings, query, sem_pool, ivf, nprobe, pq, accept);

    // Union keyed by doc_id. Ranks are positions in each original list
    // (0 = not on that list), which is what RRF needs.
    let mut by_id: std::collections::HashMap<u32, (HybridHit, usize, usize)> =
        std::collections::HashMap::new();
    let mut sem_pos = 0usize;
    for h in sem_hits {
        let sr = if h.semantic.is_finite() {
            sem_pos += 1;
            sem_pos
        } else {
            0
        };
        by_id.insert(h.doc_id, (h, 0, sr));
    }
    let mut bm25_pos = 0usize;
    for h in bm25_hits {
        let br = if h.score.is_finite() && h.score > 0.0 {
            bm25_pos += 1;
            bm25_pos
        } else {
            0
        };
        by_id
            .entry(h.doc_id)
            .and_modify(|(row, prev_br, _)| {
                row.bm25 = h.score;
                *prev_br = br;
            })
            .or_insert_with(|| {
                (
                    HybridHit {
                        doc_id: h.doc_id,
                        score: 0.0,
                        bm25: h.score,
                        semantic: embeddings.cosine(h.doc_id, query),
                    },
                    br,
                    0,
                )
            });
    }

    let mut rows: Vec<HybridHit> = Vec::with_capacity(by_id.len());
    let mut bm25_rank: Vec<usize> = Vec::with_capacity(by_id.len());
    let mut sem_rank: Vec<usize> = Vec::with_capacity(by_id.len());
    for (_, (hit, br, sr)) in by_id {
        rows.push(hit);
        bm25_rank.push(br);
        sem_rank.push(sr);
    }
    fuse_union(&mut rows, &bm25_rank, &sem_rank, fusion, k)
}

fn fuse_and_truncate(rows: &mut Vec<HybridHit>, fusion: Fusion, k: usize) -> Vec<HybridHit> {
    let n = rows.len();
    let mut bm25_rank = vec![0usize; n];
    let mut sem_rank = vec![0usize; n];
    if rrf_params(fusion).is_some() {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            cmp_score_desc(rows[a].bm25, rows[b].bm25).then(rows[a].doc_id.cmp(&rows[b].doc_id))
        });
        let mut rank = 0usize;
        for &i in &order {
            if rows[i].bm25.is_finite() && rows[i].bm25 > 0.0 {
                rank += 1;
                bm25_rank[i] = rank;
            }
        }
        order.sort_by(|&a, &b| {
            cmp_score_desc(rows[a].semantic, rows[b].semantic)
                .then(rows[a].doc_id.cmp(&rows[b].doc_id))
        });
        let mut srank = 0usize;
        for &i in &order {
            if rows[i].semantic.is_finite() {
                srank += 1;
                sem_rank[i] = srank;
            }
        }
    }
    fuse_union(rows, &bm25_rank, &sem_rank, fusion, k)
}

fn fuse_union(
    rows: &mut Vec<HybridHit>,
    bm25_rank: &[usize],
    sem_rank: &[usize],
    fusion: Fusion,
    k: usize,
) -> Vec<HybridHit> {
    if rows.is_empty() {
        return Vec::new();
    }
    match fusion {
        Fusion::Weighted { alpha } => {
            let alpha = sanitize_alpha(alpha, 0.0);
            let (lo, hi) = min_max(rows.iter().filter(|r| r.bm25 > 0.0).map(|r| r.bm25));
            let span = hi - lo;
            for r in rows.iter_mut() {
                let n = if r.bm25 <= 0.0 {
                    0.0
                } else if span <= f32::EPSILON {
                    // All matched docs share one score (or there is a single
                    // match): a lexical hit still outranks a non-match.
                    1.0
                } else {
                    (r.bm25 - lo) / span
                };
                r.score = alpha * n + (1.0 - alpha) * r.semantic;
            }
        }
        Fusion::Saturated { alpha, bm25_k } => {
            let alpha = sanitize_alpha(alpha, 0.0);
            let bm25_k = if bm25_k.is_finite() { bm25_k.max(0.1) } else { 10.0 };
            for r in rows.iter_mut() {
                let n = if r.bm25 <= 0.0 {
                    0.0
                } else {
                    r.bm25 / (r.bm25 + bm25_k)
                };
                r.score = alpha * n + (1.0 - alpha) * r.semantic;
            }
        }
        Fusion::Rrf { .. } | Fusion::WeightedRrf { .. } => {
            let (rrf_k, alpha) = rrf_params(fusion).unwrap();
            let scale = rrf_k + 1.0;
            let w_b = alpha;
            let w_s = 1.0 - alpha;
            for (i, r) in rows.iter_mut().enumerate() {
                let mut s = 0.0f32;
                if sem_rank[i] > 0 {
                    s += w_s * scale / (rrf_k + sem_rank[i] as f32);
                }
                if bm25_rank[i] > 0 {
                    s += w_b * scale / (rrf_k + bm25_rank[i] as f32);
                }
                r.score = s.min(1.0);
            }
        }
    }

    rows.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
    rows.truncate(k);
    std::mem::take(rows)
}

/// Encoder-side candidate pool: IVF cluster lists when present, else a
/// full scan of `embeddings.bin`.
pub fn semantic_pool(
    embeddings: &EmbeddingStore,
    query: &[f32],
    pool: usize,
    ivf: Option<&IvfIndex>,
    nprobe: usize,
    pq: Option<&PqIndex>,
) -> Vec<HybridHit> {
    semantic_pool_filtered(embeddings, query, pool, ivf, nprobe, pq, None)
}

/// As [`semantic_pool`], considering only documents `accept`ed.
pub fn semantic_pool_filtered(
    embeddings: &EmbeddingStore,
    query: &[f32],
    pool: usize,
    ivf: Option<&IvfIndex>,
    nprobe: usize,
    pq: Option<&PqIndex>,
    accept: Option<&dyn Fn(u32) -> bool>,
) -> Vec<HybridHit> {
    let docs: Vec<u32> = if let Some(ivf) = ivf {
        ivf.probe(query, nprobe)
    } else {
        (0..embeddings.num_docs()).collect()
    };
    let adc = pq.map(|p| p.prepare(query));
    let mut rows: Vec<HybridHit> = docs
        .into_iter()
        .filter(|&doc_id| accept.is_none_or(|f| f(doc_id)))
        .map(|doc_id| {
            let sem = match (pq, adc.as_ref()) {
                (Some(p), Some(t)) => p.adc(t, doc_id),
                _ => embeddings.cosine(doc_id, query),
            };
            HybridHit {
                doc_id,
                score: sem,
                bm25: 0.0,
                semantic: sem,
            }
        })
        .collect();
    top_k_by(&mut rows, pool, |a, b| {
        cmp_score_desc(a.semantic, b.semantic).then(a.doc_id.cmp(&b.doc_id))
    });
    rows
}

/// Brute-force cosine over every stored embedding (mmap scan, no ANN).
pub fn brute_force_semantic(
    embeddings: &EmbeddingStore,
    query: &[f32],
    k: usize,
) -> Vec<HybridHit> {
    let n = embeddings.num_docs() as usize;
    let mut rows: Vec<HybridHit> = (0..n)
        .map(|i| {
            let doc_id = i as u32;
            let sem = embeddings.cosine(doc_id, query);
            HybridHit {
                doc_id,
                score: sem,
                bm25: 0.0,
                semantic: sem,
            }
        })
        .collect();
    top_k_by(&mut rows, k, |a, b| {
        b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id))
    });
    rows
}

/// Keep the best `k` rows by `cmp` without sorting the full candidate set:
/// O(n) selection, then an O(k log k) sort of only the survivors.
fn top_k_by<T>(rows: &mut Vec<T>, k: usize, cmp: impl Fn(&T, &T) -> std::cmp::Ordering) {
    if k == 0 {
        rows.clear();
        return;
    }
    if rows.len() > k {
        rows.select_nth_unstable_by(k - 1, &cmp);
        rows.truncate(k);
    }
    rows.sort_by(cmp);
}

fn min_max(vals: impl Iterator<Item = f32>) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !lo.is_finite() {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_max_wand::SearchHit;
    use crate::embeddings::{l2_normalize, write_f16, EmbeddingStore};

    #[test]
    fn zero_k_returns_no_vector_hits() {
        let (dir, embeddings) = store_named("zero-k");
        assert!(brute_force_semantic(&embeddings, &[1., 0., 0., 0.], 0).is_empty());
        assert!(semantic_pool(&embeddings, &[1., 0., 0., 0.], 0, None, 0, None).is_empty());
        std::fs::remove_dir_all(dir).ok();
    }

    fn store() -> (std::path::PathBuf, EmbeddingStore) {
        store_named("hyb")
    }

    fn store_named(tag: &str) -> (std::path::PathBuf, EmbeddingStore) {
        let dir = std::env::temp_dir().join(format!(
            "high-performance-search-engine-{tag}-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        // doc 0 aligned with query, doc 1 orthogonal, doc 2 in between
        let mut d0 = vec![1.0f32, 0.0, 0.0, 0.0];
        let mut d1 = vec![0.0, 1.0, 0.0, 0.0];
        let mut d2 = vec![0.6, 0.8, 0.0, 0.0];
        l2_normalize(&mut d0);
        l2_normalize(&mut d1);
        l2_normalize(&mut d2);
        write_f16(&dir, 4, &[d0, d1, d2]).unwrap();
        let store = EmbeddingStore::open(&dir).unwrap();
        (dir, store)
    }

    #[test]
    fn weighted_fusion_single_bm25_hit_keeps_lexical_signal() {
        // With one BM25 hit the normalization span is zero; the hit used
        // to normalize to 0.0 and lose to pure-semantic docs even at
        // alpha = 0.9.
        let (dir, store) = store_named("hyb-single");
        let query = {
            let mut q = vec![1.0f32, 0.0, 0.0, 0.0];
            l2_normalize(&mut q);
            q
        };
        // Doc 1 is orthogonal to the query but is the only lexical match.
        let bm25 = [SearchHit {
            doc_id: 1,
            score: 5.0,
        }];
        let hits = merge_retrieve(&bm25, &store, &query, Fusion::weighted(0.9), 3, 3);
        assert_eq!(hits[0].doc_id, 1, "lexical match must win at alpha=0.9");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn weighted_fusion_promotes_semantic_match() {
        let (dir, store) = store();
        let query = {
            let mut q = vec![1.0f32, 0.0, 0.0, 0.0];
            l2_normalize(&mut q);
            q
        };
        // BM25 ranked doc1 first (wrong), doc0 second (right).
        let bm25 = [
            SearchHit {
                doc_id: 1,
                score: 10.0,
            },
            SearchHit {
                doc_id: 0,
                score: 1.0,
            },
        ];
        let bm25_only = rerank(&bm25, &store, &query, Fusion::weighted(1.0), 2);
        assert_eq!(bm25_only[0].doc_id, 1);

        let hybrid = rerank(&bm25, &store, &query, Fusion::weighted(0.3), 2);
        assert_eq!(hybrid[0].doc_id, 0, "semantic should override weak BM25");

        let rrf = rerank(&bm25, &store, &query, Fusion::rrf(60.0), 2);
        assert_eq!(rrf[0].doc_id, 0);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn merge_recovers_encoder_hit_that_bm25_missed() {
        let (dir, store) = store_named("hyb-merge");
        let query = {
            let mut q = vec![1.0f32, 0.0, 0.0, 0.0];
            l2_normalize(&mut q);
            q
        };
        // Lexical retriever never saw doc 0; the encoder should still.
        let bm25 = [SearchHit {
            doc_id: 1,
            score: 10.0,
        }];
        let merged = merge_retrieve(&bm25, &store, &query, Fusion::weighted(0.2), 2, 3);
        assert_eq!(merged[0].doc_id, 0);
        assert!(merged[0].bm25 == 0.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn segmented_selection_matches_exhaustive_sort_with_ties_and_deletes() {
        let dir = tempfile::tempdir().unwrap();
        // Cross the 4096-row boundaries and repeat scores deliberately.
        let vectors: Vec<Vec<f32>> = (0..9000)
            .map(|i| {
                let mut v = vec![(i % 31) as f32, 1.0, 0.0, 0.0];
                l2_normalize(&mut v);
                v
            })
            .collect();
        write_f16(dir.path(), 4, &vectors).unwrap();
        let stores = SegmentStores {
            stores: vec![
                Some(EmbeddingStore::open(dir.path()).unwrap()),
                None,
                Some(EmbeddingStore::open(dir.path()).unwrap()),
            ],
        };
        let live = |si: usize, doc: u32| (doc as usize + si) % 7 != 0;
        let query = [1.0, 0.0, 0.0, 0.0];
        let mut expected = Vec::new();
        for (si, store) in stores.stores.iter().enumerate() {
            if let Some(store) = store {
                for doc in 0..store.num_docs() {
                    if live(si, doc) {
                        expected.push((si, doc, store.cosine(doc, &query)));
                    }
                }
            }
        }
        expected.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        for pool in [0, 1, 10, 200, 4096, 20000] {
            let actual: Vec<_> = segmented_semantic_pool(&stores, &live, &query, pool)
                .into_iter()
                .map(|h| (h.segment, h.doc_id, h.score))
                .collect();
            assert_eq!(actual, expected[..pool.min(expected.len())], "pool={pool}");
        }
        assert!(segmented_semantic_pool(&stores, &|_, _| false, &query, 10).is_empty());
    }

    #[test]
    fn merge_retrieve_ivf_filtered_usize_max_respects_pool() {
        let dir = tempfile::tempdir().unwrap();
        let vecs: Vec<Vec<f32>> = (0..64)
            .map(|i| {
                let mut v = vec![1.0, (i as f32) * 0.05, 0.0, 0.0];
                crate::embeddings::l2_normalize(&mut v);
                v
            })
            .collect();
        crate::embeddings::write_f16(dir.path(), 4, &vecs).unwrap();
        let store = EmbeddingStore::open(dir.path()).unwrap();
        let query = [1.0, 0.0, 0.0, 0.0];
        let bm25 = vec![
            SearchHit { doc_id: 60, score: 5.0 },
            SearchHit { doc_id: 61, score: 4.0 },
        ];
        // `k = usize::MAX` must return the full fused union bounded by `pool` (5) + `bm25` (2) <= 7,
        // NOT materialize all 64 vectors in the store.
        let fused = merge_retrieve_ivf_filtered(
            &bm25,
            &store,
            &query,
            Fusion::weighted(0.25),
            usize::MAX,
            5,
            None,
            0,
            None,
            None,
        );
        assert!(fused.len() <= 7, "expected <= 7 fused hits, got {}", fused.len());
        assert!(fused.len() >= 5);
    }

    #[test]
    fn rrf_scores_are_normalized_and_segmented_rerank_matches_single() {
        let dir = tempfile::tempdir().unwrap();
        let mut v0 = vec![1.0f32, 0.0, 0.0, 0.0]; // best semantic (cos = 1.0)
        let mut v1 = vec![0.0f32, 1.0, 0.0, 0.0]; // worst semantic (cos = 0.0)
        let mut v2 = vec![0.7f32, 0.7, 0.0, 0.0]; // mid semantic (cos ≈ 0.707)
        crate::embeddings::l2_normalize(&mut v0);
        crate::embeddings::l2_normalize(&mut v1);
        crate::embeddings::l2_normalize(&mut v2);
        crate::embeddings::write_f16(dir.path(), 4, &[v0, v1, v2]).unwrap();
        let store = EmbeddingStore::open(dir.path()).unwrap();
        let query = [1.0f32, 0.0, 0.0, 0.0];

        // Doc 1 is BM25 #1, Doc 0 is BM25 #2 + Semantic #1, Doc 2 is Semantic #2 (absent from BM25).
        let bm25 = vec![
            SearchHit { doc_id: 1, score: 10.0 },
            SearchHit { doc_id: 0, score: 5.0 },
        ];
        let single_merge = merge_retrieve(&bm25, &store, &query, Fusion::rrf(60.0), 3, 3);
        for h in &single_merge {
            assert!(h.score >= 0.0 && h.score <= 1.0 + 1e-6, "score out of [0,1]: {}", h.score);
        }
        // If a doc is rank 1 in both lists, its normalized RRF score must be exactly 1.0.
        let both_top = merge_retrieve(
            &[SearchHit { doc_id: 0, score: 10.0 }],
            &store,
            &query,
            Fusion::rrf(60.0),
            3,
            3,
        );
        assert_eq!(both_top[0].doc_id, 0);
        assert!((both_top[0].score - 1.0).abs() < 1e-6, "got {}", both_top[0].score);

        // Weighted RRF with alpha=0.25 gives 0.75 weight to semantic #1 (doc 0) vs 0.25 to BM25 #1 (doc 1).
        let wrrf = merge_retrieve(&bm25, &store, &query, Fusion::weighted_rrf(60.0, 0.25), 3, 3);
        assert_eq!(wrrf[0].doc_id, 0);
        assert!((wrrf[0].score - (0.75 + 0.25 * 61.0 / 62.0)).abs() < 1e-5);

        // Regression test: `segmented_rerank` with RRF must match single-index `rerank`
        // (including unsorted inputs, ties, nonpositive BM25, and k=0 / invalid direct enum).
        let single_rerank = rerank(&bm25, &store, &query, Fusion::weighted_rrf(60.0, 0.25), 2);
        let stores = SegmentStores {
            stores: vec![Some(EmbeddingStore::open(dir.path()).unwrap())],
        };
        let seg_bm25 = vec![(0usize, 1u32, 10.0f32), (0usize, 0u32, 5.0f32)];
        let seg_rerank = segmented_rerank(
            &seg_bm25,
            &stores,
            &query,
            Fusion::weighted_rrf(60.0, 0.25),
            2,
        );
        assert_eq!(seg_rerank.len(), single_rerank.len());
        for (a, b) in seg_rerank.iter().zip(single_rerank.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert!((a.score - b.score).abs() < 1e-6);
        }

        // Direct enum construction with invalid parameters must be sanitized safely,
        // and k=0 must produce finite weighted reciprocal ranks bounded by 1.0.
        let direct_nan = merge_retrieve(&bm25, &store, &query, Fusion::Rrf { k: f32::NAN }, 3, 3);
        assert!(direct_nan.iter().all(|h| h.score.is_finite() && h.score <= 1.0));
        let k0 = merge_retrieve(
            &[SearchHit { doc_id: 0, score: 10.0 }],
            &store,
            &query,
            Fusion::WeightedRrf { k: 0.0, alpha: 0.3 },
            3,
            3,
        );
        assert_eq!(k0[0].doc_id, 0);
        assert!(k0[0].score <= 1.0 && (k0[0].score - 1.0).abs() < 1e-6);
        assert!(merge_retrieve(&[], &store, &query, Fusion::rrf(60.0), 0, 3).is_empty());
    }

    #[test]
    fn segmented_hybrid_empty_sem_pool_does_not_invent_semantic_ranks() {
        let dir = tempfile::tempdir().unwrap();
        let mut v0 = vec![1.0f32, 0.0, 0.0, 0.0];
        crate::embeddings::l2_normalize(&mut v0);
        crate::embeddings::write_f16(dir.path(), 4, &[v0]).unwrap();
        // Segment 0 has embeddings; segment 1 has no embeddings sidecar (`None`).
        let stores = SegmentStores {
            stores: vec![Some(EmbeddingStore::open(dir.path()).unwrap()), None],
        };
        let query = [1.0f32, 0.0, 0.0, 0.0];
        // Hybrid query scoped to segment 1 yields BM25 hits and an empty semantic pool.
        let seg_bm25 = vec![(1usize, 0u32, 10.0f32), (1usize, 1u32, 5.0f32)];
        let hybrid = segmented_fuse(
            &seg_bm25,
            Vec::new(),
            &stores,
            &query,
            Fusion::rrf(60.0),
            2,
        );
        assert_eq!(hybrid.len(), 2);
        // Must receive ONLY BM25 RRF credit (`<= 0.5`), never invented semantic ranks.
        assert!((hybrid[0].score - 0.5).abs() < 1e-6, "got {}", hybrid[0].score);
        assert!((hybrid[1].score - 0.5 * 61.0 / 62.0).abs() < 1e-6, "got {}", hybrid[1].score);

        // Even in explicit `segmented_rerank`, segment 1 (missing store) must not get semantic credit,
        // while segment 0 (with store) does.
        let mixed_bm25 = vec![
            (1usize, 0u32, 10.0f32),
            (0usize, 0u32, 5.0f32),
            (1usize, 1u32, 0.0f32),
        ];
        let rr = segmented_rerank(&mixed_bm25, &stores, &query, Fusion::rrf(60.0), 3);
        let seg0 = rr.iter().find(|h| h.segment == 0).unwrap();
        let seg1_top = rr.iter().find(|h| h.segment == 1 && h.doc_id == 0).unwrap();
        let seg1_zero = rr.iter().find(|h| h.segment == 1 && h.doc_id == 1).unwrap();
        // seg0 is BM25 #2 + semantic #1 => 0.5 * 61/62 + 0.5 * 61/61
        assert!((seg0.score - (0.5 * 61.0 / 62.0 + 0.5)).abs() < 1e-6);
        // seg1_top is BM25 #1 + no semantic store => 0.5 only
        assert!((seg1_top.score - 0.5).abs() < 1e-6);
        // seg1_zero has nonpositive BM25 + no semantic store => 0.0
        assert_eq!(seg1_zero.score, 0.0);
    }

    #[test]
    fn rrf_nan_cosine_never_gets_rank_one_and_unsorted_rerank_matches_single() {
        let mut rows = vec![
            HybridHit { doc_id: 0, score: 0.0, bm25: 2.0, semantic: f32::NAN },
            HybridHit { doc_id: 1, score: 0.0, bm25: 10.0, semantic: 0.8 },
            HybridHit { doc_id: 2, score: 0.0, bm25: 0.0, semantic: 0.8 },
        ];
        let out = fuse_and_truncate(&mut rows, Fusion::rrf(60.0), 3);
        // Doc 1 is BM25 #1 and semantic #1 (tie broken by doc_id: 1 < 2); doc 0 has NaN semantic => no sem credit.
        assert_eq!(out[0].doc_id, 1);
        assert!((out[0].score - 1.0).abs() < 1e-6);
        let doc0 = out.iter().find(|h| h.doc_id == 0).unwrap();
        assert!((doc0.score - 0.5 * 61.0 / 62.0).abs() < 1e-6);

        // Segmented hybrid must also deny RRF semantic credit to non-finite pool entries.
        let stores = SegmentStores { stores: vec![None] };
        let seg_sem = vec![
            SegHybridHit { segment: 0, doc_id: 9, score: f32::NAN, bm25: 0.0, semantic: f32::NAN },
            SegHybridHit { segment: 0, doc_id: 2, score: 0.7, bm25: 0.0, semantic: 0.7 },
        ];
        let seg_out = segmented_fuse(&[], seg_sem, &stores, &[1.0, 0.0, 0.0, 0.0], Fusion::rrf(60.0), 2);
        assert_eq!(seg_out[0].doc_id, 2);
        assert!((seg_out[0].score - 0.5).abs() < 1e-6);
        assert_eq!(seg_out[1].doc_id, 9);
        assert_eq!(seg_out[1].score, 0.0);
    }
}

// ---------------------------------------------------------------------------
// Hybrid retrieval over a segmented index
// ---------------------------------------------------------------------------

/// A hybrid hit addressed by (segment, segment-local doc_id).
#[derive(Debug, Clone)]
pub struct SegHybridHit {
    pub segment: usize,
    pub doc_id: u32,
    pub score: f32,
    pub bm25: f32,
    pub semantic: f32,
}

/// Per-segment vector stores for a segmented index, in segment order.
/// `None` for a segment whose embeddings sidecar is missing (it then
/// contributes only BM25 signal).
pub struct SegmentStores {
    pub stores: Vec<Option<EmbeddingStore>>,
}

impl SegmentStores {
    fn has_store(&self, segment: usize) -> bool {
        self.stores.get(segment).and_then(|s| s.as_ref()).is_some()
    }

    fn cosine(&self, segment: usize, doc_id: u32, query: &[f32]) -> f32 {
        match self.stores.get(segment).and_then(|s| s.as_ref()) {
            Some(store) => store.cosine(doc_id, query),
            None => 0.0,
        }
    }
}

/// Semantic top-`pool` over every live document of every segment: an exact
/// brute-force scan, in parallel across fixed-size document ranges.
///
/// Retained as the exhaustive oracle and benchmark baseline. Ranked retrieval
/// uses `segmented_semantic_pool_with_options` to select graph or exact paths.
pub fn segmented_semantic_pool(
    stores: &SegmentStores,
    live: &(dyn Fn(usize, u32) -> bool + Sync),
    query: &[f32],
    pool: usize,
) -> Vec<SegHybridHit> {
    segmented_exact_pool(stores, live, query, pool, &std::collections::HashSet::new()).0
}

#[derive(Default, Debug, Clone, Copy)]
pub struct VectorSearchStats {
    pub distance_computations: usize,
    pub graph_segments: usize,
    pub exact_segments: usize,
    pub graph_fallbacks: usize,
}

/// When a `path_glob` scope leaves at most this many live documents in a
/// segment, bypass HNSW and scan the in-scope bitmap directly with exact FP16
/// SIMD dot products. HNSW at `ef=128` typically evaluates ~1,500–3,000
/// distances anyway, so scanning <= 2,048 in-scope vectors directly is both
/// 100% exact (eliminating scoped HNSW recall loss) and faster.
pub const SMALL_SCOPE_EXACT_LIMIT: usize = 2048;

/// Route through per-segment HNSW when present; missing/stale graphs, small
/// `path_glob` scopes, and an explicit exact request use the parallel scan.
/// Dead nodes are routing nodes, never results. Only candidate generation is
/// approximate; scores stay FP16.
pub fn segmented_semantic_pool_with_options(
    stores: &SegmentStores,
    live: &(dyn Fn(usize, u32) -> bool + Sync),
    query: &[f32],
    pool: usize,
    ef: usize,
    exact: bool,
) -> (Vec<SegHybridHit>, VectorSearchStats) {
    segmented_semantic_pool_scoped(stores, live, None, query, pool, ef, exact)
}

/// Scoped variant of [`segmented_semantic_pool_with_options`]: skips segments
/// with zero in-scope documents, bypasses HNSW on narrow scopes
/// (`segment_matched <= SMALL_SCOPE_EXACT_LIMIT`), and iterates only set bits
/// of the scope bitmap during exact scans.
pub fn segmented_semantic_pool_scoped(
    stores: &SegmentStores,
    live: &(dyn Fn(usize, u32) -> bool + Sync),
    scope: Option<&crate::scope::DocScope>,
    query: &[f32],
    pool: usize,
    ef: usize,
    exact: bool,
) -> (Vec<SegHybridHit>, VectorSearchStats) {
    use rayon::prelude::*;
    if pool == 0 {
        return (Vec::new(), VectorSearchStats::default());
    }
    let routed: Vec<_> = stores
        .stores
        .par_iter()
        .enumerate()
        .filter_map(|(si, store)| {
            if exact {
                return None;
            }
            if let Some(sc) = scope {
                if sc.segment_matched(si) <= SMALL_SCOPE_EXACT_LIMIT {
                    return None;
                }
            }
            let store = store.as_ref()?;
            let graph = store.hnsw()?;
            Some((
                si,
                graph.search(store, query, pool, ef, &|id| {
                    live(si, id) && scope.is_none_or(|sc| sc.contains(si, id))
                }),
            ))
        })
        .collect();
    let excluded: std::collections::HashSet<_> = routed.iter().map(|(si, _)| *si).collect();
    let (mut rows, scored) = segmented_exact_pool_scoped(stores, live, scope, query, pool, &excluded);
    let mut stats = VectorSearchStats {
        distance_computations: scored,
        graph_segments: routed.len(),
        exact_segments: stores
            .stores
            .iter()
            .enumerate()
            .filter(|(si, s)| {
                s.is_some()
                    && !excluded.contains(si)
                    && scope.is_none_or(|sc| sc.segment_matched(*si) > 0)
            })
            .count(),
        graph_fallbacks: 0,
    };
    for (si, found) in routed {
        stats.distance_computations += found.distance_computations;
        stats.graph_fallbacks += usize::from(found.exact_fallback);
        rows.extend(found.hits.into_iter().map(|h| SegHybridHit {
            segment: si,
            doc_id: h.doc_id,
            score: h.score,
            bm25: 0.0,
            semantic: h.score,
        }));
    }
    top_k_by(&mut rows, pool, |a, b| {
        b.score
            .total_cmp(&a.score)
            .then(a.segment.cmp(&b.segment))
            .then(a.doc_id.cmp(&b.doc_id))
    });
    (rows, stats)
}

fn segmented_exact_pool(
    stores: &SegmentStores,
    live: &(dyn Fn(usize, u32) -> bool + Sync),
    query: &[f32],
    pool: usize,
    excluded: &std::collections::HashSet<usize>,
) -> (Vec<SegHybridHit>, usize) {
    segmented_exact_pool_scoped(stores, live, None, query, pool, excluded)
}

fn segmented_exact_pool_scoped(
    stores: &SegmentStores,
    live: &(dyn Fn(usize, u32) -> bool + Sync),
    scope: Option<&crate::scope::DocScope>,
    query: &[f32],
    pool: usize,
    excluded: &std::collections::HashSet<usize>,
) -> (Vec<SegHybridHit>, usize) {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    let scored = AtomicUsize::new(0);

    if pool == 0 {
        return (Vec::new(), 0);
    }
    let compare = |a: &SegHybridHit, b: &SegHybridHit| {
        cmp_score_desc(a.score, b.score)
            .then(a.segment.cmp(&b.segment))
            .then(a.doc_id.cmp(&b.doc_id))
    };

    // Parallelism is over fixed-size doc ranges, not segments: after a
    // compaction merge the index is one big segment, and per-segment
    // parallelism would put the entire scan on one core exactly when it
    // is largest.
    const SCAN_CHUNK: u32 = 4096;
    let mut ranges: Vec<(usize, u32, u32)> = Vec::new();
    for (si, store) in stores.stores.iter().enumerate() {
        if excluded.contains(&si) {
            continue;
        }
        if let Some(sc) = scope {
            if sc.segment_matched(si) == 0 {
                continue;
            }
        }
        let n = store.as_ref().map(|s| s.num_docs()).unwrap_or(0);
        let mut at = 0u32;
        while at < n {
            let end = (at + SCAN_CHUNK).min(n);
            ranges.push((si, at, end));
            at = end;
        }
    }
    let mut rows: Vec<SegHybridHit> = ranges
        .par_iter()
        .flat_map_iter(|&(si, start, end)| {
            let store = stores.stores[si]
                .as_ref()
                .expect("ranges only cover segments with stores");
            let mut chunk_rows = Vec::new();
            if let Some(sc) = scope {
                // Sparse word-wise iteration over set bits in [start, end).
                let bits = sc.segment_bits(si);
                let first_word = (start / 64) as usize;
                let last_word = ((end - 1) / 64) as usize;
                for (wi, &word_raw) in bits
                    .iter()
                    .enumerate()
                    .skip(first_word)
                    .take(last_word.saturating_sub(first_word) + 1)
                {
                    let mut w = word_raw;
                    while w != 0 {
                        let bit = w.trailing_zeros();
                        let doc_id = (wi as u32) * 64 + bit;
                        w &= w - 1;
                        if doc_id < start || doc_id >= end || !live(si, doc_id) {
                            continue;
                        }
                        let sem = store.cosine(doc_id, query);
                        chunk_rows.push(SegHybridHit {
                            segment: si,
                            doc_id,
                            score: sem,
                            bm25: 0.0,
                            semantic: sem,
                        });
                    }
                }
            } else {
                chunk_rows.reserve((end - start) as usize);
                for doc_id in start..end {
                    if !live(si, doc_id) {
                        continue;
                    }
                    let sem = store.cosine(doc_id, query);
                    chunk_rows.push(SegHybridHit {
                        segment: si,
                        doc_id,
                        score: sem,
                        bm25: 0.0,
                        semantic: sem,
                    });
                }
            }
            scored.fetch_add(chunk_rows.len(), AtomicOrdering::Relaxed);
            if chunk_rows.len() > pool {
                chunk_rows.select_nth_unstable_by(pool, compare);
                chunk_rows.truncate(pool);
            }
            chunk_rows
        })
        .collect();
    top_k_by(&mut rows, pool, compare);
    (rows, scored.into_inner())
}

/// Rerank BM25 hits from a segmented index using cosine against per-segment
/// embeddings (explicit `RankMode::Rerank` counterpart to single-index [`rerank`]).
///
/// Unlike [`segmented_fuse`], semantic ranks for RRF are derived over the
/// re-scored BM25 candidates that have a valid embedding store; segments
/// missing an embeddings sidecar receive no semantic RRF credit.
pub fn segmented_rerank(
    bm25_hits: &[(usize, u32, f32)],
    stores: &SegmentStores,
    query: &[f32],
    fusion: Fusion,
    k: usize,
) -> Vec<SegHybridHit> {
    segmented_fuse_inner(bm25_hits, Vec::new(), stores, query, fusion, k, true)
}

/// Fuse BM25 hits (as `(segment, doc_id, score)`) with the semantic pool.
/// Same union/normalization semantics as [`merge_retrieve`], addressed by
/// (segment, doc_id) instead of a single index's doc_id.
///
/// An empty `sem_hits` list leaves semantic RRF ranks at `0` (lexical-only
/// credit), matching single-index merge semantics when a query scope has no
/// vector hits. For `RankMode::Rerank`, call [`segmented_rerank`].
pub fn segmented_fuse(
    bm25_hits: &[(usize, u32, f32)],
    sem_hits: Vec<SegHybridHit>,
    stores: &SegmentStores,
    query: &[f32],
    fusion: Fusion,
    k: usize,
) -> Vec<SegHybridHit> {
    segmented_fuse_inner(bm25_hits, sem_hits, stores, query, fusion, k, false)
}

/// As [`segmented_fuse`], returning [`DetailedHit`] records with exact 1-based
/// BM25/semantic ranks and per-segment embedding-store presence for Stage-2A LTR.
pub fn segmented_fuse_detailed(
    bm25_hits: &[(usize, u32, f32)],
    sem_hits: Vec<SegHybridHit>,
    stores: &SegmentStores,
    query: &[f32],
    fusion: Fusion,
    k: usize,
) -> Vec<DetailedHit> {
    segmented_fuse_inner_detailed(bm25_hits, sem_hits, stores, query, fusion, k, false)
}

/// As [`segmented_rerank`], returning [`DetailedHit`] records for Stage-2A LTR.
pub fn segmented_rerank_detailed(
    bm25_hits: &[(usize, u32, f32)],
    stores: &SegmentStores,
    query: &[f32],
    fusion: Fusion,
    k: usize,
) -> Vec<DetailedHit> {
    segmented_fuse_inner_detailed(bm25_hits, Vec::new(), stores, query, fusion, k, true)
}

fn segmented_fuse_inner(
    bm25_hits: &[(usize, u32, f32)],
    sem_hits: Vec<SegHybridHit>,
    stores: &SegmentStores,
    query: &[f32],
    fusion: Fusion,
    k: usize,
    is_rerank: bool,
) -> Vec<SegHybridHit> {
    segmented_fuse_inner_detailed(bm25_hits, sem_hits, stores, query, fusion, k, is_rerank)
        .into_iter()
        .map(|d| SegHybridHit {
            segment: d.segment,
            doc_id: d.doc_id,
            score: d.score,
            bm25: d.bm25,
            semantic: d.semantic,
        })
        .collect()
}

fn segmented_fuse_inner_detailed(
    bm25_hits: &[(usize, u32, f32)],
    sem_hits: Vec<SegHybridHit>,
    stores: &SegmentStores,
    query: &[f32],
    fusion: Fusion,
    k: usize,
    is_rerank: bool,
) -> Vec<DetailedHit> {
    if k == 0 {
        return Vec::new();
    }
    let key = |si: usize, doc: u32| ((si as u64) << 32) | doc as u64;
    let mut by_id: std::collections::HashMap<u64, DetailedHit> =
        std::collections::HashMap::new();
    let mut sem_pos = 0usize;
    for h in sem_hits {
        let sr = if h.semantic.is_finite() {
            sem_pos += 1;
            sem_pos as u32
        } else {
            0
        };
        let has_store = stores.has_store(h.segment);
        by_id.insert(
            key(h.segment, h.doc_id),
            DetailedHit {
                segment: h.segment,
                doc_id: h.doc_id,
                score: h.score,
                bm25: h.bm25,
                semantic: h.semantic,
                bm25_rank: 0,
                sem_rank: sr,
                has_sem_store: has_store,
            },
        );
    }
    let mut bm25_pos = 0usize;
    for &(si, doc_id, score) in bm25_hits {
        let br = if score.is_finite() && score > 0.0 {
            bm25_pos += 1;
            bm25_pos as u32
        } else {
            0
        };
        let has_store = stores.has_store(si);
        by_id
            .entry(key(si, doc_id))
            .and_modify(|row| {
                row.bm25 = score;
                row.bm25_rank = br;
            })
            .or_insert_with(|| DetailedHit {
                segment: si,
                doc_id,
                score: 0.0,
                bm25: score,
                semantic: stores.cosine(si, doc_id, query),
                bm25_rank: br,
                sem_rank: 0,
                has_sem_store: has_store,
            });
    }

    let mut rows: Vec<DetailedHit> = by_id.into_values().collect();
    if rows.is_empty() {
        return Vec::new();
    }
    if is_rerank && rrf_params(fusion).is_some() {
        // Match single-index `rerank` / `fuse_and_truncate`: re-sort BM25
        // scores and rank finite semantic scores for segments with stores.
        for r in rows.iter_mut() {
            r.bm25_rank = 0;
            r.sem_rank = 0;
        }
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| {
            cmp_score_desc(rows[a].bm25, rows[b].bm25)
                .then(rows[a].segment.cmp(&rows[b].segment))
                .then(rows[a].doc_id.cmp(&rows[b].doc_id))
        });
        let mut brank = 0u32;
        for &i in &order {
            if rows[i].bm25.is_finite() && rows[i].bm25 > 0.0 {
                brank += 1;
                rows[i].bm25_rank = brank;
            }
        }
        order.sort_by(|&a, &b| {
            cmp_score_desc(rows[a].semantic, rows[b].semantic)
                .then(rows[a].segment.cmp(&rows[b].segment))
                .then(rows[a].doc_id.cmp(&rows[b].doc_id))
        });
        let mut srank = 0u32;
        for &i in &order {
            if rows[i].has_sem_store && rows[i].semantic.is_finite() {
                srank += 1;
                rows[i].sem_rank = srank;
            }
        }
    }
    score_detailed_hits(&mut rows, fusion, k);
    rows
}
