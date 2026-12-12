//! Retrieval-quality metrics for code-search benchmarks.
//!
//! Covers both document/chunk-level evaluation ([`evaluate`]) and unique-file
//! evaluation ([`evaluate_files`], which collapses `path:start-end` hits to
//! distinct paths in rank order).

use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default)]
pub struct Metrics {
    pub mrr: f64,
    pub mrr_at_10: f64,
    pub precision_at_1: f64,
    pub precision_at_3: f64,
    pub precision_at_5: f64,
    pub precision_at_10: f64,
    pub precision_at_20: f64,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
    pub recall_at_20: f64,
    pub recall_at_50: f64,
    pub f1_at_1: f64,
    pub f1_at_3: f64,
    pub f1_at_5: f64,
    pub f1_at_10: f64,
    pub f1_at_20: f64,
    /// Set-level precision/recall/F1 over the exact returned (deduplicated) list.
    /// Useful for adaptive/score-thresholded retrieval where result count varies.
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub success_at_1: f64,
    pub success_at_3: f64,
    pub success_at_5: f64,
    pub success_at_10: f64,
    pub ndcg_at_5: f64,
    pub ndcg_at_10: f64,
    /// Number of queries with at least one positive relevance label (`r > 0`).
    pub n: usize,
}

/// Evaluate ranked ID lists against graded relevance judgments.
///
/// Queries with no positive relevance judgments are skipped (excluded from both
/// numerator and denominator). Duplicate IDs in `ranked` are deduplicated while
/// preserving first occurrence so recall never exceeds 1.0 and DCG never
/// double-counts repeated hits.
pub fn evaluate(ranked_ids: &[Vec<String>], qrels: &[Vec<(String, u32)>]) -> Metrics {
    assert_eq!(ranked_ids.len(), qrels.len());
    let mut evaluated = 0usize;
    let mut mrr = 0.0;
    let mut mrr10 = 0.0;
    let mut p1 = 0.0;
    let mut p3 = 0.0;
    let mut p5 = 0.0;
    let mut p10 = 0.0;
    let mut p20 = 0.0;
    let mut r1 = 0.0;
    let mut r3 = 0.0;
    let mut r5 = 0.0;
    let mut r10 = 0.0;
    let mut r20 = 0.0;
    let mut r50 = 0.0;
    let mut f1_1 = 0.0;
    let mut f1_3 = 0.0;
    let mut f1_5 = 0.0;
    let mut f1_10 = 0.0;
    let mut f1_20 = 0.0;
    let mut p_all = 0.0;
    let mut r_all = 0.0;
    let mut f1_all = 0.0;
    let mut s1 = 0.0;
    let mut s3 = 0.0;
    let mut s5 = 0.0;
    let mut s10 = 0.0;
    let mut ndcg5 = 0.0;
    let mut ndcg10 = 0.0;

    for (ranked, rels) in ranked_ids.iter().zip(qrels.iter()) {
        // Deduplicate qrels per unique ID, keeping the highest grade.
        let mut rel_map: HashMap<&str, u32> = HashMap::new();
        for (doc, grade) in rels {
            if *grade > 0 {
                rel_map
                    .entry(doc.as_str())
                    .and_modify(|g| *g = (*g).max(*grade))
                    .or_insert(*grade);
            }
        }
        if rel_map.is_empty() {
            continue;
        }
        evaluated += 1;

        let deduped = dedup_preserve_order(ranked);
        let first_rank = deduped
            .iter()
            .position(|id| rel_map.contains_key(id))
            .map(|i| i + 1);

        if let Some(rank) = first_rank {
            mrr += 1.0 / rank as f64;
            if rank <= 10 {
                mrr10 += 1.0 / rank as f64;
                s10 += 1.0;
            }
            if rank <= 5 {
                s5 += 1.0;
            }
            if rank <= 3 {
                s3 += 1.0;
            }
            if rank == 1 {
                s1 += 1.0;
            }
        }
        let (qp1, qr1, qf1) = prf_at(&deduped, &rel_map, 1);
        let (qp3, qr3, qf3) = prf_at(&deduped, &rel_map, 3);
        let (qp5, qr5, qf5) = prf_at(&deduped, &rel_map, 5);
        let (qp10, qr10, qf10) = prf_at(&deduped, &rel_map, 10);
        let (qp20, qr20, qf20) = prf_at(&deduped, &rel_map, 20);
        let (_, qr50, _) = prf_at(&deduped, &rel_map, 50);
        let (qpa, qra, qfa) = prf_set(&deduped, &rel_map);
        p1 += qp1;
        p3 += qp3;
        p5 += qp5;
        p10 += qp10;
        p20 += qp20;
        r1 += qr1;
        r3 += qr3;
        r5 += qr5;
        r10 += qr10;
        r20 += qr20;
        r50 += qr50;
        f1_1 += qf1;
        f1_3 += qf3;
        f1_5 += qf5;
        f1_10 += qf10;
        f1_20 += qf20;
        p_all += qpa;
        r_all += qra;
        f1_all += qfa;
        ndcg5 += ndcg_at(&deduped, &rel_map, 5);
        ndcg10 += ndcg_at(&deduped, &rel_map, 10);
    }

    if evaluated == 0 {
        return Metrics::default();
    }
    let denom = evaluated as f64;
    Metrics {
        mrr: mrr / denom,
        mrr_at_10: mrr10 / denom,
        precision_at_1: p1 / denom,
        precision_at_3: p3 / denom,
        precision_at_5: p5 / denom,
        precision_at_10: p10 / denom,
        precision_at_20: p20 / denom,
        recall_at_1: r1 / denom,
        recall_at_3: r3 / denom,
        recall_at_5: r5 / denom,
        recall_at_10: r10 / denom,
        recall_at_20: r20 / denom,
        recall_at_50: r50 / denom,
        f1_at_1: f1_1 / denom,
        f1_at_3: f1_3 / denom,
        f1_at_5: f1_5 / denom,
        f1_at_10: f1_10 / denom,
        f1_at_20: f1_20 / denom,
        precision: p_all / denom,
        recall: r_all / denom,
        f1: f1_all / denom,
        success_at_1: s1 / denom,
        success_at_3: s3 / denom,
        success_at_5: s5 / denom,
        success_at_10: s10 / denom,
        ndcg_at_5: ndcg5 / denom,
        ndcg_at_10: ndcg10 / denom,
        n: evaluated,
    }
}

/// Strip a trailing `:START-END` range from a chunk ID to obtain its file path.
pub fn chunk_path(id: &str) -> &str {
    crate::repo::parse_id(id).map(|(p, _, _)| p).unwrap_or(id)
}

/// Collapse chunk hits to distinct file paths in rank order, capped at the
/// first `top_chunks` raw hits before collapsing (matching the Python harness).
pub fn collapse_files(ranked_chunks: &[String], top_chunks: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for hit in ranked_chunks.iter().take(top_chunks) {
        let path = chunk_path(hit);
        if seen.insert(path) {
            out.push(path.to_owned());
        }
    }
    out
}

/// File-level evaluation: collapses each query's top `top_chunks` raw hits to
/// unique file paths before scoring against file-level `qrels`.
pub fn evaluate_files(
    ranked_chunks: &[Vec<String>],
    file_qrels: &[Vec<(String, u32)>],
    top_chunks: usize,
) -> Metrics {
    let collapsed: Vec<Vec<String>> = ranked_chunks
        .iter()
        .map(|hits| collapse_files(hits, top_chunks))
        .collect();
    evaluate(&collapsed, file_qrels)
}

fn dedup_preserve_order(ranked: &[String]) -> Vec<&str> {
    let mut seen = HashSet::with_capacity(ranked.len());
    let mut out = Vec::with_capacity(ranked.len());
    for id in ranked {
        if seen.insert(id.as_str()) {
            out.push(id.as_str());
        }
    }
    out
}

fn gain(grade: u32) -> f64 {
    // Cap exponent so pathological grades (e.g. >= 1024) never overflow to
    // `inf` and yield `NaN` (`inf / inf`) in nDCG.
    2f64.powi(grade.min(50) as i32) - 1.0
}

fn f1_from_pr(p: f64, r: f64) -> f64 {
    if p + r <= 0.0 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    }
}

fn prf_at(deduped: &[&str], rel_map: &HashMap<&str, u32>, k: usize) -> (f64, f64, f64) {
    if rel_map.is_empty() || k == 0 {
        return (0.0, 0.0, 0.0);
    }
    let hit = deduped
        .iter()
        .take(k)
        .filter(|&&id| rel_map.contains_key(id))
        .count() as f64;
    let p = hit / k as f64;
    let r = hit / rel_map.len() as f64;
    (p, r, f1_from_pr(p, r))
}

fn prf_set(deduped: &[&str], rel_map: &HashMap<&str, u32>) -> (f64, f64, f64) {
    if rel_map.is_empty() || deduped.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let hit = deduped
        .iter()
        .filter(|&&id| rel_map.contains_key(id))
        .count() as f64;
    let p = hit / deduped.len() as f64;
    let r = hit / rel_map.len() as f64;
    (p, r, f1_from_pr(p, r))
}

fn ndcg_at(deduped: &[&str], rel_map: &HashMap<&str, u32>, k: usize) -> f64 {
    let dcg: f64 = deduped
        .iter()
        .take(k)
        .enumerate()
        .filter_map(|(i, &id)| {
            rel_map
                .get(id)
                .map(|&g| gain(g) / (i as f64 + 2.0).log2())
        })
        .sum();
    let mut grades: Vec<u32> = rel_map.values().copied().collect();
    grades.sort_unstable_by(|a, b| b.cmp(a));
    let idcg: f64 = grades
        .into_iter()
        .take(k)
        .enumerate()
        .map(|(i, g)| gain(g) / (i as f64 + 2.0).log2())
        .sum();
    if idcg <= 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_ranking() {
        let ranked = vec![vec!["a".into(), "b".into(), "c".into()]];
        let qrels = vec![vec![("a".into(), 3), ("b".into(), 1)]];
        let m = evaluate(&ranked, &qrels);
        assert_eq!(m.n, 1);
        assert!((m.mrr - 1.0).abs() < 1e-9);
        assert!((m.mrr_at_10 - 1.0).abs() < 1e-9);
        assert!((m.success_at_1 - 1.0).abs() < 1e-9);
        assert!((m.success_at_3 - 1.0).abs() < 1e-9);
        assert!((m.success_at_5 - 1.0).abs() < 1e-9);
        assert!((m.success_at_10 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_3 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_5 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_10 - 1.0).abs() < 1e-9);
        assert!((m.ndcg_at_10 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn miss_and_late_hit() {
        let ranked = vec![vec!["x".into(), "a".into()]];
        let qrels = vec![vec![("a".into(), 2)]];
        let m = evaluate(&ranked, &qrels);
        assert!((m.mrr - 0.5).abs() < 1e-9);
        assert!((m.success_at_1 - 0.0).abs() < 1e-9);
        assert!((m.success_at_3 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_5 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn unlabeled_and_zero_grade_queries_excluded_from_denominator() {
        let ranked = vec![
            vec!["a".into()],
            vec!["x".into()],
            vec!["y".into()],
        ];
        let qrels = vec![
            vec![("a".into(), 1)],
            vec![],
            vec![("y".into(), 0)],
        ];
        let m = evaluate(&ranked, &qrels);
        assert_eq!(m.n, 1);
        assert!((m.mrr - 1.0).abs() < 1e-9);
        assert!((m.success_at_1 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_10 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn duplicate_ranked_ids_never_exceed_unit_recall_or_inflate_ndcg() {
        let ranked = vec![vec!["a".into(), "a".into(), "a".into(), "b".into()]];
        let qrels = vec![vec![("a".into(), 2), ("b".into(), 1)]];
        let m = evaluate(&ranked, &qrels);
        assert!((m.recall_at_3 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_5 - 1.0).abs() < 1e-9);
        assert!(m.ndcg_at_10 <= 1.0 + 1e-9);
        assert!((m.ndcg_at_10 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn mrr_at_10_cuts_off_rank_11() {
        let mut hits: Vec<String> = (0..10).map(|i| format!("miss_{i}")).collect();
        hits.push("target".into());
        let m = evaluate(&[hits], &[vec![("target".into(), 1)]]);
        assert!((m.mrr - 1.0 / 11.0).abs() < 1e-9);
        assert!((m.mrr_at_10 - 0.0).abs() < 1e-9);
        assert!((m.success_at_10 - 0.0).abs() < 1e-9);
    }

    #[test]
    fn file_level_evaluation_collapses_chunk_ranges() {
        let ranked = vec![vec![
            "src/other.rs:1-40".into(),
            "src/other.rs:41-80".into(),
            "src/target.rs:10-30".into(),
            "src/target.rs:50-90".into(),
        ]];
        let qrels = vec![vec![("src/target.rs".into(), 1)]];
        let m = evaluate_files(&ranked, &qrels, 20);
        // Collapsed order is ["src/other.rs", "src/target.rs"] -> rank 2.
        assert_eq!(m.n, 1);
        assert!((m.mrr - 0.5).abs() < 1e-9);
        assert!((m.success_at_1 - 0.0).abs() < 1e-9);
        assert!((m.success_at_3 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_5 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn precision_recall_and_f1_metrics() {
        // 2 relevant docs: "a", "b". Returned top-3: ["a", "x", "b"] -> 2/3 precision, 2/2 recall.
        let ranked = vec![vec!["a".into(), "x".into(), "b".into()]];
        let qrels = vec![vec![("a".into(), 2), ("b".into(), 1)]];
        let m = evaluate(&ranked, &qrels);
        assert!((m.precision_at_1 - 1.0).abs() < 1e-9);
        assert!((m.recall_at_1 - 0.5).abs() < 1e-9);
        assert!((m.f1_at_1 - (2.0 / 3.0)).abs() < 1e-9);
        assert!((m.precision_at_3 - (2.0 / 3.0)).abs() < 1e-9);
        assert!((m.recall_at_3 - 1.0).abs() < 1e-9);
        assert!((m.f1_at_3 - 0.8).abs() < 1e-9);
        assert!((m.precision - (2.0 / 3.0)).abs() < 1e-9);
        assert!((m.recall - 1.0).abs() < 1e-9);
        assert!((m.f1 - 0.8).abs() < 1e-9);
    }

    #[test]
    fn large_relevance_grades_do_not_overflow_ndcg() {
        let ranked = vec![vec!["a".into(), "b".into()]];
        let qrels = vec![vec![("a".into(), 1024), ("b".into(), u32::MAX)]];
        let m = evaluate(&ranked, &qrels);
        assert!(m.ndcg_at_5.is_finite());
        assert!(m.ndcg_at_10.is_finite());
        assert!((m.ndcg_at_5 - 1.0).abs() < 1e-9);
    }
}
