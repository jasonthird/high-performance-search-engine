//! Exact top-k MaxScore query execution over BM25 (Turtle & Flood, 1995).
//!
//! WAND-family pivoting weakens as query terms multiply: with many cursors
//! the pivot prefix rarely clears the threshold, so little is skipped.
//! MaxScore instead splits the (max_score-ascending) term list at the
//! threshold into:
//!
//! - **non-essential** lists — the longest prefix whose summed upper bounds
//!   cannot beat the threshold alone. They are never iterated; they are only
//!   *probed* (seeked) for documents that already look competitive.
//! - **essential** lists — the rest. Only these drive document-at-a-time
//!   iteration: every candidate must contain at least one essential term,
//!   because a document with only non-essential terms is bounded below the
//!   threshold by construction.
//!
//! Scoring a candidate proceeds from the highest-bound non-essential list
//! downward, and aborts as soon as the partial score plus the remaining
//! lists' combined bound cannot reach the threshold. As the threshold rises,
//! the essential set shrinks toward the rarest terms.
//!
//! Like Block-Max WAND, every skip is justified by a safe upper bound, so
//! the top-k is exactly what an exhaustive BM25 scan would return (verified
//! against the naive oracle in tests). The engine uses MaxScore for queries
//! with many unique terms and Block-Max WAND otherwise.

use crate::block_max_wand::{Cursor, SearchHit, SearchStats, TopK};
use crate::bm25;
use crate::indexer::SearchableIndex;

/// Exact top-k MaxScore search. Duplicate terms are ignored, as in
/// [`crate::block_max_wand::search`].
pub fn search<I: SearchableIndex + ?Sized>(
    index: &I,
    terms: &[String],
    k: usize,
) -> (Vec<SearchHit>, SearchStats) {
    let mut unique_terms: Vec<&String> = Vec::with_capacity(terms.len());
    for term in terms {
        if !unique_terms.contains(&term) {
            unique_terms.push(term);
        }
    }

    let mut stats = SearchStats {
        num_docs_total: index.num_docs(),
        num_query_terms: unique_terms.len(),
        ..SearchStats::default()
    };

    if k == 0 {
        return (Vec::new(), stats);
    }

    let mut cursors: Vec<Cursor> = Vec::with_capacity(unique_terms.len());
    for term in &unique_terms {
        if let Some(postings) = index.term_postings(term) {
            if postings.df > 0 {
                cursors.push(Cursor::new(postings, &mut stats));
            }
        }
    }
    if cursors.is_empty() {
        return (Vec::new(), stats);
    }

    // Fixed order: ascending per-term upper bound. cum[i] bounds the best
    // possible combined contribution of lists 0..=i.
    cursors.sort_unstable_by(|a, b| {
        a.list_max_score()
            .partial_cmp(&b.list_max_score())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let cum: Vec<f64> = cursors
        .iter()
        .scan(0.0f64, |acc, c| {
            *acc += c.list_max_score() as f64;
            Some(*acc)
        })
        .collect();

    let avg_doc_len = index.avg_doc_len();
    let n = cursors.len();
    let mut top_k = TopK::new(k);
    // First essential list: grows monotonically as the threshold rises.
    let mut essential = 0usize;

    loop {
        let threshold = top_k.threshold() as f64;
        while essential < n && cum[essential] <= threshold {
            essential += 1;
        }
        if essential >= n {
            // Even all lists combined cannot beat the threshold.
            break;
        }

        // Candidate: smallest current document among essential lists.
        let mut candidate = u32::MAX;
        for cursor in &cursors[essential..] {
            candidate = candidate.min(cursor.doc_id());
        }
        if candidate == u32::MAX {
            break; // essential lists exhausted
        }
        // A hidden candidate (out of the query scope) is skipped without
        // scoring, together with every hidden document up to the next
        // admitted one: documents before the candidate occur only in
        // non-essential lists, whose summed bounds cannot clear the
        // threshold, and documents between the two are hidden. So every
        // cursor may seek straight to the admitted document.
        let admitted = index.next_live(candidate);
        if admitted != candidate {
            for cursor in cursors.iter_mut() {
                cursor.seek(admitted, &mut stats);
            }
            continue;
        }

        // Gather contributions from every cursor already positioned on the
        // candidate (essential or not), advancing them past it. No cursor
        // is ever left resting on an evaluated document.
        let doc_len = index.doc_len(candidate);
        let mut score = 0.0f64;
        for cursor in cursors.iter_mut() {
            if cursor.doc_id() == candidate {
                score += bm25::term_contribution(
                    cursor.idf(),
                    cursor.current_tf(),
                    doc_len,
                    avg_doc_len,
                ) as f64;
                cursor.next(&mut stats);
            }
        }

        // Probe non-essential lists from the highest bound down, abandoning
        // as soon as even the remaining bounds cannot reach the threshold.
        // Both `score` and `cum` accumulate in `f64` over `next_up()` per-term
        // bounds, so grouped-bound vs individual-term rounding cannot prune a
        // winning document.
        for i in (0..essential).rev() {
            if score + cum[i] <= threshold {
                break;
            }
            let cursor = &mut cursors[i];
            if cursor.doc_id() < candidate {
                cursor.seek(candidate, &mut stats);
            }
            if cursor.doc_id() == candidate {
                score += bm25::term_contribution(
                    cursor.idf(),
                    cursor.current_tf(),
                    doc_len,
                    avg_doc_len,
                ) as f64;
                cursor.next(&mut stats);
            }
        }

        stats.num_docs_scored += 1;
        if !index.is_deleted(candidate) {
            top_k.insert(candidate, score as f32);
        }
    }

    (top_k.into_sorted_hits(), stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::indexer::{IndexBuilder, InputDoc, SearchableIndex};
    use crate::reorder::ReorderStrategy;
    use crate::storage;

    #[test]
    fn five_term_grouped_bound_is_sound_in_f64_where_f32_inverts() {
        // Real 11-document disk corpus (doc_len = avg_doc_len = 10):
        // 8 background docs carry `t1..t4` (so df = 9/11), 1 pad-only doc,
        // `incumbent` carries `rare5` + pads, and `winner` carries `rare5` +
        // `t1..t4`. For these exact BM25 stats, `f32` grouped bounds
        // `sr + (((b1 + b1) + b1) + b1)` round BELOW `((((sr + s1) + s1) + s1) + s1)`,
        // whereas `f64` accumulation keeps the grouped bound strictly >= the sum.
        let mut docs = Vec::with_capacity(11);
        for i in 0..8 {
            docs.push(InputDoc {
                id: format!("bg_{i}"),
                title: String::new(),
                body: "t1 t2 t3 t4 pad pad pad pad pad pad".into(),
            });
        }
        docs.push(InputDoc {
            id: "pad_only".into(),
            title: String::new(),
            body: "pad pad pad pad pad pad pad pad pad pad".into(),
        });
        docs.push(InputDoc {
            id: "incumbent".into(),
            title: String::new(),
            body: "rare5 pad pad pad pad pad pad pad pad pad".into(),
        });
        docs.push(InputDoc {
            id: "winner".into(),
            title: String::new(),
            body: "rare5 t1 t2 t3 t4 pad pad pad pad pad".into(),
        });

        let mut builder = IndexBuilder::new(false, 1, 16, ReorderStrategy::None);
        builder.add_documents(&docs);
        let index = builder.finish();
        let tmp = tempfile::tempdir().unwrap();
        storage::save_index(&index, tmp.path()).unwrap();
        let disk = storage::load_index(tmp.path()).unwrap();

        let avg = disk.avg_doc_len();
        let p_rare = disk.term_postings("rare5").unwrap();
        let p_t1 = disk.term_postings("t1").unwrap();
        let sr = bm25::term_contribution(p_rare.idf, 1, 10, avg);
        let s1 = bm25::term_contribution(p_t1.idf, 1, 10, avg);
        let b1 = p_t1.list_bound();

        // Confirm the exact f32 grouped-bound inversion that f64 fixes.
        let cum3_f32 = ((b1 + b1) + b1) + b1;
        let grouped_f32 = sr + cum3_f32;
        let seq_f32 = (((sr + s1) + s1) + s1) + s1;
        assert!(
            grouped_f32 < seq_f32,
            "expected f32 inversion: grouped_f32={grouped_f32} seq_f32={seq_f32}"
        );

        let cum3_f64 = (((b1 as f64) + (b1 as f64)) + (b1 as f64)) + (b1 as f64);
        let grouped_f64 = (sr as f64) + cum3_f64;
        let final_f64 = ((((sr as f64) + (s1 as f64)) + (s1 as f64)) + (s1 as f64)) + (s1 as f64);
        assert!(grouped_f64 >= final_f64);

        let terms: Vec<String> = ["t1", "t2", "t3", "t4", "rare5"]
            .into_iter()
            .map(String::from)
            .collect();
        let (ms_hits, _) = search(&disk, &terms, 1);
        let (bmw_hits, _) = crate::block_max_wand::search(&disk, &terms, 1);
        assert_eq!(disk.doc_summary(ms_hits[0].doc_id).id, "winner");
        assert_eq!(disk.doc_summary(bmw_hits[0].doc_id).id, "winner");
        assert_eq!(ms_hits[0].score, final_f64 as f32);
        assert_eq!(bmw_hits[0].score, final_f64 as f32);
    }
}
