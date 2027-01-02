//! Exact top-k Block-Max MaxScore query execution over BM25 (Turtle & Flood,
//! 1995; per-block upper bounds).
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
//! Block-Max MaxScore tightens both halves with per-block impact bounds:
//! 1. Essential cursors sitting on `candidate` first check their combined
//!    block-level upper bound + `cum[essential - 1]` against `threshold` before
//!    fetching `doc_len`, unpacking `tf`, or touching non-essential lists; when
//!    only a single essential cursor can contribute up to its block boundary,
//!    the entire block is skipped in one seek.
//! 2. Non-essential lists (`0..essential`) are probed backward using
//!    `shallow_block_for(candidate)` metadata to tighten the remaining upper
//!    bound and abort early without decoding blocks that cannot clear
//!    `threshold`.
//!
//! Like Block-Max WAND, every skip is justified by a safe upper bound, so
//! the top-k is exactly what an exhaustive BM25 scan would return (verified
//! against the naive oracle in tests). The engine uses Block-Max MaxScore for
//! queries with many unique terms and Block-Max WAND otherwise.

use crate::block_max_wand::{Cursor, SearchHit, SearchStats, TopK};
#[cfg(test)]
use crate::bm25;
use crate::indexer::SearchableIndex;

/// Exact top-k Block-Max MaxScore search. Duplicate terms are ignored, as in
/// [`crate::block_max_wand::search`].
pub fn search<I: SearchableIndex + ?Sized>(
    index: &I,
    terms: &[String],
    k: usize,
) -> (Vec<SearchHit>, SearchStats) {
    let mut unique_terms: Vec<&str> = Vec::with_capacity(terms.len());
    for term in terms {
        let s = term.as_str();
        if !unique_terms.contains(&s) {
            unique_terms.push(s);
        }
    }
    search_unique(index, &unique_terms, k)
}

/// Exact top-k Block-Max MaxScore search over pre-deduplicated query terms.
pub(crate) fn search_unique<I: SearchableIndex + ?Sized>(
    index: &I,
    unique_terms: &[&str],
    k: usize,
) -> (Vec<SearchHit>, SearchStats) {
    let mut stats = SearchStats {
        num_docs_total: index.num_docs(),
        num_query_terms: unique_terms.len(),
        ..SearchStats::default()
    };

    if k == 0 {
        return (Vec::new(), stats);
    }

    let mut cursors: Vec<Cursor> = Vec::with_capacity(unique_terms.len());
    for &term in unique_terms {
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
        // threshold, and documents between the two are hidden. Essential
        // cursors seek straight to the admitted document; non-essential
        // cursors remain lazy until probed.
        let admitted = index.next_live(candidate);
        if admitted != candidate {
            for cursor in &mut cursors[essential..] {
                cursor.seek(admitted, &mut stats);
            }
            continue;
        }

        let non_ess_bound = if essential > 0 { cum[essential - 1] } else { 0.0 };

        // Check block-level upper bound of essential cursors positioned on
        // `candidate` before reading doc_len or unpacking TFs.
        let mut ess_block_bound = 0.0f64;
        let mut matching_ess_count = 0usize;
        let mut matching_ess_idx = essential;
        let mut min_matching_boundary = u32::MAX;
        let mut next_other_ess = u32::MAX;
        for (offset, cursor) in cursors[essential..].iter().enumerate() {
            let d = cursor.doc_id();
            if d == candidate {
                let (b_max, b_end) = cursor.current_block_info();
                ess_block_bound += b_max as f64;
                min_matching_boundary = min_matching_boundary.min(b_end);
                matching_ess_count += 1;
                matching_ess_idx = essential + offset;
            } else {
                next_other_ess = next_other_ess.min(d);
            }
        }

        if ess_block_bound + non_ess_bound <= threshold {
            // Even with every non-essential list at its global max and the
            // matching essential list(s) at their block max, `candidate`
            // cannot beat `threshold` — and neither can any doc up to
            // `min(min_matching_boundary + 1, next_other_ess)` when a single
            // essential cursor sits at `candidate`.
            if matching_ess_count == 1 {
                let jump_to = min_matching_boundary
                    .saturating_add(1)
                    .min(next_other_ess)
                    .max(candidate.saturating_add(1));
                cursors[matching_ess_idx].seek(jump_to, &mut stats);
            } else {
                for cursor in &mut cursors[essential..] {
                    if cursor.doc_id() == candidate {
                        cursor.next(&mut stats);
                    }
                }
            }
            continue;
        }

        // Gather exact BM25 contributions from essential cursors on
        // `candidate`, advancing them past it.
        let doc_len = index.doc_len(candidate);
        let mut score = 0.0f64;
        for cursor in &mut cursors[essential..] {
            if cursor.doc_id() == candidate {
                score += cursor.contribution(doc_len) as f64;
                cursor.next(&mut stats);
            }
        }

        // Probe non-essential lists from the highest bound down, tightening
        // the remaining upper bound via block metadata (`shallow_block_for`)
        // before decoding any posting block. Both `score` and `cum` accumulate
        // in `f64` over `next_up()` bounds so grouped-bound vs individual-term
        // rounding cannot prune a winning document.
        for i in (0..essential).rev() {
            if score + cum[i] <= threshold {
                break;
            }
            let prev_cum = if i > 0 { cum[i - 1] } else { 0.0 };
            let cursor = &mut cursors[i];
            let d = cursor.doc_id();
            if d > candidate {
                continue;
            }
            if d < candidate {
                let Some((block_max, _)) = cursor.shallow_block_for(candidate) else {
                    cursor.exhaust();
                    continue;
                };
                if score + prev_cum + (block_max as f64) <= threshold {
                    break;
                }
                cursor.seek(candidate, &mut stats);
            }
            if cursor.doc_id() == candidate {
                score += cursor.contribution(doc_len) as f64;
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
