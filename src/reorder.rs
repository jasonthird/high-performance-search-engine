//! Document reordering for better index compression.
//!
//! Posting lists store doc_id *gaps*. If documents that share terms get
//! adjacent doc_ids, gaps shrink and bit-packing needs fewer bits — and
//! block max scores cluster, which also helps Block-Max WAND skip more.
//! Reordering is purely a renumbering: it cannot change search results,
//! only the internal ids (a fact the tests verify).
//!
//! Two strategies:
//!
//! - `Path`: sort documents by external id. For corpora whose ids are file
//!   paths or URLs, lexicographic order clusters similar documents (same
//!   directory/site). A classic, nearly free heuristic.
//!
//! - `Bp`: recursive graph bisection ("BP") from Dhulipala et al.,
//!   "Compressing Graphs and Indexes with Recursive Graph Bisection",
//!   KDD 2016 — the state-of-the-art doc-id assignment used by modern
//!   engines. Documents are recursively split into two halves; within each
//!   split, documents are greedily swapped between halves to minimize an
//!   estimate of the compressed inverted-index size (the log-gap cost).

use rayon::prelude::*;

#[cfg(feature = "gpu")]
pub mod gpu;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReorderStrategy {
    /// Keep input order.
    None,
    /// Sort by external document id (path/URL clustering).
    Path,
    /// Recursive graph bisection (minimize estimated log-gap cost).
    Bp,
    /// Recursive graph bisection with the per-iteration gain computation
    /// running on the GPU (requires the `gpu` feature).
    BpGpu,
}

/// Stop recursing below this partition size; tiny partitions don't affect
/// the cost model enough to matter.
const BP_MIN_PARTITION: usize = 32;
/// Maximum swap iterations per bisection level (the paper uses ~20; gains
/// flatten quickly).
const BP_MAX_ITERS: usize = 12;
/// Safety cap on recursion depth (2^40 docs is unreachable anyway).
const BP_MAX_DEPTH: usize = 40;

/// Compute a BP ordering. `doc_terms[d]` lists the distinct term ids of
/// document `d`. Returns a permutation: `order[new_pos] = old_doc_index`.
pub fn bp_order(doc_terms: &[Vec<u32>]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..doc_terms.len() as u32).collect();
    bisect(&mut order, doc_terms, 0);
    order
}

/// Estimated cost (in bits, up to constants) of a term that occurs in `deg`
/// documents of a partition holding `n` documents: each of its `deg` gaps
/// costs about log2(n / (deg + 1)) bits.
fn cost(deg: u32, n: usize) -> f32 {
    if deg == 0 {
        return 0.0;
    }
    deg as f32 * (n as f32 / (deg as f32 + 1.0)).log2()
}

pub(crate) fn bisect(order: &mut [u32], doc_terms: &[Vec<u32>], depth: usize) {
    let n = order.len();
    if n <= BP_MIN_PARTITION || depth >= BP_MAX_DEPTH {
        return;
    }
    let mid = n / 2;

    // Remap this partition's terms to a dense local id space in flat CSR
    // arrays so degree counting and parallel gain evaluation stay contiguous
    // without per-document Vec allocations.
    let mut local_ids =
        std::collections::HashMap::with_hasher(crate::indexer::FnvBuildHasher);
    let mut local_offsets = Vec::with_capacity(n + 1);
    let total_edges: usize = order
        .iter()
        .map(|&doc| doc_terms[doc as usize].len())
        .sum();
    let mut local_terms = Vec::with_capacity(total_edges);
    local_offsets.push(0);
    for &doc in order.iter() {
        for &t in &doc_terms[doc as usize] {
            let next_id = local_ids.len() as u32;
            let lid = *local_ids.entry(t).or_insert(next_id);
            local_terms.push(lid);
        }
        local_offsets.push(local_terms.len());
    }
    let num_local_terms = local_ids.len();
    drop(local_ids);

    // side[i]: false = left half, true = right half (i indexes `order`).
    let mut side: Vec<bool> = (0..n).map(|i| i >= mid).collect();
    let (n_left, n_right) = (mid, n - mid);
    // Precompute cost(deg, n_side) tables once per bisection level so the
    // parallel inner loop performs 4 array lookups instead of 4 log2() calls
    // per document-term edge.
    let cost_left: Vec<f32> = (0..=n_left + 1)
        .map(|d| cost(d as u32, n_left))
        .collect();
    let cost_right: Vec<f32> = (0..=n_right + 1)
        .map(|d| cost(d as u32, n_right))
        .collect();
    let mut deg_left = vec![0u32; num_local_terms];
    let mut deg_right = vec![0u32; num_local_terms];

    for _ in 0..BP_MAX_ITERS {
        // Term degrees per side.
        deg_left.fill(0);
        deg_right.fill(0);
        for i in 0..n {
            let deg = if side[i] {
                &mut deg_right
            } else {
                &mut deg_left
            };
            for &t in &local_terms[local_offsets[i]..local_offsets[i + 1]] {
                deg[t as usize] += 1;
            }
        }

        // Move gain for every document, computed in parallel.
        let gains: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| {
                let is_right = side[i];
                let mut gain = 0.0f32;
                for &t in &local_terms[local_offsets[i]..local_offsets[i + 1]] {
                    let dl = deg_left[t as usize] as usize;
                    let dr = deg_right[t as usize] as usize;
                    gain += if is_right {
                        (cost_right[dr] + cost_left[dl])
                            - (cost_right[dr - 1] + cost_left[dl + 1])
                    } else {
                        (cost_left[dl] + cost_right[dr])
                            - (cost_left[dl - 1] + cost_right[dr + 1])
                    };
                }
                gain
            })
            .collect();

        // Candidates from each side, best gain first (deterministic ties).
        let by_gain_desc = |a: &usize, b: &usize| {
            gains[*b]
                .partial_cmp(&gains[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(b))
        };
        let mut left: Vec<usize> = (0..n).filter(|&i| !side[i]).collect();
        let mut right: Vec<usize> = (0..n).filter(|&i| side[i]).collect();
        left.sort_unstable_by(by_gain_desc);
        right.sort_unstable_by(by_gain_desc);

        // Swap the best pairs while the combined gain is positive.
        let mut swapped = 0;
        for (&l, &r) in left.iter().zip(&right) {
            if gains[l] + gains[r] <= 0.0 {
                break;
            }
            side[l] = true;
            side[r] = false;
            swapped += 1;
        }
        if swapped == 0 {
            break; // converged
        }
    }

    // Stable-partition `order` by final side assignment.
    let reordered: Vec<u32> = (0..n)
        .filter(|&i| !side[i])
        .chain((0..n).filter(|&i| side[i]))
        .map(|i| order[i])
        .collect();
    order.copy_from_slice(&reordered);

    // Recurse on both halves in parallel; they are disjoint.
    let (left_half, right_half) = order.split_at_mut(mid);
    rayon::join(
        || bisect(left_half, doc_terms, depth + 1),
        || bisect(right_half, doc_terms, depth + 1),
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn is_permutation(order: &[u32], n: usize) -> bool {
        let mut seen = vec![false; n];
        for &d in order {
            if seen[d as usize] {
                return false;
            }
            seen[d as usize] = true;
        }
        order.len() == n
    }

    /// Total log-gap cost of an ordering: for every term, the sum of
    /// log2(gap) over consecutive occurrences. Lower = more compressible.
    /// Also used by the GPU BP tests.
    pub(crate) fn log_gap_cost(order: &[u32], doc_terms: &[Vec<u32>]) -> f64 {
        let num_terms = doc_terms.iter().flatten().max().map_or(0, |&t| t + 1) as usize;
        let mut new_pos = vec![0u32; doc_terms.len()];
        for (pos, &doc) in order.iter().enumerate() {
            new_pos[doc as usize] = pos as u32;
        }
        let mut term_positions: Vec<Vec<u32>> = vec![Vec::new(); num_terms];
        for (doc, terms) in doc_terms.iter().enumerate() {
            for &t in terms {
                term_positions[t as usize].push(new_pos[doc]);
            }
        }
        let mut total = 0.0f64;
        for positions in &mut term_positions {
            positions.sort_unstable();
            for pair in positions.windows(2) {
                total += f64::from(pair[1] - pair[0]).log2();
            }
        }
        total
    }

    /// Two "topics" with disjoint vocabularies, documents interleaved —
    /// the worst case for gap compression.
    fn interleaved_corpus(n: usize) -> Vec<Vec<u32>> {
        (0..n)
            .map(|i| {
                let base = if i % 2 == 0 { 0u32 } else { 50 };
                (0..10).map(|j| base + (i as u32 * 3 + j) % 50).collect()
            })
            .collect()
    }

    #[test]
    fn bp_returns_a_permutation() {
        let docs = interleaved_corpus(500);
        let order = bp_order(&docs);
        assert!(is_permutation(&order, docs.len()));
    }

    #[test]
    fn bp_reduces_log_gap_cost_on_clustered_corpus() {
        let docs = interleaved_corpus(2000);
        let identity: Vec<u32> = (0..docs.len() as u32).collect();
        let order = bp_order(&docs);

        let before = log_gap_cost(&identity, &docs);
        let after = log_gap_cost(&order, &docs);
        assert!(
            after < before * 0.8,
            "BP should cut log-gap cost noticeably: before={before:.0}, after={after:.0}"
        );
    }

    #[test]
    fn bp_handles_tiny_and_empty_inputs() {
        assert!(bp_order(&[]).is_empty());
        let one = vec![vec![1u32, 2]];
        assert_eq!(bp_order(&one), vec![0]);
        let few: Vec<Vec<u32>> = (0..5).map(|i| vec![i as u32]).collect();
        assert!(is_permutation(&bp_order(&few), 5));
    }
}
