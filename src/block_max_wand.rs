//! Exact top-k Block-Max WAND query execution over BM25.
//!
//! The high-level idea:
//!
//! 1. Keep one cursor per query term, positioned in that term's posting list
//!    (sorted by doc_id). Cursors only ever move forward.
//! 2. Maintain a bounded min-heap of the best k results seen so far. Once the
//!    heap is full, its minimum score is the *threshold*: a document must
//!    score strictly above it to enter the top-k.
//! 3. WAND pivoting: sort cursors by their current doc_id and find the first
//!    prefix whose summed per-term upper bounds exceed the threshold. No
//!    document before the pivot document can possibly beat the threshold, so
//!    everything before it is skipped without scoring.
//! 4. Block-max refinement: per-term upper bounds are coarse. Before scoring
//!    the pivot, sum the *block* max scores of the blocks that contain the
//!    pivot document. If even that refined bound cannot beat the threshold,
//!    skip past the end of the shortest of those blocks — entire blocks of
//!    postings are skipped without decoding them.
//! 5. Only when a document survives both checks is it scored *exactly* with
//!    BM25. Because every skip is justified by a safe upper bound, the final
//!    top-k is identical to what a naive exhaustive BM25 scan would return.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use serde::Serialize;

#[cfg(test)]
use crate::bm25;
use crate::indexer::SearchableIndex;
use crate::postings::TermPostings;

/// Debug counters exposed by every search.
#[derive(Debug, Default, Clone, Serialize)]
pub struct SearchStats {
    pub num_docs_total: usize,
    pub num_query_terms: usize,
    pub num_postings_visited: usize,
    pub num_docs_scored: usize,
    pub num_blocks_visited: usize,
    pub num_blocks_skipped: usize,
}

/// A scored document (internal doc_id).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchHit {
    pub doc_id: u32,
    pub score: f32,
}

/// Entry in the top-k min-heap.
///
/// Ordering: by score ascending, then by doc_id *descending*. In a min-heap
/// this means that among equal scores the largest doc_id is evicted first,
/// so ties are resolved in favor of smaller doc_ids — the same tie-break as
/// sorting by (score desc, doc_id asc).
#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    score: f32,
    doc_id: u32,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.doc_id == other.doc_id
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Scores are always finite BM25 values, so partial_cmp cannot fail.
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| other.doc_id.cmp(&self.doc_id))
    }
}

/// Bounded min-heap holding the current top-k candidates.
pub struct TopK {
    k: usize,
    heap: BinaryHeap<Reverse<HeapEntry>>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k + 1),
        }
    }

    /// Current pruning threshold: the k-th best score once the heap is full,
    /// otherwise -inf (every positive score is competitive).
    pub fn threshold(&self) -> f32 {
        if self.k == 0 {
            return f32::INFINITY;
        }
        if self.heap.len() == self.k {
            self.heap
                .peek()
                .map(|e| e.0.score)
                .unwrap_or(f32::NEG_INFINITY)
        } else {
            f32::NEG_INFINITY
        }
    }

    /// Insert a candidate if it strictly beats the threshold.
    pub fn insert(&mut self, doc_id: u32, score: f32) -> bool {
        if self.k == 0 || score <= self.threshold() {
            return false;
        }
        self.heap.push(Reverse(HeapEntry { score, doc_id }));
        if self.heap.len() > self.k {
            self.heap.pop();
        }
        true
    }

    /// Drain into hits sorted by (score desc, doc_id asc).
    pub fn into_sorted_hits(self) -> Vec<SearchHit> {
        let mut hits: Vec<SearchHit> = self
            .heap
            .into_iter()
            .map(|Reverse(e)| SearchHit {
                doc_id: e.doc_id,
                score: e.score,
            })
            .collect();
        hits.sort_unstable_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        hits
    }
}

/// Forward-only cursor over one term's posting data.
///
/// Postings are pulled through [`TermPostings::decode_block`], so the cursor
/// works identically over in-memory postings and compressed, memory-mapped
/// blocks — and a block that is never entered is never decoded (nor paged in
/// from disk, in the mmap case).
pub(crate) struct Cursor<'a> {
    term: TermPostings<'a>,
    /// Term-level upper bound under the query's stats (cached).
    list_bound: f32,
    /// Current posting index (global across blocks).
    pos: usize,
    /// Index of the block containing `pos` (kept loosely in sync; see
    /// `align_block`).
    block: usize,
    /// Monotonic forward block cursor for `shallow_block_for` probes so
    /// repeated shallow probes at non-decreasing targets do not rescan
    /// already-passed blocks.
    probe_block: usize,
    /// Cached doc_id at `pos` (u32::MAX when exhausted).
    current_doc: u32,
    /// Lazily decoded doc_ids of `decoded_block`. Term frequencies are not
    /// decoded here — they are fetched individually only when scoring.
    decoded_docs: Vec<u32>,
    decoded_block: Option<usize>,
    /// Cached compressed TF stream parameters for `decoded_block`.
    decoded_tf: Option<(&'a [u8], usize, u8)>,
    /// Last posting position counted in the stats (avoid double-counting).
    counted_pos: Option<usize>,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(term: TermPostings<'a>, stats: &mut SearchStats) -> Self {
        let list_bound = term.list_bound();
        let mut cursor = Self {
            term,
            list_bound,
            pos: 0,
            block: 0,
            probe_block: 0,
            current_doc: u32::MAX,
            decoded_docs: Vec::with_capacity(crate::postings::DEFAULT_BLOCK_SIZE),
            decoded_block: None,
            decoded_tf: None,
            counted_pos: None,
        };
        cursor.load_current(stats);
        cursor
    }

    #[inline(always)]
    pub(crate) fn is_exhausted(&self) -> bool {
        self.pos >= self.term.df
    }

    /// Current doc_id, or u32::MAX when exhausted (sorts last).
    #[inline(always)]
    pub(crate) fn doc_id(&self) -> u32 {
        self.current_doc
    }

    #[inline(always)]
    pub(crate) fn list_max_score(&self) -> f32 {
        self.list_bound
    }

    /// Upper bound and max_doc_id of the block holding the cursor's current posting.
    #[inline(always)]
    pub(crate) fn current_block_info(&self) -> (f32, u32) {
        (
            self.term.block_bound(self.block),
            self.term.block_max_doc_ids[self.block],
        )
    }

    /// Mark the cursor exhausted without decoding any further blocks.
    #[inline(always)]
    pub(crate) fn exhaust(&mut self) {
        self.pos = self.term.df;
        self.current_doc = u32::MAX;
    }

    /// Bring `block` forward so it contains `pos`.
    #[inline(always)]
    fn align_block(&mut self) {
        let nb = self.term.num_blocks();
        while self.block < nb && self.term.block_end(self.block) <= self.pos {
            self.block += 1;
        }
        if self.probe_block < self.block {
            self.probe_block = self.block;
        }
    }

    /// Refresh the cached doc_id at `pos`, decoding its block if needed.
    #[inline]
    fn load_current(&mut self, stats: &mut SearchStats) {
        if self.is_exhausted() {
            self.current_doc = u32::MAX;
            return;
        }
        self.align_block();
        if self.decoded_block != Some(self.block) {
            self.decoded_tf = self.term.decode_docs_cached(self.block, &mut self.decoded_docs);
            self.decoded_block = Some(self.block);
            stats.num_blocks_visited += 1;
        }
        self.current_doc = self.decoded_docs[self.pos - self.term.block_start(self.block)];
        if self.counted_pos != Some(self.pos) {
            self.counted_pos = Some(self.pos);
            stats.num_postings_visited += 1;
        }
    }

    /// Term frequency of the current posting. Only called when the document
    /// is actually scored; in the compressed source this uses cached header
    /// offsets so `tf == 1` blocks return in a single branch.
    #[inline(always)]
    pub(crate) fn current_tf(&self) -> u32 {
        let within = self.pos - self.term.block_start(self.block);
        if let Some((payload, tf_bit_base, tf_bits)) = self.decoded_tf {
            crate::compress::block_tf_fast(payload, tf_bit_base, tf_bits, within)
        } else {
            self.term.tf_at(self.block, within)
        }
    }

    #[inline(always)]
    pub(crate) fn contribution(&self, doc_len: u32) -> f32 {
        self.term.contribution(self.current_tf(), doc_len)
    }

    /// Move to the next posting (after the current one was scored).
    #[inline]
    pub(crate) fn next(&mut self, stats: &mut SearchStats) {
        self.pos += 1;
        self.load_current(stats);
    }

    /// Advance to the first posting with doc_id >= target, skipping whole
    /// blocks via metadata wherever possible.
    #[inline]
    pub(crate) fn seek(&mut self, target: u32, stats: &mut SearchStats) {
        if self.current_doc >= target {
            return; // also covers the exhausted case (u32::MAX)
        }
        self.align_block();
        // Skip entire blocks that end before the target: their postings are
        // never decoded.
        let nb = self.term.num_blocks();
        while self.block < nb && self.term.block_max_doc_ids[self.block] < target {
            self.block += 1;
            stats.num_blocks_skipped += 1;
        }
        if self.probe_block < self.block {
            self.probe_block = self.block;
        }
        if self.block >= nb {
            self.pos = self.term.df;
            self.current_doc = u32::MAX;
            return;
        }
        // Binary-search the landing position inside the target block (its
        // doc_ids are sorted and its max_doc_id >= target, so a position
        // exists). Decode the block first if this cursor hasn't yet.
        let start_idx = self.term.block_start(self.block);
        if self.decoded_block != Some(self.block) {
            self.decoded_tf = self.term.decode_docs_cached(self.block, &mut self.decoded_docs);
            self.decoded_block = Some(self.block);
            stats.num_blocks_visited += 1;
        }
        let from = self.pos.max(start_idx) - start_idx;
        let within = from + self.decoded_docs[from..].partition_point(|&d| d < target);
        self.pos = start_idx + within;
        self.load_current(stats);
    }

    /// Block-max "shallow" probe: the upper bound and boundary of the block
    /// that would contain the first posting with doc_id >= target. Reads only
    /// block metadata; does not move the posting cursor or decode anything.
    /// Uses `probe_block` to avoid rescanning skipped blocks on monotonic targets.
    #[inline]
    pub(crate) fn shallow_block_for(&mut self, target: u32) -> Option<(f32, u32)> {
        let max_docs = self.term.block_max_doc_ids;
        let nb = max_docs.len();
        let mut b = self.probe_block.max(self.block);
        if b < nb && b > self.block && max_docs[b - 1] >= target {
            b = self.block;
        }
        while b < nb && max_docs[b] < target {
            b += 1;
        }
        self.probe_block = b;
        if b < nb {
            Some((self.term.block_bound(b), max_docs[b]))
        } else {
            None
        }
    }
}

/// Insertion-sort compact 8-byte `(doc_id, cursor_idx)` handles in ascending `doc_id` order.
/// Because WAND moves only 1 cursor on almost every iteration, insertion sort runs in ~O(C)
/// register comparisons without moving ~256-byte `Cursor` structs in memory.
#[inline(always)]
fn sort_order(order: &mut [(u32, usize)]) {
    for i in 1..order.len() {
        let cur = order[i];
        let mut j = i;
        while j > 0 && order[j - 1].0 > cur.0 {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = cur;
    }
}

/// Exact top-k Block-Max WAND search over any [`SearchableIndex`].
///
/// `terms` must already be tokenized. Duplicates are ignored: each unique
/// term contributes once, so "pizza pizza" scores like "pizza".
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

/// Exact top-k Block-Max WAND search over pre-deduplicated query terms.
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

    let mut order: Vec<(u32, usize)> = cursors
        .iter()
        .enumerate()
        .map(|(i, c)| (c.doc_id(), i))
        .collect();
    let mut top_k = TopK::new(k);

    loop {
        // Order compact `(doc_id, cursor_idx)` handles; exhausted cursors sort last.
        sort_order(&mut order);
        let threshold = top_k.threshold() as f64;

        // --- WAND pivot selection -------------------------------------
        // Find the first prefix of cursors whose summed term upper bounds
        // exceed the threshold. A document can only beat the threshold if it
        // contains at least the pivot term (or a later one): any document
        // before the pivot doc matches only a prefix of cursors whose total
        // upper bound is <= threshold.
        let mut pivot = None;
        let mut acc = 0.0f64;
        for (i, &(d, ci)) in order.iter().enumerate() {
            if d == u32::MAX {
                break;
            }
            acc += cursors[ci].list_max_score() as f64;
            if acc > threshold {
                pivot = Some(i);
                break;
            }
        }
        let Some(mut p) = pivot else {
            // Even using all remaining terms no document can beat the
            // threshold: the top-k is final.
            break;
        };
        let pivot_doc = order[p].0;
        if pivot_doc == u32::MAX {
            break;
        }
        // A hidden pivot (out of the query scope) can never be returned, and
        // neither can any hidden document between it and the next admitted
        // one. Every cursor at or before the pivot may therefore leap to that
        // next admitted document: documents in between either are hidden or
        // match only cursors beyond the pivot prefix, whose bound is already
        // known not to clear the threshold. For a scope that keeps one file
        // in a thousand, this is what turns a filter into less work rather
        // than more.
        let admitted = index.next_live(pivot_doc);
        if admitted != pivot_doc {
            for &mut (ref mut d, ci) in &mut order[..=p] {
                cursors[ci].seek(admitted, &mut stats);
                *d = cursors[ci].doc_id();
            }
            continue;
        }
        // Extend the pivot prefix over every cursor already positioned on
        // pivot_doc. Their contributions are part of pivot_doc's upper bound;
        // leaving them out would make the block-max skip below unsafe.
        while p + 1 < order.len() && order[p + 1].0 == pivot_doc {
            p += 1;
        }

        // --- Block-max refinement --------------------------------------
        // Sum the *block-level* upper bounds of the blocks that would contain
        // pivot_doc. This is a much tighter (still safe) bound than the
        // per-list max used for pivoting. Also track the nearest block
        // boundary, which tells us how far we may safely jump if the bound
        // fails.
        let mut block_bound = 0.0f64;
        let mut min_block_boundary = u32::MAX;
        for &(_, ci) in &order[..=p] {
            if let Some((block_max, boundary)) = cursors[ci].shallow_block_for(pivot_doc) {
                block_bound += block_max as f64;
                min_block_boundary = min_block_boundary.min(boundary);
            }
        }

        if block_bound > threshold {
            if order[0].0 == pivot_doc {
                // All cursors up to the pivot are aligned on pivot_doc:
                // score it exactly with BM25 in f64 to match pruning bounds.
                let doc_len = index.doc_len(pivot_doc);
                let mut score = 0.0f64;
                for &mut (ref mut d, ci) in &mut order {
                    if *d == pivot_doc {
                        score += cursors[ci].contribution(doc_len) as f64;
                        cursors[ci].next(&mut stats);
                        *d = cursors[ci].doc_id();
                    } else if *d > pivot_doc {
                        break;
                    }
                }
                stats.num_docs_scored += 1;
                if !index.is_deleted(pivot_doc) {
                    top_k.insert(pivot_doc, score as f32);
                }
            } else {
                // Not aligned yet: move ONE lagging cursor up to the pivot —
                // the one with the largest upper bound, which tightens future
                // pivots fastest (the standard WAND heuristic). The others
                // stay lazy: if the pivot later jumps past them, their blocks
                // are never decoded at all. Documents in between match only
                // cursors[0..p], whose summed upper bounds are <= threshold,
                // so they are safely skipped.
                let mut chosen_pos = 0; // order[0].0 < pivot_doc here
                let mut chosen_bound = cursors[order[0].1].list_max_score();
                for (pos, &(d, ci)) in order[..p].iter().enumerate().skip(1) {
                    if d < pivot_doc {
                        let b = cursors[ci].list_max_score();
                        if b > chosen_bound {
                            chosen_pos = pos;
                            chosen_bound = b;
                        }
                    }
                }
                let ci = order[chosen_pos].1;
                cursors[ci].seek(pivot_doc, &mut stats);
                order[chosen_pos].0 = cursors[ci].doc_id();
            }
        } else {
            // Even the block-level bound cannot beat the threshold, so no
            // document inside the current blocks can win. Jump past the
            // nearest block boundary (but not past the next cursor's current
            // document, which may add another term's contribution). As above,
            // move only the cursor with the largest upper bound; every cursor
            // in 0..=p has doc_id <= pivot_doc < next_doc, so all qualify.
            let mut next_doc = min_block_boundary.saturating_add(1);
            if let Some(&(next_d, _)) = order.get(p + 1) {
                next_doc = next_doc.min(next_d);
            }
            next_doc = next_doc.max(pivot_doc.saturating_add(1));
            let mut chosen_pos = 0;
            let mut chosen_bound = cursors[order[0].1].list_max_score();
            for (pos, &(_, ci)) in order[..=p].iter().enumerate().skip(1) {
                let b = cursors[ci].list_max_score();
                if b > chosen_bound {
                    chosen_pos = pos;
                    chosen_bound = b;
                }
            }
            let ci = order[chosen_pos].1;
            cursors[ci].seek(next_doc, &mut stats);
            order[chosen_pos].0 = cursors[ci].doc_id();
        }
    }

    (top_k.into_sorted_hits(), stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_keeps_best_scores() {
        let mut top_k = TopK::new(3);
        for (doc_id, score) in [(0, 1.0), (1, 5.0), (2, 3.0), (3, 4.0), (4, 0.5)] {
            top_k.insert(doc_id, score);
        }
        let hits = top_k.into_sorted_hits();
        let ids: Vec<u32> = hits.iter().map(|h| h.doc_id).collect();
        assert_eq!(ids, vec![1, 3, 2]);
        assert_eq!(hits[0].score, 5.0);
    }

    #[test]
    fn top_k_threshold_tracks_kth_score() {
        let mut top_k = TopK::new(2);
        assert_eq!(top_k.threshold(), f32::NEG_INFINITY);
        top_k.insert(0, 2.0);
        assert_eq!(top_k.threshold(), f32::NEG_INFINITY);
        top_k.insert(1, 5.0);
        assert_eq!(top_k.threshold(), 2.0);
        top_k.insert(2, 3.0);
        assert_eq!(top_k.threshold(), 3.0);
        // Equal to threshold: rejected (must strictly beat it).
        assert!(!top_k.insert(3, 3.0));
    }

    #[test]
    fn top_k_breaks_ties_by_smaller_doc_id() {
        let mut top_k = TopK::new(2);
        top_k.insert(7, 1.0);
        top_k.insert(3, 1.0);
        top_k.insert(5, 2.0);
        let hits = top_k.into_sorted_hits();
        let ids: Vec<u32> = hits.iter().map(|h| h.doc_id).collect();
        // Doc 7 and 3 tie at 1.0; the larger doc_id (7) is evicted first.
        assert_eq!(ids, vec![5, 3]);
    }

    #[test]
    fn top_k_zero_returns_nothing() {
        let mut top_k = TopK::new(0);
        assert!(!top_k.insert(0, 10.0));
        assert!(top_k.into_sorted_hits().is_empty());
    }

    #[test]
    fn high_tf_disk_fixture_top1_matches_exhaustive_scorer() {
        use crate::indexer::{IndexBuilder, InputDoc, SearchableIndex};
        use crate::reorder::ReorderStrategy;
        use crate::storage;

        // Construct two 5,000-token documents with target term frequencies
        // 3,733 and 3,734 (an adversarial pair that inverted under naive f32
        // scoring with K1=1.2, B=0.75) in both doc-id orders.
        let make_body = |target_tf: usize| -> String {
            let mut parts = Vec::with_capacity(5000);
            parts.resize(target_tf, "needle");
            parts.resize(5000, "filler");
            parts.join(" ")
        };
        for reverse in [false, true] {
            let mut builder = IndexBuilder::new(false, 1, 128, ReorderStrategy::None);
            let docs = if reverse {
                vec![
                    InputDoc {
                        id: "high_tf".into(),
                        title: String::new(),
                        body: make_body(3734),
                    },
                    InputDoc {
                        id: "low_tf".into(),
                        title: String::new(),
                        body: make_body(3733),
                    },
                ]
            } else {
                vec![
                    InputDoc {
                        id: "low_tf".into(),
                        title: String::new(),
                        body: make_body(3733),
                    },
                    InputDoc {
                        id: "high_tf".into(),
                        title: String::new(),
                        body: make_body(3734),
                    },
                ]
            };
            builder.add_documents(&docs);
            let index = builder.finish();
            let tmp = tempfile::tempdir().unwrap();
            storage::save_index(&index, tmp.path()).unwrap();
            let disk = storage::load_index(tmp.path()).unwrap();

            // Exhaustive reference over every document in the posting list.
            let postings = disk.term_postings("needle").unwrap();
            let avg = disk.avg_doc_len();
            let mut expected: Vec<(u32, f32)> = Vec::new();
            let mut block_docs = Vec::new();
            for b in 0..postings.num_blocks() {
                postings.decode_docs(b, &mut block_docs);
                for (pos, &doc_id) in block_docs.iter().enumerate() {
                    let tf = postings.tf_at(b, pos);
                    let score = bm25::term_contribution(
                        postings.idf,
                        tf,
                        disk.doc_len(doc_id),
                        avg,
                    );
                    expected.push((doc_id, score));
                }
            }
            expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

            let terms = vec!["needle".to_string()];
            let (bmw_hits, _) = search(&disk, &terms, 1);
            let (ms_hits, _) = crate::maxscore::search(&disk, &terms, 1);
            assert_eq!(bmw_hits.len(), 1);
            assert_eq!(ms_hits.len(), 1);
            assert_eq!(bmw_hits[0].doc_id, expected[0].0);
            assert_eq!(ms_hits[0].doc_id, expected[0].0);
            assert_eq!(disk.doc_summary(bmw_hits[0].doc_id).id, "high_tf");
            assert_eq!(disk.doc_summary(ms_hits[0].doc_id).id, "high_tf");
            assert_eq!(bmw_hits[0].score, expected[0].1);
            assert_eq!(ms_hits[0].score, expected[0].1);
        }
    }

    #[test]
    fn maxscore_five_term_deferred_probes_match_exhaustive() {
        use crate::indexer::{IndexBuilder, InputDoc, SearchableIndex};
        use crate::reorder::ReorderStrategy;
        use crate::storage;

        // Build a corpus where 5 query terms have ascending IDF/bounds so
        // MaxScore marks the first 4 terms non-essential once `incumbent` is
        // scored on the rare essential term `rare5`, then must probe the 4
        // deferred lists on `winner` without prematurely pruning it.
        let mut docs = Vec::new();
        // 14 background docs: 10 contain `t1..t4` (so df=11/16, idf≈0.39 and
        // cum[3] < incumbent's score -> all 4 become non-essential once
        // `incumbent` is scored), plus 4 pad docs so `rare5` stays rare.
        for i in 0..14 {
            let body = if i < 10 {
                "t1 t2 t3 t4 pad pad pad pad pad"
            } else {
                "pad pad pad pad pad pad pad pad pad"
            };
            docs.push(InputDoc {
                id: format!("bg_{i}"),
                title: String::new(),
                body: body.into(),
            });
        }
        // `incumbent` appears before `winner`, setting a threshold above
        // `cum[3]` using only `rare5` so MaxScore marks `t1..t4` non-essential.
        docs.push(InputDoc {
            id: "incumbent".into(),
            title: String::new(),
            body: "rare5 rare5 pad pad pad pad pad pad pad".into(),
        });
        // `winner` loses on essential `rare5` alone (tf=1 vs tf=2) and only
        // beats `incumbent` after MaxScore probes the 4 deferred lists `t1..t4`.
        docs.push(InputDoc {
            id: "winner".into(),
            title: String::new(),
            body: "rare5 t1 t1 t2 t2 t3 t3 t4 t4".into(),
        });

        let mut builder = IndexBuilder::new(false, 1, 16, ReorderStrategy::None);
        builder.add_documents(&docs);
        let index = builder.finish();
        let tmp = tempfile::tempdir().unwrap();
        storage::save_index(&index, tmp.path()).unwrap();
        let disk = storage::load_index(tmp.path()).unwrap();

        let terms: Vec<String> = ["t1", "t2", "t3", "t4", "rare5"]
            .into_iter()
            .map(String::from)
            .collect();

        // Exhaustive f64-accumulated reference over all documents.
        let avg = disk.avg_doc_len();
        let mut scores: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
        let mut block_docs = Vec::new();
        for term in &terms {
            let postings = disk.term_postings(term).unwrap();
            for b in 0..postings.num_blocks() {
                postings.decode_docs(b, &mut block_docs);
                for (pos, &doc_id) in block_docs.iter().enumerate() {
                    let tf = postings.tf_at(b, pos);
                    let contrib = bm25::term_contribution(
                        postings.idf,
                        tf,
                        disk.doc_len(doc_id),
                        avg,
                    ) as f64;
                    *scores.entry(doc_id).or_insert(0.0) += contrib;
                }
            }
        }
        let mut expected: Vec<(u32, f32)> = scores
            .into_iter()
            .map(|(doc_id, s)| (doc_id, s as f32))
            .collect();
        expected.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        assert_eq!(disk.doc_summary(expected[0].0).id, "winner");

        let (bmw_hits, _) = search(&disk, &terms, 1);
        let (ms_hits, _) = crate::maxscore::search(&disk, &terms, 1);
        assert_eq!(bmw_hits.len(), 1);
        assert_eq!(ms_hits.len(), 1);
        assert_eq!(bmw_hits[0].doc_id, expected[0].0);
        assert_eq!(ms_hits[0].doc_id, expected[0].0);
        assert_eq!(bmw_hits[0].score, expected[0].1);
        assert_eq!(ms_hits[0].score, expected[0].1);
    }
}
