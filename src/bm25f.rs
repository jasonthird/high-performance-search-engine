//! Code index fields. Postings retain the folded TF for compatibility and
//! compaction. Only title occurrences need extra storage. Subtract their
//! weighted counts from a posting to recover its body TF.
use crate::{bm25::K1, tokenizer::Tokenizer};
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Fields {
    pub weight: u32,
    pub totals: [u64; 4],
    pub offsets: Vec<[u32; 4]>,
    pub slots: Vec<u32>,
}

#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    pub weight: u32,
    pub totals: [u64; 4],
    pub offsets: &'a [[u32; 4]],
    pub slots: &'a [u32],
}

pub(crate) fn averages(totals: [u64; 4], n: usize) -> [f32; 4] {
    totals.map(|s| (s as f32 / n.max(1) as f32).max(f32::EPSILON))
}

impl Fields {
    pub fn new(weight: u32) -> Self {
        Self {
            weight: weight.max(1),
            ..Self::default()
        }
    }

    pub fn view(&self) -> View<'_> {
        View {
            weight: self.weight,
            totals: self.totals,
            offsets: &self.offsets,
            slots: &self.slots,
        }
    }

    pub fn push(
        &mut self,
        title: &str,
        doc_len: u32,
        tokenizer: &Tokenizer,
        mut slot: impl FnMut(&str) -> Option<u32>,
    ) {
        // Chunk::title emits path[::parent]::name, or the path alone.
        // Qualified parents may themselves contain double colons.
        let (path, parent, symbol) = match title.split_once("::") {
            None => (title, "", ""),
            Some((path, suffix)) => {
                let (parent, symbol) = suffix.rsplit_once("::").unwrap_or(("", suffix));
                (path, parent, symbol)
            }
        };
        let mut offsets = [self.slots.len() as u32; 4];
        for (i, value) in [path, parent, symbol].into_iter().enumerate() {
            tokenizer.for_each_token(value, |term| {
                if let Some(id) = slot(term) {
                    self.slots.push(id);
                }
            });
            offsets[i + 1] = u32::try_from(self.slots.len()).expect("too many title tokens");
        }
        self.offsets.push(offsets);
        for (total, n) in self.totals.iter_mut().zip(lengths(offsets, doc_len)) {
            *total += n as u64;
        }
    }
}

pub(crate) fn lengths([a, b, c, d]: [u32; 4], doc_len: u32) -> [u32; 4] {
    [b - a, c - b, d - c, doc_len.saturating_sub(d - a)]
}

pub(crate) struct Term<'a> {
    pub fields: View<'a>,
    pub slot: u32,
    pub avg: [f32; 4],
}

impl Term<'_> {
    pub fn score(&self, idf: f32, doc: u32, tf: u32, doc_len: u32) -> f32 {
        let offsets = self.fields.offsets[doc as usize];
        let len = lengths(offsets, doc_len);
        let mut body = tf;
        let mut title = 0.0;
        if tf >= self.fields.weight {
            for i in 0..3 {
                let slots = &self.fields.slots[offsets[i] as usize..offsets[i + 1] as usize];
                let count = slots.iter().filter(|&&s| s == self.slot).count() as u32;
                body = body.saturating_sub(count.saturating_mul(self.fields.weight));
                title += count as f32 / (0.75 + 0.25 * len[i] as f32 / self.avg[i]);
            }
        }
        let x = self.fields.weight as f32 * title
            + body as f32 / (0.25 + 0.75 * len[3] as f32 / self.avg[3]);
        idf * (K1 + 1.) * x / (K1 + x)
    }
}

// Every field denominator is >= 0.25. The maximum folded frequency
// therefore bounds normalized TF even when other segments change averages.
// Round outwards to cover f32 arithmetic in score().
pub(crate) fn bound(idf: f32, max_tf: u32) -> f32 {
    let x = 4.0 * max_tf as f64;
    let k = K1 as f64;
    ((idf as f64 * (1. + k) * x / (k + x)) as f32 * (1. + 8. * f32::EPSILON)).next_up()
}

#[cfg(test)]
mod tests {
    use crate::{
        block_max_wand,
        indexer::{self, InputDoc, SearchableIndex},
        maxscore,
        reorder::ReorderStrategy,
        searcher,
        segments::{SegmentedIndex, SegmentedWriter},
        storage,
    };

    fn documents() -> Vec<InputDoc> {
        (0..520)
            .map(|i| InputDoc {
                id: format!("src/{i}.rs:1-3"),
                title: match i % 3 {
                    0 => format!("src/{i}.rs::Parser::read_header"),
                    1 => format!("src/{i}.rs::header"),
                    _ => format!("src/{i}.rs"),
                },
                body: format!(
                    "{} {} {} {}",
                    "read ".repeat(i % 9),
                    "parser ".repeat(i % 5),
                    "header ".repeat(i % 11),
                    "entry ".repeat(i % 23)
                ),
            })
            .collect()
    }

    #[test]
    fn disk_pruning_and_legacy_restore() {
        let docs = documents();
        let dir = tempfile::tempdir().unwrap();
        for weight in [1, 2, 5] {
            let mut memory = indexer::build_index_weighted_ex(
                &docs,
                true,
                weight,
                16,
                ReorderStrategy::Path,
                true,
            );
            storage::save_index(&memory, dir.path()).unwrap();
            let disk = storage::load_index(dir.path()).unwrap();
            memory.fields = None;
            storage::save_index(&memory, dir.path()).unwrap();
            let mut legacy = storage::load_index(dir.path()).unwrap();
            assert!(legacy.fields().is_none());
            legacy.restore_fields(weight);
            let terms = searcher::query_terms(&disk, "read parser entry header src");
            let mut scores = vec![0.0f64; docs.len()];
            let mut ids = Vec::new();
            for term in &terms {
                let p = disk.term_postings(term).unwrap();
                let f = p.fields.as_ref().unwrap();
                for b in 0..p.num_blocks() {
                    p.decode_docs(b, &mut ids);
                    for (i, &doc) in ids.iter().enumerate() {
                        let score = f.score(p.idf, doc, p.tf_at(b, i), disk.doc_len(doc));
                        assert!(score <= p.list_bound() && score <= p.block_bound(b));
                        scores[doc as usize] += score as f64;
                    }
                }
            }
            let mut expected: Vec<_> = scores
                .into_iter()
                .enumerate()
                .map(|(i, s)| block_max_wand::SearchHit {
                    doc_id: i as u32,
                    score: s as f32,
                })
                .collect();
            expected.sort_by(|a, b| b.score.total_cmp(&a.score));
            for k in [1, 10, 200, 520] {
                for index in [&disk, &legacy] {
                    assert_eq!(block_max_wand::search(index, &terms, k).0, expected[..k]);
                    assert_eq!(maxscore::search(index, &terms, k).0, expected[..k]);
                }
            }
        }
    }

    #[test]
    fn live_field_stats_and_compaction_match_fresh_build() {
        let docs = documents();
        let dir = tempfile::tempdir().unwrap();
        let mut writer = SegmentedWriter::open_or_create_ex(dir.path(), true, 2, true).unwrap();
        writer.add_documents(&docs[..137]).unwrap();
        writer.add_documents(&docs[137..]).unwrap();
        // No matching terms on the tombstone, so df stays constant across compaction.
        writer
            .add_documents(&[InputDoc {
                id: "dead".into(),
                title: "dead::unused::other".into(),
                body: "padding ".repeat(8192),
            }])
            .unwrap();
        writer.delete_document("dead").unwrap();
        let fresh =
            indexer::build_index_weighted_ex(&docs, true, 2, 128, ReorderStrategy::None, true);
        for merged in [false, true] {
            if merged {
                writer.merge_all().unwrap();
            }
            let seg = SegmentedIndex::open(dir.path()).unwrap();
            for text in ["read parser", "read parser entry header src"] {
                let actual: Vec<_> = seg
                    .search_hits_raw(text, 200)
                    .into_iter()
                    .map(|(s, id, score)| (seg.doc_summary_in(s, id).id, score))
                    .collect();
                let expected: Vec<_> = searcher::search_hits(&fresh, text, 200)
                    .0
                    .into_iter()
                    .map(|h| (fresh.doc_summary(h.doc_id).id, h.score))
                    .collect();
                assert_eq!(actual, expected);
            }
        }
    }
}
