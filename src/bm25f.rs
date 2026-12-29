//! BM25F as a vector. A code chunk is translated once, at index time, into a
//! sparse vector with one coordinate per term:
//!
//! ```text
//! x = sum over fields of  weight * tf / (1 - b + b * len / AVG)
//! coordinate = x / (K1 + x)            in (0, 1), stored as a u8
//! ```
//!
//! and a query is the vector of its terms' idf. Their inner product is the
//! BM25F score, so the inverted index is just the column store of these
//! vectors and nothing about fields survives past indexing. Field lengths are
//! normalized against the fixed [AVG], not the live corpus: a coordinate then
//! depends on its chunk alone and is copied verbatim when segments merge.
//! Measurements and rejected variants: docs/one-vector.md.
use crate::{bm25::K1, tokenizer::Tokenizer};

/// Typical token counts of path, parent, symbol and body in code chunks.
const AVG: [f32; 4] = [8.0, 1.5, 3.0, 95.0];
const B: [f32; 4] = [0.25, 0.25, 0.25, 0.75];
const LEVELS: f32 = 255.0;

/// Translate a chunk into its (term, impact) coordinates, sorted by term, plus
/// its token count. `id` names terms. Path, parent and symbol each weigh
/// `weight`, the body 1. Impacts are 1..=255: a term that occurs never vanishes.
pub(crate) fn translate(
    title: &str,
    body: &str,
    weight: u32,
    tokenizer: &Tokenizer,
    mut id: impl FnMut(&str) -> u32,
) -> (Vec<(u32, u32)>, u32) {
    // Chunk::title emits path[::parent]::name, or the path alone.
    // Qualified parents may themselves contain double colons.
    let (path, parent, symbol) = match title.split_once("::") {
        None => (title, "", ""),
        Some((path, suffix)) => {
            let (parent, symbol) = suffix.rsplit_once("::").unwrap_or(("", suffix));
            (path, parent, symbol)
        }
    };
    let mut terms: Vec<(u32, f32)> = Vec::new();
    let mut tokens = 0;
    for (i, text) in [path, parent, symbol, body].into_iter().enumerate() {
        let start = terms.len();
        tokenizer.for_each_token(text, |t| terms.push((id(t), 0.0)));
        let len = terms.len() - start;
        tokens += len as u32;
        let w = if i == 3 { 1.0 } else { weight as f32 };
        let unit = w / (1.0 - B[i] + B[i] * len as f32 / AVG[i]);
        terms[start..].iter_mut().for_each(|t| t.1 = unit);
    }
    // Stable, so equal chunks sum in the same order and quantize identically.
    terms.sort_by_key(|t| t.0);
    let vector = terms
        .chunk_by(|a, b| a.0 == b.0)
        .map(|run| {
            let x: f32 = run.iter().map(|t| t.1).sum();
            (run[0].0, quantize(x / (K1 + x)))
        })
        .collect();
    (vector, tokens)
}

/// The stored level of a coordinate in (0, 1).
pub(crate) fn quantize(coordinate: f32) -> u32 {
    (LEVELS * coordinate).round().clamp(1.0, LEVELS) as u32
}

/// What one unit of impact is worth for a term. Keeps scores on BM25's scale.
pub(crate) fn unit(idf: f32) -> f32 {
    idf * (K1 + 1.0) / LEVELS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        block_max_wand,
        indexer::{self, InputDoc, SearchableIndex},
        maxscore,
        reorder::ReorderStrategy,
        searcher,
        segments::{SegmentedIndex, SegmentedWriter},
        storage,
    };
    use std::collections::HashMap;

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

    fn impacts(title: &str, body: &str, weight: u32) -> HashMap<String, u32> {
        let tokenizer = Tokenizer::with_flags(true, true);
        let mut names: Vec<String> = Vec::new();
        let (vector, _) = translate(title, body, weight, &tokenizer, |t| {
            names.iter().position(|n| n == t).unwrap_or_else(|| {
                names.push(t.to_owned());
                names.len() - 1
            }) as u32
        });
        vector.into_iter().map(|(t, v)| (names[t as usize].clone(), v)).collect()
    }

    #[test]
    fn translation_matches_the_formula() {
        // One symbol token (length 1, weight 2) plus two of eight body tokens.
        let v = impacts("a.rs::parser", "parser parser x1 x2 x3 x4 x5 x6", 2);
        let body = impacts("a.rs", "parser parser x1 x2 x3 x4 x5 x6", 2);
        let tokens = {
            let mut n = 0;
            Tokenizer::with_flags(true, true)
                .for_each_token("parser parser x1 x2 x3 x4 x5 x6", |_| n += 1);
            n as f32
        };
        let from_body = 2.0 / (0.25 + 0.75 * tokens / 95.0);
        let x = 2.0 / (0.75 + 0.25 / 3.0) + from_body;
        assert_eq!(v["parser"], (255.0 * x / (1.2 + x)).round() as u32);
        assert_eq!(body["parser"], (255.0 * from_body / (1.2 + from_body)).round() as u32);
        // More title weight and shorter bodies raise a coordinate, never past 255.
        assert!(impacts("a.rs::parser", "", 5)["parser"] > impacts("a.rs::parser", "", 1)["parser"]);
        assert!(
            impacts("a.rs", "parser", 2)["parser"]
                > impacts("a.rs", &format!("parser {}", "pad ".repeat(400)), 2)["parser"]
        );
        assert!(impacts("a.rs", &"parser ".repeat(100_000), 2)["parser"] <= 255);
        assert!(impacts("a.rs", &format!("rare {}", "pad ".repeat(200_000)), 2)["rare"] >= 1);
    }

    #[test]
    fn pruned_search_is_the_exact_inner_product() {
        let docs = documents();
        let dir = tempfile::tempdir().unwrap();
        let memory =
            indexer::build_index_weighted_ex(&docs, true, 2, 16, ReorderStrategy::Path, true);
        storage::save_index(&memory, dir.path()).unwrap();
        let disk = storage::load_index(dir.path()).unwrap();
        let terms = searcher::query_terms(&disk, "read parser entry header src");
        let mut scores = vec![0.0f64; docs.len()];
        let mut ids = Vec::new();
        for term in &terms {
            let p = disk.term_postings(term).unwrap();
            for b in 0..p.num_blocks() {
                p.decode_docs(b, &mut ids);
                for (i, &doc) in ids.iter().enumerate() {
                    let impact = p.tf_at(b, i);
                    assert!((1..=255).contains(&impact));
                    let score = p.contribution(impact, 0);
                    assert!(score <= p.list_bound() && score <= p.block_bound(b));
                    scores[doc as usize] += score as f64;
                }
            }
        }
        let mut expected: Vec<_> = scores
            .into_iter()
            .enumerate()
            .map(|(i, s)| block_max_wand::SearchHit { doc_id: i as u32, score: s as f32 })
            .collect();
        expected.sort_by(|a, b| b.score.total_cmp(&a.score));
        for k in [1, 10, 200, 520] {
            assert_eq!(block_max_wand::search(&disk, &terms, k).0, expected[..k]);
            assert_eq!(maxscore::search(&disk, &terms, k).0, expected[..k]);
        }
    }

    #[test]
    fn vectors_survive_segmentation_and_compaction_unchanged() {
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
