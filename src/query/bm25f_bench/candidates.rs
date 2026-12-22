//! Candidate experiments. Only compiled into the offline test worker.
use super::*;
use crate::{
    indexer::{self, SearchableIndex},
    reorder::ReorderStrategy,
    scope::{DocScope, Scoped},
    searcher,
    storage::{self, DiskIndex},
};
use std::{path::Path, time::Instant};

const METHODS: [(&str, usize, bool); 7] = [
    ("base", 200, false),
    ("file", 200, true),
    ("deep500", 500, false),
    ("file500", 500, true),
    ("deep1000", 1000, false),
    ("adaptive", 0, false),
    ("both", 0, true),
];

const DEPTHS: [(&str, usize, bool); 6] = [
    ("base", 200, false),
    ("deep1000", 1000, false),
    ("deep2500", 2500, false),
    ("deep5000", 5000, false),
    ("deep10000", 10000, false),
    ("deep200000", 200_000, false),
];

// The same line can occur in a class and a method. Include it only once.
// Retain all declaration names but count the path once per file.
fn aggregate(chunks: &[repo::Chunk]) -> (Vec<InputDoc>, Vec<std::ops::Range<usize>>) {
    let mut docs = Vec::new();
    let mut ranges = Vec::new();
    let mut start = 0;
    for group in chunks.chunk_by(|a, b| a.path == b.path) {
        let path = &group[0].path;
        let mut sorted: Vec<_> = group.iter().collect();
        sorted.sort_by_key(|c| c.start_line);
        let mut parents = Vec::new();
        let mut names = Vec::new();
        let mut seen = HashSet::new();
        let mut body = String::new();
        let mut last = 0;
        for c in sorted {
            if let Some(p) = c.parent.as_deref() {
                if seen.insert(p) {
                    parents.push(p);
                }
            }
            if let Some(name) = c.name.as_deref() {
                names.push(name);
            }
            let skip = (last + 1usize).saturating_sub(c.start_line);
            for line in c.body.lines().skip(skip) {
                body.push_str(line);
                body.push('\n');
            }
            last = last.max(c.end_line);
        }
        let title = format!(
            "{}::{}::{}",
            path,
            parents.join(" ").replace("::", " "),
            names.join(" ").replace("::", " ")
        );
        docs.push(InputDoc {
            id: path.clone(),
            title,
            body,
        });
        ranges.push(start..start + group.len());
        start += group.len();
    }
    (docs, ranges)
}

pub(super) fn build(docs: &[InputDoc], dir: &Path) -> anyhow::Result<(DiskIndex, u64)> {
    let index = indexer::build_index_weighted_ex(
        docs,
        true,
        2,
        crate::postings::DEFAULT_BLOCK_SIZE,
        ReorderStrategy::None,
        true,
    );
    storage::save_index(&index, dir)?;
    let mut bytes = 0;
    for file in std::fs::read_dir(dir)? {
        bytes += file?.metadata()?.len();
    }
    Ok((storage::load_index(dir)?, bytes))
}

pub(super) struct Pool {
    chunks: DiskIndex,
    files: Option<DiskIndex>,
    ranges: Vec<std::ops::Range<usize>>,
    stats: Value,
}

impl Pool {
    pub(super) fn build(
        chunks: &[repo::Chunk],
        docs: &[InputDoc],
        dir: &Path,
        depths_only: bool,
    ) -> anyhow::Result<Self> {
        let (chunk_index, chunk_bytes) = build(docs, &dir.join("chunks"))?;
        if depths_only {
            let mut start = 0;
            let ranges: Vec<_> = chunks
                .chunk_by(|a, b| a.path == b.path)
                .map(|g| {
                    let range = start..start + g.len();
                    start = range.end;
                    range
                })
                .collect();
            let stats = json!({"chunk_bytes":chunk_bytes,"file_bytes":0,"files":ranges.len()});
            return Ok(Self {
                chunks: chunk_index,
                files: None,
                ranges,
                stats,
            });
        }
        let (files, ranges) = aggregate(chunks);
        let (file_index, file_bytes) = build(&files, &dir.join("files"))?;
        let stats = json!({"chunk_bytes":chunk_bytes,"file_bytes":file_bytes,"files":files.len()});
        Ok(Self {
            chunks: chunk_index,
            files: Some(file_index),
            ranges,
            stats,
        })
    }
}

// The tail of the first pass indicates whether a deeper search can
// still retrieve chunks scoring competitively with the leading hit.
fn depth(hits: &[SearchHit]) -> usize {
    if hits.len() < 200 {
        return 200;
    }
    let ratio = hits[199].score / hits[0].score;
    if ratio >= 0.45 {
        1000
    } else if ratio >= 0.20 {
        500
    } else {
        200
    }
}

// Reserve a slot for each file winner, then fill remaining slots with
// chunk hits. Blend normalized lexical scores before hybrid fusion.
fn mix(
    hits: Vec<SearchHit>,
    files: &[SearchHit],
    ranges: &[std::ops::Range<usize>],
    budget: usize,
    cosine: impl Fn(u32) -> f32,
) -> Vec<SearchHit> {
    if files.is_empty() {
        return hits;
    }
    let max = hits.first().map_or(1., |h| h.score);
    let mut best = HashMap::new();
    for h in &hits {
        let f = ranges.partition_point(|r| r.end <= h.doc_id as usize);
        best.entry(f as u32).or_insert(*h);
    }
    let mut reserved = HashSet::new();
    let mut out = Vec::with_capacity(budget);
    for f in files.iter().take(budget) {
        let mut winner = best.get(&f.doc_id).copied().unwrap_or_else(|| {
            // No lexical chunk in the pool. Pick the strongest semantic
            // match within this file, including chunks outside vector top 200.
            let mut best_score = f32::NEG_INFINITY;
            let range = &ranges[f.doc_id as usize];
            let mut doc_id = range.start as u32;
            for i in range.clone() {
                let score = cosine(i as u32);
                if score > best_score {
                    best_score = score;
                    doc_id = i as u32;
                }
            }
            SearchHit { doc_id, score: 0. }
        });
        reserved.insert(winner.doc_id);
        winner.score = 0.75 * winner.score / max + 0.25 * f.score / files[0].score;
        out.push(winner);
    }
    for mut h in hits {
        if out.len() == budget {
            break;
        }
        if !reserved.contains(&h.doc_id) {
            h.score = 0.75 * h.score / max;
            out.push(h);
        }
    }
    out.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
    out
}

pub(super) fn evaluate(
    q: &Query,
    pool: &Pool,
    docs: &[InputDoc],
    store: &EmbeddingStore,
    embed: impl FnOnce(&str) -> anyhow::Result<Vec<f32>>,
) -> anyhow::Result<Value> {
    let text = strip_query_boilerplate(&q.query);
    let matcher = q.path_glob.as_deref().map(repo::path_glob_matcher);
    let mut chunk_scope = DocScope::new(&[docs.len() as u32]);
    let mut file_scope = DocScope::new(&[pool.ranges.len() as u32]);
    for (f, range) in pool.ranges.iter().enumerate() {
        if matcher
            .as_ref()
            .is_none_or(|m| m(chunk_path(&docs[range.start].id)))
        {
            file_scope.allow(0, f as u32);
            chunk_scope.allow_range(0, range.start as u32, range.len() as u32);
        }
    }
    let chunks = Scoped {
        inner: &pool.chunks,
        allowed: chunk_scope.segment_bits(0),
    };
    let files = pool.files.as_ref().map(|inner| Scoped {
        inner,
        allowed: file_scope.segment_bits(0),
    });
    let methods: &[(&str, usize, bool)] = if files.is_some() { &METHODS } else { &DEPTHS };
    let query = embed(&text)?;
    let opts = SearchOpts::default();
    let mut row = json!({"size":pool.stats});
    let mut times = vec![[[0.0; 3]; 4]; methods.len()];
    let mut deepest = Vec::new();
    // Warm once and rotate test order. Exclude model, scope creation,
    // reference-label checks and serialization from retrieval timings.
    for pass in 0..4 {
        for offset in 0..methods.len() {
            let i = (offset + pass * 2) % methods.len();
            let (name, fixed, use_files) = methods[i];
            let start = Instant::now();
            let mut hits = searcher::search_hits(&chunks, &text, fixed.max(200)).0;
            let budget = if fixed == 0 { depth(&hits) } else { fixed };
            if fixed == 0 && budget > 200 {
                hits = searcher::search_hits(&chunks, &text, budget).0;
            }
            if use_files {
                let file_hits = searcher::search_hits(files.as_ref().unwrap(), &text, 50).0;
                hits = mix(hits, &file_hits, &pool.ranges, budget, |id| {
                    store.cosine(id, &query)
                });
            }
            let lexical_end = Instant::now();
            let fused = hybrid::merge_retrieve_ivf_filtered(
                &hits,
                store,
                &query,
                Fusion::weighted(opts.alpha),
                usize::MAX,
                opts.semantic_candidates,
                None,
                0,
                None,
                Some(&|id| chunk_scope.contains(0, id)),
            );
            let fusion_end = Instant::now();
            let union = if pass == 0 {
                if pool.files.is_none() {
                    // Fixed depths are ordered smallest-first on the warm-up.
                    anyhow::ensure!(
                        hits.starts_with(&deepest),
                        "BM25F prefix changed at {fixed}"
                    );
                    deepest.clone_from(&hits);
                }
                Some(ranks(
                    fused.iter().map(|h| docs[h.doc_id as usize].id.as_str()),
                    q,
                ))
            } else {
                None
            };
            let results = materialize_and_postprocess(
                fused,
                50,
                &text,
                &opts,
                crate::query::has_symbol_boost_terms(&text),
                false,
                |h| h.score,
                |h| {
                    let doc = pool.chunks.doc_summary(h.doc_id);
                    RankedHit {
                        id: doc.id,
                        title: doc.title,
                        score: h.score,
                        bm25: h.bm25,
                        semantic: h.semantic,
                    }
                },
            );
            let end = Instant::now();
            if pass == 0 {
                anyhow::ensure!(
                    hits.len() <= budget && hits.iter().all(|h| chunk_scope.contains(0, h.doc_id))
                );
                let lexical = ranks(hits.iter().map(|h| docs[h.doc_id as usize].id.as_str()), q);
                let hybrid = ranks(results.iter().map(|h| h.id.as_str()), q);
                row[name] = json!({"lex":lexical,"union":union,"hybrid":hybrid,"budget":budget,"count":hits.len()});
            } else {
                std::hint::black_box(results);
                for (samples, duration) in times[i].iter_mut().zip([
                    end - start,
                    lexical_end - start,
                    fusion_end - lexical_end,
                    end - fusion_end,
                ]) {
                    samples[pass - 1] = duration.as_secs_f64() * 1e6;
                }
            }
        }
    }
    for (i, (name, _, _)) in methods.iter().enumerate() {
        for (samples, key) in times[i]
            .iter_mut()
            .zip(["us", "lex_us", "fusion_us", "post_us"])
        {
            samples.sort_by(f64::total_cmp);
            row[*name][key] = json!(samples[1]);
        }
    }
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    // The labeled snapshots are smaller than the largest cap. Time the same
    // retrieval path with enough matches to fill it, without loading a model.
    #[test]
    #[ignore = "large synthetic retrieval benchmark, see docs/candidate-retrieval.md"]
    fn stress_200k() -> anyhow::Result<()> {
        const N: usize = 220_000;
        let tmp = tempfile::tempdir()?;
        let docs: Vec<_> = (0..N)
            .map(|i| {
                let path = format!("src/module_{}.rs", i / 10);
                let line = (i % 10) * 10 + 1;
                let terms = ["cache", "response", "client", "retry", "timeout"];
                InputDoc {
                    id: format!("{path}:{line}-{}", line + 9),
                    title: format!("{path}::Service::handle_{}", i % 10),
                    body: format!(
                        "{}{}",
                        "request ".repeat(1 + i % 7),
                        terms[..i % (terms.len() + 1)].join(" ")
                    ),
                }
            })
            .collect();
        let (chunks, bytes) = build(&docs, &tmp.path().join("chunks"))?;
        let pool = Pool {
            chunks,
            files: None,
            ranges: (0..N).step_by(10).map(|i| i..i + 10).collect(),
            stats: json!({"chunk_bytes":bytes,"docs":N}),
        };
        // Deterministic dense vectors exercise the FP16 store and fusion.
        let mut seed = 42u32;
        let mut vector = || {
            let mut v = vec![0.; CODERANK_DIM];
            for x in &mut v {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *x = seed as i32 as f32 / i32::MAX as f32;
            }
            embeddings::l2_normalize(&mut v);
            v
        };
        let vectors: Vec<_> = (0..N).map(|_| vector()).collect();
        embeddings::write_f16(tmp.path(), CODERANK_DIM as u32, &vectors)?;
        drop(vectors);
        let store = EmbeddingStore::open(tmp.path())?;
        store.validate_live(|_| true)?;
        for text in ["request", "request cache response client retry timeout"] {
            let q = Query {
                query: text.into(),
                path_glob: None,
                refs: vec![],
            };
            let row = evaluate(&q, &pool, &docs, &store, |_| Ok(vector()))?;
            for (name, cap, _) in DEPTHS {
                assert_eq!(row[name]["count"], cap);
            }
            println!("STRESS {text} {row}");
        }
        Ok(())
    }

    #[test]
    fn overlapping_bodies_count_once_and_each_path_has_its_own_range() {
        let make = |path: &str, name: &str, start_line, end_line, text: &str| repo::Chunk {
            path: path.to_string(),
            name: Some(name.into()),
            parent: Some("Client".into()),
            kind: None,
            start_line,
            end_line,
            body: text.into(),
        };
        let (docs, ranges) = aggregate(&[
            make("a.rs", "read", 1, 2, "header\npayload"),
            make("a.rs", "send", 2, 3, "payload\nchecksum"),
            make("b.rs", "write", 1, 1, "header"),
        ]);
        assert_eq!(ranges, vec![0..2, 2..3]);
        assert_eq!(docs[0].title, "a.rs::Client::read send");
        assert_eq!(docs[0].body, "header\npayload\nchecksum\n");
        assert_eq!(docs[1].body, "header\n");
    }

    #[test]
    fn reserves_distinct_winners_and_respects_cap() {
        let hit = |doc_id, score| SearchHit { doc_id, score };
        let hits = vec![hit(1, 10.), hit(0, 5.), hit(2, 2.)];
        let files = vec![hit(0, 4.), hit(2, 2.)];
        let out = mix(hits, &files, &[0..2, 2..3, 3..6], 3, |id| {
            assert!((3..6).contains(&id));
            if id == 4 {
                0.9
            } else {
                0.1
            }
        });
        assert_eq!(out, vec![hit(1, 1.), hit(0, 0.375), hit(4, 0.125)]);
    }

    #[test]
    fn adaptive_depth_tracks_tail_and_never_repeats_an_exhausted_search() {
        let mut hits = vec![
            SearchHit {
                doc_id: 0,
                score: 1.
            };
            200
        ];
        assert_eq!(depth(&hits[..199]), 200);
        for (tail, budget) in [(0.1, 200), (0.2, 500), (0.45, 1000)] {
            hits[199].score = tail;
            assert_eq!(depth(&hits), budget);
        }
    }
}
