//! Offline BM25F quality experiment. Run via scripts/bench_bm25f.py.
//! Only query terms need postings, but lengths and DF cover the full snapshot.
use super::{materialize_and_postprocess, strip_query_boilerplate, RankedHit, SearchOpts};
use crate::{
    block_max_wand::SearchHit,
    bm25,
    embcache::{self, EmbedCache},
    embedder::{self, EmbedUse, Embedder},
    embeddings::{self, EmbeddingStore, CODERANK_DIM},
    eval::chunk_path,
    hybrid::{self, Fusion},
    indexer::InputDoc,
    repo,
    tokenizer::Tokenizer,
};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    io::{self, BufRead, Write},
    path::PathBuf,
};

mod candidates;

#[derive(Deserialize)]
struct Request {
    #[serde(default)]
    ltr: bool,
    #[serde(default)]
    candidates: bool,
    #[serde(default)]
    depths_only: bool,
    root: PathBuf,
    cache: PathBuf,
    queries: Vec<Query>,
}

#[derive(Deserialize)]
struct Query {
    query: String,
    path_glob: Option<String>,
    refs: Vec<String>,
}

type Fields = [u32; 4]; // path, parent, symbol, body
const METHODS: [&str; 4] = ["current", "title", "split", "symbol"];

struct Counts {
    len: Fields,
    tf: HashMap<usize, Fields>,
}

fn counts(chunk: &repo::Chunk, vocab: &HashMap<String, usize>) -> Counts {
    let mut row = Counts {
        len: [0; 4],
        tf: HashMap::new(),
    };
    let tokenizer = Tokenizer::with_flags(true, true);
    let parent = chunk.name.as_ref().and(chunk.parent.as_deref());
    let fields = [
        chunk.path.as_str(),
        parent.unwrap_or_default(),
        chunk.name.as_deref().unwrap_or_default(),
        &chunk.body,
    ];
    for (i, text) in fields.iter().enumerate() {
        tokenizer.for_each_token(text, |term| {
            row.len[i] += 1;
            if let Some(&j) = vocab.get(term) {
                row.tf.entry(j).or_default()[i] += 1;
            }
        });
    }
    row
}

fn contributions(idf: f32, tf: Fields, len: Fields, avg: [f32; 4], avg_doc: f32) -> [f32; 4] {
    let norm = |n: u32, mean: f32, b: f32| 1. - b + b * n as f32 / mean.max(f32::EPSILON);
    let sat = |x: f32| idf * (bm25::K1 + 1.) * x / (bm25::K1 + x);
    let title_tf = 2 * tf[..3].iter().sum::<u32>();
    let title_len = len[..3].iter().sum();
    let [path, parent, name, body] = std::array::from_fn(|i| {
        tf[i] as f32 / norm(len[i], avg[i], if i == 3 { 0.75 } else { 0.25 })
    });
    [
        bm25::term_contribution(idf, title_tf + tf[3], title_len + len[3], avg_doc),
        sat(title_tf as f32 / norm(title_len, avg[..3].iter().sum(), 0.25) + body),
        sat(2. * (path + parent + name) + body),
        sat(path + 2. * parent + 4. * name + body),
    ]
}

struct Lexical {
    vocab: HashMap<String, usize>,
    postings: Vec<Vec<(u32, [f32; 4])>>,
}

impl Lexical {
    fn build(chunks: &[repo::Chunk], queries: &[Query]) -> Self {
        let mut vocab = HashMap::new();
        for q in queries {
            Tokenizer::with_flags(true, true).for_each_token(
                &strip_query_boilerplate(&q.query),
                |t| {
                    let i = vocab.len();
                    vocab.entry(t.to_owned()).or_insert(i);
                },
            );
        }
        let rows: Vec<_> = chunks.par_iter().map(|c| counts(c, &vocab)).collect();
        let mut df = vec![0; vocab.len()];
        let mut total = [0u64; 4];
        for row in &rows {
            for &t in row.tf.keys() {
                df[t] += 1;
            }
            for (sum, len) in total.iter_mut().zip(row.len) {
                *sum += len as u64;
            }
        }
        let n = chunks.len().max(1);
        let avg = total.map(|s| s as f32 / n as f32);
        let avg_doc = total.iter().sum::<u64>() as f32 / n as f32;
        let mut postings: Vec<Vec<_>> = df.iter().map(|&d| Vec::with_capacity(d)).collect();
        let idf: Vec<_> = df.into_iter().map(|d| bm25::idf(n, d)).collect();
        for (i, row) in rows.into_iter().enumerate() {
            for (t, tf) in row.tf {
                postings[t].push((i as u32, contributions(idf[t], tf, row.len, avg, avg_doc)));
            }
        }
        Self { vocab, postings }
    }

    fn search(&self, text: &str, allowed: &[bool]) -> [Vec<SearchHit>; 4] {
        let mut scores = vec![[0f64; 4]; allowed.len()];
        let mut seen = HashSet::new();
        Tokenizer::with_flags(true, true).for_each_token(text, |term| {
            let t = self.vocab[term];
            if seen.insert(t) {
                for &(id, contrib) in &self.postings[t] {
                    if allowed[id as usize] {
                        for (s, c) in scores[id as usize].iter_mut().zip(contrib) {
                            *s += c as f64;
                        }
                    }
                }
            }
        });
        std::array::from_fn(|m| {
            let mut hits: Vec<_> = scores
                .iter()
                .enumerate()
                .filter(|(_, s)| s[m] > 0.)
                .map(|(i, s)| SearchHit {
                    doc_id: i as u32,
                    score: s[m] as f32,
                })
                .collect();
            hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
            hits.truncate(1000);
            hits
        })
    }
}

// Return first chunk ranks per relevant file. Zero means absent.
fn ranks<'a>(ids: impl Iterator<Item = &'a str>, q: &Query) -> Vec<usize> {
    let mut out = vec![0; q.refs.len()];
    for (i, id) in ids.enumerate() {
        let path = chunk_path(id);
        if let Some(j) = q.refs.iter().position(|p| p == path) {
            if out[j] == 0 {
                out[j] = i + 1;
            }
        }
    }
    out
}

fn evaluate(
    q: &Query,
    lex: &Lexical,
    index: &mut crate::indexer::Index,
    docs: &[InputDoc],
    store: &EmbeddingStore,
    model: &Embedder,
) -> anyhow::Result<Value> {
    let text = strip_query_boilerplate(&q.query);
    let matcher = q.path_glob.as_deref().map(repo::path_glob_matcher);
    let allowed: Vec<_> = docs
        .iter()
        .map(|d| matcher.as_ref().is_none_or(|f| f(chunk_path(&d.id))))
        .collect();
    let query = model.embed_query(&text)?;
    let opts = SearchOpts::default();
    let k = opts.semantic_candidates;
    let indexed = ranks(docs.iter().map(|d| d.id.as_str()), q);
    let reachable = ranks(
        docs.iter()
            .zip(&allowed)
            .filter(|(_, yes)| **yes)
            .map(|(d, _)| d.id.as_str()),
        q,
    );
    let mut row = json!({"indexed": indexed, "reachable": reachable});
    let mut scope = crate::scope::DocScope::new(&[docs.len() as u32]);
    for (i, yes) in allowed.iter().enumerate() {
        if *yes {
            scope.allow(0, i as u32);
        }
    }
    for (method, mut hits) in METHODS.into_iter().zip(lex.search(&text, &allowed)) {
        if matches!(method, "current" | "split") {
            // Exercise the actual pruned evaluator for both arms. Compare
            // against the independent, exhaustive chunk-field implementation.
            let saved = if method == "current" {
                index.fields.take()
            } else {
                None
            };
            let scoped = crate::scope::Scoped {
                inner: &*index,
                allowed: scope.segment_bits(0),
            };
            let (actual, _, _) = crate::searcher::search_hits(&scoped, &text, 1000);
            let (top, _, _) = crate::searcher::search_hits(&scoped, &text, k);
            if let Some(fields) = saved {
                index.fields = Some(fields);
            }
            anyhow::ensure!(
                top == actual[..k.min(actual.len())],
                "pruning changed top 200"
            );
            let mismatches = hits.iter().zip(&actual).filter(|(a, b)| a != b).count()
                + hits.len().abs_diff(actual.len());
            row[format!("{method}_mismatches")] = json!(mismatches);
            hits = actual;
        }
        let lexical = ranks(hits.iter().map(|h| docs[h.doc_id as usize].id.as_str()), q);
        let fused = hybrid::merge_retrieve_ivf_filtered(
            &hits[..k.min(hits.len())],
            store,
            &query,
            Fusion::weighted(opts.alpha),
            usize::MAX,
            k,
            None,
            0,
            None,
            Some(&|i| allowed[i as usize]),
        );
        let union = ranks(fused.iter().map(|h| docs[h.doc_id as usize].id.as_str()), q);
        let results = materialize_and_postprocess(
            fused,
            50,
            &text,
            &opts,
            super::has_symbol_boost_terms(&text),
            false,
            |h| h.score,
            |h| {
                let doc = &docs[h.doc_id as usize];
                RankedHit {
                    id: doc.id.clone(),
                    title: doc.title.clone(),
                    score: h.score,
                    bm25: h.bm25,
                    semantic: h.semantic,
                }
            },
        );
        row[method] = json!({"lex":lexical,"union":union,"hybrid":ranks(results.iter().map(|h|h.id.as_str()),q)});
    }
    Ok(row)
}

// Keep retrieval at 200 per method. Only the number of distinct files
// entering feature extraction changes, including pool-dependent features.
fn ltr_pools(
    index: &crate::searcher::AnyIndex,
    model: &Embedder,
    q: &Query,
) -> anyhow::Result<Value> {
    use crate::ltr;
    let opts = SearchOpts {
        mode: super::RankMode::Hybrid,
        exact_vectors: true,
        ..Default::default()
    };
    let scope = q.path_glob.as_deref().map(|g| index.scope_for_glob(g).0);
    let trace = |depth| {
        super::run_ltr_trace_scoped(
            index,
            model,
            &q.query,
            50,
            depth,
            0,
            &opts,
            scope.as_deref(),
        )
    };
    let fixed = trace(50)?;
    let all = trace(2 * opts.semantic_candidates)?;
    let hybrid = super::run_ranked_scoped(index, model, &q.query, 50, &opts, scope.as_deref())?;
    let ids = |t: &ltr::LtrTrace| {
        t.rows
            .iter()
            .map(|r| r.id.as_str())
            .chain(t.overflow.iter().map(|r| r.id.as_str()))
            .take(50)
            .eq(hybrid.results.iter().map(|r| r.id.as_str()))
    };
    anyhow::ensure!(ids(&fixed) && ids(&all), "hybrid order mismatch");
    let bundled = ltr::rerank(fixed.clone(), 50);
    let compact = |t: &ltr::LtrTrace| {
        json!({
            "ids":t.rows.iter().map(|r| &r.id).collect::<Vec<_>>(),
            "features":t.rows.iter().map(|r| &r.features).collect::<Vec<_>>(),
            "extract_ms":t.extract_ms,
        })
    };
    Ok(json!({
        "version":ltr::LTR_FEATURE_VERSION, "names":ltr::FEATURE_NAMES.as_slice(),
        "mono":ltr::MONOTONE_CONSTRAINTS.as_slice(),
        "fixed":compact(&fixed), "all":compact(&all),
        "hybrid":ranks(hybrid.results.iter().map(|r| r.id.as_str()), q),
        "bundled":ranks(bundled.iter().map(|r| r.id.as_str()), q),
    }))
}

#[test]
#[ignore = "interactive benchmark worker, see scripts/bench_bm25f.py"]
fn worker() -> anyhow::Result<()> {
    let model = Embedder::load_for(EmbedUse::Index)?;
    let (recipe, legacy) = embedder::embedding_recipe()?;
    let mut active = None;
    let mut cache = EmbedCache::with_recipe(CODERANK_DIM, recipe);
    for line in io::stdin().lock().lines() {
        let req: Request = serde_json::from_str(&line?)?;
        if active.as_ref() != Some(&req.cache) {
            cache = EmbedCache::load(&req.cache, CODERANK_DIM, recipe, legacy);
            active = Some(req.cache);
        }
        let chunks = repo::collect_chunks(&req.root)?;
        let tmp = tempfile::tempdir()?;
        let docs = repo::docs_from_chunks(chunks.clone())?;
        let pool = req
            .candidates
            .then(|| candidates::Pool::build(&chunks, &docs, tmp.path(), req.depths_only))
            .transpose()?;
        let mut original = (!req.candidates && !req.ltr).then(|| {
            (
                Lexical::build(&chunks, &req.queries),
                crate::indexer::build_index_weighted_ex(
                    &docs,
                    true,
                    2,
                    crate::postings::DEFAULT_BLOCK_SIZE,
                    crate::reorder::ReorderStrategy::None,
                    true,
                ),
            )
        });
        drop(chunks);
        let keys: Vec<_> = docs
            .iter()
            .map(|d| embcache::key_for(&format!("{}\n{}", d.title, d.body)))
            .collect();
        let misses = cache.unique_misses(&keys);
        for batch in misses.chunks(4096) {
            let texts: Vec<_> = batch
                .iter()
                .map(|&i| format!("{}\n{}", docs[i].title, docs[i].body))
                .collect();
            let refs: Vec<_> = texts.iter().map(String::as_str).collect();
            for (&i, v) in batch.iter().zip(model.embed_docs(&refs)?) {
                cache.insert(keys[i], &v);
            }
        }
        let vectors: Vec<_> = keys.iter().map(|&k| cache.get(k).unwrap()).collect();
        embeddings::write_f16(tmp.path(), CODERANK_DIM as u32, &vectors)?;
        let ltr_index = if req.ltr {
            candidates::build(&docs, tmp.path())?;
            Some(crate::searcher::AnyIndex::open(tmp.path())?)
        } else {
            None
        };
        let store = EmbeddingStore::open(tmp.path())?;
        store.validate_live(|_| true)?;
        let rows = req
            .queries
            .iter()
            .map(|q| {
                if let Some(index) = &ltr_index {
                    ltr_pools(index, &model, q)
                } else if let Some(pool) = &pool {
                    candidates::evaluate(q, pool, &docs, &store, |text| model.embed_query(text))
                } else {
                    let (lex, index) = original.as_mut().unwrap();
                    evaluate(q, lex, index, &docs, &store, &model)
                }
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        println!(
            "BM25F {}",
            json!({"docs":docs.len(),"encoded":misses.len(),"rows":rows})
        );
        io::stdout().flush()?;
    }
    Ok(())
}

#[test]
fn split_matches_engine_with_and_without_scope() {
    use crate::{indexer, reorder::ReorderStrategy, scope::Scoped, searcher};
    let make = |path: &str, name: Option<&str>, body: &str| repo::Chunk {
        path: path.into(),
        start_line: 1,
        end_line: 1,
        parent: Some("network::Client".into()),
        name: name.map(str::to_string),
        kind: None,
        body: body.into(),
    };
    let chunks = vec![
        make("src/http.rs", Some("send_request"), "client sends request"),
        make(
            "src/client.rs",
            Some("request"),
            "http request send_request",
        ),
        make("docs/request.md", None, "send request"),
        make("src/other.rs", None, "other content"),
    ];
    let q = Query {
        query: "request request Client send_request http".into(),
        path_glob: None,
        refs: vec![],
    };
    let lex = Lexical::build(&chunks, std::slice::from_ref(&q));
    let docs = repo::docs_from_chunks(chunks).unwrap();
    let index = indexer::build_index_weighted_ex(&docs, true, 2, 128, ReorderStrategy::None, true);
    for mask in [0b1111u64, 0b0101, 0] {
        let allowed: Vec<_> = (0..4).map(|i| mask & (1 << i) != 0).collect();
        let scoped = Scoped {
            inner: &index,
            allowed: &[mask],
        };
        let (expected, _, _) = searcher::search_hits(&scoped, &q.query, 200);
        let actual = lex.search(&q.query, &allowed);
        assert_eq!(actual[2].len(), expected.len());
        for (a, b) in actual[2].iter().zip(expected) {
            assert_eq!(a.doc_id, b.doc_id);
            assert!((a.score - b.score).abs() < 1e-5);
        }
        for hits in actual {
            assert!(hits.iter().all(|h| allowed[h.doc_id as usize]));
        }
    }
}

#[test]
fn field_normalization_precedes_saturation() {
    let tf = [0, 0, 1, 2];
    let avg = [1., 0., 1., 4.];
    let result = contributions(1., tf, [1, 0, 1, 8], avg, 6.);
    for (i, weight) in [(1, 2.), (2, 2.), (3, 4.)] {
        let tf = weight + 2. / 1.75;
        assert!((result[i] - 2.2 * tf / (1.2 + tf)).abs() < 1e-6);
    }
    let short = contributions(1., [0, 0, 1, 0], [1, 0, 1, 4], avg, 6.);
    let long = contributions(1., [0, 0, 1, 0], [1, 0, 1, 16], avg, 6.);
    assert!(short[0] > long[0]);
    assert_eq!(short[1..], long[1..]);
}
