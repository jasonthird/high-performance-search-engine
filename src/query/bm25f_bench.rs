//! Offline retrieval experiments on labeled snapshots, one JSON request per
//! snapshot on stdin. The one-vector lab is described in docs/one-vector.md.
use super::{materialize_and_postprocess, strip_query_boilerplate, RankedHit, SearchOpts};
use crate::{
    block_max_wand::SearchHit,
    bm25,
    embcache::{self, EmbedCache},
    embedder::{self, EmbedUse, Embedder},
    embeddings::{self, EmbeddingStore, CODERANK_DIM},
    eval::chunk_path,
    hybrid::Hit,
    indexer::InputDoc,
    repo,
    tokenizer::Tokenizer,
};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    io::{self, BufRead, Write},
    path::PathBuf,
};

mod joint;

#[derive(Deserialize)]
struct Request {
    /// Frozen field averages for the one-vector lab.
    joint: [f32; 4],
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

#[test]
#[ignore = "interactive benchmark worker, see scripts/bench_one_vector.py"]
fn worker() -> anyhow::Result<()> {
    let model = Embedder::load_for(EmbedUse::Index)?;
    let (recipe, legacy) = embedder::embedding_recipe()?;
    let mut active = None;
    let basis = joint::load_basis();
    let cov_out = std::env::var("JOINT_COV").ok();
    let mut cov = joint::Cov::new();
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
        let lab = joint::Lab::build(&chunks, req.joint);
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
        if cov_out.is_some() {
            cov.push(&vectors);
        }
        let store = EmbeddingStore::open(tmp.path())?;
        let rot = basis.as_ref().map(|b| joint::Lab::rotate_all(b, &store));
        store.validate_live(|_| true)?;
        let rows = req
            .queries
            .iter()
            .map(|q| match (&basis, &rot) {
                (Some(b), Some(r)) => lab.evaluate_quiet(b, q, &docs, &store, r, &model),
                _ => lab.evaluate(q, &docs, &store, &model),
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        println!(
            "BM25F {}",
            json!({"avg":lab.avg,"docs":docs.len(),"encoded":misses.len(),"rows":rows})
        );
        io::stdout().flush()?;
    }
    if let Some(path) = cov_out {
        cov.save(&path)?;
    }
    Ok(())
}
