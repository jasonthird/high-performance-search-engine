//! One-vector retrieval lab: BM25F as sparse impacts, as extra dimensions, and
//! folded into the encoder's own space, against the min-max fusion of two
//! top-200 lists that production used before (`prod/alpha`).
use super::*;

const WIDE: usize = 2048;
const POWERS: [f32; 3] = [0.0, 0.5, 1.0];
const ALPHAS: [f32; 8] = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65];
/// Length of each list `prod` merges.
const POOL: usize = 200;
/// Chunks every other variant keeps, as in production.
const KEEP: usize = 400;

pub(super) struct Lab {
    vocab: HashMap<String, u32>,
    idf: Vec<f32>,
    // (doc, impact) per term: frozen averages, live averages.
    postings: Vec<Vec<(u32, f32, f32)>>,
    sketch: [Vec<f32>; 3],
    pub avg: [f32; 4],
}

fn impact(tf: Fields, len: Fields, avg: [f32; 4]) -> f32 {
    let x: f32 = (0..4)
        .map(|i| {
            let (w, b) = if i == 3 { (1.0, 0.75) } else { (2.0, 0.25) };
            w * tf[i] as f32 / (1.0 - b + b * len[i] as f32 / avg[i].max(f32::EPSILON))
        })
        .sum();
    x / (bm25::K1 + x) // in [0, 1)
}

fn row(doc: usize, score: f32, bm25: f32, semantic: f32) -> Hit {
    Hit { segment: 0, doc_id: doc as u32, score, bm25, semantic, has_sem_store: true }
}

fn direction(term: &str) -> [u32; WIDE / 32] {
    let mut s = crate::hash::fnv1a(term.as_bytes());
    std::array::from_fn(|_| {
        s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (z ^ (z >> 31)) as u32
    })
}

fn add(dir: &[u32; WIDE / 32], w: f32, out: &mut [f32]) {
    for (bits, lane) in dir.iter().zip(out.chunks_exact_mut(32)) {
        for (j, x) in lane.iter_mut().enumerate() {
            *x += f32::from_bits(w.to_bits() ^ (((bits >> j) & 1) << 31));
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum()
}

impl Lab {
    pub(super) fn build(chunks: &[repo::Chunk], frozen: [f32; 4]) -> Self {
        let tokenizer = Tokenizer::with_flags(true, true);
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut rows = Vec::new();
        let mut total = [0u64; 4];
        for c in chunks {
            let parent = c.name.as_ref().and(c.parent.as_deref());
            let fields = [c.path.as_str(), parent.unwrap_or_default(), c.name.as_deref().unwrap_or_default(), &c.body];
            let mut len = [0u32; 4];
            let mut tf: HashMap<u32, Fields> = HashMap::new();
            for (i, text) in fields.iter().enumerate() {
                tokenizer.for_each_token(text, |t| {
                    len[i] += 1;
                    let n = vocab.len() as u32;
                    let id = match vocab.get(t) { Some(&id) => id, None => { vocab.insert(t.to_owned(), n); n } };
                    tf.entry(id).or_default()[i] += 1;
                });
            }
            for i in 0..4 { total[i] += len[i] as u64; }
            rows.push((len, tf));
        }
        let n = chunks.len().max(1);
        let avg = total.map(|s| s as f32 / n as f32);
        let mut postings = vec![Vec::new(); vocab.len()];
        for (d, (len, tf)) in rows.iter().enumerate() {
            for (&t, &tf) in tf {
                postings[t as usize].push((d as u32, impact(tf, *len, frozen), impact(tf, *len, avg)));
            }
        }
        let idf: Vec<f32> = postings.iter().map(|p| bm25::idf(n, p.len())).collect();
        let mut dirs = vec![[0u32; WIDE / 32]; vocab.len()];
        for (t, &i) in &vocab { dirs[i as usize] = direction(t); }
        let sketch = POWERS.map(|p| {
            let mut m = vec![0f32; n * WIDE];
            m.par_chunks_mut(WIDE).zip(&rows).for_each(|(out, (len, tf))| {
                for (&t, &tf) in tf {
                    add(&dirs[t as usize], impact(tf, *len, frozen) * idf[t as usize].powf(p), out);
                }
            });
            m
        });
        Self { vocab, idf, postings, sketch, avg }
    }

    pub(super) fn evaluate(&self, q: &Query, docs: &[InputDoc], store: &EmbeddingStore, model: &Embedder) -> anyhow::Result<Value> {
        let text = strip_query_boilerplate(&q.query);
        let matcher = q.path_glob.as_deref().map(repo::path_glob_matcher);
        let allowed: Vec<bool> = docs.iter().map(|d| matcher.as_ref().is_none_or(|f| f(chunk_path(&d.id)))).collect();
        let n = docs.len();
        let qv = model.embed_query(&text)?;
        let opts = SearchOpts::default();
        let mut terms = Vec::new();
        Tokenizer::with_flags(true, true).for_each_token(&text, |t| {
            if let Some(&id) = self.vocab.get(t) { if !terms.contains(&id) { terms.push(id); } }
        });
        let sem: Vec<f32> = (0..n).into_par_iter().map(|d| store.cosine(d as u32, &qv)).collect();
        let (mut lex, mut live, mut q8) = (vec![0f32; n], vec![0f32; n], vec![0f32; n]);
        for &t in &terms {
            let idf = self.idf[t as usize];
            for &(d, f, l) in &self.postings[t as usize] {
                lex[d as usize] += idf * f;
                live[d as usize] += idf * l;
                q8[d as usize] += idf * crate::bm25f::quantize(f) as f32 / 255.0;
            }
        }
        let l1: f32 = terms.iter().map(|&t| self.idf[t as usize]).sum::<f32>().max(1e-6);
        let l2: f32 = terms.iter().map(|&t| self.idf[t as usize].powi(2)).sum::<f32>().sqrt().max(1e-6);
        let top = |v: &[f32]| v.iter().zip(&allowed).filter(|x| *x.1).map(|x| *x.0).fold(1e-6, f32::max);
        let mut out = serde_json::Map::new();
        let finish = |rows: Vec<Hit>| {
            let r = materialize_and_postprocess(rows, 50, &text, &opts, super::super::has_symbol_boost_terms(&text), false, |h| h.score, |h| {
                let doc = &docs[h.doc_id as usize];
                RankedHit { id: doc.id.clone(), title: doc.title.clone(), score: h.score, bm25: h.bm25, semantic: h.semantic }
            });
            json!(ranks(r.iter().map(|h| h.id.as_str()), q))
        };
        let rank = |score: &(dyn Fn(usize) -> f32 + Sync)| {
            let mut rows: Vec<Hit> = (0..n).into_par_iter().filter(|&d| allowed[d]).map(|d| row(d, score(d), 0.0, sem[d])).collect();
            let cmp = |a: &Hit, b: &Hit| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id));
            if rows.len() > KEEP { rows.select_nth_unstable_by(KEEP, cmp); rows.truncate(KEEP); }
            rows.sort_unstable_by(cmp);
            finish(rows)
        };
        let mut hits: Vec<SearchHit> = live.iter().enumerate().filter(|(d, s)| **s > 0.0 && allowed[*d]).map(|(d, s)| SearchHit { doc_id: d as u32, score: s * 2.2 }).collect();
        hits.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
        hits.truncate(POOL);
        let mut near: Vec<usize> = (0..n).filter(|&d| allowed[d]).collect();
        near.sort_unstable_by(|&a, &b| sem[b].total_cmp(&sem[a]).then(a.cmp(&b)));
        near.truncate(POOL);
        let mut union: HashMap<usize, f32> = near.into_iter().map(|d| (d, 0.0)).collect();
        union.extend(hits.iter().map(|h| (h.doc_id as usize, h.score)));
        let (hi, lo) = (hits.first().map_or(0.0, |h| h.score), hits.last().map_or(0.0, |h| h.score));
        for a in ALPHAS {
            let mut rows: Vec<Hit> = union.iter().map(|(&d, &b)| {
                let x = if b <= 0.0 { 0.0 } else if hi - lo <= f32::EPSILON { 1.0 } else { (b - lo) / (hi - lo) };
                row(d, a * x + (1.0 - a) * sem[d], b, sem[d])
            }).collect();
            rows.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id)));
            out.insert(format!("prod/{a}"), finish(rows));
        }
        out.insert("sem".into(), rank(&|d| sem[d]));
        out.insert("lex".into(), rank(&|d| lex[d] / l1));
        for (norm, s) in [("l1", l1), ("l2", l2), ("max", top(&lex))] {
            for a in ALPHAS {
                out.insert(format!("sparse-{norm}/{a}"), rank(&|d| (1.0 - a) * sem[d] + a * lex[d] / s));
            }
        }
        for a in ALPHAS {
            let s = top(&live); out.insert(format!("sparselive-max/{a}"), rank(&|d| (1.0 - a) * sem[d] + a * live[d] / s));
            let s = top(&q8); out.insert(format!("sparse8-max/{a}"), rank(&|d| (1.0 - a) * sem[d] + a * q8[d] / s));
        }
        for (pi, p) in POWERS.iter().enumerate() {
            let mut qs = vec![0f32; WIDE];
            for &t in &terms {
                let term = self.vocab.iter().find(|x| *x.1 == t).unwrap().0;
                add(&direction(term), self.idf[t as usize].powf(1.0 - p), &mut qs);
            }
            let m = &self.sketch[pi];
            for dim in [256usize, 768, 2048] {
                let lx: Vec<f32> = (0..n).into_par_iter().map(|d| dot(&m[d * WIDE..d * WIDE + dim], &qs[..dim]) / dim as f32).collect();
                for (norm, s) in [("l1", l1), ("l2", l2), ("max", top(&lx))] {
                    for a in [0.15, 0.25, 0.4, 0.5] {
                        out.insert(format!("concat{dim}-p{p}-{norm}/{a}"), rank(&|d| (1.0 - a) * sem[d] + a * lx[d] / s));
                    }
                }
                if dim != 768 { continue; }
                // Same space: d' = e + b*L_d, q' = q + b*s*L_q, including the cross terms.
                for (norm, s) in [("l1", l1), ("l2", l2)] {
                    for a in [0.15f32, 0.25, 0.4, 0.5] {
                        for b in [0.01f32, 0.03, 0.1] {
                            let c = a / (1.0 - a) / s / b / 768.0;
                            let qj: Vec<f32> = qv.iter().zip(&qs).map(|(e, l)| e + c * l).collect();
                            out.insert(format!("same-p{p}-{norm}-b{b}/{a}"), rank(&|d| {
                                (1.0 - a) * (store.cosine(d as u32, &qj) + b * dot(&m[d * WIDE..d * WIDE + 768], &qj))
                            }));
                        }
                    }
                }
            }
        }
        Ok(Value::Object(out))
    }
}

/// Accumulates document vectors, then eigendecomposes their covariance.
pub(super) struct Cov { sum: Vec<f64>, mean: Vec<f64>, n: f64 }
impl Cov {
    pub(super) fn new() -> Self { Self { sum: vec![0.0; 768 * 768], mean: vec![0.0; 768], n: 0.0 } }
    pub(super) fn push(&mut self, vectors: &[Vec<f32>]) {
        for v in vectors { for (m, x) in self.mean.iter_mut().zip(v) { *m += *x as f64; } }
        self.n += vectors.len() as f64;
        self.sum.par_chunks_mut(768).enumerate().for_each(|(i, row)| for v in vectors {
            let a = v[i] as f64;
            for (r, x) in row.iter_mut().zip(v) { *r += a * *x as f64; }
        });
    }
    /// Rows are eigenvectors, largest variance first (cyclic Jacobi).
    pub(super) fn save(self, path: &str) -> anyhow::Result<()> {
        let d = 768;
        let mean: Vec<f64> = self.mean.iter().map(|m| m / self.n).collect();
        let mut a = self.sum;
        for i in 0..d { for j in 0..d { a[i * d + j] = a[i * d + j] / self.n - mean[i] * mean[j]; } }
        let mut v = vec![0f64; d * d];
        for i in 0..d { v[i * d + i] = 1.0; }
        for _ in 0..12 {
            let off: f64 = (0..d).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i * d + j].powi(2)).sum();
            if off < 1e-16 { break; }
            for p in 0..d { for q in p + 1..d {
                let apq = a[p * d + q];
                if apq.abs() < 1e-14 { continue; }
                let th = (a[q * d + q] - a[p * d + p]) / (2.0 * apq);
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt(); let s = t * c;
                for k in 0..d { let (x, y) = (a[p * d + k], a[q * d + k]); a[p * d + k] = c * x - s * y; a[q * d + k] = s * x + c * y; }
                for k in 0..d { let (x, y) = (a[k * d + p], a[k * d + q]); a[k * d + p] = c * x - s * y; a[k * d + q] = s * x + c * y; }
                for k in 0..d { let (x, y) = (v[p * d + k], v[q * d + k]); v[p * d + k] = c * x - s * y; v[q * d + k] = s * x + c * y; }
            } }
        }
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&i, &j| a[j * d + j].total_cmp(&a[i * d + i]));
        let total: f64 = (0..d).map(|i| a[i * d + i]).sum();
        let mut acc = 0.0;
        for (i, &o) in order.iter().enumerate() { acc += a[o * d + o]; if [64, 128, 256, 384, 512, 640].contains(&(i + 1)) { eprintln!("EIG {} {:.4}", i + 1, acc / total); } }
        let mut out = Vec::with_capacity(d * d * 4);
        for &o in &order { for k in 0..d { out.extend_from_slice(&(v[o * d + k] as f32).to_le_bytes()); } }
        std::fs::write(path, out)?;
        Ok(())
    }
}

fn rotate(basis: &[f32], v: &[f32]) -> Vec<f32> { basis.chunks_exact(768).map(|b| dot(b, v)).collect() }

impl Lab {
    /// Rotated space: the encoder's loud axes first, its quiet ones last.
    pub(super) fn evaluate_quiet(&self, basis: &[f32], q: &Query, docs: &[InputDoc], store: &EmbeddingStore, rot: &[f32], model: &Embedder) -> anyhow::Result<Value> {
        let text = strip_query_boilerplate(&q.query);
        let matcher = q.path_glob.as_deref().map(repo::path_glob_matcher);
        let allowed: Vec<bool> = docs.iter().map(|d| matcher.as_ref().is_none_or(|f| f(chunk_path(&d.id)))).collect();
        let n = docs.len();
        let qv = model.embed_query(&text)?;
        let qr = rotate(basis, &qv);
        let opts = SearchOpts::default();
        let mut terms = Vec::new();
        Tokenizer::with_flags(true, true).for_each_token(&text, |t| {
            if let Some(&id) = self.vocab.get(t) { if !terms.iter().any(|x: &(u32, String)| x.0 == id) { terms.push((id, t.to_owned())); } }
        });
        let idf = |t: u32| self.idf[t as usize];
        let l1: f32 = terms.iter().map(|t| idf(t.0)).sum::<f32>().max(1e-6);
        let mut lex = vec![0f32; n];
        for t in &terms { for &(d, f, _) in &self.postings[t.0 as usize] { lex[d as usize] += idf(t.0) * f; } }
        let maxlex = lex.iter().zip(&allowed).filter(|x| *x.1).map(|x| *x.0).fold(1e-6, f32::max);
        let sem: Vec<f32> = (0..n).into_par_iter().map(|d| store.cosine(d as u32, &qv)).collect();
        let mut out = serde_json::Map::new();
        let rank = |score: &(dyn Fn(usize) -> f32 + Sync)| {
            let mut rows: Vec<Hit> = (0..n).into_par_iter().filter(|&d| allowed[d]).map(|d| row(d, score(d), 0.0, 0.0)).collect();
            let cmp = |a: &Hit, b: &Hit| b.score.total_cmp(&a.score).then(a.doc_id.cmp(&b.doc_id));
            if rows.len() > KEEP { rows.select_nth_unstable_by(KEEP, cmp); rows.truncate(KEEP); }
            rows.sort_unstable_by(cmp);
            let r = materialize_and_postprocess(rows, 50, &text, &opts, super::super::has_symbol_boost_terms(&text), false, |h| h.score, |h| {
                let doc = &docs[h.doc_id as usize];
                RankedHit { id: doc.id.clone(), title: doc.title.clone(), score: h.score, bm25: h.bm25, semantic: h.semantic }
            });
            json!(ranks(r.iter().map(|h| h.id.as_str()), q))
        };
        out.insert("sparse-max/0.25".into(), rank(&|d| 0.75 * sem[d] + 0.25 * lex[d] / maxlex));
        for a in [0.3f32, 0.4, 0.5] { out.insert(format!("sparse-l1/{a}"), rank(&|d| (1.0 - a) * sem[d] + a * lex[d] / l1)); }
        for (pi, p) in [(0usize, 0.0f32), (1, 0.5)] {
            let m = &self.sketch[pi];
            let mut qs = vec![0f32; WIDE];
            for t in &terms { add(&direction(&t.1), idf(t.0).powf(1.0 - p), &mut qs); }
            for keep in [128usize, 256, 384, 512] {
                let free = 768 - keep;
                // PCA-truncated semantics + lexical in the freed axes: no cross terms.
                let pca: Vec<f32> = (0..n).into_par_iter().map(|d| dot(&rot[d * 768..d * 768 + keep], &qr[..keep])).collect();
                let lx: Vec<f32> = (0..n).into_par_iter().map(|d| dot(&m[d * WIDE..d * WIDE + free], &qs[..free]) / free as f32).collect();
                if p == 0.0 {
                    out.insert(format!("pca{keep}/-"), rank(&|d| pca[d]));
                    for a in [0.3f32, 0.4, 0.5] { out.insert(format!("sparse+pca{keep}-l1/{a}"), rank(&|d| (1.0 - a) * pca[d] + a * lex[d] / l1)); }
                    out.insert(format!("sparse+pca{keep}-max/0.25"), rank(&|d| 0.75 * pca[d] + 0.25 * lex[d] / maxlex));
                }
                for a in [0.25f32, 0.4, 0.5] {
                    out.insert(format!("split{keep}-p{p}/{a}"), rank(&|d| (1.0 - a) * pca[d] + a * lx[d] / l1));
                    // Full semantics with lexical superposed on the quiet axes only.
                    for b in [0.003f32, 0.01, 0.03] {
                        let c = a / (1.0 - a) / l1 / b / free as f32;
                        let qj: Vec<f32> = qr[keep..].iter().zip(&qs[..free]).map(|(e, l)| e + c * l).collect();
                        out.insert(format!("quiet{keep}-p{p}-b{b}/{a}"), rank(&|d| {
                            (1.0 - a) * (pca[d] + dot(&rot[d * 768 + keep..(d + 1) * 768], &qj) + b * dot(&m[d * WIDE..d * WIDE + free], &qj))
                        }));
                    }
                }
            }
        }
        Ok(Value::Object(out))
    }
    pub(super) fn rotate_all(basis: &[f32], store: &EmbeddingStore) -> Vec<f32> {
        let mut m = vec![0f32; store.num_docs() as usize * 768];
        m.par_chunks_mut(768).enumerate().for_each(|(d, out)| { let mut v = vec![0f32; 768]; store.copy_f32(d as u32, &mut v); out.copy_from_slice(&rotate(basis, &v)); });
        m
    }
}
pub(super) fn load_basis() -> Option<Vec<f32>> {
    let b = std::fs::read(std::env::var("JOINT_BASIS").ok()?).ok()?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}
