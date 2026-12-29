//! Latency and parity of a small ModernBERT cross-encoder on hips' ggml engine.
//!
//! cargo run --release --features semantic --example rerank_bench -- <model.safetensors> <pairs.json> [buckets]
//!
//! pairs.json: {"config": {...}, "queries": [{"ids": [[u32]], "expect": [f32]}]} (written by scripts/reranker/export.py).

#[cfg(not(feature = "semantic"))]
fn main() {
    eprintln!("build with --features semantic");
}

#[cfg(feature = "semantic")]
fn main() -> anyhow::Result<()> {
    imp::main()
}

#[cfg(feature = "semantic")]
mod imp {
    use anyhow::{ensure, Context, Result};
    use ggml_sys as g;
    use std::collections::HashMap;
    use std::ptr::null_mut;
    use std::time::Instant;

    type T = *mut g::ggml_tensor;

    struct Model {
        w: HashMap<String, T>,
        sched: g::ggml_backend_sched_t,
        weights: (*mut g::ggml_context, g::ggml_backend_buffer_t),
        backends: [g::ggml_backend_t; 2],
        n_embd: i64,
        n_head: i64,
        n_layer: usize,
        theta: f32,
    }

    unsafe fn load(path: &str, cfg: &serde_json::Value) -> Result<Model> {
        g::ggml_backend_load_all();
        let raw = std::fs::read(path)?;
        let n = u64::from_le_bytes(raw[..8].try_into()?) as usize;
        let head: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&raw[8..8 + n])?;
        let data = &raw[8 + n..];
        let gpu = g::ggml_backend_dev_init(g::ggml_backend_dev_by_type(g::GGML_BACKEND_DEVICE_TYPE_GPU), std::ptr::null());
        let cpu = g::ggml_backend_dev_init(g::ggml_backend_dev_by_type(g::GGML_BACKEND_DEVICE_TYPE_CPU), std::ptr::null());
        ensure!(!gpu.is_null() && !cpu.is_null(), "no backend");
        let ctx = g::ggml_init(g::ggml_init_params { mem_size: g::ggml_tensor_overhead() * 256, mem_buffer: null_mut(), no_alloc: true });
        let mut w = HashMap::new();
        let mut up: Vec<(T, Vec<u8>)> = Vec::new();
        for (name, v) in &head {
            if name == "__metadata__" {
                continue;
            }
            let shape: Vec<i64> = v["shape"].as_array().context("shape")?.iter().map(|x| x.as_i64().unwrap()).collect();
            let at = |i: usize| v["data_offsets"][i].as_u64().unwrap() as usize;
            let f: Vec<f32> = data[at(0)..at(1)].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let (t, bytes) = if shape.len() == 2 {
                let half: Vec<u8> = f.iter().flat_map(|&x| g::ggml_fp32_to_fp16(x).to_le_bytes()).collect();
                (g::ggml_new_tensor_2d(ctx, g::GGML_TYPE_F16, shape[1], shape[0]), half)
            } else {
                (g::ggml_new_tensor_1d(ctx, g::GGML_TYPE_F32, shape[0]), data[at(0)..at(1)].to_vec())
            };
            w.insert(name.clone(), t);
            up.push((t, bytes));
        }
        let buf = g::ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ensure!(!buf.is_null(), "weights");
        for (t, b) in &up {
            ensure!(g::ggml_nbytes(*t) == b.len(), "size");
            g::ggml_backend_tensor_set(*t, b.as_ptr().cast(), 0, b.len());
        }
        let mut backends = [gpu, cpu];
        let sched = g::ggml_backend_sched_new(backends.as_mut_ptr(), null_mut(), 2, 2048, false, false);
        let u = |k: &str| cfg[k].as_i64().context("config");
        Ok(Model {
            w,
            sched,
            weights: (ctx, buf),
            backends,
            n_embd: u("hidden_size")?,
            n_head: u("num_attention_heads")?,
            n_layer: u("num_hidden_layers")? as usize,
            theta: cfg["theta"].as_f64().context("theta")? as f32,
        })
    }

    impl Drop for Model {
        fn drop(&mut self) {
            unsafe {
                g::ggml_backend_sched_free(self.sched);
                g::ggml_backend_buffer_free(self.weights.1);
                g::ggml_free(self.weights.0);
                for b in self.backends {
                    g::ggml_backend_free(b);
                }
            }
        }
    }

    impl Model {
        unsafe fn score(&self, seqs: &[&Vec<u32>], pad_to: usize) -> Result<Vec<f32>> {
            let ns = seqs.len() as i64;
            let len = seqs.iter().map(|s| s.len()).max().unwrap().div_ceil(pad_to) * pad_to;
            let l = len as i64;
            let (e, h, hd) = (self.n_embd, self.n_head, self.n_embd / self.n_head);
            let ctx = g::ggml_init(g::ggml_init_params {
                mem_size: g::ggml_tensor_overhead() * 1024 + g::ggml_graph_overhead_custom(2048, false),
                mem_buffer: null_mut(),
                no_alloc: true,
            });
            let gf = g::ggml_new_graph_custom(ctx, 2048, false);
            let ids = g::ggml_new_tensor_1d(ctx, g::GGML_TYPE_I32, l * ns);
            let pos = g::ggml_new_tensor_1d(ctx, g::GGML_TYPE_I32, l);
            let m_all = g::ggml_new_tensor_4d(ctx, g::GGML_TYPE_F16, l, l, 1, ns);
            let m_loc = g::ggml_new_tensor_4d(ctx, g::GGML_TYPE_F16, l, l, 1, ns);
            let m_cls = g::ggml_new_tensor_4d(ctx, g::GGML_TYPE_F16, l, 1, 1, ns);
            let cls = g::ggml_new_tensor_1d(ctx, g::GGML_TYPE_I32, ns);
            for t in [ids, pos, m_all, m_loc, m_cls, cls] {
                g::ggml_set_input(t);
            }
            let w = |n: &str| self.w[n];
            let norm = |x: T, n: &str| g::ggml_mul(ctx, g::ggml_norm(ctx, x, 1e-5), w(n));
            let mut x = norm(g::ggml_get_rows(ctx, w("embeddings.tok_embeddings.weight"), ids), "embeddings.norm.weight");
            for i in 0..self.n_layer {
                let last = i + 1 == self.n_layer;
                let p = |s: &str| format!("layers.{i}.{s}.weight");
                let y = if i == 0 { x } else { norm(x, &p("attn_norm")) };
                let qkv = g::ggml_mul_mat(ctx, w(&p("attn.Wqkv")), y);
                let nb = (*qkv).nb[1];
                let heads = |o: i64, rows: i64| g::ggml_view_4d(ctx, qkv, hd, h, rows, ns, hd as usize * 4, nb, nb * len, (o * e) as usize * 4);
                let rope = |t: T| g::ggml_rope_ext(ctx, t, pos, null_mut(), hd as i32, g::GGML_ROPE_TYPE_NEOX as i32, 8192, self.theta, 1.0, 0.0, 1.0, 32.0, 1.0);
                let inner = |t: T| g::ggml_permute(ctx, t, 0, 2, 1, 3);
                let (q, mask, rows) = if last { (heads(0, 1), m_cls, 1) } else { (rope(heads(0, l)), if i % 3 == 0 { m_all } else { m_loc }, l) };
                let a = g::ggml_flash_attn_ext(ctx, inner(q), inner(rope(heads(1, l))), inner(heads(2, l)), mask, 1.0 / (hd as f32).sqrt(), 0.0, 0.0);
                g::ggml_flash_attn_ext_set_prec(a, g::GGML_PREC_F32);
                let a = g::ggml_mul_mat(ctx, w(&p("attn.Wo")), g::ggml_reshape_2d(ctx, a, e, rows * ns));
                if last {
                    x = g::ggml_get_rows(ctx, x, cls);
                }
                x = g::ggml_add(ctx, x, a);
                let f = g::ggml_mul_mat(ctx, w(&p("mlp.Wi")), norm(x, &p("mlp_norm")));
                x = g::ggml_add(ctx, x, g::ggml_mul_mat(ctx, w(&p("mlp.Wo")), g::ggml_geglu_erf(ctx, f)));
            }
            x = norm(x, "final_norm.weight");
            x = g::ggml_gelu_erf(ctx, g::ggml_mul_mat(ctx, w("head.dense.weight"), x));
            x = norm(x, "head.norm.weight");
            if let Some(&b) = self.w.get("head.norm.bias") {
                x = g::ggml_add(ctx, x, b);
            }
            let out = g::ggml_add(ctx, g::ggml_mul_mat(ctx, w("head.out.weight"), x), w("head.out.bias"));
            g::ggml_set_output(out);
            g::ggml_build_forward_expand(gf, out);
            g::ggml_backend_sched_reset(self.sched);
            ensure!(g::ggml_backend_sched_alloc_graph(self.sched, gf), "alloc");

            let (inf, zero) = (g::ggml_fp32_to_fp16(f32::NEG_INFINITY), g::ggml_fp32_to_fp16(0.0));
            let n = seqs.len();
            let mut vi = vec![50283i32; len * n];
            let (mut va, mut vl, mut vc) = (vec![inf; len * len * n], vec![inf; len * len * n], vec![inf; len * n]);
            for (s, q) in seqs.iter().enumerate() {
                for (j, &t) in q.iter().enumerate() {
                    vi[s * len + j] = t as i32;
                }
                for r in 0..len {
                    let o = (s * len + r) * len;
                    va[o..o + q.len()].fill(zero);
                    // Padding rows are never read, but an all -inf row would give NaN.
                    let (a, b) = if r < q.len() { (r.saturating_sub(64), (r + 65).min(q.len())) } else { (0, q.len()) };
                    vl[o + a..o + b].fill(zero);
                }
                vc[s * len..s * len + q.len()].fill(zero);
            }
            let vp: Vec<i32> = (0..len as i32).collect();
            let vx: Vec<i32> = (0..n as i32).map(|s| s * len as i32).collect();
            let set = |t: T, p: *const u8, b: usize| g::ggml_backend_tensor_set(t, p.cast(), 0, b);
            set(ids, vi.as_ptr().cast(), vi.len() * 4);
            set(pos, vp.as_ptr().cast(), vp.len() * 4);
            set(m_all, va.as_ptr().cast(), va.len() * 2);
            set(m_loc, vl.as_ptr().cast(), vl.len() * 2);
            set(m_cls, vc.as_ptr().cast(), vc.len() * 2);
            set(cls, vx.as_ptr().cast(), vx.len() * 4);
            ensure!(g::ggml_backend_sched_graph_compute(self.sched, gf) == g::GGML_STATUS_SUCCESS, "compute");
            let mut o = vec![0f32; n];
            g::ggml_backend_tensor_get(out, o.as_mut_ptr().cast(), 0, n * 4);
            g::ggml_free(ctx);
            Ok(o)
        }
    }

    pub fn main() -> Result<()> {
        let a: Vec<String> = std::env::args().skip(1).collect();
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
        let m = unsafe { load(&a[0], &j["config"])? };
        #[derive(serde::Deserialize)]
        struct Q {
            ids: Vec<Vec<u32>>,
            expect: Vec<f32>,
        }
        let qs: Vec<Q> = serde_json::from_value(j["queries"].clone())?;
        let mut worst = 0f32;
        for (top, max) in [(5, 192), (10, 128), (10, 192), (10, 320), (20, 128), (20, 192), (20, 320)] {
            for buckets in [1usize, 2, 3] {
                let mut ms = Vec::new();
                for q in &qs {
                    let n = top.min(q.ids.len());
                    let cut: Vec<Vec<u32>> = q.ids[..n]
                        .iter()
                        .map(|s| if s.len() > max { s[..max - 1].iter().copied().chain([50282]).collect() } else { s.clone() })
                        .collect();
                    let t = Instant::now();
                    let mut o: Vec<usize> = (0..n).collect();
                    o.sort_by_key(|&i| cut[i].len());
                    let mut s = vec![0f32; n];
                    for c in o.chunks(n.div_ceil(buckets)) {
                        let v = unsafe { m.score(&c.iter().map(|&i| &cut[i]).collect::<Vec<_>>(), 16)? };
                        for (&i, x) in c.iter().zip(v) {
                            s[i] = x;
                        }
                    }
                    ms.push(t.elapsed().as_secs_f64() * 1e3);
                    if max == 320 {
                        for (x, y) in s.iter().zip(&q.expect) {
                            worst = worst.max((x - y).abs());
                        }
                    }
                }
                let mut v = ms.split_off(5);
                v.sort_by(f64::total_cmp);
                println!("top{top} max{max} buckets{buckets}: p50 {:.1} ms  p95 {:.1} ms", v[v.len() / 2], v[v.len() * 95 / 100]);
            }
        }
        println!("largest score difference from PyTorch: {worst:.4}");
        Ok(())
    }
}
