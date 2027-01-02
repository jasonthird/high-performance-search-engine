//! Memory-mapped document embedding sidecar (`embeddings.bin`).
//!
//! This is **not** a second index. Row `i` is the vector for inverted-index
//! `doc_id == i` (the same ids in `postings.bin`). BM25/WAND never reads
//! this file; hybrid search only fetches rows for the candidate doc_ids.
//! Layout is a 32-byte header followed by row-major vectors, one per `doc_id`.
//!
//! ```text
//! magic[8] = b"HPSEMB01"
//! version u32 = 1
//! num_docs u32
//! dim u32
//! dtype u32   0 = f32, 1 = f16
//! reserved[12]
//! then num_docs * dim * width bytes, little-endian, L2-normalized
//! ```
//!
//! FP16 is the default: 768-d vectors cost 1.5 KB/doc, and cosine on
//! L2-normalized embeddings is a plain dot product.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use anyhow::Context;
use memmap2::Mmap;

pub const EMBEDDINGS_FILE: &str = "embeddings.bin";
pub const MAGIC: &[u8; 8] = b"HPSEMB01";
pub const VERSION: u32 = 1;
pub const HEADER_LEN: usize = 32;
pub const DTYPE_F32: u32 = 0;
pub const DTYPE_F16: u32 = 1;
/// CodeRankEmbed output size.
pub const CODERANK_DIM: usize = 768;

pub struct EmbeddingStore {
    mmap: Mmap,
    num_docs: u32,
    dim: u32,
    dtype: u32,
    modified_ns: u128,
    graph_dir: std::path::PathBuf,
    graph: std::sync::OnceLock<Option<crate::hnsw::HnswIndex>>,
    ivf: std::sync::OnceLock<Option<crate::ivf::IvfIndex>>,
    invalid_rows: std::sync::OnceLock<Vec<u32>>,
}

impl EmbeddingStore {
    pub fn open(dir: &Path) -> anyhow::Result<Self> {
        let path = dir.join(EMBEDDINGS_FILE);
        let file = File::open(&path)
            .with_context(|| format!("failed to open {} (run `embed` first)", path.display()))?;
        let metadata = file.metadata()?;
        let size = metadata.len();
        let modified_ns = metadata
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        // SAFETY: the sidecar is immutable after `embed` writes it, same
        // mmap assumption as postings.bin / docs.bin.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap {}", path.display()))?;
        anyhow::ensure!(
            mmap.len() >= HEADER_LEN && &mmap[..8] == MAGIC,
            "{} is not an embeddings sidecar",
            path.display()
        );
        let version = u32_le(&mmap[8..12]);
        anyhow::ensure!(
            version == VERSION,
            "unsupported embeddings version {version}"
        );
        let num_docs = u32_le(&mmap[12..16]);
        let dim = u32_le(&mmap[16..20]);
        let dtype = u32_le(&mmap[20..24]);
        anyhow::ensure!(
            dtype == DTYPE_F16 || dtype == DTYPE_F32,
            "unknown dtype {dtype}"
        );
        let width = if dtype == DTYPE_F16 { 2usize } else { 4 };
        let expected = HEADER_LEN as u64 + num_docs as u64 * dim as u64 * width as u64;
        anyhow::ensure!(
            size >= expected,
            "embeddings.bin truncated: have {size} want {expected}"
        );
        Ok(Self {
            mmap,
            num_docs,
            dim,
            dtype,
            modified_ns,
            graph_dir: dir.to_path_buf(),
            graph: std::sync::OnceLock::new(),
            ivf: std::sync::OnceLock::new(),
            invalid_rows: std::sync::OnceLock::new(),
        })
    }

    pub fn num_docs(&self) -> u32 {
        self.num_docs
    }

    pub fn dim(&self) -> u32 {
        self.dim
    }

    pub fn dtype_f16(&self) -> bool {
        self.dtype == DTYPE_F16
    }

    pub fn size_bytes(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Generation guard for derived sidecars. Immutable vector files must not
    /// be edited while mapped. A rewritten file must keep its new mtime.
    pub fn generation(&self) -> (u64, u128) {
        (self.size_bytes(), self.modified_ns)
    }

    /// Optional topology loads once, only for ANN queries. Exact and lexical
    /// callers never pay its allocation or validation cost.
    pub fn hnsw(&self) -> Option<&crate::hnsw::HnswIndex> {
        // Graph traversal can visit tombstoned nodes. If a retired row is
        // invalid, use exact live-row scoring until that segment is merged.
        if !self.invalid_rows().is_empty() {
            return None;
        }
        self.graph
            .get_or_init(
                || match crate::hnsw::HnswIndex::open(&self.graph_dir, self) {
                    Ok(graph) => Some(graph),
                    Err(e) => {
                        if self.graph_dir.join(crate::hnsw::FILE).exists() {
                            eprintln!(
                                "warning: {}: {e:#}; using exact vector search",
                                self.graph_dir.join(crate::hnsw::FILE).display()
                            );
                        }
                        None
                    }
                },
            )
            .as_ref()
    }

    /// Pruning data for lossless scans, loaded on the first `--ivf` query.
    pub fn ivf(&self) -> Option<&crate::ivf::IvfIndex> {
        self.ivf
            .get_or_init(|| {
                let path = self.graph_dir.join(crate::ivf::FILE);
                if !path.exists() {
                    return None;
                }
                crate::ivf::IvfIndex::open(&self.graph_dir, self)
                    .inspect_err(|e| eprintln!("warning: {}: {e:#}; scoring every vector", path.display()))
                    .ok()
            })
            .as_ref()
    }

    /// Validate before ranked retrieval: the SIMD decoder assumes finite
    /// normalized input and can turn legacy NaNs into large finite scores.
    /// Scan immutable storage once; retired rows do not invalidate live hits.
    pub fn invalid_rows(&self) -> &[u32] {
        self.invalid_rows.get_or_init(|| {
            let mut row = vec![0.0; self.dim as usize];
            (0..self.num_docs).filter(|&id| {
                self.copy_f32(id, &mut row);
                let norm: f32 = row.iter().map(|v| v * v).sum();
                !row.iter().all(|v| v.is_finite()) || !(0.9..=1.1).contains(&norm)
            }).collect()
        })
    }

    pub fn validate_live(&self, live: impl Fn(u32) -> bool) -> anyhow::Result<()> {
        let invalid = self.invalid_rows();
        if let Some(id) = invalid.iter().find(|&&id| live(id)) {
            anyhow::bail!("invalid stored embedding in {} at document {id}; results withheld. run hips index-repo for this root to repair it (MCP repairs automatically before semantic search)",
                self.graph_dir.join(EMBEDDINGS_FILE).display());
        }
        Ok(())
    }

    /// Cosine similarity = dot product of L2-normalized vectors.
    pub fn cosine(&self, doc_id: u32, query: &[f32]) -> f32 {
        debug_assert_eq!(query.len(), self.dim as usize);
        if doc_id >= self.num_docs {
            return 0.0;
        }
        let dim = self.dim as usize;
        if self.dtype == DTYPE_F16 {
            let start = HEADER_LEN + doc_id as usize * dim * 2;
            let bytes = &self.mmap[start..start + dim * 2];
            dot_f16_bytes(bytes, query)
        } else {
            let start = HEADER_LEN + doc_id as usize * dim * 4;
            let bytes = &self.mmap[start..start + dim * 4];
            let mut acc = 0.0f32;
            for i in 0..dim {
                let bits = u32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
                acc += f32::from_bits(bits) * query[i];
            }
            acc
        }
    }

    /// Copy one document vector as f32.
    pub fn copy_f32(&self, doc_id: u32, out: &mut [f32]) {
        let dim = self.dim as usize;
        if doc_id >= self.num_docs || out.len() < dim {
            return;
        }
        if self.dtype == DTYPE_F16 {
            let start = HEADER_LEN + doc_id as usize * dim * 2;
            let bytes = &self.mmap[start..start + dim * 2];
            for i in 0..dim {
                let h = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                out[i] = f16_to_f32(h);
            }
        } else {
            let start = HEADER_LEN + doc_id as usize * dim * 4;
            let bytes = &self.mmap[start..start + dim * 4];
            for i in 0..dim {
                let bits = u32::from_le_bytes([
                    bytes[i * 4],
                    bytes[i * 4 + 1],
                    bytes[i * 4 + 2],
                    bytes[i * 4 + 3],
                ]);
                out[i] = f32::from_bits(bits);
            }
        }
    }
}

fn u32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().expect("u32"))
}

/// IEEE 754 binary16 -> f32. Enough for L2-normalized embedding coordinates.
/// Dot product of a little-endian FP16 row (raw bytes) against an f32
/// query. This is the exact-scoring hot loop: on aarch64 it runs as
/// explicit NEON (8 halfs per iteration, integer decode + fused
/// multiply-add); elsewhere a 4-accumulator scalar loop that LLVM can
/// auto-vectorize. Both compute the same branch-free decode as
/// [`f16_to_f32_fast`].
pub fn dot_f16_bytes(bytes: &[u8], query: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        return unsafe { dot_f16_neon(bytes, query) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime feature detection above verified AVX2, F16C, and FMA.
            return unsafe { dot_f16_avx2(bytes, query) };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_f16_scalar(bytes, query)
    }
}

#[allow(dead_code)]
fn dot_f16_scalar(bytes: &[u8], query: &[f32]) -> f32 {
    // Four accumulators: FP addition is not associative, so a single
    // accumulator chains every add and blocks vectorization.
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut lanes = bytes.chunks_exact(8);
    let mut qs = query.chunks_exact(4);
    for (lane, q) in (&mut lanes).zip(&mut qs) {
        a0 += f16_to_f32_fast(u16::from_le_bytes([lane[0], lane[1]])) * q[0];
        a1 += f16_to_f32_fast(u16::from_le_bytes([lane[2], lane[3]])) * q[1];
        a2 += f16_to_f32_fast(u16::from_le_bytes([lane[4], lane[5]])) * q[2];
        a3 += f16_to_f32_fast(u16::from_le_bytes([lane[6], lane[7]])) * q[3];
    }
    let mut acc = (a0 + a2) + (a1 + a3);
    for (i, pair) in lanes.remainder().chunks_exact(2).enumerate() {
        let h = u16::from_le_bytes([pair[0], pair[1]]);
        acc += f16_to_f32_fast(h) * qs.remainder()[i];
    }
    acc
}

/// NEON version of the same computation: the [`f16_to_f32_fast`] bit
/// manipulation done 4 lanes at a time, accumulated with `vfmaq_f32`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_f16_neon(bytes: &[u8], query: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let n = (bytes.len() / 2).min(query.len());
    let scale = vdupq_n_f32(f32::from_bits(0x7780_0000)); // 2^112
    let sign_mask = vdupq_n_u32(0x8000);
    let mag_mask = vdupq_n_u32(0x7fff);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        // 8 halfs -> two u32x4 lanes.
        let halfs = vld1q_u16(bytes.as_ptr().add(i * 2) as *const u16);
        let lo = vmovl_u16(vget_low_u16(halfs));
        let hi = vmovl_u16(vget_high_u16(halfs));
        // ((h & 0x8000) << 16) | ((h & 0x7fff) << 13), then * 2^112 —
        // identical to f16_to_f32_fast, per lane.
        let lo_bits = vorrq_u32(
            vshlq_n_u32(vandq_u32(lo, sign_mask), 16),
            vshlq_n_u32(vandq_u32(lo, mag_mask), 13),
        );
        let hi_bits = vorrq_u32(
            vshlq_n_u32(vandq_u32(hi, sign_mask), 16),
            vshlq_n_u32(vandq_u32(hi, mag_mask), 13),
        );
        let lo_f = vmulq_f32(vreinterpretq_f32_u32(lo_bits), scale);
        let hi_f = vmulq_f32(vreinterpretq_f32_u32(hi_bits), scale);
        acc0 = vfmaq_f32(acc0, lo_f, vld1q_f32(query.as_ptr().add(i)));
        acc1 = vfmaq_f32(acc1, hi_f, vld1q_f32(query.as_ptr().add(i + 4)));
        i += 8;
    }
    let mut acc = vaddvq_f32(acc0) + vaddvq_f32(acc1);
    while i < n {
        let h = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
        acc += f16_to_f32_fast(h) * query[i];
        i += 1;
    }
    acc
}

/// x86_64 AVX2 + F16C + FMA version of [`dot_f16_bytes`]: converts 8 FP16
/// lanes per `_mm256_cvtph_ps` instruction (16 lanes per unrolled iteration)
/// and accumulates with `_mm256_fmadd_ps`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot_f16_avx2(bytes: &[u8], query: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n = (bytes.len() / 2).min(query.len());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let h0 = _mm_loadu_si128(bytes.as_ptr().add(i * 2) as *const __m128i);
        let h1 = _mm_loadu_si128(bytes.as_ptr().add((i + 8) * 2) as *const __m128i);
        let f0 = _mm256_cvtph_ps(h0);
        let f1 = _mm256_cvtph_ps(h1);
        let q0 = _mm256_loadu_ps(query.as_ptr().add(i));
        let q1 = _mm256_loadu_ps(query.as_ptr().add(i + 8));
        acc0 = _mm256_fmadd_ps(f0, q0, acc0);
        acc1 = _mm256_fmadd_ps(f1, q1, acc1);
        i += 16;
    }
    if i + 8 <= n {
        let h0 = _mm_loadu_si128(bytes.as_ptr().add(i * 2) as *const __m128i);
        let f0 = _mm256_cvtph_ps(h0);
        let q0 = _mm256_loadu_ps(query.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(f0, q0, acc0);
        i += 8;
    }
    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi128 = _mm256_extractf128_ps::<1>(sum256);
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(sum256), hi128);
    let hi64 = _mm_movehl_ps(sum128, sum128);
    let sum64 = _mm_add_ps(sum128, hi64);
    let hi32 = _mm_shuffle_ps::<0x55>(sum64, sum64);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sum64, hi32));
    while i < n {
        let h = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
        acc += f16_to_f32_fast(h) * query[i];
        i += 1;
    }
    acc
}

/// Branch-free half-to-single conversion for hot loops.
///
/// Sign and magnitude are shifted into f32 field positions, then one
/// multiply by 2^112 rescales the exponent bias (15 -> 127). Exact for
/// every finite half including subnormals; Inf/NaN would come out as large
/// finite values, but L2-normalized embeddings contain neither. The branchy
/// [`f16_to_f32`] stays the general-purpose converter.
#[inline(always)]
pub fn f16_to_f32_fast(h: u16) -> f32 {
    let scale = f32::from_bits(0x7780_0000); // 2^112
    let bits = ((h as u32 & 0x8000) << 16) | ((h as u32 & 0x7fff) << 13);
    f32::from_bits(bits) * scale
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let frac = h & 0x3ff;
    let bits = if exp == 0 {
        if frac == 0 {
            (sign as u32) << 31
        } else {
            // subnormal
            let mut f = frac as u32;
            let mut e = 127 - 15 + 1;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign as u32) << 31 | (e as u32) << 23 | f << 13
        }
    } else if exp == 31 {
        (sign as u32) << 31 | 0xff << 23 | (frac as u32) << 13
    } else {
        (sign as u32) << 31 | ((exp as u32 + (127 - 15)) << 23) | (frac as u32) << 13
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;
    if exp == 255 {
        return sign | 0x7c00 | (if frac != 0 { 0x200 } else { 0 });
    }
    let exp = exp - 127 + 15;
    if exp >= 31 {
        sign | 0x7c00
    } else if exp <= 0 {
        if exp < -10 {
            sign
        } else {
            let frac = (frac | 0x800000) >> (1 - exp);
            sign | ((frac + 0x1000) >> 13) as u16
        }
    } else {
        // Add (not OR) so a mantissa rounding carry propagates into the
        // exponent; overflow to exp 31 correctly yields infinity.
        sign | (((exp as u16) << 10) + ((frac + 0x1000) >> 13) as u16)
    }
}

/// L2-normalize in place. Zero vector is left as zeros.
pub fn l2_normalize(v: &mut [f32]) {
    let mut ss = 0.0f32;
    for &x in v.iter() {
        ss += x * x;
    }
    if ss <= 0.0 {
        return;
    }
    let inv = ss.sqrt().recip();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Write `vectors` (already L2-normalized, one per doc_id) as FP16.
pub fn write_f16(dir: &Path, dim: u32, vectors: &[Vec<f32>]) -> anyhow::Result<u64> {
    anyhow::ensure!(
        vectors.iter().all(|v| v.len() == dim as usize),
        "embedding dim mismatch"
    );
    let mut w = crate::storage::AtomicFile::create(&dir.join(EMBEDDINGS_FILE))?;
    let num_docs = vectors.len() as u32;
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&num_docs.to_le_bytes())?;
    w.write_all(&dim.to_le_bytes())?;
    w.write_all(&DTYPE_F16.to_le_bytes())?;
    w.write_all(&[0u8; 8])?; // reserved, header is 8+4*4+8 = 32
    for v in vectors {
        for &x in v {
            w.write_all(&f32_to_f16(x).to_le_bytes())?;
        }
    }
    w.commit()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_dot_matches_scalar_reference() {
        // Random-ish halfs across the finite range, odd length to hit the
        // remainder path, compared against the plain scalar loop.
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut halfs: Vec<u16> = Vec::new();
        for _ in 0..771 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mut h = (state >> 48) as u16;
            if (h >> 10) & 0x1f == 31 {
                h &= 0x7bff; // avoid Inf/NaN, absent from real embeddings
            }
            halfs.push(h);
        }
        let bytes: Vec<u8> = halfs.iter().flat_map(|h| h.to_le_bytes()).collect();
        let query: Vec<f32> = (0..771).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let simd = dot_f16_bytes(&bytes, &query);
        let reference: f32 = halfs
            .iter()
            .zip(query.iter())
            .map(|(&h, &q)| f16_to_f32(h) * q)
            .sum();
        let tolerance = reference.abs().max(1.0) * 1e-3;
        assert!(
            (simd - reference).abs() < tolerance,
            "simd {simd} vs reference {reference}"
        );

        // Irregular lengths + subnormals + negative halfs across SIMD/tail boundaries.
        let special = [0x0000u16, 0x8000, 0x0001, 0x03ff, 0x8001, 0xbc00, 0x3c00, 0x3555];
        for &len in &[0usize, 1, 3, 7, 8, 9, 15, 16, 17, 31, 64, 768] {
            let mut sub_halfs = Vec::with_capacity(len);
            for j in 0..len {
                sub_halfs.push(special[j % special.len()]);
            }
            let sub_bytes: Vec<u8> = sub_halfs.iter().flat_map(|h| h.to_le_bytes()).collect();
            let sub_query: Vec<f32> = (0..len).map(|j| ((j % 7) as f32 - 3.0) * 0.25).collect();
            let got = dot_f16_bytes(&sub_bytes, &sub_query);
            let scalar = dot_f16_scalar(&sub_bytes, &sub_query);
            let tol = scalar.abs().max(1.0) * 1e-4;
            assert!(
                (got - scalar).abs() < tol,
                "len={len}: got {got} vs scalar {scalar}"
            );
        }
    }

    #[test]
    fn fast_decode_matches_exact_for_all_finite_halfs() {
        for h in 0..=u16::MAX {
            let exp = (h >> 10) & 0x1f;
            if exp == 31 {
                continue; // Inf/NaN: fast path deliberately diverges
            }
            let exact = f16_to_f32(h);
            let fast = f16_to_f32_fast(h);
            assert!(
                exact == fast || (exact.is_nan() && fast.is_nan()),
                "h={h:#06x}: exact {exact} vs fast {fast}"
            );
        }
    }

    #[test]
    fn f16_roundtrip_unit_range() {
        for x in [-1.0, -0.5, -0.036, 0.0, 0.036, 0.5, 1.0] {
            let back = f16_to_f32(f32_to_f16(x));
            assert!((back - x).abs() < 0.001, "{x} -> {back}");
        }
    }

    #[test]
    fn f16_rounding_carry_propagates_into_exponent() {
        // Values just below a power of two round up across the exponent
        // boundary. Encoding used to OR the mantissa carry into an
        // already-set exponent bit, collapsing these to half their value.
        for (x, want) in [(0.49999997f32, 0.5f32), (1.999_999_9f32, 2.0f32)] {
            let back = f16_to_f32(f32_to_f16(x));
            assert_eq!(back, want, "{x} -> {back}, want {want}");
        }
        // Rounding at the very top of the f16 range must overflow to inf,
        // not wrap into a corrupt encoding.
        assert!(f16_to_f32(f32_to_f16(65535.0)).is_infinite());
    }

    #[test]
    fn sidecar_roundtrip_cosine() {
        let dir = std::env::temp_dir().join(format!(
            "high-performance-search-engine-emb-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = vec![1.0f32, 0.0, 0.0, 0.0];
        let mut b = vec![0.6, 0.8, 0.0, 0.0];
        l2_normalize(&mut a);
        l2_normalize(&mut b);
        write_f16(&dir, 4, &[a.clone(), b.clone()]).unwrap();
        let store = EmbeddingStore::open(&dir).unwrap();
        assert_eq!(store.num_docs(), 2);
        assert!(store.dtype_f16());
        let q = a.clone();
        let s0 = store.cosine(0, &q);
        let s1 = store.cosine(1, &q);
        assert!((s0 - 1.0).abs() < 0.002, "self cosine {s0}");
        assert!(s1 < s0, "orthogonal-ish {s1} vs {s0}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod validation_tests {
    use super::*;

    #[test]
    fn legacy_nan_and_non_normalized_rows_are_rejected_before_fast_scoring() {
        let dir = tempfile::tempdir().unwrap();
        write_f16(dir.path(), 2, &[vec![1.0, 0.0], vec![f32::NAN, f32::NAN], vec![4.0, 0.0]]).unwrap();
        let store = EmbeddingStore::open(dir.path()).unwrap();
        assert!(store.validate_live(|_| true).unwrap_err().to_string().contains("document 1"));
        // Deleted invalid vectors must not block an otherwise valid index.
        store.validate_live(|id| id == 0).unwrap();
        assert!(store.hnsw().is_none());
        assert!(store.graph.get().is_none(), "do not route through invalid retired rows");
        assert!(store.validate_live(|id| id == 2).is_err());
    }
}
