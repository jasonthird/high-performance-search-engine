//! Lossless pruning for the exact vector scan. Opt-in: `hips build-ivf` once
//! per index, then search with `--ivf`.
//!
//! k-means gives every document a unit centroid c, and its vector is split
//! into the part along c and the rest:
//!
//! ```text
//! x = along * c + rest        across = |rest|
//! ```
//!
//! so by Cauchy-Schwarz, with the query split the same way,
//!
//! ```text
//! q.x <= (q.c) * along + |q - (q.c) c| * across
//! ```
//!
//! That costs two multiplications per document instead of a full dot product.
//! [crate::hybrid::search] scores documents in order of this bound and drops
//! those whose bound cannot reach the results. Unlike a classic inverted file,
//! which skips whole clusters and loses matches, the outcome is the full scan's.

use std::io::Write as _;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use rayon::prelude::*;

use crate::embeddings::{l2_normalize, EmbeddingStore};
use crate::hnsw::MIN_DOCS;

pub const FILE: &str = "ivf.bin";
/// In the index directory: writers keep [FILE] up to date for its segments.
pub const ENABLED: &str = "ivf.enabled";
/// Files of the retired approximate inverted file start with HPSIVF01.
const MAGIC: &[u8; 8] = b"HPSIVF02";
const ITERATIONS: usize = 10;
/// Covers f32 rounding, in the bound and in the dot product it is compared to.
const SLACK: f32 = 1e-4;

pub struct IvfIndex {
    dim: usize,
    generation: (u64, u128),
    centroids: Vec<f32>,
    /// Per document: centroid, along, across.
    docs: Vec<(u32, f32, f32)>,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    let done = a.len() / 16 * 16;
    lanes.iter().sum::<f32>() + a[done..].iter().zip(&b[done..]).map(|(x, y)| x * y).sum::<f32>()
}

/// (centroid, along, across) of a vector and the centroid it is closest to.
fn split(centroids: &[f32], x: &[f32]) -> (u32, f32, f32) {
    let (c, along, center) = (0u32..)
        .zip(centroids.chunks_exact(x.len()))
        .map(|(i, c)| (i, dot(c, x), c))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("at least one centroid");
    (c, along, across(x, along, center))
}

fn across(x: &[f32], along: f32, center: &[f32]) -> f32 {
    x.iter().zip(center).map(|(x, c)| f64::from(x - along * c).powi(2)).sum::<f64>().sqrt() as f32
}

impl IvfIndex {
    pub fn build(store: &EmbeddingStore) -> Result<Self> {
        let (n, dim) = (store.num_docs() as usize, store.dim() as usize);
        ensure!(n > 0 && dim > 0, "no vectors to cluster");
        let mut vectors = vec![0f32; n * dim];
        vectors.par_chunks_mut(dim).enumerate().for_each(|(i, row)| store.copy_f32(i as u32, row));
        let k = ((n as f64).sqrt() * 2.0).round().clamp(1.0, n as f64) as usize;
        // Deterministic: evenly spaced documents are the first centroids.
        let mut centroids: Vec<f32> =
            (0..k).flat_map(|c| &vectors[c * n / k * dim..][..dim]).copied().collect();
        centroids.par_chunks_mut(dim).for_each(l2_normalize);
        let assign = |centroids: &[f32]| -> Vec<(u32, f32, f32)> {
            vectors.par_chunks_exact(dim).map(|x| split(centroids, x)).collect()
        };
        for _ in 0..ITERATIONS {
            let docs = assign(&centroids);
            let mut sums = vec![0f32; k * dim];
            for (x, d) in vectors.chunks_exact(dim).zip(&docs) {
                let sum = &mut sums[d.0 as usize * dim..][..dim];
                sum.iter_mut().zip(x).for_each(|(s, x)| *s += x);
            }
            for (old, new) in centroids.chunks_exact_mut(dim).zip(sums.chunks_exact_mut(dim)) {
                // An empty cluster keeps its centroid.
                if new.iter().any(|v| *v != 0.0) {
                    l2_normalize(new);
                    old.copy_from_slice(new);
                }
            }
        }
        let docs = assign(&centroids);
        ensure!(
            docs.iter().all(|d| d.1.is_finite() && d.2.is_finite()),
            "invalid stored embeddings; merge or repair the index first"
        );
        Ok(Self { dim, generation: store.generation(), centroids, docs })
    }

    pub fn save(&self, dir: &Path) -> Result<()> {
        let mut out = Vec::with_capacity(40 + self.centroids.len() * 4 + self.docs.len() * 12);
        out.extend(MAGIC);
        for v in [self.docs.len(), self.centroids.len() / self.dim, self.dim] {
            out.extend((v as u32).to_le_bytes());
        }
        out.extend(self.generation.0.to_le_bytes());
        out.extend(self.generation.1.to_le_bytes());
        self.centroids.iter().for_each(|v| out.extend(v.to_le_bytes()));
        for (c, along, across) in &self.docs {
            out.extend(c.to_le_bytes());
            out.extend(along.to_le_bytes());
            out.extend(across.to_le_bytes());
        }
        let mut temp = tempfile::NamedTempFile::new_in(dir)?;
        temp.write_all(&out)?;
        temp.as_file().sync_all()?;
        temp.persist(dir.join(FILE)).map_err(|e| e.error)?;
        Ok(())
    }

    pub fn open(dir: &Path, store: &EmbeddingStore) -> Result<Self> {
        let bytes = std::fs::read(dir.join(FILE))?;
        ensure!(bytes.len() >= 44 && &bytes[..8] == MAGIC, "not a lossless IVF file");
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        let (n, k, dim) = (word(8) as usize, word(12) as usize, word(16) as usize);
        let generation = (
            u64::from_le_bytes(bytes[20..28].try_into()?),
            u128::from_le_bytes(bytes[28..44].try_into()?),
        );
        ensure!(
            (n, dim) == (store.num_docs() as usize, store.dim() as usize)
                && generation == store.generation(),
            "stale IVF vector generation"
        );
        let centroids_len = k.checked_mul(dim).context("invalid IVF size")?;
        ensure!(bytes.len() as u64 == 44 + 4 * centroids_len as u64 + 12 * n as u64, "truncated IVF file");
        let float = |at: usize| f32::from_bits(word(at));
        let centroids: Vec<f32> = (0..centroids_len).map(|i| float(44 + 4 * i)).collect();
        let rows = 44 + 4 * centroids_len;
        let docs: Vec<_> = (0..n)
            .map(|i| rows + 12 * i)
            .map(|at| (word(at), float(at + 4), float(at + 8)))
            .collect();
        ensure!(
            centroids.iter().all(|v| v.is_finite())
                && docs.iter().all(|d| (d.0 as usize) < k && d.1.is_finite() && d.2.is_finite()),
            "invalid IVF data"
        );
        Ok(Self { dim, generation, centroids, docs })
    }

    pub fn num_clusters(&self) -> usize {
        self.centroids.len() / self.dim
    }

    /// For each document, a value its stored dot product with `query` cannot
    /// exceed.
    pub fn bounds(&self, query: &[f32]) -> Vec<f32> {
        let slack = SLACK * dot(query, query).sqrt().max(1.0);
        let near: Vec<(f32, f32)> = self
            .centroids
            .par_chunks_exact(self.dim)
            .map(|c| {
                let along = dot(c, query);
                (along, across(query, along, c))
            })
            .collect();
        self.docs
            .par_iter()
            .with_min_len(4096)
            .map(|&(c, along, across)| {
                let q = near[c as usize];
                q.0 * along + q.1 * across + slack
            })
            .collect()
    }
}

/// Called by segment creation and compaction, never by the query path.
pub fn build_if_enabled(index_dir: &Path, segment: &Path) -> Result<bool> {
    if !index_dir.join(ENABLED).exists() {
        return Ok(false);
    }
    let store = EmbeddingStore::open(segment)?;
    if store.num_docs() < MIN_DOCS || IvfIndex::open(segment, &store).is_ok() {
        return Ok(false);
    }
    IvfIndex::build(&store).context("build IVF")?.save(segment)?;
    Ok(true)
}

/// Turn IVF on for an index: build it for the large segments there are, and
/// have writers build it for the ones to come.
pub fn enable(index_dir: &Path) -> Result<usize> {
    ensure!(
        crate::segments::is_segmented(index_dir),
        "build-ivf needs a segmented repository index"
    );
    let lock = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(index_dir.join("writer.lock"))?;
    lock.try_lock().context("another index writer is active")?;
    let index = crate::segments::SegmentedIndex::open(index_dir)?;
    std::fs::write(index_dir.join(ENABLED), b"")?;
    let mut built = 0;
    for name in index.segment_names() {
        let segment = index_dir.join(&name);
        if segment.join(crate::embeddings::EMBEDDINGS_FILE).is_file() {
            built += usize::from(build_if_enabled(index_dir, &segment)?);
        }
    }
    Ok(built)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embeddings::write_f16;

    #[test]
    fn bounds_hold_and_files_round_trip() {
        let mut s = 7u64;
        let mut random = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        // Clustered rows, so bounds are tight enough to matter.
        let centers: Vec<Vec<f32>> = (0..8).map(|_| (0..40).map(|_| random()).collect()).collect();
        let rows: Vec<Vec<f32>> = (0..900)
            .map(|i| {
                let mut v: Vec<f32> = centers[i % 8].iter().map(|c| c + 0.2 * random()).collect();
                l2_normalize(&mut v);
                v
            })
            .collect();
        let dir = tempfile::tempdir().unwrap();
        write_f16(dir.path(), 40, &rows).unwrap();
        let store = EmbeddingStore::open(dir.path()).unwrap();
        let built = IvfIndex::build(&store).unwrap();
        built.save(dir.path()).unwrap();
        let ivf = IvfIndex::open(dir.path(), &store).unwrap();
        assert_eq!((ivf.num_clusters(), ivf.docs.len()), (60, 900));
        let mut skippable = 0;
        // Rows themselves, a centroid, and queries that are not unit length.
        let long: Vec<f32> = rows[3].iter().map(|v| v * 7.0).collect();
        for q in [&rows[0], &rows[5], &ivf.centroids[..40].to_vec(), &long, &vec![0.0; 40]] {
            let bounds = ivf.bounds(q);
            assert_eq!(bounds, built.bounds(q));
            let best = (0..900).map(|d| store.cosine(d, q)).fold(f32::MIN, f32::max);
            for (doc, bound) in bounds.iter().enumerate() {
                assert!(store.cosine(doc as u32, q) <= *bound);
                skippable += usize::from(*bound < 0.9 * best);
            }
        }
        assert!(skippable > 1000, "{skippable}");

        let path = dir.path().join(FILE);
        let bytes = std::fs::read(&path).unwrap();
        for broken in [&bytes[..bytes.len() - 1], &bytes[..10], b"HPSIVF01"] {
            std::fs::write(&path, broken).unwrap();
            assert!(IvfIndex::open(dir.path(), &store).is_err());
        }
        std::fs::write(&path, &bytes).unwrap();
        write_f16(dir.path(), 40, &rows[..899]).unwrap();
        assert!(IvfIndex::open(dir.path(), &EmbeddingStore::open(dir.path()).unwrap()).is_err());
    }

    #[test]
    fn enabled_indexes_stay_covered_as_they_change() {
        use crate::indexer::InputDoc;
        use crate::segments::{SegmentedIndex, SegmentedWriter};
        let n = MIN_DOCS as usize + 8;
        let docs: Vec<_> = (0..n + 3)
            .map(|i| InputDoc { id: i.to_string(), title: String::new(), body: "fixture".into() })
            .collect();
        let rows: Vec<Vec<f32>> = (0..n + 3)
            .map(|i| {
                let mut v: Vec<f32> = (0..8).map(|j| (((i + 1) * (j + 3)) as f32).sin()).collect();
                l2_normalize(&mut v);
                v
            })
            .collect();
        let covered = |dir: &Path| {
            let segment = dir.join(&SegmentedIndex::open(dir).unwrap().segment_names()[0]);
            EmbeddingStore::open(&segment).unwrap().ivf().map(|ivf| ivf.docs.len())
        };
        let fill = |dir: &Path| {
            let mut writer = SegmentedWriter::open_or_create(dir, false, 1).unwrap();
            let first = writer.add_documents(&docs[..n]).unwrap();
            write_f16(&dir.join(first), 8, &rows[..n]).unwrap();
            writer
        };
        let change = |dir: &Path, writer: &mut SegmentedWriter| {
            let second = writer.add_documents(&docs[n..]).unwrap();
            write_f16(&dir.join(second), 8, &rows[n..]).unwrap();
            writer.delete_document("5").unwrap();
            writer.merge_all().unwrap();
        };

        // Off by default.
        let off = tempfile::tempdir().unwrap();
        change(off.path(), &mut fill(off.path()));
        assert_eq!(covered(off.path()), None);

        let on = tempfile::tempdir().unwrap();
        let writer = fill(on.path());
        assert!(enable(on.path()).is_err(), "a writer is active");
        assert!(!on.path().join(ENABLED).exists());
        drop(writer);
        assert_eq!(enable(on.path()).unwrap(), 1);
        assert_eq!(enable(on.path()).unwrap(), 0);
        assert_eq!(covered(on.path()), Some(n));
        let mut writer = SegmentedWriter::open_or_create(on.path(), false, 1).unwrap();
        change(on.path(), &mut writer);
        assert_eq!(covered(on.path()), Some(n + 2));
    }
}
