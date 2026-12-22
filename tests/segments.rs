//! Segmented index correctness:
//!
//! - searching across segments with global stats must match a naive oracle
//!   that scores live documents under the documented df semantics (df
//!   counts tombstoned docs until merge, as in Lucene);
//! - after a merge, the index must score identically to a from-scratch
//!   rebuild of the live documents (df fully clean).

use std::path::PathBuf;

use high_performance_search_engine::indexer::{build_index_weighted, InputDoc, SearchableIndex};
use high_performance_search_engine::postings::DEFAULT_BLOCK_SIZE;
use high_performance_search_engine::reorder::ReorderStrategy;
use high_performance_search_engine::searcher;
use high_performance_search_engine::segments::{SegmentedIndex, SegmentedWriter};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn generate_docs(num_docs: usize, vocab: usize, seed: u64, prefix: &str) -> Vec<InputDoc> {
    let mut rng = Lcg(seed);
    (0..num_docs)
        .map(|i| {
            let len = 5 + rng.below(40);
            let body = (0..len)
                .map(|_| format!("w{}", rng.below(vocab).min(rng.below(vocab))))
                .collect::<Vec<_>>()
                .join(" ");
            InputDoc {
                id: format!("{prefix}-{i}"),
                title: format!("title w{}", rng.below(vocab)),
                body,
            }
        })
        .collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("high-performance-search-engine-seg-{tag}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    dir
}

/// Score all live documents exhaustively under the segmented semantics:
/// global N/avg over live docs, df per term summed over raw segment
/// postings (including tombstoned docs).
fn oracle(
    batches: &[Vec<InputDoc>],
    deleted_ids: &[&str],
    query: &str,
    k: usize,
) -> Vec<(String, f32)> {
    use high_performance_search_engine::bm25;
    use high_performance_search_engine::tokenizer::Tokenizer;

    // Replicate per-segment indexes in memory.
    let segs: Vec<_> = batches
        .iter()
        .map(|docs| build_index_weighted(docs, true, 2, DEFAULT_BLOCK_SIZE, ReorderStrategy::None))
        .collect();
    let is_deleted = |id: &str| deleted_ids.contains(&id);

    let mut live_docs = 0u64;
    let mut live_len = 0u64;
    for (seg, docs) in segs.iter().zip(batches) {
        for (d, doc) in docs.iter().enumerate() {
            if !is_deleted(&doc.id) {
                live_docs += 1;
                live_len += seg.doc_len(d as u32) as u64;
            }
        }
    }
    let avg = live_len as f32 / live_docs as f32;

    let tokenizer = Tokenizer::new(true);
    let mut terms: Vec<String> = Vec::new();
    tokenizer.for_each_token(query, |t| {
        if !terms.iter().any(|x| x == t) {
            terms.push(t.to_owned());
        }
    });

    let mut scored: Vec<(String, f32, usize, u32)> = Vec::new();
    for (si, (seg, docs)) in segs.iter().zip(batches).enumerate() {
        let mut scores = vec![0.0f32; docs.len()];
        let mut matched = vec![false; docs.len()];
        for term in &terms {
            // Global df: raw postings across all segments.
            let df: usize = segs
                .iter()
                .map(|s| s.posting_list_for(term).map_or(0, |l| l.df()))
                .sum();
            if df == 0 {
                continue;
            }
            let idf = bm25::idf(live_docs as usize, df);
            if let Some(list) = seg.posting_list_for(term) {
                for p in &list.postings {
                    scores[p.doc_id as usize] +=
                        bm25::term_contribution(idf, p.tf, seg.doc_len(p.doc_id), avg);
                    matched[p.doc_id as usize] = true;
                }
            }
        }
        for (d, doc) in docs.iter().enumerate() {
            if matched[d] && !is_deleted(&doc.id) {
                scored.push((doc.id.clone(), scores[d], si, d as u32));
            }
        }
    }
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });
    scored.truncate(k);
    scored.into_iter().map(|(id, s, _, _)| (id, s)).collect()
}

fn assert_results_match(
    actual: &[searcher::SearchResult],
    expected: &[(String, f32)],
    context: &str,
) {
    const EPS: f32 = 1e-3;
    assert_eq!(actual.len(), expected.len(), "{context}: counts differ");
    let boundary = expected.last().map(|(_, s)| *s).unwrap_or(0.0);
    let near = |x: f32, y: f32| (x - y).abs() <= EPS * x.abs().max(1.0);
    for (rank, (a, (eid, escore))) in actual.iter().zip(expected).enumerate() {
        assert!(
            near(a.score, *escore),
            "{context}: rank {rank} score {} vs {escore}",
            a.score
        );
        assert!(
            a.id == *eid || near(a.score, boundary),
            "{context}: rank {rank} doc {} vs {eid} (not a boundary tie)",
            a.id
        );
    }
}

#[test]
fn segmented_search_matches_oracle_with_deletes() {
    let dir = temp_dir("oracle");
    let batches = vec![
        generate_docs(800, 50, 1, "a"),
        generate_docs(600, 50, 2, "b"),
        generate_docs(400, 50, 3, "c"),
    ];
    let deleted = ["a-13", "a-200", "b-5", "b-599", "c-0", "c-399"];

    let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
    for batch in &batches {
        writer.add_documents(batch).unwrap();
    }
    for id in &deleted {
        assert!(writer.delete_document(id).unwrap(), "{id} should exist");
    }
    // Deleting twice reports not-found.
    assert!(!writer.delete_document("a-13").unwrap());

    let index = SegmentedIndex::open(&dir).unwrap();
    assert_eq!(index.num_segments(), 3);
    assert_eq!(index.num_docs_live(), 1800 - 6);

    let mut rng = Lcg(77);
    for q in 0..30 {
        let query = match q % 3 {
            0 => format!("w{}", rng.below(50)),
            1 => format!("w{} w{}", rng.below(50), rng.below(50)),
            _ => format!(
                "w{} w{} w{} w{} w{}",
                rng.below(50),
                rng.below(50),
                rng.below(50),
                rng.below(50),
                rng.below(50)
            ),
        };
        let outcome = index.search(&query, 10);
        let expected = oracle(&batches, &deleted, &query, 10);
        assert_results_match(&outcome.results, &expected, &format!("query={query:?}"));
        // Deleted docs never appear.
        for r in &outcome.results {
            assert!(
                !deleted.contains(&r.id.as_str()),
                "deleted doc {} returned",
                r.id
            );
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn merge_equals_fresh_rebuild_of_live_docs() {
    let dir = temp_dir("merge");
    let batches = vec![
        generate_docs(500, 40, 10, "x"),
        generate_docs(700, 40, 11, "y"),
    ];
    let deleted = ["x-100", "x-499", "y-0", "y-350"];

    let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
    for batch in &batches {
        writer.add_documents(batch).unwrap();
    }
    for id in &deleted {
        assert!(writer.delete_document(id).unwrap());
    }
    writer.merge_all().unwrap();
    drop(writer); // release the writer lock before reopening below

    let merged = SegmentedIndex::open(&dir).unwrap();
    assert_eq!(merged.num_segments(), 1);
    assert_eq!(merged.num_docs_live(), 1200 - 4);

    // Reference: a from-scratch single index over the live documents in the
    // same order.
    let live: Vec<InputDoc> = batches
        .iter()
        .flatten()
        .filter(|d| !deleted.contains(&d.id.as_str()))
        .cloned()
        .collect();
    let fresh = build_index_weighted(&live, true, 2, DEFAULT_BLOCK_SIZE, ReorderStrategy::None);

    let mut rng = Lcg(5);
    for _ in 0..25 {
        let query = format!("w{} w{}", rng.below(40), rng.below(40));
        let merged_results = merged.search(&query, 10).results;
        let fresh_results = searcher::search(&fresh, &query, 10).results;
        assert_eq!(merged_results.len(), fresh_results.len(), "query={query:?}");
        for (m, f) in merged_results.iter().zip(&fresh_results) {
            assert_eq!(m.id, f.id, "query={query:?}");
            assert!(
                (m.score - f.score).abs() <= 1e-3 * m.score.abs().max(1.0),
                "query={query:?}: {} vs {}",
                m.score,
                f.score
            );
        }
    }

    // Update flow: replace a doc, verify the new content wins.
    let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
    writer
        .update_document(InputDoc {
            id: "x-1".into(),
            title: "zzzuniqueterm in the title".into(),
            body: "zzzuniqueterm zzzuniqueterm body".into(),
        })
        .unwrap();
    let updated = SegmentedIndex::open(&dir).unwrap();
    let hits = updated.search("zzzuniqueterm", 5).results;
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "x-1");

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn upsert_detects_changes_by_content_hash() {
    let dir = temp_dir("upsert");
    let docs = generate_docs(200, 30, 21, "u");

    let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
    let (added, updated, unchanged) = writer.upsert_documents(&docs).unwrap();
    assert_eq!((added, updated, unchanged), (200, 0, 0));

    // Re-feeding the identical corpus is a no-op.
    let (added, updated, unchanged) = writer.upsert_documents(&docs).unwrap();
    assert_eq!((added, updated, unchanged), (0, 0, 200));
    let index = SegmentedIndex::open(&dir).unwrap();
    assert_eq!(index.num_docs_live(), 200);

    // Change one document, add one new; the rest skip.
    let mut next = docs.clone();
    next[7].body = format!("{} zzzchanged", next[7].body);
    next.push(InputDoc {
        id: "u-new".into(),
        title: "brand new".into(),
        body: "zzzchanged entirely fresh".into(),
    });
    let (added, updated, unchanged) = writer.upsert_documents(&next).unwrap();
    assert_eq!((added, updated, unchanged), (1, 1, 199));

    let index = SegmentedIndex::open(&dir).unwrap();
    assert_eq!(index.num_docs_live(), 201);
    let hits = index.search("zzzchanged", 5).results;
    assert_eq!(hits.len(), 2);
    let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert!(ids.contains(&"u-7") && ids.contains(&"u-new"));

    // Content hashes survive a merge: re-feeding after compaction still
    // detects everything as unchanged.
    writer.merge_all().unwrap();
    let (added, updated, unchanged) = writer.upsert_documents(&next).unwrap();
    assert_eq!((added, updated, unchanged), (0, 0, 201));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn second_writer_is_locked_out() {
    let dir = temp_dir("lock");
    let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
    writer.add_documents(&generate_docs(10, 50, 1, "l")).unwrap();

    let err = match SegmentedWriter::open_or_create(&dir, true, 2) {
        Ok(_) => panic!("second writer must not acquire the lock"),
        Err(e) => e,
    };
    assert!(
        err.to_string().contains("locked by another writer"),
        "unexpected error: {err:#}"
    );

    // Dropping the first writer releases the lock.
    drop(writer);
    SegmentedWriter::open_or_create(&dir, true, 2).unwrap();

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn stale_manifest_counts_self_heal() {
    let dir = temp_dir("heal");
    let docs = generate_docs(30, 80, 2, "h");
    {
        let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
        writer.add_documents(&docs).unwrap();
        writer.delete_document("h-3").unwrap();
    }
    // An old-format writer may have committed a bitmap before its manifest.
    // Keep testing recovery of these legacy indexes without overwriting a
    // modern manifest snapshot (modern deletes publish a new segment name).
    let current = SegmentedIndex::open(&dir).unwrap();
    let bitmap = dir.join(format!("{}.del", current.segment_names()[0]));
    let mut words = std::fs::read(&bitmap).unwrap();
    words[0] |= 1 << 4;
    std::fs::write(bitmap, words).unwrap();

    // The reader recounts from the bitmaps: both deletions visible.
    let index = SegmentedIndex::open(&dir).unwrap();
    assert_eq!(index.num_docs_live(), 28);

    // The writer heals the manifest on open; a plain re-read then agrees.
    drop(SegmentedWriter::open_or_create(&dir, true, 2).unwrap());
    let index = SegmentedIndex::open(&dir).unwrap();
    assert_eq!(index.num_docs_live(), 28);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn orphan_segments_are_garbage_collected() {
    let dir = temp_dir("gc");
    {
        let mut writer = SegmentedWriter::open_or_create(&dir, true, 2).unwrap();
        writer.add_documents(&generate_docs(10, 50, 3, "g")).unwrap();
    }
    // Simulate a crash mid-add: a segment directory and tombstone file
    // that no manifest entry references.
    let orphan = dir.join("seg-000999");
    std::fs::create_dir_all(&orphan).unwrap();
    std::fs::write(orphan.join("meta.bin"), b"partial").unwrap();
    std::fs::write(dir.join("seg-000999.del"), [0u8; 8]).unwrap();

    drop(SegmentedWriter::open_or_create(&dir, true, 2).unwrap());
    assert!(!orphan.exists(), "orphan segment dir should be removed");
    assert!(!dir.join("seg-000999.del").exists());
    // The real segment survives.
    assert_eq!(SegmentedIndex::open(&dir).unwrap().num_docs_live(), 10);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn failed_sidecar_preparation_preserves_published_documents() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, false, 1).unwrap();
    let old = InputDoc { id: "file.rs:1-4".into(), title: "old".into(), body: "original permission".into() };
    writer.add_documents(std::slice::from_ref(&old)).unwrap();
    let before = std::fs::read(dir.join("manifest.bin")).unwrap();
    let replacement = InputDoc { body: "updated permission".into(), ..old.clone() };
    let error = writer.upsert_documents_prepared(std::slice::from_ref(&replacement), std::slice::from_ref(&old.id), |pending, _| {
        assert!(pending.join("meta.bin").exists());
        let published = SegmentedIndex::open(dir)?;
        assert_eq!(published.num_segments(), 1);
        assert_eq!(published.num_docs_live(), 1);
        Err(anyhow::Error::new(std::io::Error::from_raw_os_error(28))
            .context("injected embedding cache write failure"))
    }).err().expect("preparation must fail");
    assert!(error.to_string().contains("embedding cache write failure"));
    assert!(format!("{error:#}").contains("No space left on device"));
    assert_eq!(std::fs::read(dir.join("manifest.bin")).unwrap(), before);
    drop(writer);
    let mut writer = SegmentedWriter::open_or_create(dir, false, 1).unwrap();
    let published = SegmentedIndex::open(dir).unwrap();
    assert_eq!(published.num_docs_live(), 1);
    assert_eq!(published.doc_summary_in(0, 0).title, "old");
    writer.upsert_documents_prepared(&[replacement], &[old.id], |pending, _| {
        std::fs::write(pending.join("keys.bin"), 1u64.to_le_bytes())?;
        Ok(())
    }).unwrap();
    let published = SegmentedIndex::open(dir).unwrap();
    assert_eq!(published.num_docs_live(), 1);
    assert!(dir.join(published.segment_names().last().unwrap()).join("keys.bin").exists());
}

#[test]
fn failed_merge_sidecars_preserve_source_segments() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, false, 1).unwrap();
    for i in 0..2 {
        writer.add_documents(&[InputDoc { id: format!("file{i}.rs:1-4"), title: "permission".into(), body: "validation".into() }]).unwrap();
    }
    let before = std::fs::read(dir.join("manifest.bin")).unwrap();
    let names = SegmentedIndex::open(dir).unwrap().segment_names();
    let error = writer.merge_all_prepared(|pending| {
        assert!(pending.join("meta.bin").exists());
        assert_eq!(SegmentedIndex::open(dir)?.num_segments(), 2);
        Err(anyhow::Error::new(std::io::Error::from_raw_os_error(28))
            .context("injected merged vector write failure"))
    }).unwrap_err();
    assert!(error.to_string().contains("merged vector write failure"));
    assert!(format!("{error:#}").contains("No space left on device"));
    assert_eq!(std::fs::read(dir.join("manifest.bin")).unwrap(), before);
    assert!(names.iter().all(|name| dir.join(name).is_dir()));
    drop(writer);
    let mut writer = SegmentedWriter::open_or_create(dir, false, 1).unwrap();
    writer.merge_all_prepared(|pending| {
        std::fs::write(pending.join("keys.bin"), [0u8; 16])?;
        Ok(())
    }).unwrap();
    let merged = SegmentedIndex::open(dir).unwrap();
    assert_eq!(merged.num_docs_live(), 2);
    assert_eq!(merged.num_segments(), 1);
    assert!(dir.join(&merged.segment_names()[0]).join("keys.bin").exists());
}

#[test]
fn failed_upsert_commit_preserves_documents_and_writer_can_retry() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    let old = InputDoc { id: "item".into(), title: "original".into(), body: "oldtoken".into() };
    writer.add_documents(&[old]).unwrap();
    let snapshot = SegmentedIndex::open(dir).unwrap();
    let manifest = std::fs::read(dir.join("manifest.bin")).unwrap();
    let updated = InputDoc { id: "item".into(), title: "replacement".into(), body: "newtoken".into() };
    let failed = writer.upsert_documents_prepared(std::slice::from_ref(&updated), &[], |_, _| {
        std::fs::create_dir(dir.join("manifest.tmp"))?;
        Ok(())
    });
    assert!(failed.is_err());
    assert_eq!(std::fs::read(dir.join("manifest.bin")).unwrap(), manifest);
    assert_eq!(SegmentedIndex::open(dir).unwrap().search("oldtoken", 10).results.len(), 1);
    std::fs::remove_dir(dir.join("manifest.tmp")).unwrap();
    writer.upsert_documents(std::slice::from_ref(&updated)).unwrap();
    assert_eq!(snapshot.search("oldtoken", 10).results.len(), 1, "open readers keep the old snapshot");
    let current = SegmentedIndex::open(dir).unwrap();
    assert!(current.search("oldtoken", 10).results.is_empty());
    assert_eq!(current.search("newtoken", 10).results.len(), 1);
    drop(writer);
    drop(SegmentedWriter::open_or_create(dir, true, 2).unwrap());
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 1);
}

#[test]
fn recovery_discards_unpublished_upsert_without_losing_original() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    writer.add_documents(&generate_docs(2, 10, 1, "old")).unwrap();
    let docs = generate_docs(2, 10, 2, "old");
    assert!(writer.upsert_documents_prepared(&docs, &[], |_, _| {
        std::fs::create_dir(dir.join("manifest.tmp"))?; Ok(())
    }).is_err());
    drop(writer);
    std::fs::remove_dir(dir.join("manifest.tmp")).unwrap();
    let mut recovered = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 2);
    recovered.upsert_documents(&docs).unwrap();
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 2);
}

#[test]
fn delete_and_upsert_cover_duplicate_ids_in_and_across_segments() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    let copies: Vec<_> = (0..2).map(|_| InputDoc {
        id: "same".into(), title: "duplicate".into(), body: "oldtoken".into()
    }).collect();
    writer.add_documents(&copies).unwrap();
    writer.add_documents(&copies).unwrap();
    let (added, updated, unchanged) = writer.upsert_documents(&copies[..1]).unwrap();
    assert_eq!((added, updated, unchanged), (0, 1, 0));
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 1);
    writer.add_documents(&copies).unwrap();
    assert!(writer.delete_document("same").unwrap());
    assert!(!writer.delete_document("same").unwrap());
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 0);
}

#[test]
fn manual_merge_preserves_live_vectors_keys_and_graph() {
    use high_performance_search_engine::{codeindex, embeddings, hnsw};
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    let first = writer.add_documents(&generate_docs(2, 10, 1, "first")).unwrap();
    let second = writer.add_documents(&generate_docs(1, 10, 2, "second")).unwrap();
    embeddings::write_f16(&dir.join(&first), 2, &[vec![1., 0.], vec![0., 1.]]).unwrap();
    embeddings::write_f16(&dir.join(&second), 2, &[vec![-1., 0.]]).unwrap();
    codeindex::write_keys(&dir.join(&first), &[11, 12]).unwrap();
    codeindex::write_keys(&dir.join(&second), &[13]).unwrap();
    let store = embeddings::EmbeddingStore::open(&dir.join(&first)).unwrap();
    hnsw::HnswIndex::build(&store).unwrap().save(&dir.join(&first)).unwrap();
    writer.delete_document("first-0").unwrap();
    writer.merge_all().unwrap();
    let merged = SegmentedIndex::open(dir).unwrap();
    let dest = dir.join(&merged.segment_names()[0]);
    let vectors = embeddings::EmbeddingStore::open(&dest).unwrap();
    assert_eq!(vectors.num_docs(), 2);
    assert!(vectors.cosine(0, &[0., 1.]) > 0.99);
    assert!(vectors.cosine(1, &[-1., 0.]) > 0.99);
    assert_eq!(codeindex::read_keys(&dest).unwrap(), vec![12, 13]);
    assert!(vectors.hnsw().is_some());
}

#[test]
fn manual_merge_missing_live_vectors_preserves_segments() {
    use high_performance_search_engine::embeddings;
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    let first = writer.add_documents(&generate_docs(1, 10, 1, "first")).unwrap();
    writer.add_documents(&generate_docs(1, 10, 2, "second")).unwrap();
    embeddings::write_f16(&dir.join(&first), 2, &[vec![1., 0.]]).unwrap();
    let manifest = std::fs::read(dir.join("manifest.bin")).unwrap();
    assert!(writer.merge_all().is_err());
    assert_eq!(std::fs::read(dir.join("manifest.bin")).unwrap(), manifest);
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 2);
}

#[test]
fn failed_delete_can_be_followed_by_merge_without_stale_tombstones() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut writer = SegmentedWriter::open_or_create(dir, true, 2).unwrap();
    writer.add_documents(&generate_docs(2, 10, 1, "first")).unwrap();
    writer.add_documents(&generate_docs(1, 10, 2, "second")).unwrap();
    std::fs::create_dir(dir.join("manifest.tmp")).unwrap();
    assert!(writer.delete_document("first-0").is_err());
    std::fs::remove_dir(dir.join("manifest.tmp")).unwrap();
    writer.merge_all().unwrap();
    assert_eq!(SegmentedIndex::open(dir).unwrap().num_docs_live(), 3);
}
