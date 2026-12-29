# One vector for words and meaning

Code search used to run two systems, BM25F and CodeRankEmbed, and merge their
ranked lists. It now treats every chunk as one vector and computes one score.
This page records how that works, everything that was tried, and how to try more.

## Method

**Translate.** At index time [`bm25f.rs`](../src/bm25f.rs) turns a chunk into a
sparse vector with one coordinate per term:

```
x          = sum over fields of  weight * tf / (1 - b + b * len / AVG)
coordinate = x / (1.2 + x)                      in (0, 1), stored as 1..255
```

| Field | Weight | b | AVG (tokens) |
| --- | ---: | ---: | ---: |
| Path | 2 | 0.25 | 8 |
| Parent | 2 | 0.25 | 1.5 |
| Symbol | 2 | 0.25 | 3 |
| Body | 1 | 0.75 | 95 |

The coordinate sits in the inverted index where the term frequency was. A query
is the vector of its terms' idf, so the inner product is the BM25F score up to
the constant 1.2 + 1, which the engine multiplies back in. This is BM25F split
into a part that depends on the chunk and a part that depends on the query. No field data is needed after indexing.

**Score.** [`hybrid.rs`](../src/hybrid.rs) computes

```
score = (1 - alpha) * cosine + alpha * bm25f / best_bm25f         alpha = 0.15
```

`best_bm25f` is the best lexical score of this query among live, in-scope
chunks. There are no candidate lists to merge: every chunk gets this score,
except in segments with an HNSW graph (8,192 vectors and up), which score the
graph's neighbors plus the best lexical matches. With `--ivf` it scores only the
chunks that could still reach the results, which gives the same results as
scoring all of them. The best 400 chunks go on to
boosts and file diversity.

## Is it identical to the original BM25F?

Close, not bit for bit. In an audit with 30 queries on this repository, the old
and new lexical search had the same first result for 28 and shared 92% of the
top 10. Length normalization causes most of the difference, rounding little.

| Source of difference | Status |
| --- | --- |
| Term weighting | Same formula and idf. Each coordinate is rounded to the nearest of 255 levels, and never to 0 |
| Precision, ties | Rounding can tie chunks that differed slightly. Ties break by segment, then position |
| Length normalization | Fixed average lengths instead of the live corpus averages. A coordinate then depends on its chunk alone, so an edit or merge never rewrites others. In a repository with unusually long chunks the scores move the most |
| Summation | Unchanged: 64-bit, in hybrid and in lexical search |
| Block-Max WAND, MaxScore | Lossless. Tests compare pruned search with the full inner product |
| Candidate selection | Different on purpose: the best 400 by joint score instead of the union of two top-200 lists |

`sparselive` in the lab is BM25F with live averages and no rounding, so
`sparselive-max` against `sparse8-max` isolates the first three rows.

To investigate later: per-query rank differences between the two, two-byte
coordinates, and averages measured per repository at the first build.

## Measurements

MRR of the first labeled file with the base CodeRankEmbed model. **Dev** is 308
queries (59 search replays, 249 commits) and was used to choose. **OSS** is 295
queries on 129 open source tasks and was used to confirm. Differences are
against `prod`, the previous fusion, with 95% intervals from resampling tasks.
`/a` is alpha. All variants, including `lex` and `sem`, go through the usual
boosts and file diversity.

| Variant | Dev | OSS | OSS difference |
| --- | ---: | ---: | --- |
| `prod/0.25` previous fusion of two top-200 lists, min-max | .3549 | .4028 | |
| **`sparse8-max/0.25` chosen** | .3623 | .4110 | +.0082 [-.007, +.022] |
| `sparse-max/0.25` same without rounding | .3624 | .4111 | +.0083 [-.007, +.022] |
| `sparselive-max/0.25` live averages, no rounding | .3625 | .4090 | +.0062 [-.008, +.020] |
| `sparse-l1/0.4` divide by the sum of idf instead of the best score | .3606 | .3967 | -.0061 [-.039, +.025] |
| `lex` BM25F alone | .3407 | .4052 | +.0024 [-.025, +.033] |
| `sem` cosine alone | .2850 | .3049 | -.0979 [-.140, -.054] |

No difference from the previous fusion could be measured, in either direction,
with this model. The gain is simplicity.

### Rejected: BM25F inside the CodeRankEmbed space

The tempting version folds the terms into the encoder's own 768 dimensions, so
one dense vector carries both. Each term gets a pseudo-random direction and a
chunk adds up the directions of its terms.

| Variant | Dev | Verdict |
| --- | ---: | --- |
| `concat2048` terms hashed into 2048 extra dimensions | .3551 | Level, but 2,048 more numbers per chunk |
| `concat768` 768 extra dimensions | .3475 | Lower, within noise |
| `same` added to the 768 existing dimensions | .3450 | On OSS .3548, -.0480 [-.084, -.006] |
| `quiet128` same, but only in the 640 directions the vectors use least (PCA) | .3455 | Lower, within noise; most other settings clearly worse |
| `split256` keep 256 PCA dimensions for meaning, rest for words | .3323 | Worse |
| `concat256` 256 extra dimensions | .3296 | Worse |
| `pca512`, `pca256`, `pca128` meaning alone, on that many PCA dimensions | .2903, .2873, .2667 | For reference: `sem` is .2850 |

The likely reason: a repository has tens of thousands of terms, so in 768
dimensions their directions overlap, and the overlap adds noise to every score.
The sparse index is the same idea with one dimension per term, so nothing
overlaps. There was also little time to win: see the lexical latency below.

One lead for later: the sparse index with meaning cut to 384 PCA dimensions
(`sparse+pca384-max/0.25`) scores .3638, level with the full 768. That would
halve the dense vectors and most of the scan time. It has not been confirmed on OSS.

### With the fine-tuned model

Update 2026-12-27: a further trained model ships with alpha .15, see
[embedding-model.md](embedding-model.md). The measurements on this page are from before.

A better encoder should get more weight. OSS, with the fine-tuned model `a500`:

| Variant | MRR | Difference |
| --- | ---: | --- |
| `prod/0.25` | .4980 | |
| `sparse8-max/0.25` | .5223 | +.0243 [+.011, +.039] |
| `sparse8-max/0.15` | .5456 | +.0476 [+.025, +.072] |
| `sem` | .5702 | +.0722 [+.032, +.109] |

Alpha here was read off the test queries. Choose it again on dev if that model
ships.

### In the engine: 400 chunks, not 200

The first version kept the best 200 chunks. The old fusion kept up to 400, the
union of two lists, so the last places of a 50-file result and the input of
LambdaMART got thinner. Same queries through the engine code, OSS:

| Kept chunks | Files of 50 | Hybrid MRR | Recall@50 | LambdaMART MRR | LambdaMART recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous fusion | 48.8 | .4028 | .6968 | .4696 | .5732 |
| 200 | 43.9 | .4099 | .6655 (significantly worse) | .4785 | .5537 |
| **400** | 48.7 | .4110 | .7124 | .4762 | .5691 |

Dev agrees: recall@50 is .5444, .5520 and .5568 for the three rows. LambdaMART was an
opt-in reranker, [since removed](lambdamart.md).

### End to end

`scripts/bench_stage1.py`, previous engine against this one, same 295 queries:

| Mode | MRR | Recall@10 |
| --- | --- | --- |
| Hybrid | .3989 to .4026, +.0037 [-.010, +.017] | .5337 to .5398, +.0061 [-.012, +.024] |
| LambdaMART | .4665 to .4662, -.0003 [-.012, +.012] | .5906 to .5920, +.0014 [-.021, +.024] |

LambdaMART was trained on these queries. On repositories it had not seen it did better
with this engine than with the previous one ([results](lambdamart.md)).

Retrieval time on an Apple M3 without query encoding, 176 queries, repositories of 3,000 to
3,500 chunks:

| | Previous median, p95 | Now median, p95 |
| --- | --- | --- |
| Lexical part | 0.03, 0.26 ms | 0.01, 0.08 ms |
| Hybrid | 0.56, 0.86 ms | 0.61, 0.74 ms |
| LambdaMART | 0.78, 1.27 ms | 0.89, 1.22 ms |

Scoring vectors dominates. The median is slightly slower because 400 chunks are
kept; the slowest queries are faster.

## Changing it

| Knob | Where | After a change |
| --- | --- | --- |
| alpha | `--alpha`, defaults in `src/query.rs` | Nothing to rebuild |
| Scale (`best_bm25f`) | `hybrid::search` | Nothing to rebuild |
| Field weights | `translate`, `title_weight` | Raise `VERSION_IMPACTS` in `src/storage.rs` |
| b, AVG, saturation, levels | constants in `src/bm25f.rs` | Raise `VERSION_IMPACTS` |

An index with another version is rebuilt by the next `index-repo`, the watcher
or the MCP server. Embeddings come from the cache, so nothing is re-encoded
unless the cache is missing or belongs to another model. The old index stays in
place until the new one is complete.

Ideas not tried: learned term weights (SPLADE-style) in the same slots, idf
folded into the coordinates, and alpha chosen per query.

## Rerunning the lab

The [lab](../src/query/bm25f_bench/joint.rs) scores each chunk with every
variant. Add one by inserting another `rank(...)` there. It needs a local
CodeRankEmbed model, Python 3.12, the OSS archives in
`target/horizon-rerank/snapshots` and, for dev, the private manifests in
`target/stage1-bench/{real-replay,usage-commits}`.

```sh
# choose on dev, then confirm that one choice on OSS
python3 scripts/bench_one_vector.py target/one-vector/dev.jsonl --run
python3 scripts/bench_one_vector.py target/one-vector/oss.jsonl --run \
  --suites oss-issues --variants sparse8-max/0.25
# compare chosen variants from a saved run
python3 scripts/bench_one_vector.py target/one-vector/dev.jsonl \
  --base prod/0.25 --variants sparse8-max/0.25 sparselive-max/0.25
# another encoder, with its own embedding cache
HIPS_ENCODER=ggml HIPS_MODEL_PATH=model.gguf python3 scripts/bench_one_vector.py out.jsonl --run --cache dir
```

Without `HIPS_ENCODER=ggml`, CoreML may encode queries with the base model whatever
`HIPS_MODEL_PATH` says.

The PCA variants run instead of the others when `JOINT_BASIS` names a basis
file. `JOINT_COV=file` writes one from the embeddings of a normal run.

Without `--variants` the report shows the best setting of each family, chosen on
the queries it reports. Do that on dev only.

Check the shipped engine, rather than the lab, with `scripts/bench_stage1.py`.
