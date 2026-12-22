# LambdaMART reranking

Use `hips search --root . --mode lambdamart --query "parse query filters"`
or set `"mode": "lambdamart"` on MCP `search_code`. A semantic build and
an index with embeddings are required. Hybrid remains the default.

## What the model ranks

The bundled model reorders the first 50 distinct files selected by hybrid
search. Each file contributes its best chunk after the usual boosts and
demotions. The model always sees the same pool for requests from 1 to 50.
When fewer distinct files are available, remaining slots use the original
hybrid duplicate chunks in their original order. Path filters apply before
both retrieval methods. The model expects weighted fusion with alpha 0.25,
200 candidates per method and `max_per_file=1`.

For queries with up to 10 distinct tokens after cleanup, the model can
reorder all candidates. For queries with 11 or more tokens, only tests,
documentation and examples that the user did not request can lose points.
The existing role features account for query intent and the proportion of
code files in the candidate pool. Other candidates retain their exact hybrid
scores. This limits the effect of matching many chunks in a large file.

The generated [model](../src/ltr_model.rs) contains numeric split thresholds,
leaf values, pool and prior settings, and synthetic test predictions.
[The scorer](../src/ltr.rs) sums LightGBM leaves in tree order using `f64`.
For short queries it adds that sum to the scaled hybrid score used during
training. For longer queries it skips tree traversal for unaffected candidates
and divides any negative adjustment by the training scale before applying it.
Results sort by score, then by chunk ID, before conversion to `f32`.

## Reproduce training

Use Python 3.12 with LightGBM 4.7.0, NumPy 2.5.4 and SciPy 1.18.1.
The full benchmark needs local OSS snapshot archives, real replay and
commit-query manifests and repositories, and the two BEIR datasets.
The private query manifests and benchmark outputs live outside version
control. Search and the Rust tests do not need them.

To regenerate traces in a new directory, place the replay and commit
manifests at `$d/real-replay/queries.jsonl` and `$d/usage-commits/queries.jsonl`.
The input files point to local Git snapshots. Use a fresh output directory
to keep previous runs.

```sh
d=target/ltr-fresh
cargo build --release --features semantic --example stage1_bench
export HIPS_BENCH_LTR_TRACE=1
python3 scripts/bench_stage1.py run --no-clean-slices --out-dir "$d/oss-issues-ltr"
for suite in real-replay usage-commits; do
  python3 scripts/bench_real_replay.py run --data-dir "$d/$suite" --out-dir "$d/$suite-ltr"
done
for dataset in scifact nfcorpus; do
  python3 scripts/bench_beir.py --dataset "$dataset" --split test --out-dir "$d/beir-ltr"
done
```

The trainer uses OSS issues and the development split of usage commits.
All training queries receive equal weight. Each code evaluation excludes
the evaluated repository from training. Real replay, the usage-commit
holdout and both BEIR test suites are excluded from model fitting.

The script compares the new policy to hybrid and to the previous policy
refitted on the same folds. The previous policy upweighted usage commits
and long queries, then bypassed the model for 20 or more distinct tokens.

```sh
python3 scripts/train_lambdamart_rust_trace.py --data-dir "$d" \
  --pool ltr_prod50 --export-rust src/ltr_model.rs
cargo test --features semantic --lib ltr::
```

The bundled model uses the complete v2 fixed-pool traces under
`target/stage1-bench`. Set `d=target/stage1-bench` to reproduce it from those
artifacts. Version 3 changed the optional RRF expansion to select each extra
file's best RRF chunk. Only the fixed pool supports v2. The trainer rejects
mixed versions. Use `--pool ltr_union` with a complete v3 run to experiment
with up to 30 additional candidates. Rebuild the binary after exporting.

## Evaluation of the bundled configuration

On the complete saved v2 traces, the three code suites have equal weight
in the following averages. All three configurations rank the same pool.

| Metric | Hybrid | Previous LambdaMART | Current LambdaMART |
| --- | ---: | ---: | ---: |
| MRR | 0.4243 | 0.4271 | 0.4425 |
| F1@5 | 0.1969 | 0.1979 | 0.2036 |
| nDCG@10 | 0.3640 | 0.3725 | 0.3831 |
| Coverage@20 | 0.7356 | 0.7446 | 0.7399 |
| Coverage@50 | 0.7996 | 0.7996 | 0.7996 |

| Suite | Queries | Hybrid nDCG@10 | Previous nDCG@10 | Current nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| OSS issues, all query types | 295 | 0.4027 | 0.4120 | 0.4298 |
| Real replay | 59 | 0.4469 | 0.4576 | 0.4711 |
| Usage commits | 249 | 0.2422 | 0.2478 | 0.2484 |
| SciFact | 300 | 0.6943 | 0.6964 | 0.6937 |
| NFCorpus | 323 | 0.3229 | 0.3236 | 0.3231 |

The largest raw issue losses in development came from queries with 11–19
terms. On the 129 raw issues, F1@5 improved from 0.1541 to 0.1731
(hybrid 0.1692). The OSS and development results informed model selection.

On the 39-query real replay holdout, nDCG@10 rose from 0.3944 to 0.4117
(paired 95% bootstrap interval for the change +0.0007 to +0.0323).
On the 46-query usage-commit holdout it fell from 0.3765 to 0.3658
(interval −0.0277 to +0.0023). These holdouts contain only 8 and 14 task
clusters, respectively, and were also evaluated in the previous iteration.
Treat the results as estimates. Hybrid remains the default.

A separate check on the available v3 snapshots used the same v2 training
folds. OSS nDCG@10 rose from 0.5023 to 0.5234 on 151 queries, while
usage-commit nDCG@10 fell from 0.2725 to 0.2694 on 111 queries.
These partial runs cover the snapshots that finished during regeneration.

## BM25F reranking experiment

The [paired benchmark](../scripts/bench_ltr_pools.py) varies three choices
while holding retrieval at 200 BM25F chunks and 200 exact FP16 neighbors.

* **Pool size.** Rank the first 50 distinct files or every distinct file
  in the union. Both use the same winning chunk per file. Rust recomputes
  the 36 features separately for each pool. The output stays capped at 50.
* **Scoring.** The residual model starts from the scaled hybrid score.
  The direct model learns scores from scratch, with lexical, semantic and
  hybrid scores available as features. It has no fixed hybrid contribution.
* **Long queries.** Either allow full reranking at every length or keep
  the existing restrictions above ten distinct tokens. For the guarded
  direct variant, long queries use the guarded residual model for the same
  pool because direct scores cannot be interpreted as penalties.

The trainer fits both scorers separately for each pool and evaluation fold.
It uses OSS and development commit queries, excluding the evaluated
repository across suites. All 603 queries have equal weight, following
the [BM25F audit](bm25f.md). This differs from the suite averages above.
The benchmark checks the two pools against ordinary hybrid results and
checks all reference ranks and union membership against the audit.
The bundled model has seen some evaluation repositories during training.
Use the repository-disjoint fixed-pool refit for paired comparisons.

### Results on 603 queries

The table gives means across training seeds 42, 43 and 44. Hit counts
are queries where a labeled file appeared at least once. Hybrid has no
training step. The bundled Rust scorer is included for reference only.

| File pool | Scoring | Long queries | Hits at 50 | Hits at 5 | MRR | F1@5 | nDCG@10 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 50 | Hybrid | Standard | 468 | 309 | 0.3783 | 0.1714 | 0.3420 |
| 50 | Bundled | Guarded | 468 | 341 | 0.4207 | 0.1912 | 0.3795 |
| 50 | Residual refit | Guarded | 468 | 325.7 | 0.4006 | 0.1815 | 0.3629 |
| 50 | Residual | Full | 468 | 324.3 | 0.4054 | 0.1794 | 0.3632 |
| 50 | Direct | Guarded | 468 | 317.0 | 0.3968 | 0.1762 | 0.3591 |
| 50 | Direct | Full | 468 | 316.7 | 0.3992 | 0.1736 | 0.3555 |
| All | Residual | Guarded | 477 | 326.3 | 0.4031 | 0.1841 | 0.3642 |
| All | Residual | Full | 475.3 | 326.3 | 0.4047 | 0.1829 | 0.3626 |
| All | Direct | Guarded | 476.3 | 314.7 | 0.4021 | 0.1773 | 0.3634 |
| All | Direct | Full | 473 | 312.0 | 0.3987 | 0.1743 | 0.3577 |

The union covered 512 queries, with a median of 103 distinct files
(range 1–317). Median Rust feature extraction took 0.97 ms for 50 files
and 1.41 ms for the full union. These timings exclude model inference.

Widening the guarded residual model recovered 13–14 of the 44 missed
queries at rank 50 and displaced 4–5, a net gain of 9 for every seed.
None of the recovered queries reached the top five. Top-five gains across
all queries varied from −2 to +3. For seed 42 the paired 95% repository
bootstrap interval for the nDCG@10 change was −0.0037 to +0.0048.

On the 85 previously used holdout queries, the guarded residual refit
had 59 top-five hits at depth 50 and 57–60 with the full pool. Direct
scoring with the full pool and long-query guards averaged 0.3960 nDCG@10
versus 0.3872 for the refit, but lost 11 top-five hits overall per seed.
Enabling all three changes lost 13–14 top-five hits overall and two on
the holdout. Keep the current policy for now. Training seeds measure
model variability on the same queries and provide no new holdout data.

### Reproduce the pool experiment

Use the environment and local data from the BM25F audit plus the Python
packages listed under training. Supply a fresh trace path for generation.
Omit `--run` to retrain from the saved trace. The trace contains local
file identifiers and belongs under `target/`.

```sh
python3 scripts/bench_ltr_pools.py --run --trace target/ltr-bm25f/pools.jsonl \
  --baseline target/bm25f/verified.jsonl
python3 scripts/bench_ltr_pools.py --seed 43
python3 scripts/bench_ltr_pools.py --seed 44
```

## Measure latency

Use the same read-only index and a file with one query per line. The profile
reports the first and repeated passes separately. Compare `total_ms` and
`score_ms` and check the encoder backend and cache status in the JSON.

```sh
cargo build --release --features semantic --example query_profile
target/release/examples/query_profile "$index" "$queries" target/hybrid.json
target/release/examples/query_profile "$index" "$queries" target/ltr.json --lambdamart
```
