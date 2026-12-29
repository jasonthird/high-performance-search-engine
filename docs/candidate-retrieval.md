# File retrieval and adaptive search depth

> **Historical.** These experiments sized the separate lexical candidate list, which no
> longer exists: every lexical match is scored.
> Code search has since moved to [one score over words and meaning](one-vector.md).
> The scripts and worker below were last present at commit `d150121`.

**Keep the 200-chunk BM25F default for now.** Searching deeper improved
candidate coverage, but no experiment beat the baseline on top-five hits.
All 603 labeled searches across 196 tasks reproduced the previous audit's
lexical, union and final hybrid reference ranks.

## What happens at 200,000?

The largest labeled snapshot had 37,495 chunks. A cap of 200,000 exhausted
the lexical matches for all 603 queries. The median result count was 1,943
and the maximum was 23,871. All labeled ranks at the five smaller depths
matched the earlier sweep.

| Lexical cap | Covered queries | Covered query-file pairs | Top 50 | Top 5 | Top 1 | MRR | Retrieval p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 512 | 1,169 | 468 | 309 | 164 | 0.3783 | 5.10 |
| 2,500 | 583 | 1,513 | 474 | 308 | 171 | 0.3849 | 10.58 |
| 10,000 | 584 | 1,588 | 475 | 306 | 171 | 0.3847 | 20.54 |
| 200,000 | 584 | 1,588 | 475 | 307 | 171 | 0.3846 | 27.21 |

Coverage counts matches in the union of BM25F hits and 200 semantic hits.
There were 1,897 labeled query-file pairs. Going beyond 10,000 added
388,019 chunk hits across 79 OSS queries and **zero additional labeled
files**. One query moved from rank 7 to 5, restoring its rank at the
200 default. The other 602 queries kept their top-five hit status.

For those 79 searches, the median hit count rose from 10,000 to 15,345.
Median BM25F time stayed near 2.4 ms, while vector search and fusion rose
from 6.78 to 9.27 ms and postprocessing from 8.79 to 13.23 ms.
Median retrieval time rose from 18.61 to 25.14 ms. The 19 remaining
uncovered queries need a different source of candidates or a review
of the labels and indexed content.

### Full 200,000-hit stress test

Both synthetic queries filled the requested cap on 220,000 chunks.
Warm medians in milliseconds exclude query encoding and LambdaMART.
The stage medians are independent. These two examples measure processing
cost on a synthetic corpus and give no evidence about relevance.

| Query | Hits | BM25F | Vector search and fusion | Postprocessing | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| One term | 10,000 | 7.50 | 27.20 | 5.77 | 40.40 |
| One term | 200,000 | 15.17 | 131.94 | 115.67 | 263.27 |
| Six terms | 10,000 | 9.08 | 37.42 | 8.06 | 55.34 |
| Six terms | 200,000 | 23.69 | 164.71 | 143.46 | 330.53 |

## Earlier fixed depths through 10,000

The follow-up run used the same 603 queries, held the semantic pool at
200, and omitted the file index. The worker checked that every deeper
lexical list started with the exact IDs and scores of the previous list.
All baseline labeled ranks matched the BM25F audit. Counts refer to queries
with at least one labeled file. Timings are warm medians in milliseconds.

| Lexical cap | Queries reaching cap | Union | Top 50 | Top 5 | Top 1 | MRR | BM25F ms | Total ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 502 | 512 | 468 | 309 | 164 | 0.3783 | 0.169 | 1.968 |
| 1,000 | 380 | 562 | 471 | 306 | 169 | 0.3828 | 0.241 | 2.734 |
| 2,500 | 237 | 583 | 474 | 308 | 171 | 0.3849 | 0.252 | 3.972 |
| 5,000 | 141 | 584 | 474 | 308 | 171 | 0.3848 | 0.256 | 3.901 |
| 10,000 | 79 | 584 | 475 | 306 | 171 | 0.3847 | 0.252 | 4.004 |

At 10,000 the median query returned only 1,943 matching chunks. For the
79 queries that actually returned 10,000, median BM25F time rose from
0.99 ms at 200 to 2.41 ms at 10,000. Vector search and fusion took 5.84 ms
at 10,000 and postprocessing took 7.31 ms. Median total retrieval time
rose from 3.63 to 15.97 ms on that subset. Stage medians are independent
and need not sum to the total median. System load varied substantially.
Compare depths within this run and treat absolute times as indicative.

Compared with 200, the largest pool recovered 72 additional queries.
The first relevant chunk ranked 755th at the median after fusion for those
queries. Seven reached the final 50 and none reached the top five. Of the
22 recovered beyond 1,000, none reached the final 50. Across all queries,
10,000 gained four top-five hits and lost seven. All five depths had the
same 55 top-five successes on the 85 holdout queries.

For further ranking experiments, 2,500 captured 71 of the 72 extra queries
and had the highest MRR in this sweep. The gain over 200 was 0.00659
(paired repository bootstrap 95% interval +0.00265 to +0.01098). It gained
six top-five hits and lost seven. These results precede LambdaMART.

## File and adaptive results

Counts are searches with at least one labeled file at that stage.
Times are in milliseconds. MRR uses the first relevant file through rank 50.

| Strategy | Union | Top 50 | Top 5 | Top 1 | MRR | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 512 | 468 | 309 | 164 | 0.3783 | 1.209 | 7.396 |
| deep500 | 540 | 471 | 302 | 169 | 0.3829 | 1.571 | 8.072 |
| deep1000 | 562 | 471 | 306 | 169 | 0.3828 | 2.144 | 9.560 |
| adaptive | 542 | 471 | 304 | 169 | 0.3832 | 1.681 | 10.763 |
| file | 516 | 469 | 298 | 162 | 0.3726 | 1.357 | 8.281 |
| file500 | 541 | 470 | 298 | 161 | 0.3729 | 1.660 | 9.296 |
| both | 542 | 472 | 298 | 161 | 0.3732 | 1.747 | 11.530 |

* **Depth.** Moving from 200 to 1,000 raised union coverage from 84.9%
  to 93.2%. The 95% repository bootstrap interval for the change was
  +1.50 to +11.72 percentage points. Among the 50 newly covered queries,
  the median first relevant chunk ranked 549th after fusion. Five made the
  final 50 and none made the top five. Across all rows the top 50 gained
  14 and lost 11. The top five gained three and lost six.
* **Adaptive selection.** Of 603 queries, 244 stayed at 200, 254 went
  to 500 and 105 went to 1,000. MRR rose by 0.0049, with a 95% interval
  of −0.0020 to +0.0125. The second pass made p95 slower than a single
  search at 1,000. Each strategy had 55 top-five hits on the 85 holdout
  rows, with no gains or losses at that cutoff.
* **Files.** At a budget of 200, file retrieval added six union hits
  and lost two. It gained seven top-five hits and lost 18. The estimated
  top-five difference was −1.82 percentage points with a 95% interval of
  −3.62 to −0.65. The auxiliary files added 811,329,408 bytes to
  1,507,460,563 bytes of lexical indexes across tasks (+53.8%).

LambdaMART has since been [removed](lambdamart.md). For another reranker, the
next experiment should test how to choose the 50 files sent to it. A useful control would preserve the strongest hybrid hits
and allocate a fixed number of slots to a second ranking of the same
union. Track which newly covered queries reach the top five alongside
the previously successful queries displaced by that change.

## Experiment design

The [offline worker](../src/query/bm25f_bench/candidates.rs) runs seven
strategies on the same queries and snapshots as the [BM25F audit](bm25f.md).
No experimental strategy changes the production default. Each strategy uses
the current four-field BM25F scorer, the same 200 exact FP16 semantic hits
and the standard weighted fusion, boosts, demotions and file diversity.
The reported top five are the first five hybrid results before LambdaMART.
The candidate union is the set of chunks from either retrieval method before
fusion. A query counts as covered when a chunk from any labeled file appears.

| Strategy | Lexical budget | File winners |
| --- | ---: | ---: |
| base | 200 | 0 |
| deep500 | 500 | 0 |
| deep1000 | 1,000 | 0 |
| adaptive | 200, 500 or 1,000 | 0 |
| file | 200 | up to 50 |
| file500 | 500 | up to 50 |
| both | 200, 500 or 1,000 | up to 50 |

**Adaptive depth.** Search for 200 chunks. If fewer match, stop. Otherwise
divide the last score by the first. Below 0.20 keep 200. From 0.20 up to
0.45 search again for 500. At 0.45 or above search again for 1,000.
The threshold choices were fixed before the run. Timings include both passes.

**File retrieval.** The prototype builds a separate BM25F index with one
document per path. The fields contain the path, unique parents, declaration
names and the concatenated indexed bodies. Overlapping line ranges count
once. Content skipped by the original chunker stays out. Path filters apply
to both indexes before retrieval.

Each of the top 50 files contributes its highest-ranked lexical chunk from
the current pool. If missing, its highest-cosine chunk wins. For each winner,
combine 75% of the chunk score and 25% of the file score after dividing each
list by its best score. Missing chunk scores contribute zero. Reserve those
winners, then fill the remaining budget with the best unused lexical chunks
at 75% of their normalized score. Sort again before hybrid fusion. This
tests one specific scoring and selection rule. It also lets us compare
different depths without increasing the lexical cap just for file retrieval.

**Timing and size.** Lexical indexes use the production mmap format and
pruned evaluators. We warmed each strategy once, rotated execution order,
then took the median of three timings per query. Times include lexical
retrieval, exact vector search, fusion, metadata reads and postprocessing.
They exclude embedding, index construction, resolving scopes, label checks
and I/O to the client. Local load varies. These measurements characterize
the offline worker, which uses a single segment and exact vector search.
Live HNSW and MCP latency may differ.

Size sums actual lexical files per task, including metadata, document
stores, postings and ID/hash sidecars. The shared embedding store is excluded.
File-to-chunk ranges use an additional in-memory pair of offsets per file.

## Reproduce

Use the inputs and environment described in [the BM25F audit](bm25f.md).
Use a fresh output file. Omit the optional baseline argument when the
earlier trace is unavailable. To run just one suite add, for example,
`--suites oss-issues` to both driver commands.

```sh
cargo test --offline --features semantic --lib bm25f
python3 scripts/bench_candidates.py --run --output target/candidates/full.jsonl
python3 scripts/bench_candidates.py --output target/candidates/full.jsonl \
  --baseline target/bm25f/verified.jsonl
python3 scripts/bench_candidates.py --run --depths-only \
  --output target/candidates/depth-sweep.jsonl --baseline target/bm25f/verified.jsonl
RAYON_NUM_THREADS=4 cargo test --offline --release --features semantic --lib \
  stress_200k -- --ignored --nocapture
```

The fixed-depth sweep now goes through 200,000. The driver also reads older
traces ending at 10,000. The separate stress test builds a temporary index
of 220,000 synthetic chunks across 22,000 files. Each chunk contains
`request` and a varying number of other terms. Both the single-term query
and the six-term query must fill every cap and preserve the shallower
results as exact prefixes. Deterministic 768-dimensional vectors exercise
the FP16 search and fusion path. Use this test for timing only.

The [driver](../scripts/bench_candidates.py) checks query and task alignment,
candidate budgets, reference ranks, nesting of fixed-depth pools, and
agreement of adaptive and fixed results at the same depth. The optional
baseline check verifies all labeled ranks through 1,000 lexical hits,
the original union and the original hybrid top 50. Bootstrap intervals
resample repositories together over 2,000 paired draws. We report all
strategies and treat differences as exploratory.
