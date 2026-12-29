# BM25F for code search

> **Historical.** This is why code search has four fields and these weights. Field averages,
> index format and score fusion described here have changed.
> Code search has since moved to [one score over words and meaning](one-vector.md).
> The scripts and worker below were last present at commit `d150121`.

**Code search uses the four-field Split variant.** Splitting path, parent, symbol and body recovered
three queries the original candidate union missed and lost one. The net gain
was two queries out of 603. Every new top-five hit from this variant came
from a query where the baseline already had a relevant file in its top 50.

## Results

Counts are queries with at least one labeled file at the indicated stage.
The union includes both candidate lists before fusion and file diversity.

| Scorer | Lexical @200 | Union | Hybrid @50 | Hybrid @5 | Hybrid @1 | MRR @50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous BM25 | 459 | 510 | 466 | 305 | 160 | 0.3747 |
| Title | 461 | 511 | 467 | 309 | 164 | 0.3787 |
| Split | 462 | 512 | 468 | 309 | 164 | 0.3783 |
| Symbol | 462 | 512 | 465 | 305 | 167 | 0.3819 |

Split gained seven top-five hits and lost three. The change was +0.66
percentage points, with a paired 95% interval of −0.35 to +1.94 points.
The four net gains came from OSS. The 85 queries marked holdout in the two
local suites fell from 56 to 55 hits. Symbol had the highest MRR, but its
change of +0.0072 had an interval of −0.0033 to +0.0190.

| Suite | Queries | Previous union | Split union | Previous @5 | Split @5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| OSS | 295 | 246 | 249 | 152 | 156 |
| Real replay | 59 | 55 | 55 | 46 | 46 |
| Usage commits | 249 | 209 | 208 | 107 | 107 |

## Audit

The original worker summed contributions in single precision. The engine
sums in double precision. We aligned the worker, reran the comparisons
with both pruned evaluators and checked each against exhaustive scoring.
The initial run exposed differences on 13 local queries where a qualified
parent was parsed incorrectly. After correcting that parser and rerunning
both local suites, both arms matched the independent scorer through rank
1,000 on all 603 rows. A separate top-200 request matched each prefix.
All four methods reproduced the original labeled ranks at every stage.

The size and source of the improvements matter.

* **Ranking.** Rich accounted for the entire net top-five change (64 to
  68 out of 115). Removing it left 241 hits in 488 queries for both arms.
  Resampling whole repositories gave a 95% interval of −0.65 to +1.93
  percentage points for the change in top-five hit rate. Across all rows,
  mean F1@5 went from 0.16930 to 0.17139 and graded nDCG@10 from 0.33883
  to 0.34204.
* **Retrieval.** FastAPI contributed three new union hits. All three
  were identifier queries. Usage commits lost one. Excluding all 129
  identifier queries changed the comparison to 408 versus 407 out of 474.
  Removing just the 14 identifier queries flagged for possible PR boilerplate
  preserved the two-query net gain.
* **Repeated inputs.** There are 600 unique combinations of repository,
  revision, query and scope. Repeated inputs have different reference sets.
  Keeping the first row per input gave 303 versus 307 top-five hits.
  The development and holdout repositories are disjoint.
* **Labels.** Replay grades are based on files subsequently read or edited.
  Commit labels are files changed in a later commit. Both are proxies.
  Of 1,897 labeled query/file pairs, 209 were unavailable after indexing
  and scope filtering. Two OSS rows and one replay row had no reachable
  label. Removing these rows left 305 versus 309 top-five hits out of 600.
  The main table keeps all rows and counts unavailable files as misses.
  All 25 scoped queries had at least one reachable file.

The PDF extractor skipped some files for all scorers. Removing all 16
queries with a PDF among their labels left the same net differences.
On those 587 queries, Split moved union coverage from 494 to 496 and
top-five hits from 298 to 302.

### Where the previous scorer misses

Of the 298 queries with no top-five hit, 161 had a labeled file at ranks
6–50, 44 had one in the union but outside the top 50, and 93 missed both
candidate lists. Across the three BM25F settings only three of those 93
were recovered by any setting.

Holding the semantic top 200 fixed and extending the previous lexical list
to 500 or 1,000 chunks raised union coverage from 510 to 542 or 561.
These counts follow directly from first relevant ranks. Only the 200/200
configuration went through fusion. The next test should measure how many of
those 32 or 51 extra matches survive into the top five and at what latency.

## Setup

We ran 603 labeled searches across 196 tasks and 193 distinct repository
snapshots. The suites
contain 295 OSS queries (129 issues, 129 identifier queries and 37 agent
queries), 59 real search replays and 249 commit queries. We counted a hit
when at least one labeled file appeared, including all queries in the
denominator. For replay and commit queries the reference files equal the
positive graded labels. Each query has equal weight.

The [offline worker](../src/query/bm25f_bench.rs) uses the current repository
walker, chunker and code tokenizer. It builds a full in-memory production
index and an independent exhaustive scorer over the original chunk fields.
Both count document frequency once per chunk across fields and use double
precision for summing term contributions. Each average includes empty fields.
Scope filters apply before selection and leave corpus statistics unchanged.

| Method | Fields | Weights | Length normalization b |
| --- | --- | --- | --- |
| Previous BM25 (`current` in traces) | Title and body folded together | 2, 1 | 0.75 on combined unweighted length |
| Title | Title, body | 2, 1 | 0.25, 0.75 |
| Split | Path, parent, symbol, body | 2, 2, 2, 1 | 0.25, 0.25, 0.25, 0.75 |
| Symbol | Path, parent, symbol, body | 1, 2, 4, 1 | 0.25, 0.25, 0.25, 0.75 |

For BM25F each term contributes the sum of its field frequencies multiplied by
their weights and divided by their field length factors. We saturate the sum
once with k1 = 1.2 and multiply by the shared IDF. The three settings were
chosen before scoring. We did no parameter fitting.

For each query, the top 200 lexical chunks and 200 exact FP16 CodeRankEmbed
neighbors form a union. The hybrid stage uses the production weighted fusion
(alpha 0.25), boosts, demotions and file diversity. It returns up to 50 hits
before LambdaMART. We used exact vector search to isolate lexical changes
from HNSW approximation. This baseline is specific to this run and differs
from earlier HNSW traces. We did not measure production latency.

## Index compatibility

The [scorer](../src/bm25f.rs) keeps folded term frequencies in the original
postings. New code indexes append optional metadata to the v4 section table.
The cost is 16 bytes per chunk, 4 bytes per title token and 80 bytes of
fixed metadata per segment, plus alignment. The title format is
`path[::parent]::name`. The first separator ends the path and the last
starts the name, so a qualified parent can contain `::`. Literal separators
in a path or unqualified symbol are ambiguous in this format.

Legacy segmented indexes reconstruct the fields in memory on open using the
manifest weight. Compaction persists them. Old single indexes keep their
previous scoring until rebuilt, since their headers lack the weight. Running
the repository indexer refreshes those indexes even if the tree is unchanged.
Non-code indexes retain their original format and scoring.

Segmented queries use field averages over live chunks across all segments.
Document frequencies still include tombstones until compaction. Both
Block-Max WAND and MaxScore bound normalized frequency by four times the
maximum folded frequency, since the smallest length factor is 0.25.

## Reproduction

Use a local CodeRankEmbed model, cached tree-sitter grammars and Cargo
dependencies, and Python 3.12. OSS needs the archives under
`target/horizon-rerank/snapshots`. Replay and commit evaluation need local
Git repositories and the private manifests under
`target/stage1-bench/{real-replay,usage-commits}/queries.jsonl`.
Existing embedding caches are read only. The driver builds a release test
binary and creates a new results file. Use a fresh output path for each run.

```sh
cargo test --offline --features semantic --lib bm25f
python3 scripts/bench_bm25f.py --run --output target/bm25f/full.jsonl
python3 scripts/bench_bm25f.py --output target/bm25f/full.jsonl
python3 scripts/audit_bm25f.py target/bm25f/full.jsonl
python3 scripts/bench_bm25f.py --run --suites oss-issues --output target/bm25f/oss.jsonl
```

The report uses L for lexical chunk cutoffs and H for hybrid cutoffs.
MRR is reciprocal rank of the first labeled file through hybrid rank 50,
averaged over all queries with zero for a miss. R200 and R50 are the mean
fractions of labeled files retrieved in the lexical top 200 and hybrid top 50,
respectively. Paired intervals resample tasks 2,000 times with seed 42.
Queries from the same task stay together. Different snapshots from one
repository can still be correlated.
