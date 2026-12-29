# LambdaMART reranking (removed)

hips had an opt-in learned reranker, `--mode lambdamart`. It was removed on
2026-12-26 to keep the engine simple. It was never the default. This page keeps
how it worked and how it scored, in case a learned reranker is worth trying again.

**In short:** on repositories it had not seen, it raised MRR from .3802 to .4038 and
recall@10 from .4455 to .4672 over hybrid search, for about 0.3 ms per query. Most
of the gain was on identifier queries. Retraining it, or giving it more files, did
not improve it further.

## What it did

It reordered the first 50 distinct files of a hybrid search, one chunk per file.
A LightGBM LambdaMART model (70 trees of depth 3, monotone constraints, exported to
Rust) added a correction to the hybrid score. It used 36 features: hybrid, BM25F and
cosine scores with their pool statistics, the rank under BM25F and cosine alone,
reciprocal rank fusion, chunks per file, how many query terms the body, title and
path contain, query length, and whether a file is an unrequested test, document or
example. Above 10 distinct query terms it could only demote such files.

It was trained on open source issues and the development split of the commit queries (203 of 249).

## Held-out results, current engine

The fairest numbers, from 2026-12-26. Each model is trained without the repository
family it is tested on, five seeds each. 603 queries: 295 open source issue
queries, 249 commits, 59 search replays. "Previous" is the engine that merged two
ranked lists, "now" is [one score](one-vector.md).

| Model trained on | Engine | MRR | Recall@10 | First result right | Recall@10, identifier queries |
| --- | --- | ---: | ---: | ---: | ---: |
| none (hybrid) | now | .3802 | .4455 | .2753 | .4832 |
| previous scores | previous | .3964 | .4597 | .2896 | .4953 |
| **previous scores (like the shipped model)** | now | .4038 | .4672 | .2988 | .5188 |
| new scores | now | .4034 | .4684 | .2968 | .5310 |
| new scores, 30 more files by reciprocal rank | now | .4026 | .4681 | .2952 | .5168 |

- Against hybrid: MRR +.024 [.012, .036], recall@10 +.022 [.007, .038] (95%
  intervals from resampling tasks).
- By suite, MRR of hybrid and of the shipped recipe: open source .4026 to .4470,
  commits .3041 to .3103, replays .5897 to .5822. Only the first is a clear change.
- Retraining on the new scores changed MRR by -.0004 [-.005, .004].

Retrieval time on an Apple M3 without query encoding, median and p95: hybrid 0.61 and
0.74 ms, LambdaMART 0.89 and 1.22 ms.

**Compare on held-out repositories.** The shipped model was fitted to the open source
queries. Testing it on them made the previous engine look better on identifier
queries (recall@10 .5627 against .5478). The held-out test shows the opposite.

## Earlier results, previous engine

Kept for reference. These use an older engine and older traces, so compare numbers
only within a table.

Equal weight per code suite. "Previous" is an earlier policy that skipped the model
for long queries:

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

On 39 held-out replays nDCG@10 rose from .3944 to .4117 [+.0007, +.0323]. On 46
held-out commit queries it fell from .3765 to .3658 [-.0277, +.0023].

### Pool size and scoring

Means of three seeds on 603 queries. "All" ranks every file found, not only the first
50. "Residual" corrects the hybrid score, "direct" replaces it. "Guarded" limits
long queries to demotions. Hits are queries with a labeled file in the first 50 or 5.
The bundled model had seen some of these repositories.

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

Ranking all files found 9 more queries by rank 50, but none in the top five.

## Bringing it back

Commit `d150121` has the full code: `src/ltr.rs`, `src/ltr_model.rs` and
`scripts/train_lambdamart_rust_trace.py`. It expects the previous engine, so
`hybrid::search` would again have to report each hit's rank under BM25F and cosine
alone (the best 200 of each). The trainer there also expects SciFact and NFCorpus,
which it only tests on; check their licenses first.

Better places to look first: a stronger encoder raised plain hybrid search from
.4110 to .5223 MRR on the open source queries
([measurements](one-vector.md#with-the-fine-tuned-model)).
