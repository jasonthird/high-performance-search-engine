# A small reranker that works

Update 2026-12-27: on top of the newer [embedding model](embedding-model.md) the 17M model adds
much less, and nothing on natural questions. The 149M one still helps there.

Benchmarked 2026-12-26. **Not in the engine yet.** The result: a 17M-parameter
cross-encoder, trained on our pull request data, rescoring the first 10 files.
It adds about 9 ms per query on an Apple M3.

## Result

903 queries (pull request titles and descriptions) from 34 repositories in many
languages, never used for training or tuning. Only source files compete. Blend
weights were chosen on 53 other repositories (1,430 queries). MRR of the first
changed file, 95% intervals from resampling repositories. Every row rescores 10
files, with up to 320 tokens per pair unless noted.

| Reranker | Parameters | MRR | Difference | First result right |
| --- | ---: | ---: | --- | ---: |
| none (hybrid) | | .7762 | | .678 |
| ettin-reranker-17m, as published | 17M | .7780 | +.002 [-.006, +.010] | .681 |
| gte-reranker-modernbert-base, as published | 149M | .7837 | +.008 [-.001, +.015] | .691 |
| LateOn-Code-edge, late interaction | 17M | .7845 | +.008 [+.001, +.017] | .693 |
| ettin-reranker-32m, as published | 32M | .7854 | +.009 [+.001, +.018] | .694 |
| LateOn-Code, late interaction | 149M | .7884 | +.012 [+.000, +.024] | .699 |
| **17M trained on pull requests** | 17M | **.8161** | **+.040 [+.024, +.058]** | .732 |
| same, 192 tokens per pair | 17M | .8159 | +.040 [+.024, +.057] | .733 |
| 32M trained on pull requests | 32M | .8252 | +.049 [+.028, +.073] | .753 |
| 149M trained on pull requests | 149M | .8326 | +.056 [+.034, +.083] | .756 |
| Fine-tuned CodeRankEmbed, no reranker | 0 extra | .8290 | +.053 [+.027, +.084] | .752 |
| **Fine-tuned CodeRankEmbed, then the 17M reranker** | 17M | **.8465** | **+.070 [+.038, +.111]** | .775 |

Training on this kind of data matters more than size. The fine-tuned encoder
(`a500`, see [one-vector.md](one-vector.md#with-the-fine-tuned-model)) gains more than the
reranker and costs nothing per query, and the reranker still adds +.018 [+.003, +.033] on top.

## Latency

`examples/rerank_bench.rs` on the ggml engine hips already uses, Metal, Apple M3,
80 real queries. Tokenizing is extra: a few milliseconds in Python, not measured in
Rust, and snippets could be tokenized at index time. Scores match PyTorch within .007.

| Pairs | Tokens per pair, at most | 17M median, p95 | 32M median, p95 |
| ---: | ---: | --- | --- |
| 10 | 128 | 6.2, 6.4 ms | 16.9, 19.0 ms |
| **10** | **192** | **9.4, 10.8 ms** | 24.5, 25.0 ms |
| 10 | 320 | 15.7, 17.4 ms | 43.9, 45.4 ms |
| 20 | 192 | 18.2, 19.8 ms | 54.7, 55.7 ms |

## Read this before quoting numbers

- **The open source issue benchmark flatters rerankers.** Its labels are source files
  only, so moving tests and docs down wins without understanding anything. The 17M
  model scores .4026 to .5005 there (top 10), but a rule that puts tests and docs last
  scores .5723. With only source files competing and 20 rescored, the gain is +.038 [+.009, +.069].
  The fine-tuned encoder's gain on that benchmark has the same problem.
- **No measurable change on private repositories.** 308 queries (249 commits, 59 real
  searches): +.008 [-.027, +.037]. Their labels are noisy and the set is too small
  to see an effect of the size above.
- The pools for the main table come from a Python copy of the hybrid score
  (`scripts/reranker/pools.py`), not from the engine. The other two use the engine.

## Also tried

- Teaching the 17M model with the 149M one, plus commit messages in 23 languages and
  general code search pairs: a tie (.7911 against .7921 on the tuning repositories).
- MaxSim over CodeRankEmbed's own token vectors: free, no gain.
- LambdaMART: [removed](lambdamart.md).

## Method and rerunning

Listwise softmax over one changed chunk and 15 hard negatives (source files the encoder
ranks high but the pull request did not touch), 2,185 licensed repositories, 31,967 pull
requests, best checkpoint of 4,000 steps, about 11 minutes on an RTX 5080. The base model is
cross-encoder/ettin-reranker-17m-v1 (Apache-2.0).
Final score within the rescored files: `0.4 z(hybrid) + 0.6 z(reranker)`; with the
fine-tuned encoder .5 and .5.

The scripts in `scripts/reranker` run in the GPU container, with data under `/work`:
`prep.py`, `train.py`, `pools.py`, `score.py`, `evaluate.py`, `export.py`. The trained
model is in `target/reranker/ettin17-pr` (not in git) and on the GPU box in `out/rr/ce17/best`.

```sh
cargo run --release --features semantic --example rerank_bench -- model.safetensors pairs.json
```
