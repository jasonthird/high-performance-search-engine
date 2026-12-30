# The embedding model: hips-embed-v1

2026-12-27. `hips-embed-v1` is [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed)
(137M parameters) fine-tuned on pull requests. Same size, same input format, same 768
dimensions. It replaces CodeRankEmbed and lowers the keyword weight alpha from .25 to .15.

## Result

34 repositories never used for training or choosing. MRR of the first right file, no
reranker, 95% intervals from resampling repositories.

| Queries | Count | Before | Now | Difference | First result right |
| --- | ---: | ---: | ---: | --- | --- |
| Only source files compete | | | | | |
| Pull request titles and descriptions | 903 | .7755 | .8517 | +.076 [+.052, +.106] | .677 to .782 |
| Keyword lists | 489 | .7225 | .7845 | +.062 [+.040, +.084] | .605 to .681 |
| Natural questions | 1,407 | .7077 | .7821 | +.074 [+.056, +.094] | .571 to .657 |
| All files compete | | | | | |
| Pull request titles and descriptions | 903 | .6544 | .7988 | +.144 [+.106, +.185] | .540 to .719 |
| Keyword lists | 489 | .5906 | .7147 | +.124 [+.090, +.163] | .458 to .591 |
| Natural questions | 1,407 | .5786 | .7306 | +.152 [+.126, +.177] | .427 to .596 |

With all files competing, part of the gain is that tests and docs rank lower. For the
natural questions only the source file asked about counts, so the first block is the
fairer one there. For the other two, changed tests and docs count as right too.

These numbers come from a Python copy of the hybrid score
(`scripts/embedding/dump.py`), without the engine's boosts and file diversity.

One of the 34, `Toblerity/Shapely`, turned out to be in the training data under another name
(`shapely/shapely`). Results without it are the same to within a point; see the golden test.

### Golden test

The labels above are noisy (next section), so 300 random queries from the same 34 repositories
were graded blind by Claude and Codex. Right means both said so. 295 were graded by both; they
agreed on right or not for 97.1% of the files. First result right:

| Queries | Count | CodeRankEmbed | First build | hips-embed-v1 | Over first build |
| --- | ---: | ---: | ---: | ---: | --- |
| All | 295 | .634 | .712 | **.749** | +.037 [+.015, +.062] |
| Natural questions | 148 | .716 | .757 | .791 | +.034 [-.013, +.078] |
| Pull requests | 73 | .616 | .767 | .836 | +.068 [+.017, +.122] |
| Keyword lists | 74 | .486 | .568 | .581 | +.014 [.000, +.049] |

"First build" is the model before the training data was cleaned; it was never released. Half of
the 300 are natural questions, so "All" is not an average over real use. For 24 of the 74 keyword
lists no graded file was right by both.

**Private repositories: no measurable change.** 307 queries through the engine's own ranking, MRR at
alpha .25 with CodeRankEmbed against .15 now: .3602 to .3573, -.003 [-.041, +.032]. The 58 real
searches go from .5825 to .6164, +.034 [-.020, +.144]; the 249 commit queries from .3084 to
.2970, -.011 [-.056, +.026]. One search in a very large repository was left out. The set is small
and its labels are noisy.

Alpha: .15 was chosen on the first build (.05 to .10 best on the 53 choosing repositories, .15
to .25 on the private queries) and kept. On the choosing repositories .10 is slightly better.

**GitHub issues: the last step does not show a gain.** 295 queries from FastAPI, Rich, Requests and
HTTPX, repositories that were blocked from training. Cosine only, MRR, 286 queries with a source file as answer
when only source files compete:

| Stage | Only source files | All files (295) |
| --- | ---: | ---: |
| CodeRankEmbed | .539 | .263 |
| First round | .655 | .521 |
| First build | .678 | .604 |
| hips-embed-v1 | .689 | .601 |

Against CodeRankEmbed: +.150 [+.106, +.198]. Against the first build: +.011 [-.017, +.040], and
-.009 [-.031, +.013] when combined with keyword search by rank. Identifier queries with all files
competing got worse than in the first build: -.040 [-.078, -.005]. Together with the private
queries, this means the gain from cleaning is only shown on our own held-out questions. Those were
written by language models, as were the cleaned training queries, so part of it may be style. The 34 held-out
repositories have been used for several reports; use fresh ones for the next model.

General regression, 17 public tests (nDCG@10) against CodeRankEmbed: +.028 on average. Prose, SQL
and commit search improve by .04 to .08. Plain snippet search loses up to .019 (HumanEval,
CornStack Python, JavaScript and Go). Against the first build: -.002 on average, with small real
drops in prose (-.015) and Java commits (-.013).

### Agent searches, on fresh repositories

2026-12-28. Coding agents rarely ask questions. In 2,856 different searches from a hips usage log, 46%
were plain keywords, 37% words mixed with code names, 6% questions and 4% mostly code names; the rest had one or two
words. The median was 8 words. So 286 searches in that style were written for 42 open source repositories not
used before. The writer never saw the code: one model turned the code into a ticket, another wrote the
search from the ticket. Codex, agy and Grok graded the top files blind and agreed on 95.2% of them.
Right means all three said so. First result right, on the 268 searches with a right file:

| Searches | Count | CodeRankEmbed | First round | First build | hips-embed-v1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 268 | .813 | .866 | .862 | **.888** |
| Plain keywords | 120 | .783 | .867 | .842 | .875 |
| Words and code names | 105 | .886 | .914 | .914 | .924 |
| Questions | 22 | .636 | .682 | .773 | .864 |
| One or two words | 14 | .714 | .786 | .786 | .786 |
| Mostly code names | 7 | 1.000 | .857 | .857 | .857 |

Against CodeRankEmbed: +.075 [+.041, +.113]. Against the first build: +.026 [.000, +.050], so the gain from
cleaning is likely but not certain. The last three groups are too small to say anything.

**Real searches: no proven gain.** 241 real agent searches on the hips repository itself, same judges (they agree
on 89.4% of files), 221 with a right file: CodeRankEmbed .756, first build .796, hips-embed-v1 .778. Against
CodeRankEmbed +.023 [-.027, +.072], against the first build -.018 [-.059, +.023], resampling searches because
this is one repository.

In both sets the judges only saw files that one of the models ranked high.

### How good are the labels?

Not golden. For pull requests and keyword lists, "right" means a file the pull request changed.
Nobody checked those by hand. This is why the training data was cleaned. On 2026-12-27 Claude and Codex graded the
top 5 files of CodeRankEmbed and the first build plus the labeled files, for 200 random queries from the 53 choosing
repositories, without seeing labels or models. They agreed on right or not for 96.5% of 1,263
files. Counting a file as right only if both said so:

| Queries | Count | Labeled right, but neither judge agrees | First right, CodeRankEmbed | First build |
| --- | ---: | ---: | ---: | ---: |
| Natural questions | 100 | 0% | .66 | .71 |
| Pull requests | 50 | 33% | .60 | .70 |
| Keyword lists | 50 | 51% | .38 | .44 |
| All | 200 | 27% | .575 | .640, +.065 [+.015, +.122] |

Alpha is .25 for CodeRankEmbed and .15 for the first build. The groups alone are too small to be sure
of. Both judges called 25 of the 50 keyword lists too vague to tell what is wanted. When the first
build's first result counted as wrong by label, both judges called it right in 19 of 76 cases.
These repositories were also used to choose settings, and the judges saw excerpts, not whole
files. Grades are in the separate `hips-data` repository, for testing only.

## How it was trained

1. **First round** (`a500`): 47,000 pull requests plus general code search data, 500 steps.
2. **Harder negatives**: the first round's own best wrong answers, source files only. If
   tests and docs could be negatives, the model would just learn to avoid them.
3. **Keyword queries**: 35% of pull request queries become short keyword lists, the way
   coding agents search (`kw.py`).
4. **Teacher**: a 149M cross-encoder ([reranker.md](reranker.md)) scored each query's
   positives and top 24 negatives. The model learns the in-batch contrast plus the teacher's
   order (KL, temperature 2). 1,000 steps, learning rate 1e-5, 40 minutes on an RTX 5080.
   This is the first build.
5. **Cleaned samples**: another 1,000 steps on 15,000 pull requests whose answers were checked
   (next section). Same learning rate, no teacher.

### Cleaning the samples

Checked again on 2026-12-28: Codex, agy and Grok graded 300 random cleaned samples. All three
called the answer right in 96.7%, and all three called 2.0% of the wrong answers right.

DeepSeek V4.1 Flash (MIT license) at its highest thinking effort read 18,025 pull requests, at most
12 per repository, each with up to 4 chunks we had called right and 4 we had called wrong.

- Only 42% of the chunks labeled right were right. 3,757 chunks labeled wrong were right.
- 15,252 pull requests kept. Vague descriptions are no longer used as queries.
- For each it wrote one keyword search and one natural question for a chunk it called right.
- The first build then found hard wrong answers for every query. DeepSeek graded the hardest
  for the new searches: 2.3% were right after all and were removed. 18% of the searches were
  dropped because their own answer did not hold up.

On our golden set, 96% of what DeepSeek calls right is right by both judges. Mistral 5 Flash was
slightly better at three times the price. Total cost about $22.

Starting again from CodeRankEmbed with only the cleaned data was worse on the choosing repositories
for keywords and pull requests with all files competing (-.019 to -.023), so the steps above all count.

### A fourth round, not used

2026-12-29. The 12,290 cleaned samples were rewritten as agent-style searches (`agent_queries.py`), given new hard
wrong answers (`mine_agent.py`) and used for half of the pull request queries. 1,000 steps, learning rate 1e-5:

| Model | Agent searches, first right (268) | Against hips-embed-v1 |
| --- | ---: | --- |
| hips-embed-v1 | .888 | |
| Continued from hips-embed-v1 | .877 | -.011 [-.031, +.007] |
| Continued from the first build | .888 | .000 [-.018, +.018] |

On the 53 choosing repositories at alpha .15 the first is level with hips-embed-v1 everywhere. The second gains .005
on natural questions with source files only [+.001, +.009] and loses on pull requests, -.010 [-.018, -.003] with all files.
Neither replaces the model. hips-embed-v1 already put the right chunk first for 77% of the new training
searches, so they taught it little. This used the agent searches for choosing, so the next model
needs a new final test.

On the 53 choosing repositories, all files, step 4 against the first round, both at alpha .10: keyword lists +.033,
natural questions +.013, pull requests +.008, each measurable. Without the teacher the
gain on pull requests was gone.

Training data is licensed open source only. The natural questions are for testing
only: commercial models wrote them.

## Also tried, on the choosing repositories

| Idea | Result |
| --- | --- |
| Longer queries, 128 or 256 tokens instead of 64 | No difference |
| Adding the scores of a file's next chunks | +.003 to +.008, not adopted |
| Mixing in the file's mean vector, or neighboring chunks | Within noise |
| Feeding the first results back into the query | Slightly worse |
| Penalizing chunks similar to everything, centering | Worse |
| Extra weight for path and name matches | Worse |
| Fixed scale for BM25F instead of the best score | Within noise |
| Averaging with the original model | Worse |

## A reranker on top

Measured on the first build.

Same 34 repositories, source files only, top 10 rescored, weights chosen on the other 53,
alpha .10.
Times are for an Apple M3 at up to 192 tokens per pair, measured with other work running.

| Reranker | Questions | Keywords | Pull requests | Added time |
| --- | --- | --- | --- | ---: |
| 17M | +.001 [-.006, +.008] | +.012 [-.003, +.027] | +.013 [+.005, +.023] | about 10 ms |
| 32M | +.001 [-.007, +.008] | +.022 [+.003, +.041] | +.014 [+.004, +.024] | about 25 ms |
| 149M | +.023 [+.012, +.034] | +.020 [-.001, +.044] | +.022 [+.009, +.036] | 220 to 250 ms |

Decision, 2026-12-27: no reranker in hips. The small ones add too little on this model, and the
149M one is too slow for its gain.

## Before release

- The engine expects `hips-embed-v1-f16.gguf` and its `.sha256` in a `models-v2` GitHub
  release. **That release does not exist yet**, so a fresh install cannot download the model
  until it is published. The file is in `hips-data/models/` (Git LFS, local only).
- CoreML: compiled models hold weights, so they now live in `coreml/<GGUF name>/`. The family for
  this model was built on 2026-12-30 from the PyTorch checkpoint with `scripts/ane-prototype`; every shape,
  batch-8/64 included, stays within cosine .9995 of the original weights. It is not published: each Mac builds
  its own, or uses ggml. On an M3, 128 chunks of this repository take 1.6 s with CoreML and 5.2 s with ggml,
  once warm. The first use of all shapes took about 30 s more.
- The OSS-issues benchmark ran only in the Python copy, not through the engine.
- Every index is embedded again once. The recipe check does that by itself.

## Rerunning

`scripts/embedding` runs in the GPU container with data under `/work` and the shared
`lib.py`: `mine.py` (negatives), `teach.py` (teacher scores), `train.py`, `dump.py` (scores
of whole repositories), `compare.py` (choosing), `test.py` (final), `regress.py`,
`to_gguf.py`. Cleaning: `clean_export.py`, `clean_prompts.py`, `clean_run.py` (OpenRouter, key in
`OPENROUTER_API_KEY`), `clean_apply.py`, `mine_clean.py`, `check_negatives.py`, `train_clean.py`;
golden test: `golden_pool.py`; agent searches: `dedup.py`, `pickfresh.py`, `freshrank.py`,
`agent_queries.py` and `mine_agent.py` (training searches in agent style), `ticket_prompt.txt`, `search_prompt.txt`, `judge_prompt.txt`. The scripts keep the paths of the original run
(`/work/scripts/fs`).

Training data, test questions and golden grades are not in this repository. They live in a
separate one, `hips-data`; its README explains the folders.
