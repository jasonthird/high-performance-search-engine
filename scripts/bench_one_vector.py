"""One-vector lab: many ways to score the same chunks, on labeled searches.
See docs/one-vector.md for the variants, inputs and commands."""
import argparse
import json
import os
import random
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bench_real_replay import git_archive_extract
from bench_stage1 import safe_extract_tar

DATA = Path("target/stage1-bench")
SUITES = ("real-replay", "usage-commits", "oss-issues")


def tasks(suites):
    groups = defaultdict(list)
    for suite in suites:
        source = Path("benchmarks") if suite == "oss-issues" else DATA
        with (source / suite / "queries.jsonl").open() as f:
            for row in map(json.loads, f):
                groups[suite, row["repo"], row["task"]].append(row)
    return sorted(groups.items(), key=lambda item: (suites.index(item[0][0]), *item[0][1:]))


def extract(item):
    (suite, repo, task), queries = item
    q = queries[0]
    commit = q["base_commit"]
    assert all(r["base_commit"] == commit for r in queries)
    temp = tempfile.TemporaryDirectory(prefix="hips_lab_")
    root = Path(temp.name)
    if suite == "oss-issues":
        archive = Path("target/horizon-rerank/snapshots") / f"{task}.tgz"
        safe_extract_tar(archive, root, commit)
        cache = DATA / "oss-issues-prod"
    else:
        git_archive_extract(q["repo_root"], commit, root)
        cache = DATA / suite
    req = dict(root=str(root), cache=str(cache / "emb_cache" / repo.replace("/", "__")),
               queries=[dict(query=r["query"], path_glob=r.get("path_glob"), refs=r["refs"])
                        for r in queries])
    return temp, req


def build_worker():
    result = subprocess.run(
        ["cargo", "test", "--offline", "--release", "--features", "semantic", "--lib",
         "--no-run", "--message-format=json-render-diagnostics"],
        check=True, capture_output=False, stdout=subprocess.PIPE, text=True,
    )
    artifacts = [o["executable"] for o in map(json.loads, result.stdout.splitlines())
                 if o.get("executable") and o["profile"]["test"]]
    worker, = artifacts
    return worker


def run(jobs, output, *, cache=None, **fields):
    """Score every query. `fields` select the worker's mode; `cache` replaces the
    directory holding one embedding cache per repository."""
    output.parent.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    cmd = [build_worker(), "--ignored", "--exact", "query::bm25f_bench::worker", "--nocapture"]
    env = dict(os.environ, HIPS_MODEL_OFFLINE="1", HIPS_NO_LOG="1")
    with (output.open("x") as out, ThreadPoolExecutor(3) as pool,
          subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True, env=env) as proc):
        pending = {}
        try:
            for i, ((suite, repo, task), queries) in enumerate(jobs):
                for j in range(i, min(i + 4, len(jobs))):
                    if j not in pending:
                        pending[j] = pool.submit(extract, jobs[j])
                temp, req = pending.pop(i).result()
                req.update(fields)
                if cache:
                    req["cache"] = str(cache / repo.replace("/", "__"))
                with temp:
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                    for line in proc.stdout:
                        if line.startswith("BM25F "):
                            result = json.loads(line[6:])
                            break
                    else:
                        raise RuntimeError(f"worker stopped with {proc.wait()}")
                for q, row in zip(queries, result["rows"], strict=True):
                    print(json.dumps(dict(suite=suite, task=task, query_id=q["id"], mode=q["mode"],
                                          split=q.get("split"), scores=row)), file=out)
                out.flush()
                print(f"{i+1}/{len(jobs)} {suite} docs={result['docs']} "
                      f"encoded={result['encoded']} elapsed={time.monotonic()-start:.1f}s", flush=True)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError("worker failed")


def metrics(ranks):
    """MRR, hit@5 and recall@10 from the rank of each labeled file (0 = missed)."""
    best = min(filter(bool, ranks), default=0)
    return (1 / best if best else 0.0, float(0 < best <= 5),
            sum(0 < r <= 10 for r in ranks) / len(ranks))


def report(output, suites, base, variants):
    """Each variant against `base`, with 95% intervals from resampling tasks.
    Without `variants`, show the best setting of each family: that choice was
    made on these very queries, so it only means something on a dev suite."""
    with output.open() as f:
        rows = [r for r in map(json.loads, f) if r["suite"] in suites]
    scores = {v: [metrics(r["scores"][v]) for r in rows] for v in rows[0]["scores"]}
    if base not in scores:  # PCA runs have no previous-fusion variant
        base = "sparse-max/0.25"
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["suite"], r["task"]].append(i)
    groups, rng = list(groups.values()), random.Random(0)
    draws = [[i for g in rng.choices(groups, k=len(groups)) for i in g] for _ in range(1000)]

    def mrr(v):
        return sum(s[0] for s in scores[v]) / len(rows)

    if not variants:
        families = defaultdict(list)
        for v in scores:
            families[v.split("/")[0]].append(v)
        variants = sorted((max(vs, key=mrr) for vs in families.values()), key=mrr, reverse=True)
    print(f"{len(rows)} queries; dMRR is against {base}")
    for v in variants:
        delta = [s[0] - b[0] for s, b in zip(scores[v], scores[base])]
        boot = sorted(sum(delta[i] for i in d) / len(d) for d in draws)
        means = [sum(s[k] for s in scores[v]) / len(rows) for k in range(3)]
        print(f"{v:28} MRR {means[0]:.4f} H5 {means[1]:.4f} R10 {means[2]:.4f} "
              f"dMRR {sum(delta) / len(rows):+.4f} [{boot[25]:+.4f}, {boot[974]:+.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", action="store_true", help="build and run. Omit to summarize only")
    parser.add_argument("--suites", choices=SUITES, nargs="+", default=SUITES[:2],
                        help="tune on the first two, confirm on oss-issues")
    parser.add_argument("--avg", type=json.loads, default=[8, 1.5, 3, 95],
                        help="frozen token counts of path, parent, symbol, body")
    parser.add_argument("--cache", type=Path, help="existing embedding caches (read only), for another model")
    parser.add_argument("--limit", type=int, help="only the first N tasks")
    parser.add_argument("--base", default="prod/0.25")
    parser.add_argument("--variants", nargs="+", help="default: the best of each family")
    args = parser.parse_args()
    if args.run:
        run(tasks(args.suites)[:args.limit], args.output, cache=args.cache, joint=args.avg)
    report(args.output, args.suites, args.base, args.variants)
