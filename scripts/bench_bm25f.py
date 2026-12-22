"""Paired BM25F quality benchmark. See docs/bm25f.md for inputs and commands."""
import argparse
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from bench_real_replay import git_archive_extract
from bench_stage1 import paired_task_bootstrap, safe_extract_tar

DATA = Path("target/stage1-bench")
OUTPUT = Path("target/bm25f/raw.jsonl")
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
    temp = tempfile.TemporaryDirectory(prefix="hips_bm25f_")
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


def run(suites, output, *, candidates=False, depths_only=False, ltr=False):
    output.parent.mkdir(exist_ok=True, parents=True)
    jobs = tasks(suites)
    start = time.monotonic()
    cmd = [build_worker(), "--ignored", "--exact", "query::bm25f_bench::worker", "--nocapture"]
    env = dict(os.environ, HIPS_MODEL_OFFLINE="1", HIPS_NO_LOG="1")
    with (output.open("x") as out, ThreadPoolExecutor(3) as pool,
          subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           text=True, env=env) as proc):
        pending = {}
        try:
            for i, ((suite, _, task), queries) in enumerate(jobs):
                for j in range(i, min(i + 4, len(jobs))):
                    if j not in pending:
                        pending[j] = pool.submit(extract, jobs[j])
                temp, req = pending.pop(i).result()
                req["candidates"] = candidates
                req["depths_only"] = depths_only
                req["ltr"] = ltr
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


def metrics(row, method):
    scores = row["scores"][method]

    def at(key, k):
        return sum(0 < rank <= k for rank in scores[key])

    rank = min(filter(bool, scores["hybrid"]), default=0)
    return {
        **{f"L{k}": int(at("lex", k) > 0) for k in (50, 200, 500, 1000)},
        "union": int(any(scores["union"])),
        **{f"H{k}": int(at("hybrid", k) > 0) for k in (1, 5, 20, 50)},
        "MRR": 1 / rank if rank else 0.0,
        "R200": at("lex", 200) / len(scores["lex"]),
        "R50": at("hybrid", 50) / len(scores["hybrid"]),
    }


def report(output):
    with output.open() as f:
        rows = list(map(json.loads, f))
    for name in ("all", *SUITES, "holdout", "issue", "agent", "idq"):
        group = [r for r in rows if name in ("all", r["suite"], r["mode"], r["split"])]
        if not group:
            continue
        base = [metrics(r, "current") for r in group]
        paired = ("L200", "union", "H5", "H50")
        print(name, len(group), *base[0], *(f"{key} +/-" for key in paired))
        for m in ("current", "title", "split", "symbol"):
            scores = [metrics(r, m) for r in group]
            values = []
            for key in base[0]:
                col = [s[key] for s in scores]
                values.append(round(mean(col), 4) if key in ("MRR", "R200", "R50") else sum(col))
            pairs = []
            for key in paired:
                diff = [s[key] - b[key] for s, b in zip(scores, base)]
                pairs.append(f"{diff.count(1)}/{diff.count(-1)}")
            print(f"{m:8}", *values, *pairs)
        if name == "all":
            for depth in (200, 500, 1000):
                hits = sum(b["union"] or b[f"L{depth}"] for b in base)
                print(f"current union with {depth} lexical and 200 semantic candidates: {hits}")
            for m in ("title", "split", "symbol"):
                scores = [metrics(r, m) for r in group]
                for key in ("union", "H5", "H50", "MRR"):
                    def items(data):
                        return [(f"{r['suite']}/{r['task']}", s[key]) for r, s in zip(group, data)]
                    ci = paired_task_bootstrap(items(scores), items(base))
                    print(f"{m} {key} delta {ci['delta']:+.4f} "
                          f"95% CI [{ci['ci_lo']:+.4f}, {ci['ci_hi']:+.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="build and run. Omit to summarize only")
    parser.add_argument("--suites", choices=SUITES, nargs="+", default=SUITES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.run:
        run(args.suites, args.output)
    report(args.output)
