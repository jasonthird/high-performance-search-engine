"""Verify the paired BM25F run against local manifests. Print aggregates only."""
import argparse
import json
from collections import Counter
from math import log2
from pathlib import Path
from statistics import mean

from bench_bm25f import SUITES, metrics, tasks
from bench_stage1 import detect_polluted_idqs, paired_task_bootstrap


def quality(row, q, method):
    """Use actual graded labels when available, uniform relevance on OSS."""
    scores = row["scores"][method]
    grades = dict(q.get("qrels", [(p, 1) for p in q["refs"]]))
    ranks = scores["hybrid"]
    gains = [2 ** grades[p] - 1 for p in q["refs"]]
    dcg = sum(g / log2(i + 1) for g, i in zip(gains, ranks) if 0 < i <= 10)
    ideal = sum(g / log2(i + 2) for i, g in enumerate(sorted(gains, reverse=True)[:10]))
    result = metrics(row, method)
    result["nDCG10"] = dcg / ideal
    result["F1@5"] = 2 * sum(0 < i <= 5 for i in ranks) / (5 + len(ranks))
    return result


def validate(row, q):
    refs = q["refs"]
    assert refs and len(refs) == len(set(refs))
    if "qrels" in q:
        assert set(refs) == {p for p, grade in q["qrels"] if grade > 0}
    if "query_ts" in q:
        assert q["commit_ts"] <= q["query_ts"]
    s = row["scores"]
    for key in ("indexed", "reachable"):
        assert len(s[key]) == len(refs)
    for m in ("current", "split", "title", "symbol"):
        for key, k in (("lex", 1000), ("union", 400), ("hybrid", 50)):
            ranks = s[m][key]
            assert len(ranks) == len(refs) and all(0 <= v <= k for v in ranks)
            assert len(set(ranks) - {0}) == sum(v > 0 for v in ranks)
        for i, (lex, union, hybrid) in enumerate(zip(s[m]["lex"], s[m]["union"], s[m]["hybrid"])):
            assert not (0 < lex <= 200 or hybrid) or union
            assert not (lex or union) or s["reachable"][i]
            assert not s["reachable"][i] or s["indexed"][i]


def audit(output, suites):
    with output.open() as f:
        rows = list(map(json.loads, f))
    jobs = tasks(suites)
    queries = [dict(q, suite=s) for (s, _, _), group in jobs for q in group]
    seen = set()
    unique = []
    for row, q in zip(rows, queries, strict=True):
        assert all(row[k] == q.get(k) for k in ("suite", "task", "mode", "split"))
        if "query_id" in row:
            assert row["query_id"] == q["id"]
        validate(row, q)
        key = (q["repo"], q["base_commit"], q["query"], q.get("path_glob"))
        unique.append(key not in seen)
        seen.add(key)
    print("rows, unique inputs, tasks, unique snapshots", len(rows), len(seen), len(jobs),
          len({(q["repo"], q["base_commit"]) for q in queries}))
    print("dev/holdout shared repositories", len(
        {q["repo"] for q in queries if q.get("split") == "dev"} &
        {q["repo"] for q in queries if q.get("split") == "holdout"}))
    for method in ("current", "split"):
        print(method, "queries with any score or rank mismatch vs exhaustive top 1000",
              sum(r["scores"][method + "_mismatches"] > 0 for r in rows))
    for suite in suites:
        data = [r["scores"] for r in rows if r["suite"] == suite]
        print(suite, "no indexed label, no reachable label, unreachable labels, total labels",
              sum(not any(d["indexed"]) for d in data), sum(not any(d["reachable"]) for d in data),
              sum(d["reachable"].count(0) for d in data), sum(len(d["reachable"]) for d in data))

    polluted = detect_polluted_idqs([q for q in queries if q["suite"] == "oss-issues"])
    print("possible boilerplate IDQs", len(polluted))
    groups = {
        "all": [True] * len(rows),
        "first per distinct input": unique,
        "reachable": [any(r["scores"]["reachable"]) for r in rows],
        "without flagged IDQs": [q["id"] not in polluted for q in queries],
        "without IDQs": [q["mode"] != "idq" for q in queries],
        "holdout": [q.get("split") == "holdout" for q in queries],
        "scoped": [bool(q.get("path_glob")) for q in queries],
        "single reference": [len(q["refs"]) == 1 for q in queries],
        "without PDF labels": [not any(p.lower().endswith(".pdf") for p in q["refs"]) for q in queries],
        **{s: [q["suite"] == s for q in queries] for s in suites},
    }
    for repo in sorted({q["repo"] for q in queries if q["suite"] == "oss-issues"}):
        groups[repo] = [q["repo"] == repo for q in queries]
    before, after = [[quality(r, q, m) for r, q in zip(rows, queries)] for m in ("current", "split")]
    for name, keep in groups.items():
        if not any(keep):
            continue
        print(name, sum(keep), "union H5 H50 MRR F1@5 nDCG10")
        for arm in (before, after):
            subset = [v for v, yes in zip(arm, keep) if yes]
            print(*(sum(v[k] for v in subset) for k in ("union", "H5", "H50")),
                  *(round(mean(v[k] for v in subset), 5) for k in ("MRR", "F1@5", "nDCG10")))
    for key in ("union", "H5", "MRR"):
        a, b = [[(q["repo"], v[key]) for q, v in zip(queries, arm)] for arm in (after, before)]
        ci = paired_task_bootstrap(a, b)
        print(key, "repository bootstrap", *(round(ci[k], 5) for k in ("delta", "ci_lo", "ci_hi")))
    print("new top-five hits by previous stage", Counter(
        "top50" if a["H50"] else "union" if a["union"] else "absent"
        for a, b in zip(before, after) if b["H5"] and not a["H5"]))
    assert not any(r["scores"][m + "_mismatches"] for r in rows for m in ("current", "split")), (
        "pruned search disagrees with exhaustive search")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suites", choices=SUITES, nargs="+", default=SUITES)
    args = parser.parse_args()
    audit(args.output, args.suites)
