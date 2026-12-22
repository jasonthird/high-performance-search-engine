"""Benchmark paired candidate retrieval methods. See docs/candidate-retrieval.md."""
import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from audit_bm25f import quality
from bench_bm25f import SUITES, run, tasks
from bench_stage1 import paired_task_bootstrap

ARMS = ("base", "deep500", "deep1000", "adaptive", "file", "file500", "both")

BUDGETS = (200, 1000, 2500, 5000, 10000, 200000)
DEPTHS = ("base", *(f"deep{n}" for n in BUDGETS[1:]))


def check(row, query, arms=ARMS):
    assert row["query_id"] == query["id"] and row["suite"] == query["suite"]
    assert row["task"] == query["task"] and row["split"] == query.get("split")
    scores = row["scores"]
    assert set(scores) == {"size", *arms}
    for method in arms:
        v = scores[method]
        assert 0 <= v["count"] <= v["budget"] and v["us"] > 0
        for key, limit in (("lex", v["count"]), ("union", v["count"] + 200), ("hybrid", 50)):
            ranks = v[key]
            assert len(ranks) == len(query["refs"]) and all(0 <= r <= limit for r in ranks)
            assert len(set(ranks) - {0}) == sum(r > 0 for r in ranks)
        for l, u, h in zip(v["lex"], v["union"], v["hybrid"]):
            assert u or not (l or h)
    fixed_depths = ARMS[:3] if arms == ARMS else arms
    for small, large in zip(fixed_depths, fixed_depths[1:]):
        assert scores[small]["count"] == min(scores[large]["count"], scores[small]["budget"])
        for l, r in zip(scores[small]["lex"], scores[large]["lex"]):
            assert l == (r if r <= scores[small]["budget"] else 0)
        for l, r in zip(scores[small]["union"], scores[large]["union"]):
            assert not l or r
        if scores[small]["count"] == scores[large]["count"]:
            for key in ("union", "hybrid"):
                assert scores[small][key] == scores[large][key]
    if arms != ARMS:
        for name, budget in zip(arms, BUDGETS):
            v = scores[name]
            assert v["budget"] == budget
            assert all(v[key] >= 0 for key in ("lex_us", "fusion_us", "post_us"))
        return
    depth = scores["adaptive"]["budget"]
    assert scores["both"]["budget"] == depth
    for arm, fixed in (("adaptive", {200: "base", 500: "deep500", 1000: "deep1000"}),
                       ("both", {200: "file", 500: "file500"})):
        if depth in fixed:
            for key in ("lex", "union", "hybrid"):
                assert scores[arm][key] == scores[fixed[depth]][key]


def verify_baseline(rows, baseline):
    suites = list(dict.fromkeys(r["suite"] for r in rows))
    with baseline.open() as f:
        previous = [r for r in map(json.loads, f) if r["suite"] in suites]
    previous.sort(key=lambda x: suites.index(x["suite"]))
    for row, prev in zip(rows, previous, strict=True):
        assert all(row[k] == prev[k] for k in ("suite", "mode", "task", "split"))
        if "query_id" in prev:
            assert row["query_id"] == prev["query_id"]
        before, after = prev["scores"]["split"], row["scores"]["base"]
        assert before["hybrid"] == after["hybrid"] and before["union"] == after["union"]
        assert before["lex"] == row["scores"]["deep1000"]["lex"]
    print("Audited BM25F baseline reproduced on", len(rows), "queries")


def depth_timings(rows, arms):
    full = [r for r in rows if r["scores"]["deep10000"]["count"] == 10000]
    expanded = [r for r in rows if r["scores"]["deep10000"]["count"] > 1000]
    for label, subset in (("all", rows), ("over1000", expanded), ("full10000", full)):
        if not subset:
            continue
        print(label, len(subset), "cap_hits median_count max_count lex_ms fusion_ms post_ms total_ms p95_ms union H50 H5")
        for name in arms:
            v = [r["scores"][name] for r in subset]
            totals = sorted(a["us"] / 1000 for a in v)
            print(f"{name:9}", sum(a["count"] == a["budget"] for a in v),
                  median(a["count"] for a in v), max(a["count"] for a in v),
                  *(f"{median(a[k] for a in v)/1000:.3f}" for k in ("lex_us", "fusion_us", "post_us", "us")),
                  f"{totals[ceil(.95*len(totals))-1]:.3f}", sum(any(a["union"]) for a in v),
                  sum(any(a["hybrid"]) for a in v), sum(any(0 < i <= 5 for i in a["hybrid"]) for a in v))
    for small, large in (("deep1000", "deep10000"), ("deep10000", "deep200000")):
        if large not in arms:
            continue
        pairs = [(r["scores"][small], r["scores"][large]) for r in rows]
        added = [b for a, b in pairs if not any(a["union"]) and any(b["union"])]
        refs = sum(not x and bool(y) for a, b in pairs for x, y in zip(a["union"], b["union"]))
        print(small, "to", large, "expanded queries", sum(b["count"] > a["count"] for a, b in pairs),
              "extra chunks", sum(b["count"] - a["count"] for a, b in pairs),
              "extra query-file pairs", refs)
        print("new queries in union, top 50, top 5", len(added), sum(any(a["hybrid"]) for a in added),
              sum(any(0 < i <= 5 for i in a["hybrid"]) for a in added))


def report(suites, output, baseline=None):
    with output.open() as f:
        rows = list(map(json.loads, f))
    queries = [dict(q, suite=s) for (s, _, _), group in tasks(suites) for q in group]
    if baseline:
        verify_baseline(rows, baseline)
    arms = ARMS
    if "deep10000" in rows[0]["scores"]:
        # The original sweep ended at 10k.
        arms = DEPTHS if "deep200000" in rows[0]["scores"] else DEPTHS[:-1]
    sizes = {}
    for row, q in zip(rows, queries, strict=True):
        check(row, q, arms)
        size = row["scores"]["size"]
        previous_size = sizes.setdefault((row["suite"], row["task"]), size)
        assert previous_size == size
    chunk = sum(v["chunk_bytes"] for v in sizes.values())
    files = sum(v["file_bytes"] for v in sizes.values())
    print(f"{len(sizes)} tasks, lexical bytes {chunk}, additional file bytes {files} (+{files/chunk:.1%})")
    if arms != ARMS:
        depth_timings(rows, arms)
    else:
        print("Adaptive budgets", Counter(r["scores"]["adaptive"]["budget"] for r in rows))
    scores = {arm: [quality(r, q, arm) for r, q in zip(rows, queries)] for arm in arms}
    for name in ("all", *suites, "holdout", "scoped", "issue", "idq", "agent", "without IDQ"):
        group = [i for i, q in enumerate(queries)
                 if name in ("all", q["suite"], q.get("split"), q["mode"])
                 or (name == "scoped" and q.get("path_glob"))
                 or (name == "without IDQ" and q["mode"] != "idq")]
        if not group:
            continue
        print(name, len(group), "union H50 H20 H5 H1 MRR F1@5 nDCG10 p50ms p95ms H5+/- newUnion->H5")
        for arm in arms:
            data = [scores[arm][i] for i in group]
            base = [scores["base"][i] for i in group]
            delta = [a["H5"] - b["H5"] for a, b in zip(data, base)]
            rescued = sum(a["H5"] and not b["union"] for a, b in zip(data, base))
            ms = sorted(rows[i]["scores"][arm]["us"] / 1000 for i in group)
            print(f"{arm:9}", *(sum(v[k] for v in data) for k in ("union", "H50", "H20", "H5", "H1")),
                  *(f"{mean(v[k] for v in data):.4f}" for k in ("MRR", "F1@5", "nDCG10")),
                  f"{median(ms):.3f} {ms[ceil(.95*len(ms))-1]:.3f}",
                  f"{delta.count(1)}/{delta.count(-1)}", rescued)
    print("Compared with base: extra union hits, union losses, median first fused rank of")
    print("new hits, new hits retained at 50/5, top-50 gains/losses, paired median latency ratio,")
    print("top-five gains split by previous stage")
    for arm in arms[1:]:
        pairs = list(zip(scores[arm], scores["base"]))
        new = [i for i, (a, b) in enumerate(pairs) if a["union"] and not b["union"]]
        lost = sum(b["union"] and not a["union"] for a, b in pairs)
        first = [min(filter(bool, rows[i]["scores"][arm]["union"])) for i in new]
        moves = [a["H50"] - b["H50"] for a, b in pairs]
        sources = Counter("top50" if b["H50"] else "union" if b["union"] else "absent"
                          for a, b in pairs if a["H5"] and not b["H5"])
        ratio = median(r["scores"][arm]["us"] / r["scores"]["base"]["us"] for r in rows)
        print(arm, len(new), lost, median(first) if new else "-",
              *(sum(scores[arm][i][k] for i in new) for k in ("H50", "H5")),
              f"{moves.count(1)}/{moves.count(-1)}", round(ratio, 3), dict(sources))
    for arm in arms[1:]:
        for metric in ("union", "H50", "H5", "MRR"):
            a, b = [[(q["repo"], v[metric]) for q, v in zip(queries, scores[key])]
                    for key in (arm, "base")]
            ci = paired_task_bootstrap(a, b)
            print(arm, metric, "repository bootstrap",
                  *(round(ci[k], 5) for k in ("delta", "ci_lo", "ci_hi")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true", help="build and evaluate, omit to summarize")
    p.add_argument("--depths-only", action="store_true", help="run fixed lexical depths through 200,000")
    p.add_argument("--output", type=Path, default=Path("target/candidates/raw.jsonl"))
    p.add_argument("--baseline", type=Path, help="verify against the previous BM25F audit")
    p.add_argument("--suites", choices=SUITES, nargs="+", default=SUITES)
    args = p.parse_args()
    if args.run:
        run(args.suites, args.output, candidates=True, depths_only=args.depths_only)
    report(args.suites, args.output, args.baseline)
