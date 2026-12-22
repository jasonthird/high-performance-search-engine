"""Paired LambdaMART experiments on BM25F + exact semantic candidate pools."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from audit_bm25f import quality
from bench_bm25f import SUITES, run, tasks
from bench_stage1 import chunk_path, paired_task_bootstrap
from train_lambdamart_rust_trace import (
    EXPECTED_LTR_VERSION, INIT_SCALE, LEN_ALPHA, MAX_FULL_RERANK_TERMS,
    fit_lgb, serving_scores, stage15_prior,
)


def file_ranks(paths, refs):
    # The Rust trace has one row per file. Duplicate backfill can never
    # supply a file's first relevant hit.
    positions = {path: i for i, path in enumerate(paths[:50], 1)}
    return [positions.get(p, 0) for p in refs]


def load(trace, baseline):
    queries = [dict(q, suite=s) for (s, _, _), group in tasks(SUITES) for q in group]
    examples = []
    with trace.open() as f, baseline.open() as b:
        for q, row, audit in zip(queries, map(json.loads, f), map(json.loads, b), strict=True):
            for source in (row, audit):
                assert all(source[k] == q.get(k) for k in ("suite", "task", "split", "mode"))
                assert source.get("query_id", q["id"]) == q["id"]
            s = row["scores"]
            base = audit["scores"]["split"]
            assert s["version"] == EXPECTED_LTR_VERSION and s["hybrid"] == base["hybrid"]
            if not examples:
                names, mono = s["names"], s["mono"]
            assert names == s["names"] and mono == s["mono"]
            assert s["fixed"]["ids"] == s["all"]["ids"][:50]
            grades = dict(q.get("qrels", [(p, 1) for p in q["refs"]]))
            ex = dict(q=q, base=base, results={k: s[k] for k in ("hybrid", "bundled")})
            for pool in ("fixed", "all"):
                t = s[pool]
                paths = list(map(chunk_path, t["ids"]))
                n = len(paths)
                assert len(set(paths)) == n <= (50 if pool == "fixed" else 400)
                assert file_ranks(paths, q["refs"]) == s["hybrid"]
                if pool == "all":
                    files = set(paths)
                    assert [p in files for p in q["refs"]] == list(map(bool, base["union"]))
                X = np.asarray(t["features"], dtype=np.float32).reshape(n, len(names))
                assert np.isfinite(X).all()
                qlog = float(X[0, names.index("q_tok_cnt_log")]) if n else 0.
                ex[pool] = dict(X=X, y=np.array([grades.get(p, 0) for p in paths], dtype=np.int32),
                                stage15=X[:, names.index("stage15_score")], q_tok_cnt_log=qlog,
                                suite=q["suite"], ids=t["ids"], paths=paths, ms=t["extract_ms"])
            assert ex["fixed"]["q_tok_cnt_log"] == ex["all"]["q_tok_cnt_log"]
            ex["long"] = round(np.expm1(qlog)) > MAX_FULL_RERANK_TERMS
            examples.append(ex)
    return examples, names, mono


def score(ex, pool, models, names):
    t = ex[pool]
    X, ids = t["X"], t["ids"]
    if not ids:
        return {key: ex["results"]["hybrid"] for key in
                ("residual_guard", "residual_full", "direct_guard", "direct_full")}
    residual, direct = [m.predict(X, num_threads=1, raw_score=True) for m in models]
    prior = stage15_prior(t["stage15"], t["q_tok_cnt_log"], INIT_SCALE, LEN_ALPHA)
    guarded = serving_scores(X, residual, names)
    # A direct model emits absolute scores, not role penalties. Preserve
    # the current residual policy on restricted queries for this control.
    scores = dict(residual_guard=guarded, residual_full=prior + residual,
                  direct_guard=guarded if ex["long"] else direct, direct_full=direct)
    results = {}
    for key, values in scores.items():
        assert np.isfinite(values).all()
        order = sorted(range(len(ids)), key=lambda i: (-values[i], ids[i]))
        results[key] = file_ranks([t["paths"][i] for i in order], ex["q"]["refs"])
    return results


def evaluate(examples, names, mono, seed):
    train = [e for e in examples if e["q"]["suite"] == "oss-issues"]
    train += [e for e in examples if e["q"]["suite"] == "usage-commits" and e["q"]["split"] == "dev"]
    repos = {e["q"]["repo"] for e in train}
    # Reuse the full fit for repositories absent from all training data.
    folds = {}
    for e in examples:
        repo = e["q"]["repo"]
        folds.setdefault(repo if repo in repos else None, []).append(e)
    print(len(examples), "queries,", len(train), "eligible training queries,", len(folds), "folds, seed", seed)
    for pool in ("fixed", "all"):
        print(pool, "files min/median/max", min(len(e[pool]["ids"]) for e in examples),
              median(len(e[pool]["ids"]) for e in examples), max(len(e[pool]["ids"]) for e in examples),
              "median extraction ms", round(median(e[pool]["ms"] for e in examples), 3))
        for repo, test in folds.items():
            tr = [e for e in train if e["q"]["repo"] != repo]
            assert {e["q"]["repo"] for e in tr}.isdisjoint(e["q"]["repo"] for e in test)
            models = [fit_lgb([e[pool] for e in tr], names, mono, init_scale=scale, seed=seed)
                      for scale in (INIT_SCALE, 0.)]
            for e in test:
                for key, ranks in score(e, pool, models, names).items():
                    e["results"][pool + "_" + key] = ranks
    for e in examples:
        base = e["base"]
        for pool in ("fixed", "all"):
            for model in ("residual", "direct"):
                guard = e["results"][f"{pool}_{model}_guard"]
                expected = "residual_guard" if e["long"] else f"{model}_full"
                assert guard == e["results"][f"{pool}_{expected}"]
        e["metrics"] = {}
        for arm, ranks in e["results"].items():
            assert all(not rank or u for rank, u in zip(ranks, base["union"], strict=True))
            if arm.startswith("fixed") or arm == "bundled":
                assert list(map(bool, ranks)) == list(map(bool, base["hybrid"]))
            row = {"scores": {arm: dict(base, hybrid=ranks)}}
            e["metrics"][arm] = quality(row, e["q"], arm)


def report(examples):
    control = "fixed_residual_guard"
    for label in ("all", "holdout", *SUITES, "long", "short", "without IDQ", "rescued pool"):
        group = [e for e in examples if label in ("all", e["q"]["suite"], e["q"].get("split"),
                                                 "long" if e["long"] else "short")
                 or (label == "without IDQ" and e["q"]["mode"] != "idq")
                 or (label == "rescued pool" and any(e["base"]["union"]) and not any(e["base"]["hybrid"]))]
        if not group:
            continue
        print(label, len(group), "H50 H5 H1 MRR F1@5 nDCG10 H50+/- H5+/- vs refit")
        for arm in group[0]["metrics"]:
            metrics = [e["metrics"][arm] for e in group]
            def moves(key):
                ds = [m[key] - e["metrics"][control][key] for m, e in zip(metrics, group)]
                return f"{ds.count(1)}/{ds.count(-1)}"
            print(f"{arm:22}", *(sum(m[k] for m in metrics) for k in ("H50", "H5", "H1")),
                  *(f"{mean(m[k] for m in metrics):.5f}" for k in ("MRR", "F1@5", "nDCG10")),
                  moves("H50"), moves("H5"))
        if label in ("all", "holdout"):
            for arm in group[0]["metrics"]:
                if arm in ("bundled", control):
                    continue
                ci = paired_task_bootstrap(*[[(e["q"]["repo"], e["metrics"][a]["nDCG10"]) for e in group]
                                             for a in (arm, control)])
                print(arm, "nDCG10 vs refit, repository bootstrap",
                      *(round(ci[k], 5) for k in ("delta", "ci_lo", "ci_hi")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true", help="generate new paired Rust traces first")
    p.add_argument("--trace", type=Path, default=Path("target/ltr-bm25f/pools.jsonl"))
    p.add_argument("--baseline", type=Path, default=Path("target/bm25f/verified.jsonl"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.run:
        run(SUITES, args.trace, ltr=True)
    data, features, constraints = load(args.trace, args.baseline)
    evaluate(data, features, constraints, args.seed)
    report(data)
