#!/usr/bin/env python3
"""Run and evaluate the Phase 1 real-usage replay benchmark against `stage1_bench`.

Checks out each `(repo_root, base_commit)` cleanly into a temporary directory via
`git archive` (never touching working trees), shares per-repo `embcache.bin`,
runs the production `stage1_bench` worker, and reports:
  - MRR, MRR@10, S@1/3/5/10, Cov@20/50
  - Precision@5/10/20, Recall@5/10/20/50, F1@5/10/20
  - Graded nDCG@5/10 (edited files grade=2, read files grade=1)
  - Paired bootstrap resampling 95% CIs + two-sided p-values
  - Split strictly into `dev`, `holdout`, and `grep_fallback` slices.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import io
import json
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "target" / "stage1-bench" / "real-replay"
DEFAULT_WORKER = ROOT / "target" / "release" / "examples" / "stage1_bench"
VARIANTS = ("bm25", "semantic_hnsw", "semantic_exact", "hybrid_hnsw", "hybrid_exact")
_CHUNK_ID_RE = re.compile(r"^(.*):([0-9]+)-([0-9]+)$")


def chunk_path(doc_id: str) -> str:
    m = _CHUNK_ID_RE.match(doc_id)
    return m.group(1) if m else doc_id


def collapse_files(hits: list[str], top_chunks: int | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    sliced = hits if top_chunks is None else hits[:top_chunks]
    for h in sliced:
        p = chunk_path(h)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def cap_per_file(hits: list[str], cap: int, limit: int) -> list[str]:
    counts: dict[str, int] = defaultdict(int)
    out: list[str] = []
    for h in hits:
        p = chunk_path(h)
        if counts[p] < cap:
            counts[p] += 1
            out.append(h)
            if len(out) >= limit:
                break
    return out


def graded_ndcg_at(files: list[str], rel_map: dict[str, int], k: int) -> float:
    if not rel_map or k <= 0:
        return 0.0
    dcg = 0.0
    for i, p in enumerate(files[:k]):
        g = rel_map.get(p, 0)
        if g > 0:
            dcg += (2.0**g - 1.0) / math.log2(i + 2.0)
    grades = sorted((g for g in rel_map.values() if g > 0), reverse=True)
    idcg = sum((2.0**g - 1.0) / math.log2(i + 2.0) for i, g in enumerate(grades[:k]))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def query_metrics(hits: list[str], rel_map: dict[str, int], pool_depth: int = 20) -> dict[str, float]:
    refs = {p for p, g in rel_map.items() if g > 0}
    files_pool = collapse_files(hits, pool_depth)
    files_full = collapse_files(hits, None)

    first_rank = None
    for idx, p in enumerate(files_pool, 1):
        if p in refs:
            first_rank = idx
            break
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0
    mrr10 = (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0

    def chunk_prf(k: int) -> tuple[float, float, float]:
        if not refs or k <= 0:
            return 0.0, 0.0, 0.0
        found = {chunk_path(h) for h in hits[:k] if chunk_path(h) in refs}
        p = len(found) / k
        r = len(found) / len(refs)
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        return p, r, f1

    cp1, cr1, cf1_1 = chunk_prf(1)
    cp3, cr3, cf1_3 = chunk_prf(3)
    cp5, cr5, cf1_5 = chunk_prf(5)
    cp10, cr10, cf1_10 = chunk_prf(10)
    cp20, cr20, cf1_20 = chunk_prf(20)
    _, cr50, _ = chunk_prf(50)

    def hit_in_chunks(k: int) -> float:
        return 1.0 if any(chunk_path(h) in refs for h in hits[:k]) else 0.0

    return {
        "file_mrr": mrr,
        "file_mrr10": mrr10,
        "s1": hit_in_chunks(1),
        "s3": hit_in_chunks(3),
        "s5": hit_in_chunks(5),
        "s10": hit_in_chunks(10),
        "p5": cp5,
        "r5": cr5,
        "f1_5": cf1_5,
        "p10": cp10,
        "r10": cr10,
        "f1_10": cf1_10,
        "p20": cp20,
        "r20": cr20,
        "f1_20": cf1_20,
        "r50": cr50,
        "cov20": hit_in_chunks(20),
        "cov50": hit_in_chunks(50),
        "ndcg5": graded_ndcg_at(files_full, rel_map, 5),
        "ndcg10": graded_ndcg_at(files_full, rel_map, 10),
        "uniq5": float(len({chunk_path(h) for h in hits[:5]})),
    }


def paired_bootstrap(
    a_vals: list[float], b_vals: list[float], n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    assert len(a_vals) == len(b_vals)
    n = len(a_vals)
    if n == 0:
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0}
    diffs_obs = [a - b for a, b in zip(a_vals, b_vals)]
    delta = sum(diffs_obs) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs_obs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    extreme = sum(1 for d in boots if abs(d - delta) >= abs(delta))
    p_val = (extreme + 1.0) / (n_boot + 1.0)
    return {"delta": delta, "ci_lo": lo, "ci_hi": hi, "p_value": p_val}


def git_archive_extract(repo_root: str, commit: str, dest: Path) -> None:
    import os
    res = subprocess.run(
        ["git", "-C", repo_root, "archive", "--format=tar", commit],
        capture_output=True,
        check=True,
    )
    dest_resolved = str(dest.resolve())
    with tarfile.open(fileobj=io.BytesIO(res.stdout), mode="r:") as tf:
        members = []
        for m in tf.getmembers():
            if not (m.isreg() or m.isdir()):
                continue
            target = str((dest / m.name).resolve())
            if os.path.commonpath([dest_resolved, target]) != dest_resolved:
                raise ValueError(f"Unsafe archive path: {m.name}")
            members.append(m)
        tf.extractall(dest, members=members)


def run_replay(args: argparse.Namespace) -> Path:
    data_dir = Path(args.data_dir).resolve()
    queries_path = data_dir / "queries.jsonl"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    emb_cache_root = data_dir / "emb_cache"
    emb_cache_root.mkdir(parents=True, exist_ok=True)
    worker_bin = Path(args.worker).resolve()

    rows = [json.loads(l) for l in queries_path.open() if l.strip()]
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]

    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    task_order = sorted(by_task.keys(), key=lambda t: (by_task[t][0]["repo"], t))

    cmd = [str(worker_bin), "--depth", str(args.depth)]
    if args.ablate:
        cmd.append("--ablate")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    t0 = time.time()
    try:
        with raw_path.open("w") as out_f:
            for idx, task in enumerate(task_order, 1):
                trows = by_task[task]
                repo = trows[0]["repo"]
                repo_root = trows[0]["repo_root"]
                commit = trows[0]["base_commit"]
                cache_dir = emb_cache_root / repo.replace("/", "__")
                all_refs = sorted({p for r in trows for p in r["refs"]})
                req_queries = [
                    {
                        "id": r["id"],
                        "mode": r["split"],
                        "query": r["query"],
                        "path_glob": r.get("path_glob"),
                    }
                    for r in trows
                ]
                with tempfile.TemporaryDirectory(prefix=f"hips_real_snap_{task}_") as snap_tmp:
                    with tempfile.TemporaryDirectory(prefix=f"hips_real_idx_{task}_") as idx_tmp:
                        git_archive_extract(repo_root, commit, Path(snap_tmp))
                        req = {
                            "task": task,
                            "root": str(snap_tmp),
                            "index_dir": str(idx_tmp),
                            "cache_dir": str(cache_dir),
                            "refs": all_refs,
                            "queries": req_queries,
                        }
                        proc.stdin.write(json.dumps(req) + "\n")
                        proc.stdin.flush()
                        resp_line = proc.stdout.readline()
                        if not resp_line:
                            rc = proc.wait()
                            raise RuntimeError(f"stage1_bench exited prematurely ({rc}) on {task}")
                resp = json.loads(resp_line)
                resp["repo"] = repo
                out_f.write(json.dumps(resp) + "\n")
                out_f.flush()
                print(
                    f"[{idx:2d}/{len(task_order)}] {task:34s} docs={resp['num_docs']:5d} "
                    f"enc={resp['encoded']:4d} cache={resp['cached']:4d} "
                    f"refs={resp.get('refs_indexed','?')}/{resp.get('refs_total','?')} "
                    f"idx={resp['index_ms']:6.0f}ms elapsed={time.time()-t0:4.0f}s",
                    file=sys.stderr,
                )
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"stage1_bench exited with status {rc}")

    return raw_path


def evaluate_replay(raw_path: Path, queries_path: Path, out_dir: Path) -> None:
    meta_by_id = {r["id"]: r for r in (json.loads(l) for l in queries_path.open() if l.strip())}
    records: list[dict] = []
    for line in raw_path.open():
        if not line.strip():
            continue
        trec = json.loads(line)
        for qres in trec["results"]:
            m = meta_by_id.get(qres["id"])
            if not m:
                continue
            rec = dict(qres)
            rec["split"] = m["split"]
            rec["repo"] = m["repo"]
            rec["used_grep_fallback"] = m["used_grep_fallback"]
            rec["rel_map"] = {p: int(g) for p, g in m["qrels"]}
            records.append(rec)

    # Discover all variants present in raw records (baseline + any --ablate t1_* variants).
    extra_vars: list[str] = []
    if records:
        for k, v in records[0].items():
            if k not in VARIANTS and isinstance(v, dict) and "hits" in v:
                extra_vars.append(k)
    all_variants = list(VARIANTS) + sorted(extra_vars)

    slices = {
        "dev": [r for r in records if r["split"] == "dev"],
        "holdout": [r for r in records if r["split"] == "holdout"],
        "scoped": [r for r in records if r.get("path_glob")],
        "grep_fallback": [r for r in records if r["used_grep_fallback"]],
        "all": records,
    }

    lines = ["# Real-Usage Replay & Tier-1 Stage-1 Ablation Report", ""]
    summary: dict = {"slices": {}, "bootstrap": {}, "latency_ms": {}, "file_cap_sim": {}}

    for sname, srows in slices.items():
        if not srows:
            continue
        summary["slices"][sname] = {}
        lines.append(f"## Slice: `{sname}` (n={len(srows)})")
        lines.append("")
        lines.append(
            "| Variant | MRR@20 | S@1 | S@3 | S@5 | S@10 | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | P@20 | R@20 | F1@20 | R@50 | Cov@20 | Cov@50 | nDCG@5 | nDCG@10 | UniqF@5 | p50 ms |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        per_var: dict[str, list[dict[str, float]]] = {}
        for var in all_variants:
            ms = [query_metrics(r.get(var, {"hits": []})["hits"], r["rel_map"]) for r in srows]
            per_var[var] = ms
            agg = {k: sum(x[k] for x in ms) / len(ms) for k in ms[0].keys()}
            agg["n"] = len(ms)
            lat = sorted(float(r.get(var, {}).get("total_ms", 0.0)) for r in srows)
            p50_ms = lat[len(lat) // 2] if lat else 0.0
            agg["p50_ms"] = p50_ms
            summary["slices"][sname][var] = agg
            lines.append(
                f"| `{var}` | {agg['file_mrr']:.4f} | {agg['s1']:.4f} | {agg['s3']:.4f} | {agg['s5']:.4f} | {agg['s10']:.4f} | "
                f"{agg['p5']:.4f} | {agg['r5']:.4f} | {agg['f1_5']:.4f} | "
                f"{agg['p10']:.4f} | {agg['r10']:.4f} | {agg['f1_10']:.4f} | "
                f"{agg['p20']:.4f} | {agg['r20']:.4f} | {agg['f1_20']:.4f} | {agg['r50']:.4f} | "
                f"{agg['cov20']:.4f} | {agg['cov50']:.4f} | {agg['ndcg5']:.4f} | {agg['ndcg10']:.4f} | {agg['uniq5']:.2f} | {p50_ms:.2f} |"
            )
        lines.append("")

        # Offline file-cap simulation on hybrid_hnsw.
        summary["file_cap_sim"][sname] = {}
        for cap in (1, 2):
            ms = [query_metrics(cap_per_file(r["hybrid_hnsw"]["hits"], cap, 50), r["rel_map"]) for r in srows]
            agg = {k: sum(x[k] for x in ms) / len(ms) for k in ms[0].keys()}
            summary["file_cap_sim"][sname][f"cap_{cap}"] = agg

        if sname in ("dev", "holdout"):
            lines.append(f"### Paired Bootstrap vs `hybrid_hnsw` (`{sname}`)")
            lines.append("")
            lines.append("| Variant | MRR delta (95% CI, p) | F1@5 delta (95% CI, p) | nDCG@10 delta (95% CI, p) | R@20 delta (95% CI, p) |")
            lines.append("|---|---|---|---|---|")
            base = per_var["hybrid_hnsw"]
            summary["bootstrap"][sname] = {}
            for var in all_variants:
                if var == "hybrid_hnsw":
                    continue
                other = per_var[var]
                b_mrr = paired_bootstrap([x["file_mrr"] for x in other], [x["file_mrr"] for x in base])
                b_f5 = paired_bootstrap([x["f1_5"] for x in other], [x["f1_5"] for x in base])
                b_n10 = paired_bootstrap([x["ndcg10"] for x in other], [x["ndcg10"] for x in base])
                b_r20 = paired_bootstrap([x["r20"] for x in other], [x["r20"] for x in base])
                summary["bootstrap"][sname][var] = {"mrr": b_mrr, "f1_5": b_f5, "ndcg10": b_n10, "r20": b_r20}
                lines.append(
                    f"| `{var}` | {b_mrr['delta']:+.4f} [{b_mrr['ci_lo']:+.4f}, {b_mrr['ci_hi']:+.4f}] p={b_mrr['p_value']:.4f} | "
                    f"{b_f5['delta']:+.4f} [{b_f5['ci_lo']:+.4f}, {b_f5['ci_hi']:+.4f}] p={b_f5['p_value']:.4f} | "
                    f"{b_n10['delta']:+.4f} [{b_n10['ci_lo']:+.4f}, {b_n10['ci_hi']:+.4f}] p={b_n10['p_value']:.4f} | "
                    f"{b_r20['delta']:+.4f} [{b_r20['ci_lo']:+.4f}, {b_r20['ci_hi']:+.4f}] p={b_r20['p_value']:.4f} |"
                )
            lines.append("")

    # Print offline file-cap summary table.
    lines.append("## Offline File-Cap Simulation on `hybrid_hnsw`")
    lines.append("")
    lines.append("| Config | Slice | MRR@20 | S@1 | S@3 | S@5 | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | R@20 | nDCG@5 | nDCG@10 | UniqF@5 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sname, cmap in summary["file_cap_sim"].items():
        for cfg, m in cmap.items():
            lines.append(
                f"| `{cfg}` | `{sname}` | {m['file_mrr']:.4f} | {m['s1']:.4f} | {m['s3']:.4f} | {m['s5']:.4f} | "
                f"{m['p5']:.4f} | {m['r5']:.4f} | {m['f1_5']:.4f} | "
                f"{m['p10']:.4f} | {m['r10']:.4f} | {m['f1_10']:.4f} | "
                f"{m['r20']:.4f} | {m['ndcg5']:.4f} | {m['ndcg10']:.4f} | {m['uniq5']:.2f} |"
            )
    lines.append("")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report)
    print(report)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run/evaluate Phase 1 real-usage replay benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--data-dir", default=str(DEFAULT_DIR))
    p_run.add_argument("--out-dir", default=None)
    p_run.add_argument("--worker", default=str(DEFAULT_WORKER))
    p_run.add_argument("--split", default="all", choices=("all", "dev", "holdout"))
    p_run.add_argument("--depth", type=int, default=50)
    p_run.add_argument("--ablate", action="store_true")

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--data-dir", default=str(DEFAULT_DIR))
    p_rep.add_argument("--raw", default=None)

    args = ap.parse_args()
    data_dir = Path(args.data_dir).resolve()
    if args.cmd == "run":
        raw_path = run_replay(args)
        evaluate_replay(raw_path, data_dir / "queries.jsonl", raw_path.parent)
    else:
        raw_path = Path(args.raw).resolve() if args.raw else data_dir / "raw.jsonl"
        evaluate_replay(raw_path, data_dir / "queries.jsonl", raw_path.parent)


if __name__ == "__main__":
    main()
