#!/usr/bin/env python3
"""Production-faithful Stage-1 retrieval benchmark runner and evaluator.

Drives `target/release/examples/stage1_bench` (which runs the exact production
`hips` pipeline: `repo::walk` -> tree-sitter `chunk_files` -> segmented
`RepoIndexer::build()` -> per-segment HNSW + `embcache.bin`) over repository
snapshots, and computes unified retrieval metrics matching `src/eval.rs`.

Usage:
  python3 scripts/bench_stage1.py run --limit 4
  python3 scripts/bench_stage1.py run --out-dir target/stage1-bench/oss-issues-prod
  python3 scripts/bench_stage1.py report --raw target/stage1-bench/oss-issues-prod/raw.jsonl
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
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
DEFAULT_QUERIES = ROOT / "benchmarks" / "oss-issues" / "queries.jsonl"
DEFAULT_SNAPSHOTS = ROOT / "target" / "horizon-rerank" / "snapshots"
DEFAULT_WORKER = ROOT / "target" / "release" / "examples" / "stage1_bench"
DEFAULT_OUT_DIR = ROOT / "target" / "stage1-bench" / "oss-issues-prod"

MIN_REPO_QUERIES = 10
VARIANTS = ("bm25", "semantic_hnsw", "semantic_exact", "hybrid_hnsw", "hybrid_exact")

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_AI_DETAILS_BLOCK = re.compile(
    r"<details>\s*<summary>\s*AI transcript\s*</summary>.*?</details>",
    re.DOTALL | re.IGNORECASE,
)
_CHECKLIST_SECTION = re.compile(
    r"^##+\s*(Checklist|Type of changes)\s*\n(?:\s*[-*]\s*\[[ xX]?\]\s*.*\n?)*",
    re.MULTILINE | re.IGNORECASE,
)
_BOILERPLATE_HEADING = re.compile(
    r"^##+\s*(Checklist|AI Disclaimer|Pull Request|Type of changes|Description)\s*$",
    re.MULTILINE | re.IGNORECASE,
)
_PR_TEMPLATE_LINE = re.compile(
    r"^\s*(Discussion:\s*$|Codex with GPT[^\n]*|I have read the .*|Please submit your .*)$",
    re.MULTILINE | re.IGNORECASE,
)
_MULTI_BLANK = re.compile(r"\n{3,}")
_CHUNK_ID_RE = re.compile(r"^(.*):([0-9]+)-([0-9]+)$")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_.-]+")


def clean_issue(text: str) -> str:
    """Strip GitHub PR template boilerplate while preserving technical blocks & stack traces."""
    s = text.replace("\r\n", "\n")
    s = _HTML_COMMENT.sub("", s)
    s = _AI_DETAILS_BLOCK.sub("", s)
    s = _CHECKLIST_SECTION.sub("", s)
    s = _BOILERPLATE_HEADING.sub("", s)
    s = _PR_TEMPLATE_LINE.sub("", s)
    s = _MULTI_BLANK.sub("\n\n", s).strip()
    return s if s else text.strip()


def issue_title(text: str) -> str:
    """Extract first non-empty line (PR/issue title)."""
    for line in text.replace("\r\n", "\n").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return text.strip()


def chunk_path(doc_id: str) -> str:
    """Match `src/repo.rs::parse_id` and `src/eval.rs::chunk_path`."""
    m = _CHUNK_ID_RE.match(doc_id)
    return m.group(1) if m else doc_id


def collapse_files(hits: list[str], top_chunks: int | None = None) -> list[str]:
    """Collapse chunk hits to unique file paths in rank order."""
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
    """Keep at most `cap` chunks per unique file, preserving rank order."""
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


def load_queries(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def detect_polluted_idqs(rows: list[dict]) -> set[str]:
    """Flag IDQ queries containing tokens present only in stripped PR boilerplate."""
    issues = {r["task"]: r["query"] for r in rows if r["mode"] == "issue"}
    polluted: set[str] = set()
    for r in rows:
        if r["mode"] != "idq":
            continue
        raw_issue = issues.get(r["task"])
        if not raw_issue:
            continue
        raw_toks = {t.lower() for t in _TOKEN_RE.findall(raw_issue)}
        clean_toks = {t.lower() for t in _TOKEN_RE.findall(clean_issue(raw_issue))}
        boilerplate_only = raw_toks - clean_toks
        idq_toks = {t.lower() for t in _TOKEN_RE.findall(r["query"])}
        if idq_toks & boilerplate_only:
            polluted.add(r["id"])
    return polluted


def build_task_queries(task_rows: list[dict], add_cleaned_slices: bool) -> list[dict]:
    """Build query list sent to stage1_bench for a single task."""
    out: list[dict] = []
    for r in task_rows:
        out.append(
            {
                "id": r["id"],
                "mode": r["mode"],
                "query": r["query"],
                "path_glob": r.get("path_glob"),
            }
        )
        if add_cleaned_slices and r["mode"] == "issue":
            out.append(
                {
                    "id": f"{r['task']}:issue_clean",
                    "mode": "issue_clean",
                    "query": clean_issue(r["query"]),
                    "path_glob": r.get("path_glob"),
                }
            )
            out.append(
                {
                    "id": f"{r['task']}:issue_title",
                    "mode": "issue_title",
                    "query": issue_title(r["query"]),
                    "path_glob": r.get("path_glob"),
                }
            )
    return out


def safe_extract_tar(tgz_path: Path, dest: Path, expected_commit: str | None = None) -> None:
    """Safely extract snapshot tarball into dest, rejecting links/traversal and verifying PAX commit."""
    dest_resolved = str(dest.resolve())
    with tarfile.open(tgz_path, "r:gz") as tf:
        pax_commit = tf.pax_headers.get("comment") if getattr(tf, "pax_headers", None) else None
        if expected_commit and pax_commit and pax_commit.strip() != expected_commit.strip():
            raise ValueError(
                f"Snapshot {tgz_path.name} commit mismatch: tar has {pax_commit!r}, expected {expected_commit!r}"
            )
        safe_members = []
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                continue
            target = str((dest / member.name).resolve())
            if os.path.commonpath([dest_resolved, target]) != dest_resolved:
                raise ValueError(f"Unsafe tar member path: {member.name}")
            safe_members.append(member)
        tf.extractall(dest, members=safe_members)


def compute_run_signature(queries_path: Path, worker_bin: Path, args: argparse.Namespace) -> dict:
    q_sha = hashlib.sha256(queries_path.read_bytes()).hexdigest()[:16]
    w_stat = worker_bin.stat()
    s15_enabled = bool(getattr(args, "s15", False)) or (
        os.environ.get("HIPS_BENCH_S15", "") not in ("", "0")
    )
    fusion_enabled = os.environ.get("HIPS_BENCH_FUSION", "") not in ("", "0")
    ltr_trace_enabled = os.environ.get("HIPS_BENCH_LTR_TRACE", "") not in ("", "0")
    return {
        "queries_sha16": q_sha,
        "depth": args.depth,
        "no_clean_slices": bool(args.no_clean_slices),
        "ablate": bool(getattr(args, "ablate", False)),
        "s15": s15_enabled,
        "fusion": fusion_enabled,
        "ltr_trace": ltr_trace_enabled,
        "worker_size": w_stat.st_size,
        "worker_mtime_ns": w_stat.st_mtime_ns,
    }


def run_benchmark(args: argparse.Namespace) -> Path:
    if args.depth < 20:
        raise SystemExit(f"--depth must be >= 20 (got {args.depth})")
    queries_path = Path(args.queries).resolve()
    snapshots_dir = Path(args.snapshots).resolve()
    worker_bin = Path(args.worker).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    manifest_path = out_dir / "run_manifest.json"
    emb_cache_root = (
        Path(args.emb_cache_dir).resolve()
        if getattr(args, "emb_cache_dir", None)
        else (out_dir / "emb_cache")
    )
    emb_cache_root.mkdir(parents=True, exist_ok=True)

    if not worker_bin.exists():
        raise SystemExit(
            f"Worker binary missing: {worker_bin}\n"
            "Build with: CCACHE_DISABLE=1 cargo build --release --offline "
            "--features semantic --example stage1_bench"
        )

    sig = compute_run_signature(queries_path, worker_bin, args)
    rows = load_queries(queries_path)
    by_task: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    # Validate label consistency within each task.
    for task, trows in by_task.items():
        ref_sets = {tuple(sorted(r["refs"])) for r in trows}
        if len(ref_sets) != 1:
            raise ValueError(f"Task {task} has inconsistent refs across queries: {ref_sets}")

    # Sort tasks grouped by repo so embcache.bin stays warm across snapshots of the same repo.
    task_order = sorted(
        by_task.keys(),
        key=lambda t: (by_task[t][0]["repo"], t),
    )
    if args.limit is not None:
        task_order = task_order[: args.limit]

    done_tasks: set[str] = set()
    if args.resume and raw_path.exists():
        if not manifest_path.exists():
            raise SystemExit(
                f"Refusing --resume: {raw_path} exists without {manifest_path}; "
                "cannot verify matching run configuration."
            )
        prev_sig = json.loads(manifest_path.read_text())
        if prev_sig != sig:
            raise SystemExit(
                f"Refusing --resume: run configuration changed.\n"
                f"Previous: {prev_sig}\nCurrent:  {sig}"
            )
        with raw_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done_tasks.add(rec["task"])
        print(f"Resuming: {len(done_tasks)} tasks already completed in {raw_path}", file=sys.stderr)
    else:
        if raw_path.exists():
            raw_path.unlink()
        manifest_path.write_text(json.dumps(sig, indent=2) + "\n")

    pending = [t for t in task_order if t not in done_tasks]
    if not pending:
        print("All requested tasks already completed.", file=sys.stderr)
        return raw_path

    worker_cmd = [str(worker_bin), "--depth", str(args.depth)]
    if getattr(args, "ablate", False):
        worker_cmd.append("--ablate")
    if getattr(args, "s15", False):
        worker_cmd.append("--s15")
    proc = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    t0 = time.time()
    try:
        with raw_path.open("a") as out_f:
            for idx, task in enumerate(pending, 1):
                task_rows = by_task[task]
                repo = task_rows[0]["repo"]
                base_commit = task_rows[0].get("base_commit")
                task_refs = sorted(set(task_rows[0]["refs"]))
                repo_slug = repo.replace("/", "__")
                tgz_path = snapshots_dir / f"{task}.tgz"
                if not tgz_path.exists():
                    raise FileNotFoundError(f"Snapshot tarball not found: {tgz_path}")

                req_queries = build_task_queries(task_rows, add_cleaned_slices=not args.no_clean_slices)
                cache_dir = emb_cache_root / repo_slug

                with tempfile.TemporaryDirectory(prefix=f"hips_snap_{task}_") as snap_tmp:
                    with tempfile.TemporaryDirectory(prefix=f"hips_idx_{task}_") as idx_tmp:
                        snap_root = Path(snap_tmp)
                        safe_extract_tar(tgz_path, snap_root, expected_commit=base_commit)

                        req = {
                            "task": task,
                            "root": str(snap_root),
                            "index_dir": str(idx_tmp),
                            "cache_dir": str(cache_dir),
                            "refs": task_refs,
                            "queries": req_queries,
                        }
                        proc.stdin.write(json.dumps(req) + "\n")
                        proc.stdin.flush()

                        resp_line = proc.stdout.readline()
                        if not resp_line:
                            rc = proc.wait()
                            raise RuntimeError(f"stage1_bench exited prematurely (code {rc}) on task {task}")

                resp = json.loads(resp_line)
                resp["repo"] = repo
                out_f.write(json.dumps(resp) + "\n")
                out_f.flush()

                elapsed = time.time() - t0
                rate = idx / max(elapsed, 1e-6)
                eta_s = (len(pending) - idx) / max(rate, 1e-6)
                print(
                    f"[{idx:3d}/{len(pending)}] {task:20s} ({repo}) "
                    f"docs={resp['num_docs']:5d} enc={resp['encoded']:4d} cache={resp['cached']:4d} "
                    f"refs={resp.get('refs_indexed','?')}/{resp.get('refs_total','?')} "
                    f"idx={resp['index_ms']:6.0f}ms chunker={resp['chunker']} eta={eta_s:5.0f}s",
                    file=sys.stderr,
                )
    finally:
        if proc.stdin:
            proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"stage1_bench exited with status {rc}")

    return raw_path


def _prf_at(files: list[str], refs: set[str], k: int) -> tuple[float, float, float]:
    """Precision@k, Recall@k, F1@k on a deduplicated file list."""
    if not refs or k <= 0:
        return 0.0, 0.0, 0.0
    hits = sum(1 for p in files[:k] if p in refs)
    p = hits / k
    r = hits / len(refs)
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
    return p, r, f1


def _ndcg_at(files: list[str], refs: set[str], k: int) -> float:
    """Binary-relevance nDCG@k on a deduplicated file list (matching src/eval.rs)."""
    if not refs or k <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2.0) for i, p in enumerate(files[:k]) if p in refs)
    ideal_hits = min(len(refs), k)
    idcg = sum(1.0 / math.log2(i + 2.0) for i in range(ideal_hits))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def query_metrics(hits: list[str], refs: set[str], pool_depth: int = 20) -> dict[str, float]:
    """Compute per-query Precision, Recall, F1, nDCG, MRR, Success, and Coverage metrics."""
    # File-level collapsed metrics over top `pool_depth` raw chunks (matching src/eval.rs::evaluate_files).
    files_pool = collapse_files(hits, pool_depth)
    files_full = collapse_files(hits, None)
    first_file_rank = None
    for idx, p in enumerate(files_pool, 1):
        if p in refs:
            first_file_rank = idx
            break

    file_mrr = (1.0 / first_file_rank) if first_file_rank is not None else 0.0
    file_mrr10 = (1.0 / first_file_rank) if (first_file_rank is not None and first_file_rank <= 10) else 0.0

    # Unique-file Precision@k, Recall@k, F1@k, nDCG@k (collapsed in rank order).
    p1, r1, f1_1 = _prf_at(files_full, refs, 1)
    p3, r3, f1_3 = _prf_at(files_full, refs, 3)
    p5, r5, f1_5 = _prf_at(files_full, refs, 5)
    p10, r10, f1_10 = _prf_at(files_full, refs, 10)
    p20, r20, f1_20 = _prf_at(files_full, refs, 20)
    _, r50, _ = _prf_at(files_full, refs, 50)
    ndcg5 = _ndcg_at(files_full, refs, 5)
    ndcg10 = _ndcg_at(files_full, refs, 10)

    # Raw chunk-budget Precision@k / Recall@k / F1@k (same unique-file unit for both P and R:
    # duplicate chunks of a relevant file never inflate precision; duplicates waste slots).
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

    # Raw chunk-budget hit rates (at least 1 relevant file in top-k chunks).
    def hit_in_chunks(k: int) -> float:
        return 1.0 if any(chunk_path(h) in refs for h in hits[:k]) else 0.0

    chunk_s1 = hit_in_chunks(1)
    chunk_s3 = hit_in_chunks(3)
    chunk_s5 = hit_in_chunks(5)
    chunk_s10 = hit_in_chunks(10)
    cov20 = hit_in_chunks(20)
    cov50 = hit_in_chunks(50)

    uniq3 = len({chunk_path(h) for h in hits[:3]})
    uniq5 = len({chunk_path(h) for h in hits[:5]})
    uniq10 = len({chunk_path(h) for h in hits[:10]})

    return {
        "p1": p1,
        "r1": r1,
        "f1_1": f1_1,
        "p3": p3,
        "r3": r3,
        "f1_3": f1_3,
        "p5": p5,
        "r5": r5,
        "f1_5": f1_5,
        "p10": p10,
        "r10": r10,
        "f1_10": f1_10,
        "p20": p20,
        "r20": r20,
        "f1_20": f1_20,
        "r50": r50,
        "ndcg5": ndcg5,
        "ndcg10": ndcg10,
        "cp1": cp1,
        "cr1": cr1,
        "cf1_1": cf1_1,
        "cp3": cp3,
        "cr3": cr3,
        "cf1_3": cf1_3,
        "cp5": cp5,
        "cr5": cr5,
        "cf1_5": cf1_5,
        "cp10": cp10,
        "cr10": cr10,
        "cf1_10": cf1_10,
        "cp20": cp20,
        "cr20": cr20,
        "cf1_20": cf1_20,
        "cr50": cr50,
        "file_mrr": file_mrr,
        "file_mrr10": file_mrr10,
        "chunk_s1": chunk_s1,
        "chunk_s3": chunk_s3,
        "chunk_s5": chunk_s5,
        "chunk_s10": chunk_s10,
        "cov20": cov20,
        "cov50": cov50,
        "uniq3": float(uniq3),
        "uniq5": float(uniq5),
        "uniq10": float(uniq10),
    }


def aggregate_metrics(per_query: list[tuple[str, str, dict[str, float]]]) -> dict:
    """Aggregate list of (task, repo, metrics_dict)."""
    n = len(per_query)
    if n == 0:
        return {"n": 0}
    keys = list(per_query[0][2].keys())
    out: dict = {"n": n}
    for k in keys:
        out[k] = sum(m[k] for _, _, m in per_query) / n

    # Repo-macro MRR excluding tiny repos (< MIN_REPO_QUERIES).
    by_repo: dict[str, list[float]] = defaultdict(list)
    for _, repo, m in per_query:
        by_repo[repo].append(m["file_mrr"])
    eligible = {r: vals for r, vals in by_repo.items() if len(vals) >= MIN_REPO_QUERIES}
    excluded = {r: len(vals) for r, vals in by_repo.items() if len(vals) < MIN_REPO_QUERIES}
    if eligible:
        out["repo_macro_mrr"] = sum(sum(v) / len(v) for v in eligible.values()) / len(eligible)
        out["repo_macro_fallback"] = False
    else:
        out["repo_macro_mrr"] = sum(sum(v) / len(v) for v in by_repo.values()) / len(by_repo)
        out["repo_macro_fallback"] = True
    out["repo_macro_excluded"] = excluded
    out["by_repo_mrr"] = {r: sum(v) / len(v) for r, v in sorted(by_repo.items())}
    out["by_repo_n"] = {r: len(v) for r, v in sorted(by_repo.items())}
    return out


def paired_task_bootstrap(
    a_items: list[tuple[str, float]],
    b_items: list[tuple[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI for mean(A) - mean(B) resampled at task level."""
    assert len(a_items) == len(b_items)
    by_task: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for (ta, va), (tb, vb) in zip(a_items, b_items):
        assert ta == tb
        by_task[ta].append((va, vb))
    tasks = sorted(by_task.keys())
    if not tasks:
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}

    obs_a = [v for _, v in a_items]
    obs_b = [v for _, v in b_items]
    delta = (sum(obs_a) - sum(obs_b)) / len(obs_a)

    rng = random.Random(seed)
    diffs: list[float] = []
    n_tasks = len(tasks)
    for _ in range(n_boot):
        s_diff = 0.0
        cnt = 0
        for _ in range(n_tasks):
            t = tasks[rng.randrange(n_tasks)]
            for va, vb in by_task[t]:
                s_diff += va - vb
                cnt += 1
        diffs.append(s_diff / cnt)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    # Null-centered two-sided paired bootstrap p-value (never reports p=0).
    extreme = sum(1 for d in diffs if abs(d - delta) >= abs(delta))
    p_val = (extreme + 1.0) / (n_boot + 1.0)
    return {"delta": delta, "ci_lo": lo, "ci_hi": hi, "p_value": p_val}


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p / 100.0 * len(s))) - 1))
    return s[idx]


def evaluate_raw(raw_path: Path, queries_path: Path, out_dir: Path) -> dict:
    q_rows = load_queries(queries_path)
    refs_by_task: dict[str, set[str]] = {}
    repo_by_task: dict[str, str] = {}
    for r in q_rows:
        refs_by_task[r["task"]] = set(r["refs"])
        repo_by_task[r["task"]] = r["repo"]
    polluted_idqs = detect_polluted_idqs(q_rows)

    # Flatten raw task records into per-query records.
    records: list[dict] = []
    task_stats: list[dict] = []
    with raw_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            trec = json.loads(line)
            task = trec["task"]
            repo = trec.get("repo") or repo_by_task.get(task, "unknown")
            refs = refs_by_task.get(task, set())
            task_stats.append(
                {
                    "task": task,
                    "repo": repo,
                    "num_docs": trec["num_docs"],
                    "num_files": trec["num_files"],
                    "encoded": trec["encoded"],
                    "cached": trec["cached"],
                    "refs_indexed": trec.get("refs_indexed", 0),
                    "refs_total": trec.get("refs_total", 0),
                    "index_ms": trec["index_ms"],
                    "chunker": trec["chunker"],
                }
            )
            for qres in trec["results"]:
                if not refs:
                    continue
                qres = dict(qres)
                qres["task"] = task
                qres["repo"] = repo
                qres["refs"] = refs
                records.append(qres)

    slices: dict[str, list[dict]] = {
        "all_raw": [r for r in records if r["mode"] in ("issue", "idq", "agent")],
        "issue_raw": [r for r in records if r["mode"] == "issue"],
        "issue_clean": [r for r in records if r["mode"] == "issue_clean"],
        "issue_title": [r for r in records if r["mode"] == "issue_title"],
        "idq_all": [r for r in records if r["mode"] == "idq"],
        "idq_clean": [r for r in records if r["mode"] == "idq" and r["id"] not in polluted_idqs],
        "agent": [r for r in records if r["mode"] == "agent"],
    }

    summary: dict = {
        "raw_path": str(raw_path),
        "n_tasks": len(task_stats),
        "chunker_versions": sorted({t["chunker"] for t in task_stats}),
        "total_docs_indexed": sum(t["num_docs"] for t in task_stats),
        "total_encoded": sum(t["encoded"] for t in task_stats),
        "total_cached": sum(t["cached"] for t in task_stats),
        "refs_indexed": sum(t.get("refs_indexed", 0) for t in task_stats),
        "refs_total": sum(t.get("refs_total", 0) for t in task_stats),
        "mean_index_ms": statistics.mean(t["index_ms"] for t in task_stats) if task_stats else 0.0,
        "polluted_idq_count": len(polluted_idqs),
        "hnsw_stats": {},
        "slices": {},
        "bootstrap_vs_hybrid_hnsw": {},
        "hnsw_vs_exact_overlap": {},
        "file_cap_sim": {},
        "union_pools": {},
        "latency_ms": {},
    }

    # Summarize HNSW graph engagement vs exact segments on all_raw.
    raw_rows = slices["all_raw"]
    if raw_rows:
        g_segs = sum((r["hybrid_hnsw"].get("vector_stats") or {}).get("graph_segments", 0) for r in raw_rows)
        e_segs = sum((r["hybrid_hnsw"].get("vector_stats") or {}).get("exact_segments", 0) for r in raw_rows)
        g_fb = sum((r["hybrid_hnsw"].get("vector_stats") or {}).get("graph_fallbacks", 0) for r in raw_rows)
        q_with_graph = sum(
            1 for r in raw_rows if ((r["hybrid_hnsw"].get("vector_stats") or {}).get("graph_segments", 0) > 0)
        )
        summary["hnsw_stats"] = {
            "queries_with_graph": q_with_graph,
            "total_queries": len(raw_rows),
            "graph_segments": g_segs,
            "exact_segments": e_segs,
            "graph_fallbacks": g_fb,
        }

    # Discover all variants present in raw_rows (baseline + any --ablate variants).
    extra_vars: set[str] = set()
    for r in raw_rows:
        for k, v in r.items():
            if k not in VARIANTS and isinstance(v, dict) and "hits" in v:
                extra_vars.add(k)
    all_variants = list(VARIANTS) + sorted(extra_vars)

    # Main metrics per slice and variant.
    per_slice_variant_items: dict[tuple[str, str], list[tuple[str, str, dict[str, float]]]] = {}
    for sname, srows in slices.items():
        if not srows:
            continue
        summary["slices"][sname] = {}
        for var in all_variants:
            if not all(var in r for r in srows):
                continue
            items = [
                (r["task"], r["repo"], query_metrics(r[var]["hits"], r["refs"], pool_depth=20))
                for r in srows
            ]
            per_slice_variant_items[(sname, var)] = items
            summary["slices"][sname][var] = aggregate_metrics(items)

    # Paired bootstrap CIs vs hybrid_hnsw on key slices.
    for sname in ("all_raw", "issue_raw", "issue_clean", "issue_title", "idq_all", "idq_clean", "agent"):
        if (sname, "hybrid_hnsw") not in per_slice_variant_items:
            continue
        base = per_slice_variant_items[(sname, "hybrid_hnsw")]
        summary["bootstrap_vs_hybrid_hnsw"][sname] = {}
        for var in all_variants:
            if var == "hybrid_hnsw" or (sname, var) not in per_slice_variant_items:
                continue
            other = per_slice_variant_items[(sname, var)]
            summary["bootstrap_vs_hybrid_hnsw"][sname][var] = {
                "file_mrr": paired_task_bootstrap(
                    [(t, m["file_mrr"]) for t, _, m in other],
                    [(t, m["file_mrr"]) for t, _, m in base],
                ),
                "f1_5": paired_task_bootstrap(
                    [(t, m["cf1_5"]) for t, _, m in other],
                    [(t, m["cf1_5"]) for t, _, m in base],
                ),
                "ndcg10": paired_task_bootstrap(
                    [(t, m["ndcg10"]) for t, _, m in other],
                    [(t, m["ndcg10"]) for t, _, m in base],
                ),
                "cov20": paired_task_bootstrap(
                    [(t, m["cov20"]) for t, _, m in other],
                    [(t, m["cov20"]) for t, _, m in base],
                ),
            }

    # HNSW vs Exact chunk overlap on all_raw.
    if raw_rows:
        sem_overlaps = []
        hyb_overlaps = []
        for r in raw_rows:
            sh = set(r["semantic_hnsw"]["hits"][:20])
            se = set(r["semantic_exact"]["hits"][:20])
            hh = set(r["hybrid_hnsw"]["hits"][:20])
            he = set(r["hybrid_exact"]["hits"][:20])
            if se:
                sem_overlaps.append(len(sh & se) / len(se))
            if he:
                hyb_overlaps.append(len(hh & he) / len(he))
        summary["hnsw_vs_exact_overlap"] = {
            "semantic_top20_recall": sum(sem_overlaps) / max(len(sem_overlaps), 1),
            "hybrid_top20_recall": sum(hyb_overlaps) / max(len(hyb_overlaps), 1),
        }

    # Offline simulation of per-file chunk capping on hybrid_hnsw.
    for cap in (1, 2):
        summary["file_cap_sim"][f"cap_{cap}"] = {}
        for sname in ("all_raw", "issue_clean", "idq_clean", "agent"):
            srows = slices.get(sname, [])
            if not srows:
                continue
            items = [
                (
                    r["task"],
                    r["repo"],
                    query_metrics(cap_per_file(r["hybrid_hnsw"]["hits"], cap, 50), r["refs"], pool_depth=20),
                )
                for r in srows
            ]
            summary["file_cap_sim"][f"cap_{cap}"][sname] = aggregate_metrics(items)

    # Weight-free BM25 U Semantic pool coverage (on real production tree-sitter chunks).
    union_configs = [
        ("bm25_10_U_sem_10_raw", 10, 10, None, "semantic_hnsw"),
        ("bm25_15_U_sem_20_cap1_hnsw", 15, 20, 1, "semantic_hnsw"),
        ("bm25_15_U_sem_20_cap2_hnsw", 15, 20, 2, "semantic_hnsw"),
        ("bm25_20_U_sem_25_cap1_hnsw", 20, 25, 1, "semantic_hnsw"),
        ("bm25_15_U_sem_20_cap1_exact", 15, 20, 1, "semantic_exact"),
    ]
    for uname, nb, ns, cap, sem_var in union_configs:
        summary["union_pools"][uname] = {}
        for sname in ("all_raw", "issue_raw", "issue_clean", "idq_all", "idq_clean", "agent"):
            srows = slices.get(sname, [])
            if not srows:
                continue
            covs = []
            sizes = []
            for r in srows:
                b_hits = r["bm25"]["hits"]
                s_hits = r[sem_var]["hits"]
                if cap is not None:
                    b_hits = cap_per_file(b_hits, cap, nb)
                    s_hits = cap_per_file(s_hits, cap, ns)
                else:
                    b_hits = b_hits[:nb]
                    s_hits = s_hits[:ns]
                pool = list(dict.fromkeys(b_hits + s_hits))
                sizes.append(len(pool))
                covs.append(1.0 if any(chunk_path(h) in r["refs"] for h in pool) else 0.0)
            summary["union_pools"][uname][sname] = {
                "n": len(srows),
                "coverage": sum(covs) / len(covs),
                "avg_chunks": sum(sizes) / len(sizes),
            }

    # Latency percentiles on all_raw.
    if raw_rows:
        enc_ms = [r["encode_ms"] for r in raw_rows]
        summary["latency_ms"]["encode_query"] = {
            "p50": percentile(enc_ms, 50),
            "p90": percentile(enc_ms, 90),
        }
        if all("encode_clean_ms" in r for r in raw_rows):
            enc_clean_ms = [r["encode_clean_ms"] for r in raw_rows]
            summary["latency_ms"]["encode_clean_query"] = {
                "p50": percentile(enc_clean_ms, 50),
                "p90": percentile(enc_clean_ms, 90),
            }
        for var in all_variants:
            if not all(var in r for r in raw_rows):
                continue
            t_ms = [r[var]["total_ms"] for r in raw_rows]
            summary["latency_ms"][var] = {
                "p50": percentile(t_ms, 50),
                "p90": percentile(t_ms, 90),
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    report_md = format_markdown_report(summary)
    (out_dir / "report.md").write_text(report_md)
    print(report_md)
    return summary


def format_markdown_report(summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Stage-1 Fresh-Index MCP Retrieval Benchmark Report")
    lines.append("")
    lines.append(
        f"- **Tasks:** {summary['n_tasks']} | **Chunker versions:** {summary['chunker_versions']} "
        f"| **Docs indexed:** {summary['total_docs_indexed']} "
        f"(encoded: {summary['total_encoded']}, embcache hits: {summary['total_cached']})"
    )
    if summary.get("refs_total"):
        lines.append(
            f"- **Indexed ref-file coverage:** {summary['refs_indexed']}/{summary['refs_total']} "
            f"({100.0 * summary['refs_indexed'] / max(summary['refs_total'], 1):.1f}%) "
            f"| **Mean snapshot index time:** {summary['mean_index_ms']:.0f} ms "
            f"| **Flagged boilerplate-polluted IDQs:** {summary['polluted_idq_count']}"
        )
    else:
        lines.append(
            f"- **Mean snapshot index time:** {summary['mean_index_ms']:.0f} ms "
            f"| **Flagged boilerplate-polluted IDQs:** {summary['polluted_idq_count']}"
        )
    if summary.get("hnsw_stats"):
        hs = summary["hnsw_stats"]
        lines.append(
            f"- **HNSW engagement (`all_raw`):** {hs['queries_with_graph']}/{hs['total_queries']} queries hit graph segments "
            f"(graph_segs={hs['graph_segments']}, exact_segs={hs['exact_segments']}, fallbacks={hs['graph_fallbacks']})"
        )
    if summary.get("hnsw_vs_exact_overlap"):
        ov = summary["hnsw_vs_exact_overlap"]
        lines.append(
            f"- **HNSW vs Exact top-20 chunk overlap (`all_raw`):** "
            f"semantic={ov['semantic_top20_recall']:.4f}, hybrid={ov['hybrid_top20_recall']:.4f}"
        )
    lines.append("")

    for sname, vmap in summary["slices"].items():
        n = next(iter(vmap.values()))["n"]
        lines.append(f"## Slice: `{sname}` (n={n})")
        lines.append("")
        lines.append(
            "| Variant | MRR@20 | S@1 | S@3 | S@5 | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | P@20 | R@20 | F1@20 | R@50 | Cov@20 | Cov@50 | nDCG@5 | nDCG@10 | UniqF@5 |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for var, m in vmap.items():
            lines.append(
                f"| `{var}` | {m['file_mrr']:.4f} | {m['chunk_s1']:.4f} | {m['chunk_s3']:.4f} | {m['chunk_s5']:.4f} | "
                f"{m['cp5']:.4f} | {m['cr5']:.4f} | {m['cf1_5']:.4f} | "
                f"{m['cp10']:.4f} | {m['cr10']:.4f} | {m['cf1_10']:.4f} | "
                f"{m['cp20']:.4f} | {m['cr20']:.4f} | {m['cf1_20']:.4f} | {m['cr50']:.4f} | "
                f"{m['cov20']:.4f} | {m['cov50']:.4f} | {m['ndcg5']:.4f} | {m['ndcg10']:.4f} | {m['uniq5']:.2f} |"
            )
        lines.append("")

    if summary.get("file_cap_sim"):
        lines.append("## Offline File-Cap Simulation on `hybrid_hnsw`")
        lines.append("")
        lines.append("| Config | Slice | MRR@20 | S@1 | S@3 | S@5 | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | R@20 | Cov@20 | nDCG@5 | nDCG@10 | UniqF@5 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cfg, smap in summary["file_cap_sim"].items():
            for sname, m in smap.items():
                lines.append(
                    f"| `{cfg}` | `{sname}` | {m['file_mrr']:.4f} | {m['chunk_s1']:.4f} | {m['chunk_s3']:.4f} | {m['chunk_s5']:.4f} | "
                    f"{m['cp5']:.4f} | {m['cr5']:.4f} | {m['cf1_5']:.4f} | "
                    f"{m['cp10']:.4f} | {m['cr10']:.4f} | {m['cf1_10']:.4f} | "
                    f"{m['cr20']:.4f} | {m['cov20']:.4f} | {m['ndcg5']:.4f} | {m['ndcg10']:.4f} | {m['uniq5']:.2f} |"
                )
        lines.append("")

    if summary.get("union_pools"):
        lines.append("## Weight-Free `BM25 U Semantic` Union Pools")
        lines.append("")
        lines.append("| Pool Config | `all_raw` Cov (avg chunks) | `issue_clean` Cov | `idq_clean` Cov | `agent` Cov |")
        lines.append("|---|---:|---:|---:|---:|")
        for uname, smap in summary["union_pools"].items():
            ar = smap.get("all_raw")
            ic = smap.get("issue_clean")
            idqc = smap.get("idq_clean")
            ag = smap.get("agent")
            ar_s = f"{ar['coverage']:.4f} ({ar['avg_chunks']:.1f})" if ar else "-"
            ic_s = f"{ic['coverage']:.4f}" if ic else "-"
            idqc_s = f"{idqc['coverage']:.4f}" if idqc else "-"
            ag_s = f"{ag['coverage']:.4f}" if ag else "-"
            lines.append(f"| `{uname}` | {ar_s} | {ic_s} | {idqc_s} | {ag_s} |")
        lines.append("")

    if summary.get("bootstrap_vs_hybrid_hnsw"):
        lines.append("## Paired Task-Bootstrap Significance vs `hybrid_hnsw` (`all_raw`)")
        lines.append("")
        lines.append("| Variant | File MRR delta (95% CI, p) | F1@5 delta (95% CI, p) | nDCG@10 delta (95% CI, p) | Cov@20 delta (95% CI, p) |")
        lines.append("|---|---|---|---|---|")
        for var, bmap in summary["bootstrap_vs_hybrid_hnsw"].get("all_raw", {}).items():
            fm = bmap["file_mrr"]
            f5 = bmap["f1_5"]
            n10 = bmap["ndcg10"]
            c20 = bmap["cov20"]
            lines.append(
                f"| `{var}` | {fm['delta']:+.4f} [{fm['ci_lo']:+.4f}, {fm['ci_hi']:+.4f}] p={fm['p_value']:.4f} | "
                f"{f5['delta']:+.4f} [{f5['ci_lo']:+.4f}, {f5['ci_hi']:+.4f}] p={f5['p_value']:.4f} | "
                f"{n10['delta']:+.4f} [{n10['ci_lo']:+.4f}, {n10['ci_hi']:+.4f}] p={n10['p_value']:.4f} | "
                f"{c20['delta']:+.4f} [{c20['ci_lo']:+.4f}, {c20['ci_hi']:+.4f}] p={c20['p_value']:.4f} |"
            )
        lines.append("")

    if summary.get("latency_ms"):
        lines.append("## Warmed Ranking Component Timings (`all_raw`, excl. index build & MCP concurrency)")
        lines.append("")
        lines.append("| Component / Variant | p50 (ms) | p90 (ms) |")
        lines.append("|---|---:|---:|")
        for k, v in summary["latency_ms"].items():
            lines.append(f"| `{k}` | {v['p50']:.2f} | {v['p90']:.2f} |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Production-faithful Stage-1 retrieval benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Index snapshots and run Stage-1 benchmark")
    p_run.add_argument("--queries", default=str(DEFAULT_QUERIES))
    p_run.add_argument("--snapshots", default=str(DEFAULT_SNAPSHOTS))
    p_run.add_argument("--worker", default=str(DEFAULT_WORKER))
    p_run.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_run.add_argument("--depth", type=int, default=50)
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--no-clean-slices", action="store_true")
    p_run.add_argument("--ablate", action="store_true")
    p_run.add_argument("--s15", action="store_true")
    p_run.add_argument("--emb-cache-dir", default=None)

    p_rep = sub.add_parser("report", help="Compute report from an existing raw.jsonl")
    p_rep.add_argument("--raw", required=True)
    p_rep.add_argument("--queries", default=str(DEFAULT_QUERIES))
    p_rep.add_argument("--out-dir", default=None)

    args = ap.parse_args()
    if args.cmd == "run":
        raw_path = run_benchmark(args)
        evaluate_raw(raw_path, Path(args.queries).resolve(), Path(args.out_dir).resolve())
    elif args.cmd == "report":
        raw_path = Path(args.raw).resolve()
        out_dir = Path(args.out_dir).resolve() if args.out_dir else raw_path.parent
        evaluate_raw(raw_path, Path(args.queries).resolve(), out_dir)


if __name__ == "__main__":
    main()
