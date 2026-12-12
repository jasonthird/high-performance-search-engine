#!/usr/bin/env python3
"""Download and evaluate public BEIR datasets (`github.com/beir-cellar/beir`)
through `hips`'s production `stage1_bench` worker (including `--ablate`).

Supports compact BEIR benchmarks such as:
  - `scifact`  (5,183 docs, 300 test queries)
  - `nfcorpus` (3,633 docs, 323 test queries)
  - `fiqa`     (57,638 docs, 648 test queries)

Reports the full standardized metric suite:
  MRR@20, S@1/3/5/10, P@5/10/20, R@5/10/20/50, F1@5/10/20,
  nDCG@5/10, Cov@20/50, latency p50, and paired bootstrap significance tests.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "target" / "stage1-bench" / "beir"
DEFAULT_WORKER = ROOT / "target" / "release" / "examples" / "stage1_bench"
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
BASE_VARIANTS = ("bm25", "semantic_hnsw", "semantic_exact", "hybrid_hnsw", "hybrid_exact")
_CHUNK_ID_RE = re.compile(r"^(.*):([0-9]+)-([0-9]+)$")


def doc_id_from_hit(hit: str) -> str:
    m = _CHUNK_ID_RE.match(hit)
    path = m.group(1) if m else hit
    name = path.rsplit("/", 1)[-1]
    if name.endswith(".md"):
        name = name[:-3]
    return name


def collapse_docs(hits: list[str], top_chunks: int | None = None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    sliced = hits if top_chunks is None else hits[:top_chunks]
    for h in sliced:
        d = doc_id_from_hit(h)
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def graded_ndcg_at(docs: list[str], rel_map: dict[str, int], k: int) -> float:
    if not rel_map or k <= 0:
        return 0.0
    dcg = 0.0
    for i, d in enumerate(docs[:k]):
        g = rel_map.get(d, 0)
        if g > 0:
            dcg += (2.0**g - 1.0) / math.log2(i + 2.0)
    grades = sorted((g for g in rel_map.values() if g > 0), reverse=True)
    idcg = sum((2.0**g - 1.0) / math.log2(i + 2.0) for i, g in enumerate(grades[:k]))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def query_metrics(hits: list[str], rel_map: dict[str, int], pool_depth: int = 20) -> dict[str, float]:
    refs = {d for d, g in rel_map.items() if g > 0}
    docs_pool = collapse_docs(hits, pool_depth)
    docs_full = collapse_docs(hits, None)

    first_rank = None
    for idx, d in enumerate(docs_pool, 1):
        if d in refs:
            first_rank = idx
            break
    mrr = (1.0 / first_rank) if first_rank is not None else 0.0

    def prf(k: int) -> tuple[float, float, float]:
        if not refs or k <= 0:
            return 0.0, 0.0, 0.0
        found = {doc_id_from_hit(h) for h in hits[:k] if doc_id_from_hit(h) in refs}
        p = len(found) / k
        r = len(found) / len(refs)
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0
        return p, r, f1

    p5, r5, f1_5 = prf(5)
    p10, r10, f1_10 = prf(10)
    p20, r20, f1_20 = prf(20)
    _, r50, _ = prf(50)

    def hit_k(k: int) -> float:
        return 1.0 if any(doc_id_from_hit(h) in refs for h in hits[:k]) else 0.0

    return {
        "mrr": mrr,
        "s1": hit_k(1),
        "s3": hit_k(3),
        "s5": hit_k(5),
        "s10": hit_k(10),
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
        "cov20": hit_k(20),
        "cov50": hit_k(50),
        "ndcg5": graded_ndcg_at(docs_full, rel_map, 5),
        "ndcg10": graded_ndcg_at(docs_full, rel_map, 10),
        "uniq5": float(len({doc_id_from_hit(h) for h in hits[:5]})),
    }


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    n = len(a)
    if n == 0:
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0}
    diffs = [x - y for x, y in zip(a, b)]
    delta = sum(diffs) / n
    rng = random.Random(seed)
    boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    extreme = sum(1 for d in boots if abs(d - delta) >= abs(delta))
    p_val = (extreme + 1.0) / (n_boot + 1.0)
    return {"delta": delta, "ci_lo": lo, "ci_hi": hi, "p_value": p_val}


def sanitize_id(doc_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]", "_", doc_id)


def download_beir(dataset: str, base_dir: Path) -> Path:
    ds_dir = base_dir / dataset
    if (ds_dir / "corpus.jsonl").exists():
        return ds_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    zip_path = base_dir / f"{dataset}.zip"
    if not zip_path.exists():
        url = BEIR_URL.format(dataset=dataset)
        print(f"Downloading {url} -> {zip_path}", file=sys.stderr)
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(base_dir)
    return ds_dir


def materialize_corpus_dir(ds_dir: Path, corpus_root: Path) -> dict[str, str]:
    """Write each BEIR doc as a single markdown file under corpus_root (sharded by prefix)."""
    corpus_root.mkdir(parents=True, exist_ok=True)
    id_map: dict[str, str] = {}
    with (ds_dir / "corpus.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            raw_id = str(doc["_id"])
            safe = sanitize_id(raw_id)
            id_map[raw_id] = safe
            sub = corpus_root / safe[:2]
            sub.mkdir(exist_ok=True)
            title = (doc.get("title") or "").strip()
            text = (doc.get("text") or "").strip()
            content = f"# {title}\n\n{text}\n" if title else f"{text}\n"
            fp = sub / f"{safe}.md"
            if not fp.exists():
                fp.write_text(content, encoding="utf-8")
    return id_map


def load_beir_queries_and_qrels(ds_dir: Path, split: str, id_map: dict[str, str]) -> tuple[list[dict], dict[str, dict[str, int]]]:
    queries_by_id: dict[str, str] = {}
    with (ds_dir / "queries.jsonl").open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            queries_by_id[str(row["_id"])] = str(row["text"])

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    qrel_file = ds_dir / "qrels" / f"{split}.tsv"
    with qrel_file.open() as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            qid, did, score = row[0], row[1], int(row[2])
            if score > 0 and qid in queries_by_id:
                qrels[qid][id_map.get(did, sanitize_id(did))] = score

    qlist = [
        {"id": qid, "mode": split, "query": queries_by_id[qid], "path_glob": None}
        for qid in sorted(qrels.keys())
    ]
    return qlist, qrels


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark hips on a public BEIR dataset")
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--worker", default=str(DEFAULT_WORKER))
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out_base = Path(args.out_dir).resolve()
    ds_dir = download_beir(args.dataset, out_base)
    corpus_root = ds_dir / "corpus_md"
    id_map = materialize_corpus_dir(ds_dir, corpus_root)
    qlist, qrels = load_beir_queries_and_qrels(ds_dir, args.split, id_map)
    if args.limit:
        qlist = qlist[: args.limit]
    print(f"BEIR {args.dataset}/{args.split}: {len(id_map)} docs, {len(qlist)} queries", file=sys.stderr)

    cache_dir = ds_dir / "emb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = [str(Path(args.worker).resolve()), "--depth", str(args.depth)]
    if args.ablate:
        cmd.append("--ablate")

    with tempfile.TemporaryDirectory(prefix=f"hips_beir_{args.dataset}_") as idx_tmp:
        req = {
            "task": f"beir_{args.dataset}_{args.split}",
            "root": str(corpus_root),
            "index_dir": str(idx_tmp),
            "cache_dir": str(cache_dir),
            "refs": [],
            "queries": qlist,
        }
        t0 = time.time()
        proc = subprocess.run(
            cmd,
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        resp = json.loads(proc.stdout.strip().splitlines()[-1])
        print(
            f"Indexed {resp['num_docs']} chunks (enc={resp['encoded']}, cache={resp['cached']}) "
            f"in {resp['index_ms']:.0f} ms; total {time.time() - t0:.1f}s",
            file=sys.stderr,
        )

    raw_path = ds_dir / f"raw_{args.split}.json"
    raw_path.write_text(json.dumps(resp))

    results = resp["results"]
    extra_vars = sorted(
        k for k, v in results[0].items()
        if k not in BASE_VARIANTS and isinstance(v, dict) and "hits" in v
    )
    all_vars = list(BASE_VARIANTS) + extra_vars

    lines = [
        f"# BEIR `{args.dataset}` (`{args.split}`, n={len(results)}) Stage-1 Benchmark",
        "",
        f"- **Chunks indexed:** {resp['num_docs']} (encoded: {resp['encoded']}, cached: {resp['cached']})",
        "",
        "| Variant | MRR@20 | S@1 | S@3 | S@5 | S@10 | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | P@20 | R@20 | F1@20 | R@50 | Cov@20 | Cov@50 | nDCG@5 | nDCG@10 | p50 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    per_var: dict[str, list[dict[str, float]]] = {}
    summary: dict = {"dataset": args.dataset, "split": args.split, "n": len(results), "variants": {}, "bootstrap": {}}
    for var in all_vars:
        ms = [query_metrics(r.get(var, {"hits": []})["hits"], qrels[r["id"]]) for r in results]
        per_var[var] = ms
        agg = {k: sum(x[k] for x in ms) / len(ms) for k in ms[0].keys()}
        lat = sorted(float(r.get(var, {}).get("total_ms", 0.0)) for r in results)
        agg["p50_ms"] = lat[len(lat) // 2] if lat else 0.0
        summary["variants"][var] = agg
        lines.append(
            f"| `{var}` | {agg['mrr']:.4f} | {agg['s1']:.4f} | {agg['s3']:.4f} | {agg['s5']:.4f} | {agg['s10']:.4f} | "
            f"{agg['p5']:.4f} | {agg['r5']:.4f} | {agg['f1_5']:.4f} | "
            f"{agg['p10']:.4f} | {agg['r10']:.4f} | {agg['f1_10']:.4f} | "
            f"{agg['p20']:.4f} | {agg['r20']:.4f} | {agg['f1_20']:.4f} | {agg['r50']:.4f} | "
            f"{agg['cov20']:.4f} | {agg['cov50']:.4f} | {agg['ndcg5']:.4f} | {agg['ndcg10']:.4f} | {agg['p50_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## Paired Bootstrap Significance vs `hybrid_hnsw`",
        "",
        "| Variant | MRR delta (95% CI, p) | F1@5 delta (95% CI, p) | nDCG@10 delta (95% CI, p) | R@20 delta (95% CI, p) |",
        "|---|---|---|---|---|",
    ])
    base = per_var["hybrid_hnsw"]
    for var in all_vars:
        if var == "hybrid_hnsw":
            continue
        other = per_var[var]
        bm = paired_bootstrap([x["mrr"] for x in other], [x["mrr"] for x in base])
        bf = paired_bootstrap([x["f1_5"] for x in other], [x["f1_5"] for x in base])
        bn = paired_bootstrap([x["ndcg10"] for x in other], [x["ndcg10"] for x in base])
        br = paired_bootstrap([x["r20"] for x in other], [x["r20"] for x in base])
        summary["bootstrap"][var] = {"mrr": bm, "f1_5": bf, "ndcg10": bn, "r20": br}
        lines.append(
            f"| `{var}` | {bm['delta']:+.4f} [{bm['ci_lo']:+.4f}, {bm['ci_hi']:+.4f}] p={bm['p_value']:.4f} | "
            f"{bf['delta']:+.4f} [{bf['ci_lo']:+.4f}, {bf['ci_hi']:+.4f}] p={bf['p_value']:.4f} | "
            f"{bn['delta']:+.4f} [{bn['ci_lo']:+.4f}, {bn['ci_hi']:+.4f}] p={bn['p_value']:.4f} | "
            f"{br['delta']:+.4f} [{br['ci_lo']:+.4f}, {br['ci_hi']:+.4f}] p={br['p_value']:.4f} |"
        )

    report = "\n".join(lines) + "\n"
    (ds_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (ds_dir / f"report_{args.split}.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
