#!/usr/bin/env python3
"""Production-faithful Stage-2 reranker benchmark over saved Stage-1.5 pools.

Evaluates local cross-encoder rerankers directly on `hips` Stage-1.5
(`prod_defaults`) top-K pools across:
  - `oss-issues`    (129 snapshots, n=295 raw queries: issue/idq/agent)
  - `real-replay`   (21 snapshots, n=59 real agent queries from usage.jsonl)
  - `usage-commits` (46 snapshots, n=249 multi-language queries: dev/holdout/scoped)
  - `beir-scifact`  (n=300 scientific claim verification queries)
  - `beir-nfcorpus` (n=323 biomedical queries)

Reports the full standardized metric suite (MRR@20, S@1/3/5/10, P@5/10/20,
R@5/10/20/50, F1@5/10/20, Cov@20/50, nDCG@5/10), paired bootstrap 95% CIs
and null-centered p-values vs Stage-1.5 `prod_defaults`, warmed p50/p90 ms
latency, pure-rerank vs Stage-1.5 z-score fusion, and oracle ceilings.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_stage1 as bs1  # noqa: E402

DEFAULT_OUT_ROOT = ROOT / "target/stage2-bench"

SUITE_DEFAULTS = {
    "oss-issues": {
        "raw": ROOT / "target/stage1-bench/oss-issues-s15-v2/raw.jsonl",
        "queries": ROOT / "benchmarks/oss-issues/queries.jsonl",
        "snapshots": ROOT / "target/horizon-rerank/snapshots",
    },
    "real-replay": {
        "raw": ROOT / "target/stage1-bench/real-replay-s15-v2/raw.jsonl",
        "queries": ROOT / "target/stage1-bench/real-replay/queries.jsonl",
    },
    "usage-commits": {
        "raw": ROOT / "target/stage1-bench/usage-commits-s15-v2/raw.jsonl",
        "queries": ROOT / "target/stage1-bench/usage-commits/queries.jsonl",
    },
    "beir-scifact": {
        "raw": ROOT / "target/stage1-bench/beir/scifact/raw_test.json",
        "corpus": ROOT / "target/stage1-bench/beir/scifact/corpus_md",
        "qrels": ROOT / "target/stage1-bench/beir/scifact/qrels/test.tsv",
        "queries": ROOT / "target/stage1-bench/beir/scifact/queries.jsonl",
    },
    "beir-nfcorpus": {
        "raw": ROOT / "target/stage1-bench/beir/nfcorpus/raw_test.json",
        "corpus": ROOT / "target/stage1-bench/beir/nfcorpus/corpus_md",
        "qrels": ROOT / "target/stage1-bench/beir/nfcorpus/qrels/test.tsv",
        "queries": ROOT / "target/stage1-bench/beir/nfcorpus/queries.jsonl",
    },
}

MODELS = {
    "ettin-68m": {
        "repo": "cross-encoder/ettin-reranker-68m-v1",
        "kind": "ettin",
        "default_bs": 20,
        "dtype": "fp16",
    },
    "ettin-150m": {
        "repo": "cross-encoder/ettin-reranker-150m-v1",
        "kind": "ettin",
        "default_bs": 20,
        "dtype": "fp16",
    },
    "horizon-small": {
        "repo": str(ROOT / "target/horizon-rerank/model/torch"),
        "tokenizer_repo": str(ROOT / "target/horizon-rerank/model"),
        "kind": "seq_cls_encoder",
        "default_bs": 20,
        "dtype": "fp16",
    },
    "qwen3-0.6b": {
        "repo": "tomaarsen/Qwen3-Reranker-0.6B-seq-cls",
        "kind": "qwen3_reranker",
        "default_bs": 10,
        "dtype": "bf16",
    },
    "minilm-l6": {
        "repo": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "kind": "seq_cls_encoder",
        "use_token_type_ids": True,
        "default_bs": 32,
        "dtype": "fp16",
    },
    "cohere-5-fast": {
        "repo": "cohere/rerank-5-fast",
        "kind": "openrouter_rerank",
        "default_bs": 1,
        "dtype": "api",
    },
    "cohere-5-pro": {
        "repo": "cohere/rerank-5-pro",
        "kind": "openrouter_rerank",
        "default_bs": 1,
        "dtype": "api",
    },
    "embeddinggemma-300m": {
        "repo": "unsloth/embeddinggemma-300m",
        "kind": "biencoder_gemma",
        "default_bs": 20,
        "dtype": "bf16",
    },
}

OPENROUTER_RERANK_URL = "https://openrouter.ai/api/v1/rerank"

INSTRUCTION_CODE = (
    "Given a GitHub issue or code search query, retrieve the source code "
    "that must be read or changed to resolve it"
)
INSTRUCTION_BEIR = (
    "Given a search query, retrieve relevant passages that answer or support the query"
)
QWEN_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

_CHUNK_SPAN_RE = re.compile(r"^(.*):(\d+)-(\d+)$")


def parse_chunk_id(cid: str) -> tuple[str, int | None, int | None]:
    m = _CHUNK_SPAN_RE.match(cid)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    return cid, None, None


def slice_chunk_text(rel_path: str, file_text: str | None, start: int | None, end: int | None) -> str:
    if not file_text:
        return rel_path
    if start is not None and end is not None and start >= 1 and end >= start:
        lines = file_text.splitlines()
        snippet = "\n".join(lines[start - 1 : end])
        if snippet.strip():
            return f"{rel_path}\n{snippet}"
    return f"{rel_path}\n{file_text[:4000]}"


# ── Query boilerplate cleaning (mirrors src/query.rs strip_query_boilerplate) ──
_CHECKLIST_HEADINGS = {
    "type of changes",
    "type of change",
    "first check",
    "pr checklist",
    "pre-flight checklist",
}
_GENERIC_CHECKLIST_HEADINGS = {"checklist", "checks", "prerequisites"}
_CONTENT_TEMPLATE_HEADINGS = {
    "description",
    "describe the bug",
    "to reproduce",
    "steps to reproduce",
    "expected behavior",
    "additional context",
    "screenshots",
    "environment",
    "operating system",
    "operating system details",
    "python version",
}
_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_GH_ASSET_RE = re.compile(
    r"https://user-images\.githubusercontent\.com/\S+|"
    r"https://github\.com/user-attachments/assets/[^\s/]+(?=[)\]>.,'\"]*(?:\s|$))|"
    r"https://github\.com/[^/\s]+/[^/\s]+/assets/\d+/[^\s/]+(?=[)\]>.,'\"]*(?:\s|$))"
)


def clean_query_for_rerank(query: str) -> str:
    """Clean unambiguous GitHub issue/PR template boilerplate on long (>=180B) queries."""
    if len(query.encode("utf-8")) < 180:
        return query
    # Preserve fenced code blocks while stripping HTML comments outside fences.
    lines = query.splitlines(keepends=True)
    out_p1: list[str] = []
    in_fence: tuple[str, int] | None = None
    in_comment = False
    pending: list[str] = []
    comments_mod = False
    for line in lines:
        t = line.strip()
        if not in_comment:
            if in_fence is not None:
                out_p1.append(line)
                ch, n = in_fence
                if len(t) >= n and all(c == ch for c in t):
                    in_fence = None
                continue
            if t.startswith("```") and "`" not in t[3:]:
                in_fence = ("`", len(t) - len(t.lstrip("`")))
                out_p1.append(line)
                continue
            if t.startswith("~~~"):
                in_fence = ("~", len(t) - len(t.lstrip("~")))
                out_p1.append(line)
                continue
        cur = line
        while cur:
            if in_comment:
                end = cur.find("-->")
                if end != -1:
                    pending.clear()
                    in_comment = False
                    comments_mod = True
                    cur = cur[end + 3 :]
                else:
                    pending.append(cur)
                    cur = ""
            else:
                pos = cur.find("<!--")
                if pos == -1:
                    out_p1.append(cur)
                    break
                # Skip if inside inline backticks on this line.
                if cur[:pos].count("`") % 2 == 1:
                    out_p1.append(cur[: pos + 4])
                    cur = cur[pos + 4 :]
                    continue
                out_p1.append(cur[:pos])
                pending.append("<!--")
                in_comment = True
                cur = cur[pos + 4 :]
    if in_comment:
        out_p1.extend(pending)
    text_p1 = "".join(out_p1)

    has_unambig_head = False
    for line in text_p1.splitlines():
        t = line.strip()
        if t.startswith("#"):
            h = t.lstrip("#").strip().lower()
            if h in _CHECKLIST_HEADINGS or h in _CONTENT_TEMPLATE_HEADINGS:
                has_unambig_head = True
                break
    has_scaffold = comments_mod or has_unambig_head

    section = "pre"
    out_p2: list[str] = []
    in_fence = None
    modified = comments_mod
    for line in text_p1.splitlines(keepends=True):
        t = line.strip()
        if in_fence is not None:
            out_p2.append(line)
            ch, n = in_fence
            if len(t) >= n and all(c == ch for c in t):
                in_fence = None
            continue
        if t.startswith("```") and "`" not in t[3:]:
            in_fence = ("`", len(t) - len(t.lstrip("`")))
            out_p2.append(line)
            continue
        if t.startswith("~~~"):
            in_fence = ("~", len(t) - len(t.lstrip("~")))
            out_p2.append(line)
            continue
        if t.startswith("#"):
            h = t.lstrip("#").strip().lower()
            if h in _CHECKLIST_HEADINGS or (h in _GENERIC_CHECKLIST_HEADINGS and has_scaffold):
                section = "checklist"
                modified = True
                continue
            if h in _CONTENT_TEMPLATE_HEADINGS:
                section = "content"
                modified = True
                continue
            section = "content"
        elif t.startswith(("- [ ]", "* [ ]", "- [x]", "- [X]", "* [x]", "* [X]")):
            if section == "checklist" or (section == "pre" and has_scaffold):
                modified = True
                continue
        if "`" not in line:
            new_line = _GH_ASSET_RE.sub("", _IMG_RE.sub("", line))
            if new_line != line:
                modified = True
                if new_line.strip():
                    out_p2.append(new_line)
                continue
        out_p2.append(line)
    if not modified:
        return query
    cleaned = "".join(out_p2).strip()
    return cleaned if len(cleaned) >= 16 else query


# ── Suite pool loaders ──


def load_oss_issues_pools(depth: int) -> tuple[list[dict], dict[str, list[int]]]:
    cfg = SUITE_DEFAULTS["oss-issues"]
    q_meta = {r["id"]: r for r in bs1.load_queries(cfg["queries"])}
    raw_tasks = [json.loads(l) for l in cfg["raw"].open() if l.strip()]
    items: list[dict] = []
    missing_chunks = 0
    total_chunks = 0

    for trec in raw_tasks:
        task = trec["task"]
        # Only raw modes (`issue`, `idq`, `agent`), matching `all_raw` (n=295).
        raw_qs = [q for q in trec["results"] if q["mode"] in ("issue", "idq", "agent") and q["id"] in q_meta]
        if not raw_qs:
            continue
        needed_paths: set[str] = set()
        for q in raw_qs:
            for cid in q["prod_defaults"]["hits"][:depth]:
                p, _, _ = parse_chunk_id(cid)
                needed_paths.add(p)

        file_texts: dict[str, str] = {}
        tgz = cfg["snapshots"] / f"{task}.tgz"
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                name = m.name.lstrip("./")
                if name in needed_paths:
                    f = tf.extractfile(m)
                    if f is not None:
                        file_texts[name] = f.read().decode("utf-8", errors="replace")

        for q in raw_qs:
            qid = q["id"]
            meta = q_meta[qid]
            pd = q["prod_defaults"]
            hits = pd["hits"][:depth]
            scores = pd["scores"][:depth]
            texts = []
            for cid in hits:
                total_chunks += 1
                p, s, e = parse_chunk_id(cid)
                ft = file_texts.get(p)
                if ft is None:
                    missing_chunks += 1
                texts.append(slice_chunk_text(p, ft, s, e))
            items.append(
                {
                    "id": qid,
                    "task": task,
                    "repo": meta["repo"],
                    "mode": q["mode"],
                    "query": meta["query"],
                    "rel_map": {r: 1 for r in meta["refs"]},
                    "refs": list(meta["refs"]),
                    "s1_hits": list(pd["hits"]),
                    "s1_scores": list(pd["scores"]),
                    "s1_total_ms": float(pd.get("total_ms", 0.0)),
                    "candidate_ids": hits,
                    "candidate_scores": scores,
                    "candidate_texts": texts,
                    "instruction": INSTRUCTION_CODE,
                }
            )

    slices = {
        "all_raw": list(range(len(items))),
        "issue_raw": [i for i, it in enumerate(items) if it["mode"] == "issue"],
        "idq_all": [i for i, it in enumerate(items) if it["mode"] == "idq"],
        "agent": [i for i, it in enumerate(items) if it["mode"] == "agent"],
    }
    print(
        f"[oss-issues] loaded {len(items)} queries (depth={depth}, chunks={total_chunks}, missing={missing_chunks})",
        file=sys.stderr,
        flush=True,
    )
    return items, slices


def load_git_replay_pools(suite: str, depth: int) -> tuple[list[dict], dict[str, list[int]]]:
    cfg = SUITE_DEFAULTS[suite]
    q_meta = {r["id"]: r for r in (json.loads(l) for l in cfg["queries"].open() if l.strip())}
    raw_tasks = [json.loads(l) for l in cfg["raw"].open() if l.strip()]
    items: list[dict] = []
    file_cache: dict[tuple[str, str, str], str | None] = {}
    missing_chunks = 0
    total_chunks = 0

    def batch_git_show(repo_root: str, specs: set[tuple[str, str]]) -> None:
        import io

        missing_specs = [(c, p) for (c, p) in specs if (repo_root, c, p) not in file_cache]
        if not missing_specs:
            return
        payload = "".join(f"{c}:{p}\n" for c, p in missing_specs).encode("utf-8")
        proc = subprocess.Popen(
            ["git", "-C", repo_root, "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        stdout_bytes, _ = proc.communicate(payload)
        buf = io.BytesIO(stdout_bytes)
        for c, p in missing_specs:
            header = buf.readline()
            if not header:
                file_cache[(repo_root, c, p)] = None
                continue
            parts = header.decode("utf-8", errors="replace").strip().split()
            if len(parts) >= 3 and parts[1] == "blob":
                size = int(parts[2])
                data = buf.read(size)
                buf.read(1)  # trailing newline
                if b"\x00" in data[:4096]:
                    file_cache[(repo_root, c, p)] = None
                else:
                    file_cache[(repo_root, c, p)] = data.decode("utf-8", errors="replace")
            else:
                file_cache[(repo_root, c, p)] = None

    # Pre-fetch all needed blobs in one `git cat-file --batch` per repository.
    by_repo: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for trec in raw_tasks:
        for q in trec["results"]:
            meta = q_meta.get(q["id"])
            if not meta:
                continue
            for cid in q["prod_defaults"]["hits"][:depth]:
                p, _, _ = parse_chunk_id(cid)
                by_repo[meta["repo_root"]].add((meta["base_commit"], p))
    for repo_root, specs in by_repo.items():
        batch_git_show(repo_root, specs)

    for trec in raw_tasks:
        task = trec["task"]
        for q in trec["results"]:
            qid = q["id"]
            meta = q_meta.get(qid)
            if not meta:
                continue
            pd = q["prod_defaults"]
            hits = pd["hits"][:depth]
            scores = pd["scores"][:depth]
            texts = []
            for cid in hits:
                total_chunks += 1
                p, s, e = parse_chunk_id(cid)
                ft = file_cache.get((meta["repo_root"], meta["base_commit"], p))
                if ft is None:
                    missing_chunks += 1
                texts.append(slice_chunk_text(p, ft, s, e))
            items.append(
                {
                    "id": qid,
                    "task": task,
                    "repo": meta["repo"],
                    "mode": meta["mode"],
                    "split": meta["split"],
                    "path_glob": meta.get("path_glob"),
                    "used_grep_fallback": bool(meta.get("used_grep_fallback", False)),
                    "query": meta["query"],
                    "rel_map": {p: int(g) for p, g in meta["qrels"]},
                    "refs": list(meta["refs"]),
                    "s1_hits": list(pd["hits"]),
                    "s1_scores": list(pd["scores"]),
                    "s1_total_ms": float(pd.get("total_ms", 0.0)),
                    "candidate_ids": hits,
                    "candidate_scores": scores,
                    "candidate_texts": texts,
                    "instruction": INSTRUCTION_CODE,
                }
            )

    slices = {
        "all": list(range(len(items))),
        "dev": [i for i, it in enumerate(items) if it["split"] == "dev"],
        "holdout": [i for i, it in enumerate(items) if it["split"] == "holdout"],
        "scoped": [i for i, it in enumerate(items) if it.get("path_glob")],
        "grep_fallback": [i for i, it in enumerate(items) if it.get("used_grep_fallback")],
    }
    slices = {k: v for k, v in slices.items() if v}
    print(
        f"[{suite}] loaded {len(items)} queries (depth={depth}, chunks={total_chunks}, missing/binary={missing_chunks})",
        file=sys.stderr,
        flush=True,
    )
    return items, slices


def load_beir_pools(suite: str, depth: int) -> tuple[list[dict], dict[str, list[int]]]:
    cfg = SUITE_DEFAULTS[suite]
    raw_obj = json.loads(cfg["raw"].read_text())
    queries_by_id: dict[str, str] = {}
    for line in cfg["queries"].open():
        if line.strip():
            obj = json.loads(line)
            queries_by_id[str(obj["_id"])] = obj["text"]

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with cfg["qrels"].open() as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                qid, doc_id, score = parts[0], parts[1], int(float(parts[2]))
                if score > 0:
                    # Match bench_beir.py corpus_md shard naming (`<doc_id[:2]>/<doc_id>.md` or `<doc_id>.md`).
                    qrels[qid][doc_id] = score

    # Build lookup from doc_id -> rel path in corpus_md.
    corpus_dir: Path = cfg["corpus"]
    doc_path_map: dict[str, str] = {}
    for md in corpus_dir.rglob("*.md"):
        rel = md.relative_to(corpus_dir).as_posix()
        doc_path_map[md.stem] = rel

    file_cache: dict[str, str] = {}
    items: list[dict] = []
    missing_chunks = 0
    total_chunks = 0

    for q in raw_obj["results"]:
        qid = str(q["id"])
        qtext = queries_by_id.get(qid, "")
        rmap_raw = qrels.get(qid, {})
        rel_map = {doc_path_map.get(did, f"{did}.md"): g for did, g in rmap_raw.items()}
        pd = q["prod_defaults"]
        hits = pd["hits"][:depth]
        scores = pd["scores"][:depth]
        texts = []
        for cid in hits:
            total_chunks += 1
            p, s, e = parse_chunk_id(cid)
            if p not in file_cache:
                fp = corpus_dir / p
                file_cache[p] = fp.read_text(encoding="utf-8", errors="replace") if fp.exists() else ""
            ft = file_cache[p]
            if not ft:
                missing_chunks += 1
            texts.append(slice_chunk_text(p, ft, s, e))
        items.append(
            {
                "id": qid,
                "task": qid,
                "repo": suite,
                "mode": "beir",
                "query": qtext,
                "rel_map": rel_map,
                "refs": list(rel_map.keys()),
                "s1_hits": list(pd["hits"]),
                "s1_scores": list(pd["scores"]),
                "s1_total_ms": float(pd.get("total_ms", 0.0)),
                "candidate_ids": hits,
                "candidate_scores": scores,
                "candidate_texts": texts,
                "instruction": INSTRUCTION_BEIR,
            }
        )

    slices = {"test": list(range(len(items)))}
    print(
        f"[{suite}] loaded {len(items)} queries (depth={depth}, chunks={total_chunks}, missing={missing_chunks})",
        file=sys.stderr,
        flush=True,
    )
    return items, slices


def load_suite(suite: str, depth: int) -> tuple[list[dict], dict[str, list[int]]]:
    if suite == "oss-issues":
        return load_oss_issues_pools(depth)
    if suite in ("real-replay", "usage-commits"):
        return load_git_replay_pools(suite, depth)
    if suite in ("beir-scifact", "beir-nfcorpus"):
        return load_beir_pools(suite, depth)
    raise ValueError(f"Unknown suite: {suite}")


# ── Model loading & asymmetric dynamic packing ──


def pack_encoder_batch(
    tokenizer,
    query: str,
    docs: list[str],
    max_q: int,
    max_total: int,
    use_token_type_ids: bool = False,
):
    q_clean = clean_query_for_rerank(query)
    q_ids = tokenizer.encode(q_clean, add_special_tokens=False)[:max_q]
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    assert cls_id is not None and sep_id is not None, f"Tokenizer lacks cls/sep ids: {tokenizer}"
    d_budget = max(32, max_total - len(q_ids) - 3)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    all_ids = []
    all_types = []
    for doc in docs:
        d_ids = tokenizer.encode(doc, add_special_tokens=False)[:d_budget]
        ids = [cls_id] + q_ids + [sep_id] + d_ids + [sep_id]
        if len(ids) > max_total:
            ids = ids[: max_total - 1] + [sep_id]
        all_ids.append(ids)
        if use_token_type_ids:
            q_part = len(q_ids) + 2
            all_types.append([0] * q_part + [1] * (len(ids) - q_part))

    max_len = min(max_total, ((max(len(x) for x in all_ids) + 7) // 8) * 8)
    input_ids, attention_mask, token_type_ids = [], [], []
    for idx, ids in enumerate(all_ids):
        ids = ids[:max_len]
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
        if use_token_type_ids:
            tids = all_types[idx][:max_len]
            token_type_ids.append(tids + [0] * pad_n)
    out = {"input_ids": input_ids, "attention_mask": attention_mask}
    if use_token_type_ids:
        out["token_type_ids"] = token_type_ids
    return out


def pack_qwen3_batch(tokenizer, query: str, docs: list[str], instruction: str, max_q: int, max_total: int):
    q_clean = clean_query_for_rerank(query)
    prefix_ids = tokenizer.encode(f"{QWEN_PREFIX}<Instruct>: {instruction}\n<Query>: ", add_special_tokens=False)
    mid_ids = tokenizer.encode("\n<Document>: ", add_special_tokens=False)
    suffix_ids = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    overhead = len(prefix_ids) + len(mid_ids) + len(suffix_ids)
    q_ids = tokenizer.encode(q_clean, add_special_tokens=False)[:max_q]
    d_budget = max(32, max_total - overhead - len(q_ids))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    all_ids = []
    for doc in docs:
        d_ids = tokenizer.encode(doc, add_special_tokens=False)[:d_budget]
        ids = prefix_ids + q_ids + mid_ids + d_ids + suffix_ids
        all_ids.append(ids[:max_total])

    max_len = min(max_total, ((max(len(x) for x in all_ids) + 7) // 8) * 8)
    input_ids, attention_mask = [], []
    for ids in all_ids:
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def load_model_and_tokenizer(model_name: str, device: str):
    import torch
    import torch.nn as nn
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerFast

    spec = MODELS[model_name]
    repo = spec["repo"]
    tok_repo = spec.get("tokenizer_repo", repo)
    kind = spec["kind"]
    if device == "mps":
        dtype = torch.float16 if spec["dtype"] == "fp16" else torch.bfloat16
    else:
        dtype = torch.float32

    tok_json = Path(tok_repo) / "tokenizer.json"
    if tok_json.exists() and not (Path(tok_repo) / "tokenizer_config.json").exists():
        tok = PreTrainedTokenizerFast(
            tokenizer_file=str(tok_json),
            bos_token="<bos>",
            eos_token="<eos>",
            pad_token="<pad>",
        )
    else:
        tok = AutoTokenizer.from_pretrained(tok_repo)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    if kind == "ettin":
        class EttinReranker(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = AutoModel.from_pretrained(repo, dtype=dtype)
                c2 = json.loads(Path(hf_hub_download(repo, "2_Dense/config.json")).read_text())
                c3 = json.loads(Path(hf_hub_download(repo, "3_LayerNorm/config.json")).read_text())
                c4 = json.loads(Path(hf_hub_download(repo, "4_Dense/config.json")).read_text())
                self.dense2 = nn.Linear(c2["in_features"], c2["out_features"], bias=c2["bias"], dtype=dtype)
                self.act = nn.GELU()
                self.norm3 = nn.LayerNorm(c3["dimension"], dtype=dtype)
                self.dense4 = nn.Linear(c4["in_features"], c4["out_features"], bias=c4["bias"], dtype=dtype)
                s2 = load_file(hf_hub_download(repo, "2_Dense/model.safetensors"))
                s3 = load_file(hf_hub_download(repo, "3_LayerNorm/model.safetensors"))
                s4 = load_file(hf_hub_download(repo, "4_Dense/model.safetensors"))
                with torch.no_grad():
                    self.dense2.weight.copy_(s2["linear.weight"].to(dtype))
                    if c2["bias"]:
                        self.dense2.bias.copy_(s2["linear.bias"].to(dtype))
                    self.norm3.weight.copy_(s3["norm.weight"].to(dtype))
                    self.norm3.bias.copy_(s3["norm.bias"].to(dtype))
                    self.dense4.weight.copy_(s4["linear.weight"].to(dtype))
                    if c4["bias"]:
                        self.dense4.bias.copy_(s4["linear.bias"].to(dtype))

            def forward(self, input_ids, attention_mask):
                h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
                return self.dense4(self.norm3(self.act(self.dense2(h))))

        model = EttinReranker().to(device).eval()
    elif kind == "biencoder_gemma":
        import torch.nn.functional as F

        class EmbeddingGemmaBiEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = AutoModel.from_pretrained(repo, dtype=dtype)
                c2 = json.loads(Path(hf_hub_download(repo, "2_Dense/config.json")).read_text())
                c3 = json.loads(Path(hf_hub_download(repo, "3_Dense/config.json")).read_text())
                self.dense2 = nn.Linear(c2["in_features"], c2["out_features"], bias=c2["bias"], dtype=dtype)
                self.dense3 = nn.Linear(c3["in_features"], c3["out_features"], bias=c3["bias"], dtype=dtype)
                s2 = load_file(hf_hub_download(repo, "2_Dense/model.safetensors"))
                s3 = load_file(hf_hub_download(repo, "3_Dense/model.safetensors"))
                with torch.no_grad():
                    self.dense2.weight.copy_(s2["linear.weight"].to(dtype))
                    self.dense3.weight.copy_(s3["linear.weight"].to(dtype))

            def encode(self, input_ids, attention_mask):
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                mask = attention_mask.unsqueeze(-1).to(out.dtype)
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                proj = self.dense3(self.dense2(pooled))
                return F.normalize(proj.float(), p=2, dim=-1)

        model = EmbeddingGemmaBiEncoder().to(device).eval()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(repo, dtype=dtype).to(device).eval()
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tok.pad_token_id

    return model, tok, kind, dtype


def score_openrouter_on_suite(
    suite: str,
    model_name: str,
    items: list[dict],
    out_dir: Path,
    depth: int,
    max_total: int,
    workers: int = 6,
) -> dict[str, dict]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    import urllib.error
    import urllib.request

    out_path = out_dir / f"{model_name}_d{depth}_s{max_total}.jsonl"
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    if len(done) == len(items):
        print(f"[{suite}/{model_name}] complete ({len(done)}/{len(items)}), using cached scores.", file=sys.stderr, flush=True)
        return done

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        env_path = ROOT / ".env"
        if env_path.exists():
            for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "OPENROUTER_API_KEY":
                    api_key = v.strip().strip('"').strip("'")
                    break
    if not api_key:
        raise SystemExit(f"OPENROUTER_API_KEY env var (or .env entry) is required to score {model_name}")
    repo = MODELS[model_name]["repo"]
    stop = threading.Event()
    write_lock = threading.Lock()

    def call_one(item: dict) -> dict:
        qid = item["id"]
        docs = item["candidate_texts"]
        if not docs:
            return {"id": qid, "scores": [], "ms": 0.0, "params": 0}
        q_clean = clean_query_for_rerank(item["query"])
        body_bytes = json.dumps(
            {
                "model": repo,
                "query": q_clean,
                "documents": docs,
                "top_n": len(docs),
            }
        ).encode("utf-8")
        for attempt in range(4):
            if stop.is_set():
                raise RuntimeError("Stopped after another request failed")
            req = urllib.request.Request(
                OPENROUTER_RERANK_URL,
                data=body_bytes,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=40) as resp:
                    raw_body = resp.read().decode("utf-8")
                ms = (time.perf_counter() - t0) * 1000.0
                parsed = json.loads(raw_body)
                results = parsed.get("results", [])
                scores: list[float | None] = [None] * len(docs)
                for entry in results:
                    idx = entry["index"]
                    sc = float(entry["relevance_score"])
                    if not (0 <= idx < len(docs)) or not math.isfinite(sc) or scores[idx] is not None:
                        raise ValueError(f"Invalid rerank response entry: {entry}")
                    scores[idx] = sc
                if any(s is None for s in scores):
                    raise ValueError(f"Expected {len(docs)} scores, got {len(results)}")
                return {
                    "id": qid,
                    "scores": [float(s) for s in scores],
                    "ms": ms,
                    "params": 0,
                    "returned_model": parsed.get("model"),
                    "usage": parsed.get("usage") or {},
                }
            except urllib.error.HTTPError as exc:
                err_txt = ""
                try:
                    err_txt = exc.read().decode("utf-8", errors="replace").replace(api_key, "[redacted]")[:250]
                except Exception:
                    pass
                if exc.code in (429, 502, 503, 504) and attempt < 3:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = min(30.0, float(retry_after)) if retry_after else float(2**attempt)
                    except ValueError:
                        delay = float(2**attempt)
                    if stop.wait(delay):
                        raise RuntimeError("Stopped after another request failed")
                    continue
                raise RuntimeError(f"HTTP {exc.code} on {model_name}/{qid}: {err_txt}") from None
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == 3:
                    raise RuntimeError(f"Network error on {model_name}/{qid}: {exc}") from None
                time.sleep(2**attempt)
        raise RuntimeError(f"Retry limit reached on {model_name}/{qid}")

    pending = [it for it in items if it["id"] not in done]
    out_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as out_f:
        # Authenticated smoke request first.
        first = call_one(pending[0])
        out_f.write(json.dumps(first) + "\n")
        out_f.flush()
        done[first["id"]] = first
        print(
            f"[{suite}/{model_name}] smoke ok ({first['ms']:.0f} ms, model={first.get('returned_model')}); running {len(pending)-1} remaining with {workers} workers...",
            file=sys.stderr,
            flush=True,
        )
        rest = pending[1:]
        if rest:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(call_one, it): it["id"] for it in rest}
                for fut in as_completed(futs):
                    try:
                        row = fut.result()
                    except Exception:
                        stop.set()
                        for pf in futs:
                            pf.cancel()
                        raise
                    with write_lock:
                        out_f.write(json.dumps(row) + "\n")
                        out_f.flush()
                        done[row["id"]] = row
                        if len(done) % 25 == 0 or len(done) == len(items):
                            lats = sorted(r["ms"] for r in done.values() if r["ms"] > 0)
                            p50 = lats[len(lats) // 2] if lats else 0.0
                            print(
                                f"  [{suite}/{model_name}] {len(done)}/{len(items)} queries  p50={p50:.0f} ms",
                                file=sys.stderr,
                                flush=True,
                            )
    return done


def format_gemma_doc(raw_text: str, is_beir: bool) -> str:
    if is_beir:
        # Strip synthetic shard filename line (`43/43385013.md\n`) and split `# Title\n\nBody`.
        lines = raw_text.splitlines()
        body_lines = lines[1:] if (lines and lines[0].endswith(".md")) else lines
        body = "\n".join(body_lines).strip()
        if body.startswith("# "):
            first, _, rest = body.partition("\n")
            title = first[2:].strip() or "none"
            text = rest.strip() or title
            return f"title: {title} | text: {text}"
        return f"title: none | text: {body}"
    first, sep, rest = raw_text.partition("\n")
    if sep:
        return f"title: {first.strip() or 'none'} | text: {rest}"
    return f"title: none | text: {raw_text}"


def score_biencoder_on_suite(
    suite: str,
    model_name: str,
    items: list[dict],
    out_dir: Path,
    depth: int,
    max_q: int,
    max_total: int,
    batch_size: int | None,
) -> dict[str, dict]:
    out_path = out_dir / f"{model_name}_d{depth}_s{max_total}.jsonl"
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    if len(done) == len(items):
        print(f"[{suite}/{model_name}] complete ({len(done)}/{len(items)}), using cached scores.", file=sys.stderr, flush=True)
        return done

    import torch

    is_beir = suite.startswith("beir-")
    q_prefix = "task: search result | query: " if is_beir else "task: code retrieval | query: "
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    bs = batch_size if batch_size is not None else MODELS[model_name]["default_bs"]
    t0 = time.perf_counter()
    model, tok, _, dtype = load_model_and_tokenizer(model_name, device)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"[{suite}/{model_name}] loaded {params/1e6:.1f}M params on {device} ({dtype}) in {time.perf_counter()-t0:.1f}s (d={depth}, seq={max_total}, bs={bs})",
        file=sys.stderr,
        flush=True,
    )

    def encode_texts(texts: list[str], max_len: int):
        enc = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        tensors = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        return model.encode(**tensors)

    # Sanity check + warmup
    with torch.inference_mode():
        qv = encode_texts(["task: search result | query: Which planet is known as the Red Planet?"], max_q)
        dv = encode_texts(
            [
                "title: Mars | text: Mars, known for its reddish appearance, is often referred to as the Red Planet.",
                "title: Saturn | text: Saturn is famous for its rings.",
            ],
            max_total,
        )
        sc = (qv @ dv.T).squeeze(0).cpu().tolist()
        assert sc[0] > sc[1], f"[{model_name}] sanity check failed: {sc}"
        _ = encode_texts(["title: a.py | text: def foo(x):\n    return x + 1\n" * 12] * min(4, bs), max_total)
        if device == "mps":
            torch.mps.synchronize()
        print(f"[{suite}/{model_name}] sanity ok (pos={sc[0]:.3f} > neg={sc[1]:.3f})", file=sys.stderr, flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as out_f:
        for idx, item in enumerate(items, 1):
            qid = item["id"]
            if qid in done:
                continue
            docs = item["candidate_texts"]
            if not docs:
                row = {"id": qid, "scores": [], "ms": 0.0, "query_ms": 0.0, "params": params}
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                done[qid] = row
                continue
            q_str = q_prefix + clean_query_for_rerank(item["query"])
            doc_strs = [format_gemma_doc(d, is_beir) for d in docs]
            if device == "mps":
                torch.mps.synchronize()
            t_start = time.perf_counter()
            with torch.inference_mode():
                qv = encode_texts([q_str], max(max_q, 256))
                if device == "mps":
                    torch.mps.synchronize()
                query_ms = (time.perf_counter() - t_start) * 1000.0
                d_vecs = []
                for i in range(0, len(doc_strs), bs):
                    d_vecs.append(encode_texts(doc_strs[i : i + bs], max_total))
                dv = torch.cat(d_vecs, dim=0)
                scores = (qv @ dv.T).squeeze(0).float().cpu().tolist()
                if isinstance(scores, float):
                    scores = [scores]
            if device == "mps":
                torch.mps.synchronize()
            ms = (time.perf_counter() - t_start) * 1000.0
            row = {"id": qid, "scores": scores, "ms": ms, "query_ms": query_ms, "params": params}
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
            done[qid] = row
            if idx % 25 == 0 or idx == len(items):
                lats = sorted(r["ms"] for r in done.values() if r["ms"] > 0)
                qlats = sorted(r.get("query_ms", 0.0) for r in done.values() if r.get("query_ms", 0.0) > 0)
                p50 = lats[len(lats) // 2] if lats else 0.0
                qp50 = qlats[len(qlats) // 2] if qlats else 0.0
                print(
                    f"  [{suite}/{model_name}] {len(done)}/{len(items)} queries  rerank_p50={p50:.0f} ms  query_p50={qp50:.0f} ms",
                    file=sys.stderr,
                    flush=True,
                )

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return done


def score_model_on_suite(
    suite: str,
    model_name: str,
    items: list[dict],
    out_dir: Path,
    depth: int,
    max_q: int,
    max_total: int,
    batch_size: int | None,
    api_workers: int = 6,
) -> dict[str, dict]:
    if MODELS[model_name]["kind"] == "openrouter_rerank":
        return score_openrouter_on_suite(suite, model_name, items, out_dir, depth, max_total, workers=api_workers)
    if MODELS[model_name]["kind"] == "biencoder_gemma":
        return score_biencoder_on_suite(suite, model_name, items, out_dir, depth, max_q, max_total, batch_size)
    out_path = out_dir / f"{model_name}_d{depth}_s{max_total}.jsonl"
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    if len(done) == len(items):
        print(f"[{suite}/{model_name}] complete ({len(done)}/{len(items)}), using cached scores.", file=sys.stderr, flush=True)
        return done

    import torch

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    bs = batch_size if batch_size is not None else MODELS[model_name]["default_bs"]
    t0 = time.perf_counter()
    model, tok, kind, dtype = load_model_and_tokenizer(model_name, device)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"[{suite}/{model_name}] loaded {params/1e6:.1f}M params on {device} ({dtype}) in {time.perf_counter()-t0:.1f}s (d={depth}, seq={max_total}, bs={bs})",
        file=sys.stderr,
        flush=True,
    )

    use_ttids = bool(MODELS[model_name].get("use_token_type_ids", False))

    def run_pair_batch(query: str, docs: list[str], instruction: str) -> list[float]:
        if kind == "qwen3_reranker":
            batch = pack_qwen3_batch(tok, query, docs, instruction, max_q=max_q, max_total=max_total)
        else:
            batch = pack_encoder_batch(
                tok,
                query,
                docs,
                max_q=max_q,
                max_total=max_total,
                use_token_type_ids=use_ttids,
            )
        tensors = {k: torch.tensor(v, device=device) for k, v in batch.items()}
        out = model(**tensors)
        logits = out if isinstance(out, torch.Tensor) else out.logits
        if logits.ndim == 2 and logits.shape[-1] > 1:
            logits = logits[:, -1]
        s = logits.squeeze(-1).float().cpu().tolist()
        return [s] if isinstance(s, float) else s

    # Sanity check + warmup
    with torch.inference_mode():
        sc = run_pair_batch(
            "Which planet is known as the Red Planet?",
            [
                "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
                "Saturn is famous for its rings.",
            ],
            INSTRUCTION_BEIR,
        )
        assert sc[0] > sc[1], f"[{model_name}] sanity check failed: {sc}"
        _ = run_pair_batch("warm up query", ["def foo(x):\n    return x + 1\n" * 12] * min(4, bs), INSTRUCTION_CODE)
        if device == "mps":
            torch.mps.synchronize()
        print(f"[{suite}/{model_name}] sanity ok (pos={sc[0]:.3f} > neg={sc[1]:.3f})", file=sys.stderr, flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    with out_path.open("a") as out_f:
        for idx, item in enumerate(items, 1):
            qid = item["id"]
            if qid in done:
                continue
            docs = item["candidate_texts"]
            if not docs:
                row = {"id": qid, "scores": [], "ms": 0.0, "params": params}
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                done[qid] = row
                continue
            if device == "mps":
                torch.mps.synchronize()
            t_start = time.perf_counter()
            scores: list[float] = []
            with torch.inference_mode():
                for i in range(0, len(docs), bs):
                    scores.extend(run_pair_batch(item["query"], docs[i : i + bs], item["instruction"]))
            if device == "mps":
                torch.mps.synchronize()
            ms = (time.perf_counter() - t_start) * 1000.0
            row = {"id": qid, "scores": scores, "ms": ms, "params": params}
            out_f.write(json.dumps(row) + "\n")
            out_f.flush()
            done[qid] = row
            if idx % 25 == 0 or idx == len(items):
                lats = sorted(r["ms"] for r in done.values() if r["ms"] > 0)
                p50 = lats[len(lats) // 2] if lats else 0.0
                print(
                    f"  [{suite}/{model_name}] {len(done)}/{len(items)} queries  p50={p50:.0f} ms",
                    file=sys.stderr,
                    flush=True,
                )

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return done


# ── Metrics & Bootstrap (unified with Stage-1 reports) ──


def query_metrics_graded(hits: list[str], rel_map: dict[str, int]) -> dict[str, float]:
    """Full P/R/F1/MRR/S/Cov/nDCG over file-deduped ranked hits."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for h in hits:
        p = bs1.chunk_path(h)
        if p not in seen_set:
            seen_set.add(p)
            seen.append(p)

    pos_files = {p for p, g in rel_map.items() if g > 0}
    n_rel = len(pos_files)

    first_rank = None
    for idx, p in enumerate(seen[:20], 1):
        if p in pos_files:
            first_rank = idx
            break
    mrr20 = 1.0 / first_rank if first_rank else 0.0

    def prf(k: int) -> tuple[float, float, float, float]:
        top = seen[:k]
        tp = sum(1 for p in top if p in pos_files)
        prec = tp / k
        rec = tp / n_rel if n_rel > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        s = 1.0 if tp > 0 else 0.0
        return prec, rec, f1, s

    p5, r5, f1_5, s5 = prf(5)
    p10, r10, f1_10, s10 = prf(10)
    p20, r20, f1_20, cov20 = prf(20)
    _, r50, _, cov50 = prf(50)
    s1 = 1.0 if any(p in pos_files for p in seen[:1]) else 0.0
    s3 = 1.0 if any(p in pos_files for p in seen[:3]) else 0.0

    def ndcg(k: int) -> float:
        dcg = 0.0
        for idx, p in enumerate(seen[:k], 1):
            g = rel_map.get(p, 0)
            if g > 0:
                dcg += (2**g - 1) / math.log2(idx + 1)
        ideal = sorted((g for g in rel_map.values() if g > 0), reverse=True)[:k]
        idcg = sum((2**g - 1) / math.log2(idx + 1) for idx, g in enumerate(ideal, 1))
        return dcg / idcg if idcg > 0 else 0.0

    return {
        "mrr20": mrr20,
        "s1": s1,
        "s3": s3,
        "s5": s5,
        "s10": s10,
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
        "cov20": cov20,
        "cov50": cov50,
        "ndcg5": ndcg(5),
        "ndcg10": ndcg(10),
    }


def zscore(xs: list[float]) -> list[float]:
    if not xs:
        return []
    mu = sum(xs) / len(xs)
    var = sum((x - mu) ** 2 for x in xs) / len(xs)
    sd = math.sqrt(var)
    if sd < 1e-8:
        return [0.0 for _ in xs]
    return [(x - mu) / sd for x in xs]


def rerank_hits(item: dict, rr_scores: list[float], blend_w: float) -> list[str]:
    cand_ids = item["candidate_ids"]
    cand_s1 = [
        float(x[0]) if isinstance(x, (list, tuple)) else float(x)
        for x in item["candidate_scores"]
    ]
    n = len(cand_ids)
    if n == 0:
        return list(item["s1_hits"])
    if blend_w >= 0.999:
        combined = rr_scores
    else:
        zs1 = zscore(cand_s1)
        zrr = zscore(rr_scores)
        combined = [(1.0 - blend_w) * a + blend_w * b for a, b in zip(zs1, zrr)]
    order = sorted(range(n), key=lambda i: (-combined[i], i))
    reranked_head = [cand_ids[i] for i in order]
    tail = item["s1_hits"][n:]
    return reranked_head + tail


def oracle_hits(item: dict, depth: int) -> list[str]:
    pos = {p for p, g in item["rel_map"].items() if g > 0}
    head = item["s1_hits"][:depth]
    tail = item["s1_hits"][depth:]
    order = sorted(
        range(len(head)),
        key=lambda i: (-item["rel_map"].get(bs1.chunk_path(head[i]), 0), i),
    )
    return [head[i] for i in order] + tail


def paired_cluster_bootstrap(
    a_pairs: list[tuple[str, float]],
    b_pairs: list[tuple[str, float]],
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    assert len(a_pairs) == len(b_pairs)
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for (t, a), (_, b) in zip(a_pairs, b_pairs):
        by_cluster[t].append(a - b)
    clusters = list(by_cluster.values())
    n_c = len(clusters)
    if n_c == 0:
        return {"delta": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0}
    total_q = sum(len(c) for c in clusters)
    obs = sum(sum(c) for c in clusters) / total_q
    c_sums = [sum(c) for c in clusters]
    c_lens = [len(c) for c in clusters]

    rng = random.Random(seed)
    boot_deltas = []
    null_exceed = 0
    for _ in range(n_resamples):
        s = 0.0
        cnt = 0
        for _ in range(n_c):
            idx = rng.randrange(n_c)
            s += c_sums[idx]
            cnt += c_lens[idx]
        d = s / cnt
        boot_deltas.append(d)
        if abs(d - obs) >= abs(obs) - 1e-12:
            null_exceed += 1
    boot_deltas.sort()
    ci_lo = boot_deltas[int(0.025 * n_resamples)]
    ci_hi = boot_deltas[int(0.975 * n_resamples)]
    p_val = (null_exceed + 1) / (n_resamples + 1)
    return {"delta": obs, "ci_lo": ci_lo, "ci_hi": ci_hi, "p_value": p_val}


def evaluate_suite(
    suite: str,
    items: list[dict],
    slices: dict[str, list[int]],
    model_runs: dict[str, dict[str, dict]],
    depth: int,
    max_total: int,
    out_dir: Path,
) -> str:
    variants: list[tuple[str, list[list[str]], list[float]]] = []

    # Baseline Stage-1.5 prod_defaults
    s1_hits_all = [it["s1_hits"] for it in items]
    s1_lats_all = [it["s1_total_ms"] for it in items]
    variants.append(("stage15_prod_defaults", s1_hits_all, s1_lats_all))

    # Reranker variants: pure + z-score blends (0.70 and 0.50)
    for mname, done in model_runs.items():
        lats = [float(done[it["id"]]["ms"]) for it in items]
        for label, w in (("pure", 1.0), ("blend70", 0.70), ("blend50", 0.50)):
            hits_list = [rerank_hits(it, done[it["id"]]["scores"], w) for it in items]
            variants.append((f"{mname} ({label})", hits_list, lats))

    # Oracle ceilings for context
    variants.append((f"oracle_top{depth}", [oracle_hits(it, depth) for it in items], [0.0] * len(items)))
    if depth < 50:
        variants.append(("oracle_top50", [oracle_hits(it, 50) for it in items], [0.0] * len(items)))

    per_var_metrics = {
        vname: [query_metrics_graded(h, it["rel_map"]) for h, it in zip(hlist, items)]
        for vname, hlist, _ in variants
    }
    lats_by_var = {vname: lats for vname, _, lats in variants}

    summary = {"suite": suite, "depth": depth, "max_total": max_total, "slices": {}, "bootstrap_vs_stage15": {}}
    lines = [
        f"# Stage-2 Reranker Benchmark — `{suite}` (pool top-{depth}, max_len={max_total})",
        "",
    ]

    for sname, idxs in slices.items():
        if not idxs:
            continue
        summary["slices"][sname] = {}
        lines.append(f"## Slice: `{sname}` (n={len(idxs)})")
        lines.append("")
        lines.append(
            "| Variant | MRR@20 | S@1 | S@3 | S@5 | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | R@20 | F1@20 | Cov@20 | nDCG@5 | nDCG@10 | p50 ms | p90 ms |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for vname, _, _ in variants:
            ms = [per_var_metrics[vname][i] for i in idxs]
            agg = {k: sum(m[k] for m in ms) / len(ms) for k in ms[0].keys()}
            slats = sorted(lats_by_var[vname][i] for i in idxs)
            p50 = slats[len(slats) // 2] if slats else 0.0
            p90 = slats[int(0.90 * (len(slats) - 1))] if slats else 0.0
            agg["p50_ms"] = p50
            agg["p90_ms"] = p90
            summary["slices"][sname][vname] = agg
            lines.append(
                f"| `{vname}` | {agg['mrr20']:.4f} | {agg['s1']:.4f} | {agg['s3']:.4f} | {agg['s5']:.4f} | "
                f"{agg['p5']:.4f} | {agg['r5']:.4f} | {agg['f1_5']:.4f} | "
                f"{agg['p10']:.4f} | {agg['r10']:.4f} | {agg['f1_10']:.4f} | "
                f"{agg['r20']:.4f} | {agg['f1_20']:.4f} | {agg['cov20']:.4f} | "
                f"{agg['ndcg5']:.4f} | {agg['ndcg10']:.4f} | {p50:.1f} | {p90:.1f} |"
            )
        lines.append("")

        # Paired bootstrap vs stage15_prod_defaults
        summary["bootstrap_vs_stage15"][sname] = {}
        lines.append(f"### Paired Bootstrap vs `stage15_prod_defaults` (`{sname}`)")
        lines.append("")
        lines.append("| Variant | MRR@20 delta (95% CI, p) | F1@5 delta (95% CI, p) | R@5 delta (95% CI, p) | nDCG@10 delta (95% CI, p) |")
        lines.append("|---|---|---|---|---|")
        base_ms = [per_var_metrics["stage15_prod_defaults"][i] for i in idxs]
        clusters = [items[i]["task"] for i in idxs]
        for vname, _, _ in variants:
            if vname == "stage15_prod_defaults" or vname.startswith("oracle_"):
                continue
            cand_ms = [per_var_metrics[vname][i] for i in idxs]
            bmap = {}
            for key in ("mrr20", "f1_5", "r5", "ndcg10"):
                bmap[key] = paired_cluster_bootstrap(
                    [(c, m[key]) for c, m in zip(clusters, cand_ms)],
                    [(c, m[key]) for c, m in zip(clusters, base_ms)],
                )
            summary["bootstrap_vs_stage15"][sname][vname] = bmap
            def fmt(d: dict[str, float]) -> str:
                return f"{d['delta']:+.4f} [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}] p={d['p_value']:.4f}"
            lines.append(
                f"| `{vname}` | {fmt(bmap['mrr20'])} | {fmt(bmap['f1_5'])} | {fmt(bmap['r5'])} | {fmt(bmap['ndcg10'])} |"
            )
        lines.append("")

    report = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_d{depth}_s{max_total}.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / f"report_d{depth}_s{max_total}.md").write_text(report + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark Stage-2 rerankers on Stage-1.5 pools")
    ap.add_argument("--suite", required=True, choices=list(SUITE_DEFAULTS))
    ap.add_argument("--models", default="ettin-68m,horizon-small,ettin-150m,qwen3-0.6b")
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--max-q", type=int, default=160)
    ap.add_argument("--max-total", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--api-workers", type=int, default=6)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="Verify pool/text loading only")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_OUT_ROOT / args.suite)
    items, slices = load_suite(args.suite, args.depth)
    if args.dry_run:
        print(f"Dry run OK: {len(items)} items, slices={ {k: len(v) for k, v in slices.items()} }")
        return

    model_list = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_list:
        if m not in MODELS:
            raise SystemExit(f"Unknown model {m!r}; choices: {list(MODELS)}")

    model_runs: dict[str, dict[str, dict]] = {}
    for m in model_list:
        model_runs[m] = score_model_on_suite(
            args.suite,
            m,
            items,
            out_dir,
            depth=args.depth,
            max_q=args.max_q,
            max_total=args.max_total,
            batch_size=args.batch_size,
            api_workers=args.api_workers,
        )

    report = evaluate_suite(args.suite, items, slices, model_runs, args.depth, args.max_total, out_dir)
    print(report)


if __name__ == "__main__":
    main()
