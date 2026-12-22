#!/usr/bin/env python3
"""Offline Leakage-Free LambdaMART (LightGBM) Stage-2A Reranker Benchmark.

Trains shallow, pure-Rust-deployable LightGBM LambdaMART models over zero-cost
Stage-1/Stage-1.5 candidate features across all 5 hips benchmark suites:
  - oss-issues (n=295, 4 OSS repos)
  - real-replay (n=59, real coding-agent logs)
  - usage-commits (n=249, local commit-fix queries)
  - beir-scifact (n=300, scientific prose)
  - beir-nfcorpus (n=323, medical prose)

Strict leakage-prevention protocols:
  1. Leave-One-Repo-Out (LORO) CV on oss-issues (never trains on the target repo).
  2. 100% Zero-Shot Transfer from oss-issues -> real-replay, usage-commits,
     beir-scifact, beir-nfcorpus.
  3. Repo-Disjoint Multi-Source CV combining oss-issues + usage-commits/dev
     (excluding any repo appearing in the evaluated fold).

All deltas are evaluated with paired bootstrap (task-clustered on oss-issues,
query-paired on replay & BEIR) directly against Stage-1.5 `prod_defaults`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench_beir as bb
import bench_real_replay as brr
import bench_stage1 as bs1

CODE_EXTS = {
    "rs", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs", "go", "java",
    "c", "h", "cc", "cpp", "cxx", "hpp", "swift", "kt", "kts", "rb",
    "cs", "php", "scala", "sh", "bash", "zsh", "lua", "zig", "ex", "exs",
    "ml", "mli", "hs", "clj", "dart", "r", "m", "mm", "sql", "proto",
    "vue", "svelte", "sol",
}
DOC_EXTS = {"md", "mdx", "rst", "txt", "adoc", "org", "tex", "html", "htm"}
CFG_EXTS = {"json", "yaml", "yml", "toml", "ini", "cfg", "conf", "xml", "lock"}

NON_ENGLISH_LANG_CODES = {
    "af", "am", "ar", "az", "bg", "bn", "bs", "ca", "cs", "cy", "da", "de",
    "el", "eo", "es", "et", "eu", "fa", "fi", "fo", "fr", "ga", "gd", "gl",
    "gu", "ha", "he", "hi", "hr", "hu", "hy", "id", "it", "ja", "jv", "ka",
    "kk", "km", "kn", "ko", "ku", "ky", "lb", "lo", "lt", "lv", "mk", "ml",
    "mn", "mr", "ms", "mt", "nb", "ne", "nl", "nn", "no", "pa", "pl", "ps",
    "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr", "sv", "sw", "ta", "te",
    "tg", "th", "tk", "tl", "tr", "ug", "uk", "ur", "uz", "vi", "yi", "yo",
    "zh", "zu", "em",
}

I18N_INTENT_TOKENS = {
    "i18n", "l10n", "locale", "locales", "localize", "localized", "localization",
    "translate", "translated", "translation", "translations", "multilingual",
    "arabic", "chinese", "french", "german", "japanese", "korean", "portuguese",
    "russian", "spanish", "ukrainian", "vietnamese", "turkish", "polish",
}

TEST_QUERY_TOKENS = {"test", "tests", "testing", "pytest", "unittest", "spec", "specs", "assert", "mock", "fixture"}
DOC_QUERY_TOKENS = {"doc", "docs", "documentation", "readme", "tutorial", "guide", "markdown", "sphinx", "mkdocs"}
EXAMPLE_QUERY_TOKENS = {"example", "examples", "demo", "sample", "samples", "benchmark", "benchmarks", "script", "scripts"}
META_QUERY_TOKENS = {"changelog", "changes", "history", "release", "releases", "contributing", "license", "template", "readme"}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "are", "was",
    "were", "not", "but", "can", "all", "one", "use", "using", "when", "what",
    "how", "why", "where", "does", "should", "would", "could", "into", "some",
    "also", "only", "more", "than", "then", "there", "here", "file", "code",
    "error", "issue", "bug", "fix", "work", "working", "expected", "actual",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_OR_SNAKE_RE = re.compile(r"(?:[a-z][A-Z]|[A-Za-z0-9]_[A-Za-z0-9])")


def parse_chunk_id(doc_id: str) -> tuple[str, int, int]:
    """Return (file_path, start_line, end_line)."""
    if ":" in doc_id:
        path, span = doc_id.rsplit(":", 1)
        if "-" in span:
            a, b = span.split("-", 1)
            if a.isdigit() and b.isdigit():
                return path, int(a), int(b)
    return doc_id, 1, 1


def is_localized_doc(path: str) -> bool:
    parts = path.lower().split("/")
    for i, seg in enumerate(parts[:-1]):
        if seg in ("docs", "doc", "documentation", "i18n", "locales", "locale") and i + 1 < len(parts) - 1:
            nxt = parts[i + 1].split("-")[0].split("_")[0]
            if nxt in NON_ENGLISH_LANG_CODES:
                return True
    fname = parts[-1]
    dot_parts = fname.split(".")
    if len(dot_parts) >= 3 and dot_parts[-1] in ("md", "rst", "txt"):
        lang = dot_parts[-2].split("-")[0].split("_")[0]
        if lang in NON_ENGLISH_LANG_CODES:
            return True
    return False


def is_boilerplate(path: str) -> bool:
    low = path.lower()
    fname = low.rsplit("/", 1)[-1]
    stem = fname.split(".", 1)[0]
    if stem in ("changelog", "changes", "history", "contributing", "license", "copying", "code_of_conduct", "security"):
        return True
    if ".github/" in low and "template" in low:
        return True
    return False


def is_test_path(path: str) -> bool:
    low = path.lower()
    parts = low.split("/")
    fname = parts[-1]
    for seg in parts[:-1]:
        if seg in ("test", "tests", "__tests__", "spec", "specs", "testing", "testdata", "fixtures"):
            return True
    if fname.startswith("test_") or fname.endswith("_test.py") or fname.endswith("_test.go") or fname.endswith("_test.rs"):
        return True
    if ".test." in fname or ".spec." in fname or fname.startswith("tests."):
        return True
    return False


def is_docs_dir(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(seg in ("docs", "doc", "documentation", "guide", "guides", "tutorial", "tutorials", "website", "site") for seg in parts)


def is_example_path(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(seg in ("examples", "example", "samples", "sample", "demo", "demos", "benchmarks", "benchmark", "bench", "scripts", "tools") for seg in parts)


def is_src_dir(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(seg in ("src", "lib", "pkg", "internal", "core", "app", "packages", "crates") for seg in parts)


def is_init_file(path: str) -> bool:
    fname = path.lower().rsplit("/", 1)[-1]
    return fname in ("__init__.py", "mod.rs", "lib.rs", "index.ts", "index.tsx", "index.js", "index.jsx")


FEATURE_NAMES = [
    # Core fusion & score features
    "prod_score",
    "prod_rank_inv",
    "weighted_raw_25",
    "prod_delta_stage15",
    "bm25_raw",
    "bm25_log",
    "bm25_norm",
    "bm25_sat10",
    "bm25_zscore",
    "bm25_ratio_max",
    "sem_raw",
    "sem_zscore",
    "sem_gap_max",
    "sem_norm",
    # Rank & RRF features
    "bm25_inv_rank60",
    "sem_inv_rank60",
    "bm25_inv_rank20",
    "sem_inv_rank20",
    "rrf_k60",
    "rrf_k20",
    "in_both_lists",
    "in_bm25",
    "in_sem_pool",
    "bm25_x_sem",
    "rank_diff",
    # Multi-chunk corroboration & chunk geometry
    "file_chunk_cnt_bm25",
    "file_chunk_cnt_sem",
    "file_chunk_cnt_total",
    "chunk_span_log",
    "chunk_start_log",
    "is_first_chunk",
    # Query-level confidence & regime features
    "q_len_log",
    "q_tok_cnt_log",
    "q_has_ident",
    "q_has_path_sep",
    "q_bm25_max_log",
    "q_bm25_top12_ratio",
    "q_sem_max",
    "q_sem_std",
    "q_pool_frac_code",
    # File-role & intent-guarded structural features
    "path_depth",
    "is_code_ext",
    "is_doc_ext",
    "is_cfg_ext",
    "is_test_path",
    "is_docs_dir",
    "is_example_path",
    "is_src_dir",
    "is_boilerplate",
    "is_readme",
    "is_localized_doc",
    "is_init_file",
    "unrequested_test",
    "unrequested_doc",
    "unrequested_example",
    "unrequested_boil",
    "unrequested_i18n",
    # Path-query lexical overlap
    "stem_exact_match",
    "path_tok_overlap_cnt",
    "path_tok_overlap_frac",
    "path_substr_match",
]


def build_query_examples(
    qid: str,
    suite: str,
    repo: str,
    task_id: str,
    split: str,
    qtext: str,
    raw_res: dict,
    rel_map: dict[str, int],
    is_beir: bool,
    pool_mode: str = "union",
    extra_meta: dict | None = None,
) -> dict:
    """Build candidate feature matrix and relevance labels for one query."""

    def norm_file(hit_id: str) -> str:
        return bb.doc_id_from_hit(hit_id) if is_beir else parse_chunk_id(hit_id)[0]

    # Collect per-file best info across all available Stage-1/Stage-1.5 lists
    prod_hits = raw_res["prod_defaults"]["hits"]
    prod_scores = raw_res["prod_defaults"]["scores"]
    rrf60_hits = raw_res["rrf_k60"]["hits"]
    rrf60_scores = raw_res["rrf_k60"]["scores"]
    rrf20_hits = raw_res["rrf_k20"]["hits"]
    bm25_hits = raw_res["bm25"]["hits"]
    bm25_scores = raw_res["bm25"]["scores"]
    sem_hits = raw_res["semantic_hnsw"]["hits"]
    sem_scores = raw_res["semantic_hnsw"]["scores"]

    # Track chunk counts per file in BM25 and Semantic top-50 lists
    bm25_file_cnt: dict[str, int] = defaultdict(int)
    bm25_file_best: dict[str, tuple[int, float, str]] = {}
    for rank, (h, s) in enumerate(zip(bm25_hits, bm25_scores), 1):
        f = norm_file(h)
        bm25_file_cnt[f] += 1
        sc = float(s[0] if isinstance(s, list) else s)
        if f not in bm25_file_best:
            bm25_file_best[f] = (rank, sc, h)

    sem_file_cnt: dict[str, int] = defaultdict(int)
    sem_file_best: dict[str, tuple[int, float, str]] = {}
    for rank, (h, s) in enumerate(zip(sem_hits, sem_scores), 1):
        f = norm_file(h)
        sem_file_cnt[f] += 1
        sc = float(s[2] if isinstance(s, list) and len(s) >= 3 else (s[0] if isinstance(s, list) else s))
        if f not in sem_file_best:
            sem_file_best[f] = (rank, sc, h)

    prod_by_file: dict[str, tuple[int, float, float, float, str]] = {}
    for rank, (h, s) in enumerate(zip(prod_hits, prod_scores), 1):
        f = norm_file(h)
        if f not in prod_by_file:
            prod_by_file[f] = (rank, float(s[0]), float(s[1]), float(s[2]), h)

    rrf60_by_file: dict[str, tuple[int, float, float, float, str]] = {}
    for rank, (h, s) in enumerate(zip(rrf60_hits, rrf60_scores), 1):
        f = norm_file(h)
        if f not in rrf60_by_file:
            rrf60_by_file[f] = (rank, float(s[0]), float(s[1]), float(s[2]), h)

    rrf20_scores = raw_res["rrf_k20"]["scores"]
    rrf20_by_file: dict[str, tuple[int, float, float, float, str]] = {}
    for rank, (h, s) in enumerate(zip(rrf20_hits, rrf20_scores), 1):
        f = norm_file(h)
        if f not in rrf20_by_file:
            rrf20_by_file[f] = (rank, float(s[0]), float(s[1]), float(s[2]), h)

    # Decide candidate pool
    cand_files: list[str] = []
    seen: set[str] = set()
    if pool_mode == "prod_only":
        sources = [prod_hits]
    else:
        sources = [prod_hits, rrf60_hits, rrf20_hits, bm25_hits, sem_hits]
    for src in sources:
        for h in src:
            f = norm_file(h)
            if f not in seen:
                seen.add(f)
                cand_files.append(f)

    if not cand_files:
        return {
            "qid": qid, "suite": suite, "repo": repo, "task_id": task_id,
            "split": split, "rel_map": rel_map, "is_beir": is_beir,
            "cand_ids": [], "cand_files": [], "X": np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int32),
            "prod_hits": prod_hits, "extra_meta": extra_meta or {},
        }

    # Resolve best available (chunk_id, bm25_raw, sem_raw, prod_score, prod_rank) per candidate file
    rec_list = []
    for f in cand_files:
        if f in prod_by_file:
            pr, ps, b_raw, s_raw, cid = prod_by_file[f]
        elif f in rrf60_by_file:
            pr = 60
            _, _, b_raw, s_raw, cid = rrf60_by_file[f]
            ps = -1.0  # mark absent from prod_top50
        elif f in rrf20_by_file:
            pr = 65
            _, _, b_raw, s_raw, cid = rrf20_by_file[f]
            ps = -1.0
        else:
            pr = 70
            ps = -1.0
            b_raw = bm25_file_best[f][1] if f in bm25_file_best else 0.0
            s_raw = sem_file_best[f][1] if f in sem_file_best else 0.0
            cid = bm25_file_best[f][2] if f in bm25_file_best else sem_file_best[f][2]
        # Fill missing b_raw/s_raw from pure lists if zero
        if b_raw <= 0.0 and f in bm25_file_best:
            b_raw = bm25_file_best[f][1]
        if s_raw <= 0.0 and f in sem_file_best:
            s_raw = sem_file_best[f][1]
        b_rank = bm25_file_best[f][0] if f in bm25_file_best else 0
        s_rank = sem_file_best[f][0] if f in sem_file_best else 0
        rec_list.append((f, cid, pr, ps, b_raw, s_raw, b_rank, s_rank))

    n = len(rec_list)
    b_arr = np.array([r[4] for r in rec_list], dtype=np.float64)
    s_arr = np.array([r[5] for r in rec_list], dtype=np.float64)

    pos_b = b_arr[b_arr > 0.0]
    b_lo = float(pos_b.min()) if len(pos_b) else 0.0
    b_hi = float(pos_b.max()) if len(pos_b) else 0.0
    b_span = b_hi - b_lo
    b_mean = float(b_arr.mean())
    b_std = float(b_arr.std()) + 1e-6

    s_lo = float(s_arr.min())
    s_hi = float(s_arr.max())
    s_span = s_hi - s_lo
    s_mean = float(s_arr.mean())
    s_std = float(s_arr.std()) + 1e-6

    # Top-1 vs Top-2 BM25 ratio (lexical sharpness / confidence!)
    b_sorted = np.sort(b_arr)[::-1]
    q_bm25_max = float(b_sorted[0]) if n >= 1 else 0.0
    q_bm25_second = float(b_sorted[1]) if n >= 2 else 0.0
    q_bm25_top12_ratio = (q_bm25_max / (q_bm25_second + 1e-3)) if q_bm25_max > 0 else 0.0
    q_bm25_top12_ratio = min(q_bm25_top12_ratio, 10.0)

    # Query features
    q_low = qtext.lower()
    q_tokens_raw = TOKEN_RE.findall(qtext)
    q_tokens_low = [t.lower() for t in q_tokens_raw]
    q_tok_set = set(q_tokens_low)
    q_dist_tokens = [t for t in q_tok_set if len(t) >= 3 and t not in STOPWORDS]
    q_len_log = math.log1p(len(qtext))
    q_tok_cnt_log = math.log1p(len(q_tokens_raw))
    q_has_ident = 1.0 if CAMEL_OR_SNAKE_RE.search(qtext) else 0.0
    q_has_path_sep = 1.0 if ("/" in qtext or re.search(r"\.[a-z]{1,4}\b", q_low)) else 0.0
    q_is_ascii = qtext.isascii()

    q_mentions_test = bool(q_tok_set & TEST_QUERY_TOKENS)
    q_mentions_doc = bool(q_tok_set & DOC_QUERY_TOKENS)
    q_mentions_example = bool(q_tok_set & EXAMPLE_QUERY_TOKENS)
    q_mentions_meta = bool(q_tok_set & META_QUERY_TOKENS)
    q_mentions_i18n = bool(q_tok_set & I18N_INTENT_TOKENS)

    # Pool-level code fraction (distinguishes code repos from pure prose/BEIR corpora!)
    code_flags = []
    for r in rec_list:
        f = r[0]
        ext = f.rsplit(".", 1)[-1].lower() if "." in f.rsplit("/", 1)[-1] else ""
        code_flags.append(1.0 if (not is_beir and ext in CODE_EXTS) else 0.0)
    q_pool_frac_code = float(sum(code_flags)) / max(n, 1)

    # Recompute exact within-pool BM25 & Sem ranks for every candidate so even
    # candidates outside raw top-50 get consistent within-pool ranks
    b_order = np.argsort(-b_arr, kind="mergesort")
    b_pool_rank = np.zeros(n, dtype=np.int32)
    rk = 0
    for idx in b_order:
        if b_arr[idx] > 0.0:
            rk += 1
            b_pool_rank[idx] = rk

    s_order = np.argsort(-s_arr, kind="mergesort")
    s_pool_rank = np.zeros(n, dtype=np.int32)
    rk = 0
    for idx in s_order:
        if s_arr[idx] > 0.0:
            rk += 1
            s_pool_rank[idx] = rk

    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    y = np.zeros((n,), dtype=np.int32)
    cand_ids = []

    for i, (f, cid, pr, ps, b_raw, s_raw, b_rank_ext, s_rank_ext) in enumerate(rec_list):
        cand_ids.append(cid)
        y[i] = int(rel_map.get(f, 0))

        b_norm = 0.0 if b_raw <= 0.0 else (1.0 if b_span <= 1e-6 else (b_raw - b_lo) / b_span)
        b_sat10 = (b_raw / (b_raw + 10.0)) if b_raw > 0.0 else 0.0
        b_log = math.log1p(max(b_raw, 0.0))
        b_z = (b_raw - b_mean) / b_std
        b_ratio_max = (b_raw / b_hi) if b_hi > 0.0 else 0.0

        s_z = (s_raw - s_mean) / s_std
        s_gap_max = s_raw - s_hi
        s_norm = 0.0 if s_span <= 1e-6 else (s_raw - s_lo) / s_span

        weighted_raw_25 = 0.25 * b_norm + 0.75 * s_raw
        eff_prod_score = ps if ps >= 0.0 else weighted_raw_25
        prod_delta = eff_prod_score - weighted_raw_25

        br = b_rank_ext if b_rank_ext > 0 else int(b_pool_rank[i])
        sr = s_rank_ext if s_rank_ext > 0 else int(s_pool_rank[i])
        inv_b60 = (61.0 / (60.0 + br)) if br > 0 else 0.0
        inv_s60 = (61.0 / (60.0 + sr)) if sr > 0 else 0.0
        inv_b20 = (21.0 / (20.0 + br)) if br > 0 else 0.0
        inv_s20 = (21.0 / (20.0 + sr)) if sr > 0 else 0.0
        rrf60 = 0.5 * (inv_b60 + inv_s60)
        rrf20 = 0.5 * (inv_b20 + inv_s20)
        in_both = 1.0 if (b_raw > 0.0 and s_rank_ext > 0) else 0.0
        in_bm25 = 1.0 if b_raw > 0.0 else 0.0
        in_sem_pool = 1.0 if s_rank_ext > 0 else 0.0
        rank_diff = ((br if br > 0 else 65) - (sr if sr > 0 else 65)) / 50.0

        _, start_line, end_line = parse_chunk_id(cid)
        span_lines = max(1, end_line - start_line + 1)

        # File-role & path features (zeroed/neutral on BEIR doc IDs naturally!)
        if is_beir:
            path_depth = 0.0
            code_ext = 0.0
            doc_ext = 1.0
            cfg_ext = 0.0
            test_f = 0.0
            docs_d = 0.0
            ex_f = 0.0
            src_d = 0.0
            boil_f = 0.0
            readme_f = 0.0
            i18n_f = 0.0
            init_f = 0.0
            stem_match = 0.0
            ov_cnt = 0.0
            ov_frac = 0.0
            sub_match = 0.0
        else:
            path_depth = float(f.count("/"))
            fname = f.rsplit("/", 1)[-1].lower()
            ext = fname.rsplit(".", 1)[-1] if "." in fname else ""
            stem = fname.rsplit(".", 1)[0] if "." in fname else fname
            code_ext = 1.0 if ext in CODE_EXTS else 0.0
            doc_ext = 1.0 if ext in DOC_EXTS else 0.0
            cfg_ext = 1.0 if ext in CFG_EXTS else 0.0
            test_f = 1.0 if is_test_path(f) else 0.0
            docs_d = 1.0 if is_docs_dir(f) else 0.0
            ex_f = 1.0 if is_example_path(f) else 0.0
            src_d = 1.0 if is_src_dir(f) else 0.0
            boil_f = 1.0 if is_boilerplate(f) else 0.0
            readme_f = 1.0 if stem.startswith("readme") else 0.0
            i18n_f = 1.0 if is_localized_doc(f) else 0.0
            init_f = 1.0 if is_init_file(f) else 0.0

            path_segs = {s.lower() for s in re.split(r"[^A-Za-z0-9]+", f) if len(s) >= 2}
            stem_match = 1.0 if (len(stem) >= 3 and stem in q_tok_set) else 0.0
            ov = sum(1 for t in q_dist_tokens if t in path_segs)
            ov_cnt = float(ov)
            ov_frac = float(ov) / max(min(len(q_dist_tokens), 6), 1) if q_dist_tokens else 0.0
            sub_match = 1.0 if (fname in q_low or f.lower() in q_low) else 0.0

        is_code_repo = 1.0 if q_pool_frac_code > 0.1 else 0.0
        unreq_test = 1.0 if (test_f > 0.5 and not q_mentions_test) else 0.0
        unreq_doc = 1.0 if ((docs_d > 0.5 or doc_ext > 0.5 or readme_f > 0.5) and not q_mentions_doc and is_code_repo > 0.5) else 0.0
        unreq_ex = 1.0 if (ex_f > 0.5 and not q_mentions_example) else 0.0
        unreq_boil = 1.0 if (boil_f > 0.5 and not q_mentions_meta) else 0.0
        unreq_i18n = 1.0 if (i18n_f > 0.5 and q_is_ascii and not q_mentions_i18n) else 0.0

        bc = float(bm25_file_cnt.get(f, 0))
        sc = float(sem_file_cnt.get(f, 0))

        X[i] = [
            eff_prod_score,
            1.0 / (10.0 + pr),
            weighted_raw_25,
            prod_delta,
            b_raw,
            b_log,
            b_norm,
            b_sat10,
            b_z,
            b_ratio_max,
            s_raw,
            s_z,
            s_gap_max,
            s_norm,
            inv_b60,
            inv_s60,
            inv_b20,
            inv_s20,
            rrf60,
            rrf20,
            in_both,
            in_bm25,
            in_sem_pool,
            b_norm * s_raw,
            rank_diff,
            bc,
            sc,
            bc + sc,
            math.log1p(span_lines),
            math.log1p(max(start_line - 1, 0)),
            1.0 if start_line <= 5 else 0.0,
            q_len_log,
            q_tok_cnt_log,
            q_has_ident,
            q_has_path_sep,
            math.log1p(max(q_bm25_max, 0.0)),
            q_bm25_top12_ratio,
            s_hi,
            s_std,
            q_pool_frac_code,
            path_depth,
            code_ext,
            doc_ext,
            cfg_ext,
            test_f,
            docs_d,
            ex_f,
            src_d,
            boil_f,
            readme_f,
            i18n_f,
            init_f,
            unreq_test,
            unreq_doc,
            unreq_ex,
            unreq_boil,
            unreq_i18n,
            stem_match,
            ov_cnt,
            ov_frac,
            sub_match,
        ]

    return {
        "qid": qid,
        "suite": suite,
        "repo": repo,
        "task_id": task_id,
        "split": split,
        "rel_map": rel_map,
        "is_beir": is_beir,
        "cand_ids": cand_ids,
        "cand_files": cand_files,
        "X": X,
        "y": y,
        "prod_hits": prod_hits,
        "extra_meta": extra_meta or {},
    }


def load_all_suites(pool_mode: str = "union") -> dict[str, list[dict]]:
    suites: dict[str, list[dict]] = {}

    # 1. oss-issues
    qrows = bs1.load_queries(ROOT / "benchmarks/oss-issues/queries.jsonl")
    polluted = bs1.detect_polluted_idqs(qrows)
    by_id = {q["id"]: q for q in qrows}
    oss_exs = []
    for line in (ROOT / "target/stage1-bench/oss-issues-fusion/raw.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        snap = json.loads(line)
        tid = snap["task"]
        for r in snap["results"]:
            q = by_id.get(r["id"])
            if not q:
                continue
            rel_map = {p: 1 for p in q["refs"]}
            oss_exs.append(build_query_examples(
                qid=q["id"], suite="oss-issues", repo=q["repo"], task_id=tid,
                split=q["mode"], qtext=q["query"], raw_res=r, rel_map=rel_map,
                is_beir=False, pool_mode=pool_mode,
                extra_meta={"polluted": q["id"] in polluted},
            ))
    suites["oss-issues"] = oss_exs

    # 2 & 3. real-replay and usage-commits
    for sname, raw_rel, q_rel in [
        ("real-replay", "target/stage1-bench/real-replay-fusion/raw.jsonl", "target/stage1-bench/real-replay/queries.jsonl"),
        ("usage-commits", "target/stage1-bench/usage-commits-fusion/raw.jsonl", "target/stage1-bench/usage-commits/queries.jsonl"),
    ]:
        qmeta = {}
        for line in (ROOT / q_rel).read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                qmeta[obj["id"]] = obj
        exs = []
        for line in (ROOT / raw_rel).read_text().splitlines():
            if not line.strip():
                continue
            snap = json.loads(line)
            for r in snap["results"]:
                m = qmeta.get(r["id"])
                if not m:
                    continue
                rel_map = {p: int(g) for p, g in m["qrels"]}
                exs.append(build_query_examples(
                    qid=m["id"], suite=sname, repo=m["repo"], task_id=m["task"],
                    split=m["split"], qtext=m["query"], raw_res=r, rel_map=rel_map,
                    is_beir=False, pool_mode=pool_mode,
                    extra_meta={
                        "used_grep_fallback": bool(m.get("used_grep_fallback")),
                        "path_glob": r.get("path_glob"),
                    },
                ))
        suites[sname] = exs

    # 4 & 5. BEIR scifact and nfcorpus
    for bname in ("scifact", "nfcorpus"):
        ds_dir = ROOT / f"target/stage1-bench/beir-fusion/{bname}"
        raw = json.loads((ds_dir / "raw_test.json").read_text())
        id_map = {}
        for line in (ds_dir / "corpus.jsonl").read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                orig = str(obj["_id"])
                id_map[orig] = bb.sanitize_id(orig)
        qlist, qrels = bb.load_beir_queries_and_qrels(ds_dir, "test", id_map)
        qtext_by_id = {q["id"]: q["query"] for q in qlist}
        exs = []
        for r in raw["results"]:
            qid = r["id"]
            exs.append(build_query_examples(
                qid=qid, suite=f"beir-{bname}", repo=f"beir-{bname}", task_id=qid,
                split="test", qtext=qtext_by_id.get(qid, ""), raw_res=r,
                rel_map=qrels[qid], is_beir=True, pool_mode=pool_mode,
            ))
        suites[f"beir-{bname}"] = exs

    return suites


def fit_lambdamart(
    train_exs: list[dict],
    val_exs: list[dict] | None = None,
    num_leaves: int = 7,
    max_depth: int = 3,
    n_estimators: int = 80,
    learning_rate: float = 0.05,
    min_child_samples: int = 50,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_lambda: float = 5.0,
    objective: str = "lambdarank",
    seed: int = 42,
) -> lgb.LGBMRanker:
    # Filter queries with at least one positive and one negative candidate
    tr = [e for e in train_exs if len(e["y"]) >= 2 and e["y"].max() > 0 and e["y"].min() == 0]
    X_tr = np.vstack([e["X"] for e in tr])
    y_tr = np.concatenate([e["y"] for e in tr])
    g_tr = [len(e["y"]) for e in tr]

    # Map relevance grades cleanly (LightGBM lambdarank accepts 0..4)
    y_tr = np.clip(y_tr, 0, 4)

    model = lgb.LGBMRanker(
        objective=objective,
        metric="ndcg",
        eval_at=[5, 10, 20],
        lambdarank_truncation_level=20,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        subsample=subsample,
        subsample_freq=1,
        colsample_bytree=colsample_bytree,
        reg_lambda=reg_lambda,
        reg_alpha=1.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    if val_exs:
        va = [e for e in val_exs if len(e["y"]) >= 2 and e["y"].max() > 0]
        if va:
            X_va = np.vstack([e["X"] for e in va])
            y_va = np.clip(np.concatenate([e["y"] for e in va]), 0, 4)
            g_va = [len(e["y"]) for e in va]
            model.fit(
                X_tr, y_tr, group=g_tr,
                eval_set=[(X_va, y_va)], eval_group=[g_va],
                callbacks=[lgb.early_stopping(20, verbose=False)],
            )
            return model
    model.fit(X_tr, y_tr, group=g_tr)
    return model


def predict_hits(model: lgb.LGBMRanker, ex: dict) -> list[str]:
    if len(ex["cand_ids"]) == 0:
        return []
    scores = model.predict(ex["X"])
    order = np.argsort(-scores, kind="mergesort")
    return [ex["cand_ids"][i] for i in order[:50]]


def eval_predictions(exs: list[dict], pred_hits_list: list[list[str]], title: str) -> dict:
    is_oss = exs[0]["suite"] == "oss-issues"
    is_beir = exs[0]["is_beir"]
    m_keys = ["mrr", "f1_5", "ndcg10", "r20", "cov20", "cov50"] if is_beir else ["file_mrr", "f1_5", "ndcg10", "r20", "cov20", "cov50"]

    base_rows = []
    pred_rows = []
    for ex, ph in zip(exs, pred_hits_list):
        if is_oss:
            refs = {p for p, g in ex["rel_map"].items() if g > 0}
            bm = bs1.query_metrics(ex["prod_hits"], refs)
            pm = bs1.query_metrics(ph, refs)
            # Align key names
            bm["f1_5"] = bm["cf1_5"]
            pm["f1_5"] = pm["cf1_5"]
            base_rows.append((ex["task_id"], bm))
            pred_rows.append((ex["task_id"], pm))
        elif is_beir:
            bm = bb.query_metrics(ex["prod_hits"], ex["rel_map"])
            pm = bb.query_metrics(ph, ex["rel_map"])
            base_rows.append((ex["qid"], bm))
            pred_rows.append((ex["qid"], pm))
        else:
            bm = brr.query_metrics(ex["prod_hits"], ex["rel_map"])
            pm = brr.query_metrics(ph, ex["rel_map"])
            base_rows.append((ex["qid"], bm))
            pred_rows.append((ex["qid"], pm))

    n = len(exs)
    out = {}
    parts = []
    for k in m_keys:
        b_mean = sum(m[k] for _, m in base_rows) / n
        p_mean = sum(m[k] for _, m in pred_rows) / n
        if is_oss:
            bt = bs1.paired_task_bootstrap([(t, m[k]) for t, m in pred_rows], [(t, m[k]) for t, m in base_rows])
        elif is_beir:
            bt = bb.paired_bootstrap([m[k] for _, m in pred_rows], [m[k] for _, m in base_rows])
        else:
            bt = brr.paired_bootstrap([m[k] for _, m in pred_rows], [m[k] for _, m in base_rows])
        star = "*" if bt["p_value"] < 0.05 else ""
        out[k] = {"base": b_mean, "pred": p_mean, "delta": bt["delta"], "p": bt["p_value"]}
        label = "MRR" if "mrr" in k else k
        parts.append(f"{label}:{b_mean:.4f}->{p_mean:.4f}({bt['delta']:+.4f},p={bt['p_value']:.3f}{star})")
    print(f"  {title:32s} (n={n:3d}) | " + "  ".join(parts))
    return out


def run_experiment(suites: dict[str, list[dict]], label: str, hp: dict) -> None:
    print(f"\n==================== {label} ====================")
    oss = suites["oss-issues"]
    rr = suites["real-replay"]
    uc = suites["usage-commits"]
    sci = suites["beir-scifact"]
    nfc = suites["beir-nfcorpus"]

    # --- REGIME A: Train ONLY on oss-issues (LORO on oss-issues, 100% Zero-Shot on all other 4 suites!) ---
    print("\n[Regime A: Train ONLY on oss-issues -> LORO CV on oss-issues, 100% ZERO-SHOT on other 4 suites]")
    repos = sorted({e["repo"] for e in oss})
    oss_preds_by_id: dict[str, list[str]] = {}
    for hold_repo in repos:
        tr = [e for e in oss if e["repo"] != hold_repo]
        te = [e for e in oss if e["repo"] == hold_repo]
        m = fit_lambdamart(tr, **hp)
        for e in te:
            oss_preds_by_id[e["qid"]] = predict_hits(m, e)

    eval_predictions(oss, [oss_preds_by_id[e["qid"]] for e in oss], "oss-issues all_raw (LORO)")
    for mode in ("issue", "idq", "agent"):
        sub = [e for e in oss if e["split"] == mode]
        eval_predictions(sub, [oss_preds_by_id[e["qid"]] for e in sub], f"oss-issues {mode} (LORO)")

    # Fit full oss-issues model -> 100% zero-shot transfer to all 4 other suites!
    m_oss = fit_lambdamart(oss, **hp)
    eval_predictions(rr, [predict_hits(m_oss, e) for e in rr], "real-replay all (0-shot)")
    rr_hold = [e for e in rr if e["split"] == "holdout"]
    eval_predictions(rr_hold, [predict_hits(m_oss, e) for e in rr_hold], "real-replay holdout (0-shot)")
    eval_predictions(uc, [predict_hits(m_oss, e) for e in uc], "usage-commits all (0-shot)")
    uc_hold = [e for e in uc if e["split"] == "holdout"]
    eval_predictions(uc_hold, [predict_hits(m_oss, e) for e in uc_hold], "usage-commits holdout (0-shot)")
    eval_predictions(sci, [predict_hits(m_oss, e) for e in sci], "beir-scifact test (0-shot)")
    eval_predictions(nfc, [predict_hits(m_oss, e) for e in nfc], "beir-nfcorpus test (0-shot)")

    # Top-12 feature importances (gain)
    imp = m_oss.booster_.feature_importance(importance_type="gain")
    top_idx = np.argsort(-imp)[:12]
    print("  Top-12 features (gain):", ", ".join(f"{FEATURE_NAMES[i]}={imp[i]:.1f}" for i in top_idx))

    # --- REGIME B: Repo-Disjoint Multi-Source (oss-issues + usage-commits/dev) ---
    print("\n[Regime B: Repo-Disjoint Multi-Source (oss-issues + usage-commits/dev, strictly excluding eval repos)]")
    uc_dev = [e for e in uc if e["split"] == "dev"]

    # LORO on oss-issues + all uc_dev (100% disjoint repos!)
    oss_b_preds: dict[str, list[str]] = {}
    for hold_repo in repos:
        tr = [e for e in oss if e["repo"] != hold_repo] + uc_dev
        te = [e for e in oss if e["repo"] == hold_repo]
        m = fit_lambdamart(tr, **hp)
        for e in te:
            oss_b_preds[e["qid"]] = predict_hits(m, e)
    eval_predictions(oss, [oss_b_preds[e["qid"]] for e in oss], "oss-issues all_raw (LORO+uc)")
    oss_agent = [e for e in oss if e["split"] == "agent"]
    eval_predictions(oss_agent, [oss_b_preds[e["qid"]] for e in oss_agent], "oss-issues agent (LORO+uc)")

    # Strict repo-disjoint CV on real-replay (exclude each target repo from uc_dev!)
    rr_b_preds: dict[str, list[str]] = {}
    for hold_repo in sorted({e["repo"] for e in rr}):
        tr = oss + [e for e in uc_dev if e["repo"] != hold_repo]
        te = [e for e in rr if e["repo"] == hold_repo]
        m = fit_lambdamart(tr, **hp)
        for e in te:
            rr_b_preds[e["qid"]] = predict_hits(m, e)
    eval_predictions(rr, [rr_b_preds[e["qid"]] for e in rr], "real-replay all (repo-disj)")
    eval_predictions(rr_hold, [rr_b_preds[e["qid"]] for e in rr_hold], "real-replay holdout (repo-disj)")

    # Strict repo-disjoint on usage-commits/holdout
    uc_hold_preds: dict[str, list[str]] = {}
    for hold_repo in sorted({e["repo"] for e in uc_hold}):
        tr = oss + [e for e in uc_dev if e["repo"] != hold_repo]
        te = [e for e in uc_hold if e["repo"] == hold_repo]
        m = fit_lambdamart(tr, **hp)
        for e in te:
            uc_hold_preds[e["qid"]] = predict_hits(m, e)
    eval_predictions(uc_hold, [uc_hold_preds[e["qid"]] for e in uc_hold], "usage-commits holdout (repo-disj)")

    # Zero-shot on BEIR
    m_all = fit_lambdamart(oss + uc_dev, **hp)
    eval_predictions(sci, [predict_hits(m_all, e) for e in sci], "beir-scifact test (0-shot)")
    eval_predictions(nfc, [predict_hits(m_all, e) for e in nfc], "beir-nfcorpus test (0-shot)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["union", "prod_only"], default="union")
    args = ap.parse_args()

    print(f"Loading all 5 suites (pool_mode={args.pool})...")
    suites = load_all_suites(pool_mode=args.pool)
    for k, v in suites.items():
        avg_c = sum(len(e["y"]) for e in v) / max(len(v), 1)
        pos_q = sum(1 for e in v if len(e["y"]) > 0 and e["y"].max() > 0)
        print(f"  {k:15s}: queries={len(v):3d}, avg_cands={avg_c:.1f}, pool_cov={pos_q/len(v):.4f}")

    configs = [
        ("LambdaMART-d3-L7-T60 (lambdarank)", dict(max_depth=3, num_leaves=7, n_estimators=60, learning_rate=0.05, min_child_samples=60, reg_lambda=10.0, objective="lambdarank")),
        ("LambdaMART-d4-L12-T100 (lambdarank)", dict(max_depth=4, num_leaves=12, n_estimators=100, learning_rate=0.05, min_child_samples=50, reg_lambda=10.0, objective="lambdarank")),
        ("LambdaMART-d3-L7-T60 (rank_xendcg)", dict(max_depth=3, num_leaves=7, n_estimators=60, learning_rate=0.05, min_child_samples=60, reg_lambda=10.0, objective="rank_xendcg")),
    ]
    for label, hp in configs:
        run_experiment(suites, label, hp)


if __name__ == "__main__":
    main()
