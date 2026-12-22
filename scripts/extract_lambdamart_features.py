#!/usr/bin/env python3
"""Extract universal, zero-bias Stage-2A content + fusion features for LambdaMART.

Reads all 5 fusion suites (`oss-issues`, `real-replay`, `usage-commits`,
`beir-scifact`, `beir-nfcorpus`), loads the actual candidate chunk text from
each snapshot/git commit/BEIR corpus, computes orthogonal IR + code-syntax
features (pool-IDF coverage, proximity min-span, same-line density, bigram/
phrase match, header/signature coverage, exact-case & definition-site match,
multi-chunk corroboration, Weighted+RRF fusion), and caches everything to
`target/stage2-bench/lambdamart_content_cache.pkl` for fast training sweeps.
"""
from __future__ import annotations

import io
import json
import math
import pickle
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench_beir as bb
import bench_stage1 as bs1
import bench_stage2_rerank as bs2
import train_lambdamart as tl

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
DEF_LINE_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:export\s+)?(?:default\s+)?"
    r"(?:def|class|fn|struct|enum|trait|interface|type|func|function|const|let|var|impl|module|protocol)\b"
)

CONTENT_FEATURE_SPECS: list[tuple[str, int]] = [
    # Stage-1 & Stage-1.5 scores / fusion (monotone +1)
    ("prod_score", 1),
    ("weighted_raw_25", 1),
    ("prod_delta_stage15", 1),
    ("bm25_log", 1),
    ("bm25_norm", 1),
    ("bm25_sat10", 1),
    ("bm25_zscore", 1),
    ("bm25_ratio_max", 1),
    ("sem_raw", 1),
    ("sem_zscore", 1),
    ("sem_gap_max", 1),
    ("sem_norm", 1),
    # Ranks & RRF
    ("bm25_inv_rank60", 1),
    ("sem_inv_rank60", 1),
    ("bm25_inv_rank20", 1),
    ("sem_inv_rank20", 1),
    ("rrf_k60", 1),
    ("rrf_k20", 1),
    ("in_both_lists", 1),
    ("in_bm25", 1),
    ("in_sem_pool", 1),
    ("bm25_x_sem", 1),
    ("rank_diff", 0),
    # Multi-chunk corroboration
    ("file_chunk_cnt_bm25", 1),
    ("file_chunk_cnt_sem", 1),
    ("file_chunk_cnt_total", 1),
    # Query-level gating features (unconstrained 0)
    ("q_len_log", 0),
    ("q_tok_cnt_log", 0),
    ("q_has_ident", 0),
    ("q_has_path_sep", 0),
    ("q_bm25_max_log", 0),
    ("q_bm25_top12_ratio", 0),
    ("q_sem_max", 0),
    ("q_sem_std", 0),
    # Universal Stage-1.5 demotions (monotone -1)
    ("unrequested_boil", -1),
    ("unrequested_i18n", -1),
    # Path-query lexical overlap (monotone +1)
    ("stem_exact_match", 1),
    ("path_tok_overlap_cnt", 1),
    ("path_tok_overlap_frac", 1),
    ("path_substr_match", 1),
    # === NEW ORTHOGONAL CONTENT / PROXIMITY / DEFINITION FEATURES ===
    ("tok_cov_frac", 1),
    ("tok_cov_idf", 1),
    ("tok_cov_all_hit", 1),
    ("tok_cov_cnt", 1),
    ("exact_case_ident_cov", 1),
    ("exact_def_match", 1),
    ("def_tok_cov", 1),
    ("bigram_cov_frac", 1),
    ("exact_phrase_3", 1),
    ("min_span_inv", 1),
    ("same_line_max_toks_frac", 1),
    ("header_tok_cov", 1),
    ("header_idf_cov", 1),
    ("text_tok_density", 0),
]

CONTENT_FEAT_NAMES = [f for f, _ in CONTENT_FEATURE_SPECS]
BASE_IDX = [tl.FEATURE_NAMES.index(f) for f in CONTENT_FEAT_NAMES[:40]]


def extract_query_content_struct(qtext: str) -> dict:
    q_clean = bs2.clean_query_for_rerank(qtext)
    raw_toks = WORD_RE.findall(q_clean)
    low_toks = [t.lower() for t in raw_toks]
    # Distinctive query tokens (preserve order, dedup, cap at 24 for speed)
    dist_ordered: list[str] = []
    seen: set[str] = set()
    for t in low_toks:
        if len(t) >= 2 and t not in tl.STOPWORDS and t not in seen:
            seen.add(t)
            dist_ordered.append(t)
            if len(dist_ordered) >= 24:
                break
    if not dist_ordered:
        dist_ordered = list(dict.fromkeys(low_toks))[:12]

    # Case-sensitive code identifiers (CamelCase, snake_case, or >=4 chars with uppercase)
    idents: list[str] = []
    seen_id: set[str] = set()
    for t in raw_toks:
        if (tl.CAMEL_OR_SNAKE_RE.search(t) or (len(t) >= 4 and any(c.isupper() for c in t))) and t not in seen_id:
            seen_id.add(t)
            idents.append(t)
            if len(idents) >= 12:
                break

    # Bigrams & 3-grams of non-stopword sequence (or raw sequence for short queries)
    seq = [t for t in low_toks if len(t) >= 2][:32]
    bigrams = list(dict.fromkeys((seq[i], seq[i + 1]) for i in range(len(seq) - 1)))[:20]
    trigrams = list(dict.fromkeys((seq[i], seq[i + 1], seq[i + 2]) for i in range(len(seq) - 2)))[:12]

    return {
        "dist": dist_ordered,
        "dist_set": set(dist_ordered),
        "idents": idents,
        "bigrams": bigrams,
        "trigrams": trigrams,
    }


def compute_min_span_inv(doc_toks: list[str], q_set: set[str]) -> float:
    """Sliding-window minimum span covering all distinct matched query tokens."""
    if not q_set or not doc_toks:
        return 0.0
    pos_list: list[tuple[int, str]] = []
    present: set[str] = set()
    for idx, t in enumerate(doc_toks):
        if t in q_set:
            pos_list.append((idx, t))
            present.add(t)
    k = len(present)
    if k == 0:
        return 0.0
    if k == 1:
        return 0.25  # single term hit has no pairwise proximity
    need = k
    counts: dict[str, int] = defaultdict(int)
    have = 0
    left = 0
    best = 10**9
    for right, (r_pos, r_tok) in enumerate(pos_list):
        if counts[r_tok] == 0:
            have += 1
        counts[r_tok] += 1
        while have == need:
            l_pos, l_tok = pos_list[left]
            span = r_pos - l_pos + 1
            if span < best:
                best = span
            counts[l_tok] -= 1
            if counts[l_tok] == 0:
                have -= 1
            left += 1
    return float(k) / float(max(best, k))


def compute_content_features_for_query(qtext: str, chunk_texts: list[str]) -> np.ndarray:
    """Return (N, 14) float32 array of orthogonal content features."""
    n = len(chunk_texts)
    out = np.zeros((n, 14), dtype=np.float32)
    if n == 0:
        return out

    qs = extract_query_content_struct(qtext)
    dist = qs["dist"]
    dist_set = qs["dist_set"]
    idents = qs["idents"]
    bigrams = qs["bigrams"]
    trigrams = qs["trigrams"]

    # Pass 1: tokenize each chunk (capped at 600 words for sub-ms Rust parity!)
    # and compute within-pool DF for pool-IDF weighting.
    parsed = []
    df: Counter[str] = Counter()
    for txt in chunk_texts:
        # Strip the prepended path line if present
        lines = txt.splitlines()
        body_lines = lines[1:] if len(lines) > 1 else lines
        body_text = "\n".join(body_lines)
        raw_toks = WORD_RE.findall(body_text)[:600]
        low_toks = [t.lower() for t in raw_toks]
        low_set = set(low_toks)
        raw_set = set(raw_toks)
        for t in dist_set:
            if t in low_set:
                df[t] += 1
        parsed.append((body_lines, raw_toks, low_toks, low_set, raw_set))

    # Pool IDF weights for query tokens
    idf = {t: math.log((n + 1.0) / (df[t] + 1.0)) + 0.5 for t in dist}
    total_idf = sum(idf.values()) + 1e-6
    n_dist = max(len(dist), 1)
    n_idents = max(len(idents), 1)
    n_bi = max(len(bigrams), 1)

    for i, (body_lines, raw_toks, low_toks, low_set, raw_set) in enumerate(parsed):
        matched = dist_set & low_set
        cov_cnt = len(matched)
        cov_frac = float(cov_cnt) / float(n_dist)
        cov_idf = sum(idf[t] for t in matched) / total_idf
        all_hit = 1.0 if cov_cnt >= min(len(dist), 6) and len(dist) > 0 else 0.0

        # Exact-case identifier match
        id_hits = sum(1 for ident in idents if ident in raw_set) if idents else 0
        id_cov = (float(id_hits) / float(n_idents)) if idents else 0.0

        # Definition-line & header (first 3 non-empty lines) & same-line max coverage
        non_empty = [ln for ln in body_lines if ln.strip()]
        header_text = "\n".join(non_empty[:3])
        header_low_set = {t.lower() for t in WORD_RE.findall(header_text)}
        header_matched = dist_set & header_low_set
        header_cov = float(len(header_matched)) / float(n_dist)
        header_idf = sum(idf[t] for t in header_matched) / total_idf

        exact_def = 0.0
        best_def_cov = 0.0
        max_line_hits = 0
        for ln in non_empty[:120]:
            ln_raw = WORD_RE.findall(ln)
            if not ln_raw:
                continue
            ln_low_set = {t.lower() for t in ln_raw}
            lh = len(dist_set & ln_low_set)
            if lh > max_line_hits:
                max_line_hits = lh
            if DEF_LINE_RE.match(ln):
                dc = float(lh) / float(n_dist)
                if dc > best_def_cov:
                    best_def_cov = dc
                if idents:
                    ln_raw_set = set(ln_raw)
                    if any(ident in ln_raw_set for ident in idents):
                        exact_def = 1.0
                elif lh >= 2:
                    exact_def = max(exact_def, 0.5)
        same_line_frac = float(max_line_hits) / float(n_dist)

        # Bigrams & trigrams
        doc_bi = set(zip(low_toks, low_toks[1:])) if len(low_toks) >= 2 else set()
        bi_hits = sum(1 for bg in bigrams if bg in doc_bi) if bigrams else 0
        bi_cov = (float(bi_hits) / float(n_bi)) if bigrams else 0.0

        tri_hit = 0.0
        if trigrams and len(low_toks) >= 3:
            doc_tri = set(zip(low_toks, low_toks[1:], low_toks[2:]))
            if any(tg in doc_tri for tg in trigrams):
                tri_hit = 1.0

        min_span_inv = compute_min_span_inv(low_toks, dist_set)
        tok_density = float(sum(1 for t in low_toks if t in dist_set)) / float(max(len(low_toks), 1))

        out[i] = [
            cov_frac,
            cov_idf,
            all_hit,
            float(cov_cnt),
            id_cov,
            exact_def,
            best_def_cov,
            bi_cov,
            tri_hit,
            min_span_inv,
            same_line_frac,
            header_cov,
            header_idf,
            tok_density,
        ]
    return out


def fetch_git_files(repo_root: str, commit: str, paths: set[str]) -> dict[str, str]:
    """Batch-read file blobs from a git commit using communicate() (no pipe deadlock)."""
    if not paths:
        return {}
    req_lines = [f"{commit}:{p}\n" for p in sorted(paths)]
    payload = "".join(req_lines).encode("utf-8")
    proc = subprocess.Popen(
        ["git", "-C", repo_root, "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    stdout_bytes, _ = proc.communicate(payload)
    bio = io.BytesIO(stdout_bytes)
    texts: dict[str, str] = {}
    for p in sorted(paths):
        hdr = bio.readline()
        if not hdr:
            break
        parts = hdr.decode("utf-8", errors="replace").strip().split()
        if len(parts) >= 3 and parts[1] == "blob":
            size = int(parts[2])
            data = bio.read(size)
            bio.read(1)  # trailing LF
            texts[p] = data.decode("utf-8", errors="replace")
    return texts


def attach_content_features(suites: dict[str, list[dict]]) -> dict[str, list[dict]]:
    t0 = time.time()

    # 1. oss-issues (from snapshot tarballs)
    print("Extracting content features for oss-issues...", flush=True)
    snap_dir = ROOT / "target/stage1-bench/snapshots"
    by_task: dict[str, list[dict]] = defaultdict(list)
    for ex in suites["oss-issues"]:
        by_task[ex["task_id"]].append(ex)
    for task_id, exs in by_task.items():
        needed = {tl.parse_chunk_id(cid)[0] for ex in exs for cid in ex["cand_ids"]}
        ftexts: dict[str, str] = {}
        tgz = snap_dir / f"{task_id}.tgz"
        if tgz.exists():
            with tarfile.open(tgz, "r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    name = m.name.lstrip("./")
                    if name in needed:
                        f = tf.extractfile(m)
                        if f is not None:
                            ftexts[name] = f.read().decode("utf-8", errors="replace")
        for ex in exs:
            ctexts = []
            for cid in ex["cand_ids"]:
                p, s, e = bs2.parse_chunk_id(cid)
                ctexts.append(bs2.slice_chunk_text(p, ftexts.get(p), s, e))
            ex["X_content"] = compute_content_features_for_query(ex["qtext"], ctexts)

    # 2 & 3. real-replay and usage-commits (from git commits)
    for sname, qpath in [
        ("real-replay", ROOT / "target/stage1-bench/real-replay/queries.jsonl"),
        ("usage-commits", ROOT / "target/stage1-bench/usage-commits/queries.jsonl"),
    ]:
        print(f"Extracting content features for {sname}...", flush=True)
        qmeta = {json.loads(l)["id"]: json.loads(l) for l in qpath.read_text().splitlines() if l.strip()}
        by_commit: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for ex in suites[sname]:
            m = qmeta[ex["qid"]]
            by_commit[(m["repo_root"], m["base_commit"])].append(ex)
        for (repo_root, commit), exs in by_commit.items():
            needed = {tl.parse_chunk_id(cid)[0] for ex in exs for cid in ex["cand_ids"]}
            ftexts = fetch_git_files(repo_root, commit, needed)
            for ex in exs:
                ctexts = []
                for cid in ex["cand_ids"]:
                    p, s, e = bs2.parse_chunk_id(cid)
                    ctexts.append(bs2.slice_chunk_text(p, ftexts.get(p), s, e))
                ex["X_content"] = compute_content_features_for_query(ex["qtext"], ctexts)

    # 4 & 5. BEIR scifact and nfcorpus (from corpus_md)
    for bname in ("scifact", "nfcorpus"):
        print(f"Extracting content features for beir-{bname}...", flush=True)
        corpus_root = ROOT / f"target/stage1-bench/beir-fusion/{bname}/corpus_md"
        file_cache: dict[str, str] = {}
        for ex in suites[f"beir-{bname}"]:
            ctexts = []
            for cid in ex["cand_ids"]:
                p, s, e = bs2.parse_chunk_id(cid)
                if p not in file_cache:
                    fp = corpus_root / p
                    file_cache[p] = fp.read_text(errors="replace") if fp.exists() else ""
                ctexts.append(bs2.slice_chunk_text(p, file_cache[p], s, e))
            ex["X_content"] = compute_content_features_for_query(ex["qtext"], ctexts)

    # Combine base 40 + content 14 -> 54 universal features
    for sname, exs in suites.items():
        for ex in exs:
            base_part = ex["X"][:, BASE_IDX] if len(ex["X"]) else np.zeros((0, len(BASE_IDX)), dtype=np.float32)
            ex["X_full"] = np.hstack([base_part, ex["X_content"]]).astype(np.float32)
            del ex["X_content"]
            del ex["X"]
    print(f"Done extracting 54 features across all 5 suites in {time.time() - t0:.1f}s!", flush=True)
    return suites


def main() -> None:
    # Load all suites (also keep qtext attached)
    suites = tl.load_all_suites("union")
    # Attach qtext from query files
    qtext_maps: dict[str, dict[str, str]] = {}
    qtext_maps["oss-issues"] = {q["id"]: q["query"] for q in bs1.load_queries(ROOT / "benchmarks/oss-issues/queries.jsonl")}
    for sname, qpath in [
        ("real-replay", ROOT / "target/stage1-bench/real-replay/queries.jsonl"),
        ("usage-commits", ROOT / "target/stage1-bench/usage-commits/queries.jsonl"),
    ]:
        qtext_maps[sname] = {json.loads(l)["id"]: json.loads(l)["query"] for l in qpath.read_text().splitlines() if l.strip()}
    for bname in ("scifact", "nfcorpus"):
        ds_dir = ROOT / f"target/stage1-bench/beir-fusion/{bname}"
        qtext_maps[f"beir-{bname}"] = {
            str(json.loads(l)["_id"]): json.loads(l)["text"]
            for l in (ds_dir / "queries.jsonl").read_text().splitlines() if l.strip()
        }
    for sname, exs in suites.items():
        qm = qtext_maps[sname]
        for ex in exs:
            ex["qtext"] = qm.get(ex["qid"], "")

    attach_content_features(suites)

    out_path = ROOT / "target/stage2-bench/lambdamart_content_cache.pkl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        pickle.dump({"feature_specs": CONTENT_FEATURE_SPECS, "suites": suites}, f)
    print(f"Saved cache to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
