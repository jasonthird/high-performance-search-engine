#!/usr/bin/env python3
"""Train and evaluate monotone residual LambdaMART on canonical Rust traces.

Training and serving share the following contract with `src/ltr.rs`:
  - Shared `Stage15Context` bit-exact `stage15_score` verified against `prod_defaults`
  - `file_chunk_cnt_*` capped at `MAX_FILE_CHUNK_COUNT = 3` in Rust
  - Exact `LtrTrace::overflow` backfill appended whenever unique files < 50
  - Exact `f64` query-length-adaptive residual prior (`stage15_prior`) + `-0.0` canonicalization
  - Strict BEIR train/test deduplication by BOTH query ID AND case-folded whitespace-normalized text

Strict leakage-free validation:
  - `oss-issues`: LORO CV across the 4 OSS repos (task-clustered paired bootstrap + 95% CI)
  - `usage-commits`: LORO CV across all 12 local repos (commit/task-clustered paired bootstrap)
  - `real-replay`: strict repo-disjoint CV (excluding every matching repo from train)
  - `beir-scifact/test` (n=300) & `beir-nfcorpus/test` (n=323): 100% held-out test splits
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import bench_beir as bb
import bench_real_replay as brr
import bench_stage1 as bs1

EXPECTED_LTR_VERSION = 3
LTR_POOL_DEPTH = 50
INIT_SCALE = 5.0
LEN_ALPHA = 2.0
LEN_THRESH = 2.5
MAX_FULL_RERANK_TERMS = 10
ROLE_FEATURES = ("gated_unreq_test", "gated_unreq_docs_dir", "gated_unreq_example")


def f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def canonicalize_score(score: float) -> float:
    """Match `src/ltr.rs::canonicalize_score` bit-for-bit."""
    if not math.isfinite(score):
        return float("-inf")
    return 0.0 if score == 0.0 else float(score)


def stage15_prior(
    stage15_scores: np.ndarray,
    q_tok_cnt_log: float,
    init_scale: float,
    len_alpha: float,
    len_thresh: float = 2.5,
) -> np.ndarray:
    """Match `src/ltr.rs::stage15_prior` bit-for-bit in `f64`."""
    qlog = float(np.float32(q_tok_cnt_log)) if math.isfinite(q_tok_cnt_log) else 0.0
    excess = max(0.0, qlog - float(len_thresh))
    scale = float(init_scale) * (1.0 + float(len_alpha) * excess)
    out = np.empty(len(stage15_scores), dtype=np.float64)
    for i, s in enumerate(stage15_scores):
        sf = float(np.float32(s))
        s15 = sf if math.isfinite(sf) else 0.0
        out[i] = canonicalize_score(s15 * scale)
    return out


def norm_query_text(text: str) -> str:
    return " ".join(text.casefold().split())


def load_rust_traces(data_dir: Path, pool_key: str = "ltr_prod50", *, load_beir_train: bool = False) -> tuple[list[str], list[int], dict[str, list[dict]]]:
    """Validate five suites and optionally load the separate BEIR training splits."""
    expected_pool_kind = f"prod_{LTR_POOL_DEPTH}" if pool_key == "ltr_prod50" else f"prod_{LTR_POOL_DEPTH}_u_rrf_30"
    # v3 changed which chunks enter the RRF extension only. Never mix
    # versions, or train an expanded model on legacy expansion semantics.
    trace_version: int | None = None
    feat_names: list[str] | None = None
    mono_constraints: list[int] | None = None
    suites: dict[str, list[dict]] = {}
    parity_checked = 0
    parity_mismatches = 0

    def verify_header(obj: dict) -> None:
        nonlocal feat_names, mono_constraints, trace_version
        ver = obj.get("ltr_version")
        if trace_version is None:
            if ver != EXPECTED_LTR_VERSION and not (ver == 2 and pool_key == "ltr_prod50"):
                raise ValueError(f"Unsupported trace version {ver} for {pool_key}")
            trace_version = ver
            print(f"  Loading v{ver} {pool_key} traces")
        if ver != trace_version:
            raise ValueError("Cannot train on mixed trace versions")
        fn = obj["ltr_feature_names"]
        mc = obj["ltr_monotone_constraints"]
        if feat_names is None:
            feat_names = list(fn)
            mono_constraints = list(mc)
        else:
            assert fn == feat_names, "Feature names mismatch across traces!"
            assert mc == mono_constraints, "Monotone constraints mismatch across traces!"

    def make_ex(
        qid: str, suite: str, repo: str, task_id: str, split: str,
        raw_res: dict, rel_map: dict[str, int], is_beir: bool, extra: dict | None = None,
    ) -> dict:
        nonlocal parity_checked, parity_mismatches
        tr = raw_res[pool_key]
        assert tr.get("version") == trace_version, f"Trace row version mismatch on {qid}: {tr.get('version')}"
        assert tr.get("pool_kind") == expected_pool_kind, (
            f"Trace pool_kind mismatch on {qid}: expected {expected_pool_kind}, got {tr.get('pool_kind')}"
        )
        rows = tr["rows"]
        if len(rows) > (50 if pool_key == "ltr_prod50" else 80):
            raise ValueError(f"Unexpected pool depth on {qid}")
        if len({bs1.chunk_path(r["id"]) for r in rows}) != len(rows):
            raise ValueError(f"Duplicate primary file on {qid}")
        overflow = tr.get("overflow", [])
        n = len(rows)
        n_f = len(feat_names)
        X = np.zeros((n, n_f), dtype=np.float32)
        y = np.zeros((n,), dtype=np.int32)
        cand_ids = []
        stage15 = np.zeros((n,), dtype=np.float32)
        for i, row in enumerate(rows):
            cid = row["id"]
            cand_ids.append(cid)
            key = bb.doc_id_from_hit(cid) if is_beir else bs1.chunk_path(cid)
            y[i] = int(rel_map.get(key, 0))
            feats = np.asarray(row["features"], dtype=np.float32)
            assert len(feats) == n_f, f"Feature length mismatch on {qid}/{cid}"
            assert np.isfinite(feats).all(), f"Non-finite feature on {qid}/{cid}"
            if f32_bits(feats[0]) != f32_bits(row["stage15_score"]):
                raise ValueError(f"Stage-1.5 prior mismatch on {qid}/{cid}")
            X[i] = feats
            stage15[i] = np.float32(row["stage15_score"])

        overflow_ids = [ov["id"] for ov in overflow]

        # Strict bit-for-bit production parity verification on `ltr_prod50`
        # (including full overflow backfill up to LTR_POOL_DEPTH).
        tr_p50 = raw_res["ltr_prod50"]
        if tr_p50["version"] != trace_version or tr_p50["pool_kind"] != f"prod_{LTR_POOL_DEPTH}":
            raise ValueError(f"Invalid baseline trace on {qid}")
        prod_hits = raw_res["prod_defaults"]["hits"]
        prod_scores = raw_res["prod_defaults"]["scores"]
        rebuilt_ids = [r["id"] for r in tr_p50["rows"]]
        rebuilt_scores = [r["stage15_score"] for r in tr_p50["rows"]]
        for ov in tr_p50.get("overflow", []):
            if len(rebuilt_ids) >= LTR_POOL_DEPTH:
                break
            rebuilt_ids.append(ov["id"])
            rebuilt_scores.append(ov["score"])
        parity_checked += 1
        if len(rebuilt_scores) != len(prod_scores) or rebuilt_ids != prod_hits:
            parity_mismatches += 1
        elif any(f32_bits(a) != f32_bits(b[0]) for a, b in zip(rebuilt_scores, prod_scores)):
            parity_mismatches += 1

        q_len_idx = feat_names.index("q_tok_cnt_log")
        q_tok_cnt_log = float(X[0, q_len_idx]) if n > 0 else 0.0

        return {
            "qid": qid,
            "suite": suite,
            "repo": repo,
            "task_id": task_id,
            "split": split,
            "is_beir": is_beir,
            "rel_map": rel_map,
            "cand_ids": cand_ids,
            "overflow_ids": overflow_ids,
            "X": X,
            "y": y,
            "stage15": stage15,
            "q_tok_cnt_log": q_tok_cnt_log,
            "prod_hits": prod_hits,
            "extract_ms": float(tr["extract_ms"]),
            "extra": extra or {},
        }

    # 1. oss-issues (295 canonical `all_raw` queries; synthetic `issue_title`/`issue_clean`
    #    variants in raw.jsonl are counted and explicitly excluded).
    oss_path = data_dir / "oss-issues-ltr/raw.jsonl"
    if oss_path.exists():
        qrows = bs1.load_queries(ROOT / "benchmarks/oss-issues/queries.jsonl")
        polluted = bs1.detect_polluted_idqs(qrows)
        by_id = {q["id"]: q for q in qrows}
        exs = []
        skipped_variants = 0
        for line in oss_path.read_text().splitlines():
            if not line.strip():
                continue
            snap = json.loads(line)
            verify_header(snap)
            tid = snap["task"]
            for r in snap["results"]:
                q = by_id.get(r["id"])
                if not q:
                    skipped_variants += 1
                    continue
                rel_map = {p: 1 for p in q["refs"]}
                exs.append(make_ex(
                    q["id"], "oss-issues", q["repo"], tid, q["mode"], r, rel_map, False,
                    {"polluted": q["id"] in polluted},
                ))
        suites["oss-issues"] = exs
        print(f"  [oss-issues] loaded {len(exs)} canonical queries (excluded {skipped_variants} synthetic title/clean variants)")

    # 2 & 3. real-replay & usage-commits
    for sname, raw_rel, q_rel in [
        ("real-replay", "real-replay-ltr/raw.jsonl", "real-replay/queries.jsonl"),
        ("usage-commits", "usage-commits-ltr/raw.jsonl", "usage-commits/queries.jsonl"),
    ]:
        qmeta = {json.loads(l)["id"]: json.loads(l) for l in (data_dir / q_rel).read_text().splitlines() if l.strip()}
        exs = []
        for line in (data_dir / raw_rel).read_text().splitlines():
            if not line.strip():
                continue
            snap = json.loads(line)
            verify_header(snap)
            for r in snap["results"]:
                m = qmeta.get(r["id"])
                if not m:
                    continue
                rel_map = {p: int(g) for p, g in m["qrels"]}
                exs.append(make_ex(
                    m["id"], sname, m["repo"], m["task"], m["split"], r, rel_map, False,
                    {"used_grep_fallback": bool(m.get("used_grep_fallback")), "path_glob": r.get("path_glob")},
                ))
        suites[sname] = exs

    # 4 & 5. BEIR scifact & nfcorpus (train + test) with STRICT ID + normalized-text leakage guard.
    for ds in ("scifact", "nfcorpus"):
        ds_dir = data_dir / f"beir-ltr/{ds}"
        id_map = {}
        for line in (ds_dir / "corpus.jsonl").read_text().splitlines():
            if line.strip():
                orig = str(json.loads(line)["_id"])
                id_map[orig] = bb.sanitize_id(orig)
        q_texts = {}
        for line in (ds_dir / "queries.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                q_texts[str(row["_id"])] = norm_query_text(row["text"])

        # Load test first so we know all held-out test IDs and normalized texts.
        test_ids: set[str] = set()
        test_norm_texts: set[str] = set()
        for sp in (("test", "train") if load_beir_train else ("test",)):
            rp = ds_dir / f"raw_{sp}.json"
            if not rp.exists():
                continue
            raw = json.loads(rp.read_text())
            verify_header(raw)
            _, qrels = bb.load_beir_queries_and_qrels(ds_dir, sp, id_map)
            exs = []
            dropped_dup = 0
            for r in raw["results"]:
                qid = str(r["id"])
                ntxt = q_texts[qid]
                if sp == "test":
                    test_ids.add(qid)
                    test_norm_texts.add(ntxt)
                else:
                    if qid in test_ids or ntxt in test_norm_texts:
                        dropped_dup += 1
                        continue
                exs.append(make_ex(
                    qid, f"beir-{ds}-{sp}", f"beir-{ds}", qid, sp, r, qrels[qid], True,
                    {"norm_text": ntxt},
                ))
            suites[f"beir-{ds}-{sp}"] = exs
            if sp == "train":
                tr_ids = {e["qid"] for e in exs}
                tr_txts = {e["extra"]["norm_text"] for e in exs}
                assert tr_ids.isdisjoint(test_ids), f"BEIR {ds} train/test ID overlap!"
                assert tr_txts.isdisjoint(test_norm_texts), f"BEIR {ds} train/test text overlap!"
                print(f"  [beir-{ds}-train] loaded {len(exs)} clean train queries (dropped {dropped_dup} test-text duplicates)")

    for suite, count in {"oss-issues": 295, "usage-commits": 249, "real-replay": 59,
                         "beir-scifact-test": 300, "beir-nfcorpus-test": 323}.items():
        rows = suites.get(suite, [])
        if len(rows) != count or len({e["qid"] for e in rows}) != count:
            raise ValueError(f"Expected {count} distinct queries for {suite}, got {len(rows)} rows")
    assert feat_names is not None and mono_constraints is not None
    if parity_mismatches:
        raise ValueError(f"Found {parity_mismatches}/{parity_checked} production parity differences")
    print(f"  [parity] verified 0 bit-exact (`to_bits()`) + backfill diffs across {parity_checked} queries!")
    return feat_names, mono_constraints, suites


def fit_lgb(
    train_exs: list[dict],
    feat_names: list[str],
    mono: list[int],
    init_scale: float = 5.0,
    len_alpha: float = 2.0,
    len_thresh: float = 2.5,
    n_estimators: int = 70,
    num_leaves: int = 6,
    max_depth: int = 3,
    learning_rate: float = 0.04,
    min_child_samples: int = 80,
    reg_lambda: float = 30.0,
    suite_weights: dict[str, float] | None = None,
    long_q_boost_w: float = 1.0,
    seed: int = 42,
) -> lgb.Booster:
    tr = [e for e in train_exs if len(e["y"]) >= 2 and e["y"].max() > 0 and e["y"].min() == 0]
    X_tr = np.vstack([e["X"] for e in tr])
    y_tr = np.clip(np.concatenate([e["y"] for e in tr]), 0, 4)
    g_tr = [len(e["y"]) for e in tr]

    init_tr = (
        np.concatenate([
            stage15_prior(e["stage15"], e["q_tok_cnt_log"], init_scale, len_alpha, len_thresh)
            for e in tr
        ])
        if init_scale > 0.0
        else None
    )
    sw = suite_weights or {}
    w_list = []
    for e in tr:
        w = sw.get(e["suite"], 1.0)
        if long_q_boost_w != 1.0 and e["q_tok_cnt_log"] >= 3.0 and not e["is_beir"]:
            w *= long_q_boost_w
        w_list.append(np.full(len(e["y"]), w, dtype=np.float32))
    w_tr = np.concatenate(w_list)

    dtrain = lgb.Dataset(
        X_tr, label=y_tr, group=g_tr, weight=w_tr, init_score=init_tr,
        feature_name=feat_names,
        free_raw_data=False,
    )
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "lambdarank_truncation_level": 20,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "min_data_in_leaf": min_child_samples,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "lambda_l2": reg_lambda,
        "lambda_l1": 1.0,
        "monotone_constraints": mono,
        "seed": seed,
        "num_threads": 4,
        "verbose": -1,
    }
    return lgb.train(params, dtrain, num_boost_round=n_estimators)


def serving_scores(X: np.ndarray, delta: np.ndarray, features: list[str]) -> np.ndarray:
    """Apply the same per-row scoring policy as Rust, including long-query limits."""
    qlog = X[:, features.index("q_tok_cnt_log")].astype(np.float64)
    stage15 = X[:, features.index("stage15_score")].astype(np.float64)
    scale = INIT_SCALE * (1.0 + LEN_ALPHA * np.maximum(qlog - LEN_THRESH, 0.0))
    long_query = np.rint(np.expm1(qlog)) > MAX_FULL_RERANK_TERMS
    unrequested = np.any(X[:, [features.index(f) for f in ROLE_FEATURES]] > 0, axis=1)
    # On longer queries only penalize unrequested roles. Keep the hybrid
    # scale so unchanged hits retain their exact original scores.
    penalty = np.where(unrequested, np.minimum(delta, 0.0), 0.0)
    return np.where(long_query, stage15 + penalty / scale, stage15 * scale + delta)


def predict_hits(booster: lgb.Booster, ex: dict, *, previous: bool = False) -> list[str]:
    if not ex["cand_ids"]:
        return []
    if previous and ex["q_tok_cnt_log"] >= 3.0:
        return ex["prod_hits"]
    delta = booster.predict(ex["X"], num_threads=1, raw_score=True)
    if previous:
        scores = delta + stage15_prior(ex["stage15"], ex["q_tok_cnt_log"], INIT_SCALE, LEN_ALPHA)
    else:
        scores = serving_scores(ex["X"], delta, booster.feature_name())
    order = sorted(range(len(scores)), key=lambda i: (-canonicalize_score(scores[i]), ex["cand_ids"][i]))
    ranked = [ex["cand_ids"][i] for i in order[:LTR_POOL_DEPTH]]
    return ranked + ex["overflow_ids"][:LTR_POOL_DEPTH - len(ranked)]


def eval_slice(
    exs: list[dict],
    preds: list[list[str]],
    title: str,
    ref_preds: list[list[str]] | None = None,
) -> dict:
    is_oss = exs[0]["suite"] == "oss-issues"
    is_beir = exs[0]["is_beir"]
    m_keys = ["mrr", "f1_5", "ndcg10", "r20", "cov20", "cov50"] if is_beir else ["file_mrr", "f1_5", "ndcg10", "r20", "cov20", "cov50"]

    base_rows = []
    pred_rows = []
    for i, (ex, ph) in enumerate(zip(exs, preds)):
        bh = ref_preds[i] if ref_preds is not None else ex["prod_hits"]
        if is_oss:
            refs = {p for p, g in ex["rel_map"].items() if g > 0}
            bm = bs1.query_metrics(bh, refs)
            pm = bs1.query_metrics(ph, refs)
            bm["f1_5"] = bm["cf1_5"]
            pm["f1_5"] = pm["cf1_5"]
            base_rows.append((ex["task_id"], bm))
            pred_rows.append((ex["task_id"], pm))
        elif is_beir:
            base_rows.append((ex["qid"], bb.query_metrics(bh, ex["rel_map"])))
            pred_rows.append((ex["qid"], bb.query_metrics(ph, ex["rel_map"])))
        else:
            base_rows.append((ex["task_id"], brr.query_metrics(bh, ex["rel_map"])))
            pred_rows.append((ex["task_id"], brr.query_metrics(ph, ex["rel_map"])))

    n = len(exs)
    n_clusters = len({c for c, _ in base_rows})
    out = {}
    parts = []
    for k in m_keys:
        b_mean = sum(m[k] for _, m in base_rows) / n
        p_mean = sum(m[k] for _, m in pred_rows) / n
        if is_beir:
            bt = bb.paired_bootstrap([m[k] for _, m in pred_rows], [m[k] for _, m in base_rows])
        else:
            bt = bs1.paired_task_bootstrap([(t, m[k]) for t, m in pred_rows], [(t, m[k]) for t, m in base_rows])
        star = "*" if bt["p_value"] < 0.05 else ""
        ci_lo, ci_hi = bt["ci_lo"], bt["ci_hi"]
        out[k] = {"base": b_mean, "pred": p_mean, "delta": bt["delta"], "ci": (ci_lo, ci_hi), "p": bt["p_value"]}
        lbl = "MRR" if "mrr" in k else k
        parts.append(f"{lbl}:{b_mean:.4f}->{p_mean:.4f}({bt['delta']:+.4f}[{ci_lo:+.4f},{ci_hi:+.4f}],p={bt['p_value']:.3f}{star})")
    print(f"  {title:32s} (n={n:3d},K={n_clusters:3d}) | " + "  ".join(parts))
    return out


def evaluate_models(names: list[str], mono: list[int], suites: dict[str, list[dict]]) -> lgb.Booster:
    """Compare both serving policies on identical repository-disjoint folds."""
    code = ["oss-issues", "real-replay", "usage-commits"]
    train = suites["oss-issues"] + [e for e in suites["usage-commits"] if e["split"] == "dev"]
    examples = [e for key in code for e in suites[key]]
    test_suites = code + ["beir-scifact-test", "beir-nfcorpus-test"]

    def fit(rows: list[dict], previous: bool) -> lgb.Booster:
        return fit_lgb(
            rows, names, mono, init_scale=INIT_SCALE, len_alpha=LEN_ALPHA, len_thresh=LEN_THRESH,
            suite_weights={"usage-commits": 1.5, "oss-issues": 0.75} if previous else None,
            long_q_boost_w=2.0 if previous else 1.0,
        )

    for previous, key in [(True, "previous"), (False, "candidate")]:
        full = fit(train, previous)
        for repo in sorted({e["repo"] for e in examples}):
            rows = [e for e in train if e["repo"] != repo]
            model = full if len(rows) == len(train) else fit(rows, previous)
            for e in examples:
                if e["repo"] == repo:
                    e[key] = predict_hits(model, e, previous=previous)
        for suite in test_suites[len(code):]:
            for e in suites[suite]:
                e[key] = predict_hits(full, e, previous=previous)

    for baseline in ["hybrid", "previous"]:
        print(f"\nCandidate vs {baseline}")
        def report(rows: list[dict], title: str) -> dict:
            ref = None if baseline == "hybrid" else [e["previous"] for e in rows]
            return eval_slice(rows, [e["candidate"] for e in rows], title, ref_preds=ref)

        metrics = {}
        for suite in test_suites:
            rows = suites[suite]
            metrics[suite] = report(rows, suite)
            splits = ("issue", "idq", "agent") if suite == "oss-issues" else ("holdout",) if suite in code else ()
            for split in splits:
                report([e for e in rows if e["split"] == split], f"{suite} {split}")
        for metric in ["file_mrr", "f1_5", "ndcg10", "cov20", "cov50"]:
            for label, keys in [("3-code", code), ("5-suite", test_suites)]:
                values = [metrics[k]["mrr" if metric == "file_mrr" and k not in code else metric] for k in keys]
                base = np.mean([m["base"] for m in values])
                pred = np.mean([m["pred"] for m in values])
                print(f"  {label} {metric:9s} {base:.4f} -> {pred:.4f} ({pred-base:+.4f})")

    return full


def export_rust(booster: lgb.Booster, path: Path, pool: str) -> None:
    """Flatten numeric trees in preorder. Left children follow their parent."""
    model = booster.dump_model()
    names = model["feature_names"]
    if model["average_output"] or model["num_tree_per_iteration"] != 1:
        raise ValueError("Expected additive single-output LambdaMART trees")
    nodes = []
    roots = []

    def visit(node: dict) -> None:
        if "leaf_value" in node:
            value = float(node["leaf_value"])
            if not math.isfinite(value) or "leaf_coeff" in node:
                raise ValueError("Unsupported LightGBM leaf")
            nodes.append(f"Leaf({value!r})")
            return
        if node["decision_type"] != "<=" or node["missing_type"] == "Zero":
            raise ValueError("Only numeric, finite-feature splits are supported")
        feature = int(node["split_feature"])
        threshold = float(node["threshold"])
        if not (0 <= feature < len(names) and math.isfinite(threshold)):
            raise ValueError("Invalid split")
        index = len(nodes)
        nodes.append(None)
        visit(node["left_child"])
        nodes[index] = f"Split({feature}, {len(nodes)}, {threshold!r})"
        visit(node["right_child"])

    for tree in model["tree_info"]:
        roots.append(len(nodes))
        visit(tree["tree_structure"])

    # Synthetic f32 inputs exercise the compiled scorer without embedding any
    # repository text, IDs or query logs. Probe both sides of the length boundary.
    samples = np.array([
        [((i * 37 + j * 17 + i * j) % 113 - 10) / 64 for j in range(len(names))]
        for i in range(64)
    ], dtype=np.float32)
    samples[:32, names.index("q_tok_cnt_log")] = math.log(11)
    samples[32:, names.index("q_tok_cnt_log")] = math.log(12)
    roles = [names.index(f) for f in ROLE_FEATURES]
    samples[:, roles] = 0
    for i in range(len(samples)):
        if i % 4:
            samples[i, roles[i % 4 - 1]] = 1
    scores = serving_scores(samples, booster.predict(samples, raw_score=True), names)
    lines = [
        "// Generated by scripts/train_lambdamart_rust_trace.py --export-rust. Do not edit.",
        "use super::Node::{self, Leaf, Split};",
        f"pub(super) const VERSION: u32 = {EXPECTED_LTR_VERSION};",
        f"pub(super) const DEPTH: usize = {LTR_POOL_DEPTH};",
        f"pub(super) const EXPANSION: usize = {30 if pool == 'ltr_union' else 0};",
        f"pub(super) const INIT_SCALE: f64 = {INIT_SCALE};",
        f"pub(super) const LEN_ALPHA: f64 = {LEN_ALPHA};",
        f"pub(super) const LEN_THRESH: f64 = {LEN_THRESH};",
        f"pub(super) const MAX_FULL_RERANK_TERMS: usize = {MAX_FULL_RERANK_TERMS};",
        f"pub(super) const ROLES: [usize; 3] = {roles};",
        f"pub(super) const QUERY_LOG: usize = {names.index('q_tok_cnt_log')};",
        "#[cfg(test)]",
        f"pub(super) const FEATURES: [&str; {len(names)}] = [",
        *(f"    {json.dumps(name)}," for name in names),
        "];",
        "#[cfg(test)]",
        "pub(super) const EXPECTED: &[f64] = &[",
        *(f"    {float(score)!r}," for score in scores),
        "];",
        "#[rustfmt::skip]",
        "pub(super) const ROOTS: &[usize] = &[",
        *("    " + ", ".join(map(str, roots[i:i+12])) + "," for i in range(0, len(roots), 12)),
        "];",
        "pub(super) static NODES: &[Node] = &[",
        *(f"    {node}," for node in nodes),
        "];",
    ]
    path.write_text("\n".join(lines) + "\n")
    print(f"Exported {len(roots)} trees ({len(nodes)} nodes) to {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=["ltr_prod50", "ltr_union"], default="ltr_prod50")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "target/stage1-bench",
                    help="Directory containing benchmark traces (default: target/stage1-bench)")
    ap.add_argument("--export-rust", type=Path, help="Write the adaptive model as a Rust module")
    args = ap.parse_args()

    feat_names, mono, suites = load_rust_traces(args.data_dir, pool_key=args.pool)
    print(f"Loaded canonical Rust traces ({args.pool}, {len(feat_names)} features):")
    for k, v in suites.items():
        avg_n = sum(len(e["y"]) for e in v) / max(len(v), 1)
        cov = sum(1 for e in v if len(e["y"]) > 0 and e["y"].max() > 0) / max(len(v), 1)
        ex_ms = sorted(e["extract_ms"] for e in v)
        p50 = ex_ms[len(ex_ms) // 2] if ex_ms else 0.0
        print(f"  {k:20s}: q={len(v):4d}  avg_cands={avg_n:4.1f}  pool_cov={cov:.4f}  rust_extract_p50={p50:.3f}ms")

    candidate = evaluate_models(feat_names, mono, suites)
    if args.export_rust:
        export_rust(candidate, args.export_rust, args.pool)


if __name__ == "__main__":
    main()
