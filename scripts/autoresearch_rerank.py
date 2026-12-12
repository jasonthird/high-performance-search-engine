"""Sweep Hips candidate allocations on development data and score a frozen setting."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
import re
from statistics import mean

from report_rerank import RRF_K, TOP_CHUNKS, file_rank

REGRESSION_LABELS = Path(__file__).resolve().parents[1] / "benchmarks/oss-issues/queries.jsonl"
FREEZE_VERSION = 1
# Repositories with fewer queries than this are reported individually in `by_repo`
# but excluded from `repo_macro_mrr` so a 2-query repo cannot outweigh a 150-query repo.
MIN_REPO_QUERIES = 10


@dataclass(frozen=True)
class Setting:
    depth: int
    bm25_percent: int | None = None
    overlap_bonus: float = 0.0

    @property
    def name(self):
        if self.bm25_percent is None:
            return f"hybrid-top{self.depth}"
        return f"top{self.depth}-bm25-{self.bm25_percent}-overlap-{self.overlap_bonus:g}"


def settings():
    for depth in (20, 50):
        yield Setting(depth)
        for bm25_percent, bonus in product((0, 20, 40), (0.0, 0.5, 1.0)):
            yield Setting(depth, bm25_percent, bonus)


def chunk_path(hit: str) -> str:
    """Strip trailing `:START-END` only when valid digits, matching Rust `repo::parse_id`."""
    if ":" in hit:
        path, rng = hit.rsplit(":", 1)
        if "-" in rng:
            start, end = rng.split("-", 1)
            if start.isdigit() and end.isdigit():
                return path
    return hit


def candidate_order(pools, setting):
    if setting.bm25_percent is None:
        return list(dict.fromkeys(pools["hybrid_full"]))[:setting.depth]
    semantic = list(dict.fromkeys(pools["semantic_full"]))
    lexical = list(dict.fromkeys(pools["bm25"]))
    quota = setting.depth * setting.bm25_percent // 100
    # Reserve the best BM25 hits and give overlapping hits a single slot.
    selected = list(dict.fromkeys([*lexical[:quota], *semantic, *lexical]))[:setting.depth]
    semantic_rank = {hit: rank for rank, hit in enumerate(semantic, 1)}
    lexical_rank = {hit: rank for rank, hit in enumerate(lexical, 1)}
    missing_rank = len(semantic) + 1

    def score(hit):
        dense = 1 / (RRF_K + semantic_rank[hit]) if hit in semantic_rank else 0.0
        bm25 = 1 / (RRF_K + lexical_rank[hit]) if hit in lexical_rank else 0.0
        # At zero use the strongest source. At one use standard RRF.
        return max(dense, bm25) + setting.overlap_bonus * min(dense, bm25)

    return sorted(selected, key=lambda hit: (-score(hit), semantic_rank.get(hit, missing_rank), hit))


def load_rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def collect(raw_path, labels):
    """Join query ids in the worker output to their separately stored labels."""
    examples = {}
    for task in load_rows(raw_path):
        for result in task["results"]:
            query_id = result["id"]
            label = labels.get(query_id)
            if label is None or label["task"] != task["task"] or label["mode"] != result["mode"]:
                raise ValueError(f"Candidate output does not match labels for {query_id}")
            if query_id in examples:
                raise ValueError(f"Duplicate candidate output for {query_id}")
            if not {"hybrid_full", "semantic_full", "bm25"} <= result["pools"].keys():
                raise ValueError(f"Missing candidate pools for {query_id}. Rebuild with the updated static_query worker.")
            examples[query_id] = result["pools"]
    if not examples or examples.keys() != labels.keys():
        raise ValueError("Candidate output must include exactly one result per labeled query")
    return examples


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(labels):
    """Record split identities without storing issue or query text in the freeze."""
    repos, families, tasks, commits, substantial_queries = set(), set(), set(), set(), set()
    for label in labels:
        repo = label["repo"].casefold()
        repos.add(repo)
        families.add((label.get("repo_family") or repo).casefold())
        tasks.add(f"{repo}/{label['task'].casefold()}")
        if label.get("base_commit"):
            commits.add(label["base_commit"].casefold())
        words = re.findall(r"[\w]+", label["query"].casefold())
        if len(words) >= 12:
            substantial_queries.add(sha256(" ".join(words).encode()))
    return {k: sorted(v) for k, v in {
        "repositories": repos, "families": families, "tasks": tasks, "commits": commits,
        "normalized_query_hashes": substantial_queries,
    }.items()}


def require_disjoint(left, right, name):
    for field, values in left.items():
        overlap = set(values).intersection(right[field])
        if overlap:
            raise ValueError(f"{name} overlaps on {field} ({len(overlap)} matches)")


def metrics(rows):
    return {
        "queries": len(rows),
        "file_mrr": mean(1 / rank if rank is not None else 0.0 for rank, _, _, _ in rows),
        "file_mrr_at_10": mean(1 / rank if rank is not None and rank <= 10 else 0.0 for rank, _, _, _ in rows),
        "success_at_1": mean(rank is not None and rank <= 1 for rank, _, _, _ in rows),
        "success_at_3": mean(rank is not None and rank <= 3 for rank, _, _, _ in rows),
        "success_at_5": mean(rank is not None and rank <= 5 for rank, _, _, _ in rows),
        "success_at_10": mean(rank is not None and rank <= 10 for rank, _, _, _ in rows),
        # Retained alias for compatibility with older reports (first-ref file Success@10).
        "recall_at_10": mean(rank is not None and rank <= 10 for rank, _, _, _ in rows),
        "candidate_coverage": mean(covered for _, covered, _, _ in rows),
        "mean_unique_files": mean(files for _, _, files, _ in rows),
        "mean_unique_files_in_top5_chunks": mean(files5 for _, _, _, files5 in rows),
    }


def evaluate(setting, examples, labels):
    by_repo, by_mode = defaultdict(list), defaultdict(list)
    tasks = []
    for query_id, pools in examples.items():
        label = labels[query_id]
        ranked = candidate_order(pools, setting)
        refs = set(label["refs"])
        paths = {chunk_path(hit) for hit in ranked}
        paths5 = {chunk_path(hit) for hit in ranked[:5]}
        row = file_rank(ranked, refs), bool(refs & paths), len(paths), len(paths5)
        tasks.append(row)
        by_repo[label["repo"].casefold()].append(row)
        by_mode[label["mode"]].append(row)
    repositories = {repo: metrics(rows) for repo, rows in sorted(by_repo.items())}
    eligible = [res["file_mrr"] for res in repositories.values() if res["queries"] >= MIN_REPO_QUERIES]
    excluded = [repo for repo, res in repositories.items() if res["queries"] < MIN_REPO_QUERIES]
    macro_fallback = not eligible
    macro_mrr = mean(eligible) if eligible else mean(res["file_mrr"] for res in repositories.values())
    return {
        "setting": asdict(setting), "overall": metrics(tasks),
        "repo_macro_mrr": macro_mrr,
        "repo_macro_min_queries": MIN_REPO_QUERIES,
        "repo_macro_excluded": excluded,
        "repo_macro_fallback": macro_fallback,
        "by_repo": repositories,
        "by_query_type": {mode: metrics(rows) for mode, rows in sorted(by_mode.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("regression", "tune", "holdout"))
    parser.add_argument("--raw", type=Path, required=True, help="static-query benchmark raw.jsonl")
    parser.add_argument("--queries", type=Path, required=True, help="labeled JSONL used to generate the pools")
    parser.add_argument("--out", type=Path, required=True, help="JSON report")
    parser.add_argument("--freeze", type=Path, help="setting written by tune and read by holdout")
    args = parser.parse_args()
    if args.mode != "regression" and args.freeze is None:
        parser.error(f"{args.mode} requires --freeze")
    if args.freeze is not None and args.freeze.resolve() == args.out.resolve():
        parser.error("--out and --freeze must be different files")
    labels = {}
    for label in load_rows(args.queries):
        key = label["id"]
        if key in labels or not label["refs"]:
            raise ValueError(f"Duplicate query id or missing reference files for {key}")
        labels[key] = label
    identity = {"raw_sha256": sha256(args.raw.read_bytes()), "labels_sha256": sha256(args.queries.read_bytes())}

    split = fingerprint(labels.values())
    if args.mode != "regression":
        protected = fingerprint(load_rows(REGRESSION_LABELS))
        require_disjoint(split, protected, "Research split and the Gemma regression set")
    if args.mode == "holdout":
        frozen = json.loads(args.freeze.read_text())
        if frozen["version"] != FREEZE_VERSION:
            raise ValueError("Unsupported frozen setting version")
        require_disjoint(split, frozen["development_split"], "Holdout and development")
        winner = Setting(**frozen["winner"])
        trials = {winner, Setting(winner.depth)}
    else:
        trials = settings()

    examples = collect(args.raw, labels)
    results = {setting.name: evaluate(setting, examples, labels) for setting in trials}
    results = dict(sorted(results.items()))
    report = {"mode": args.mode, "inputs": identity, "score_at_chunks": TOP_CHUNKS,
              "rrf_k": RRF_K, "experiment_count": len(results), "results": results}
    if args.mode == "tune":
        winner_name, best = min(results.items(), key=lambda item: (
            -item[1]["repo_macro_mrr"], item[1]["setting"]["depth"],
            item[1]["setting"]["overlap_bonus"], item[0],
        ))
        frozen = {"version": FREEZE_VERSION, "winner": best["setting"], "development_inputs": identity,
                  "development_split": split}
        args.freeze.parent.mkdir(parents=True, exist_ok=True)
        with args.freeze.open("x", encoding="utf-8") as destination:
            json.dump(frozen, destination, indent=2)
            destination.write("\n")
        report["selected_on_development"] = winner_name

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, trial in results.items():
        overall = trial["overall"]
        print(f"{name:34} MRR {overall['file_mrr']:.3f}  "
              f"repo macro MRR {trial['repo_macro_mrr']:.3f}  "
              f"R@10 {overall['recall_at_10']:.3f}  coverage {overall['candidate_coverage']:.3f}")
    if args.mode == "tune":
        print(f"Frozen development setting {winner_name} in {args.freeze}")


if __name__ == "__main__":
    main()
