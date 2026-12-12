#!/usr/bin/env python3
"""Extract a commit-grounded real-usage benchmark (including real `path_glob` scopes)
from `~/.cache/csearch/usage.jsonl` and local git histories.

For each real `hips` search event on a local git repository:
  - Looks for coherent non-merge commits (1..10 changed files) made within
    `(ts, ts + 3600s]` after the search.
  - Uses `commit^` as `base_commit` (exact pre-edit repository state).
  - Keeps only changed files that exist as `blob` objects at `base_commit`
    and have indexable text/code extensions.
  - When `path_glob` is present, requires at least one labeled file to match
    the glob (approximated via fnmatch/glob semantics) so scoped queries have
    in-scope ground truth.
  - Outputs strictly to `target/stage1-bench/usage-commits/` (gitignored).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import fnmatch
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "target" / "stage1-bench" / "usage-commits"

_UNINDEXED_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tiff",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
    ".bin", ".exe", ".dll", ".so", ".dylib", ".a", ".o", ".pyc", ".whl",
    ".lock",
}


def glob_matches(path: str, pattern: str) -> bool:
    """Approximate `hips` path_glob matching (supports `{a,b}` braces and `**/`)."""
    patterns = [pattern]
    if "{" in pattern and "}" in pattern:
        pre, rest = pattern.split("{", 1)
        mid, post = rest.split("}", 1)
        patterns = [f"{pre}{opt}{post}" for opt in mid.split(",")]
    for pat in patterns:
        if fnmatch.fnmatch(path, pat):
            return True
        if "**/" in pat and fnmatch.fnmatch(path, pat.replace("**/", "")):
            return True
    return False


def assign_split(repo_root: str) -> str:
    low = repo_root.lower()
    if "search_test" in low or "mycerth" in low:
        return "dev"
    if "ilias-bot-core" in low or "emergenow" in low:
        return "holdout"
    h = int(hashlib.sha256(Path(repo_root).name.encode()).hexdigest()[:8], 16)
    return "holdout" if (h % 2 == 0) else "dev"


def blob_exists(repo_root: str, commit: str, rel: str) -> bool:
    if Path(rel).suffix.lower() in _UNINDEXED_EXTS:
        return False
    res = subprocess.run(
        ["git", "-C", repo_root, "cat-file", "-t", f"{commit}:{rel}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0 and res.stdout.strip() == "blob"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build commit-grounded usage.jsonl benchmark")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--max-commit-files", type=int, default=10)
    ap.add_argument("--window-secs", type=int, default=3600)
    args = ap.parse_args()

    usage_path = Path.home() / ".cache" / "csearch" / "usage.jsonl"
    by_root: dict[str, list[dict]] = defaultdict(list)
    for line in usage_path.read_text().splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        r = ev.get("root") or ""
        if not r or "/tmp/" in r or "/var/folders/" in r or "/private/var/" in r:
            continue
        p = Path(r)
        if p.exists() and (p / ".git").exists():
            by_root[str(p.resolve())].append(ev)

    rows: list[dict] = []
    seen: set[tuple] = set()

    for repo_root, evs in sorted(by_root.items()):
        res = subprocess.run(
            ["git", "-C", repo_root, "log", "--no-merges", "--format=COMMIT %ct %H %P", "--name-only", "-n", "400"],
            capture_output=True,
            text=True,
            check=False,
        )
        commits: list[tuple[int, str, str, list[str]]] = []
        cur: tuple[int, str, str] | None = None
        cur_files: list[str] = []
        for ln in res.stdout.splitlines():
            if ln.startswith("COMMIT "):
                if cur is not None:
                    commits.append((cur[0], cur[1], cur[2], cur_files))
                parts = ln.split()
                parent = parts[3] if len(parts) > 3 else ""
                cur = (int(parts[1]), parts[2], parent)
                cur_files = []
            elif ln.strip():
                cur_files.append(ln.strip())
        if cur is not None:
            commits.append((cur[0], cur[1], cur[2], cur_files))

        # Keep coherent non-root commits with 1..max_commit_files files.
        commits = [c for c in commits if c[2] and 1 <= len(c[3]) <= args.max_commit_files]
        if not commits:
            continue

        # Sort chronologically ascending so we pick the earliest following commit.
        commits.sort(key=lambda c: c[0])
        blob_cache: dict[tuple[str, str], bool] = {}

        for ev in evs:
            ts = ev.get("ts")
            q = (ev.get("query") or "").strip()
            if not q or not isinstance(ts, (int, float)):
                continue
            t_s = int(ts // 1000) if ts > 1e12 else int(ts)
            # Pick the earliest coherent commit in (t_s, t_s + window_secs].
            match = None
            for c in commits:
                if t_s < c[0] <= t_s + args.window_secs:
                    match = c
                    break
            if not match:
                continue

            _, commit_sha, base_commit, files = match
            pglob = ev.get("path_glob") or None
            valid_files = []
            for rel in files:
                ck = (base_commit, rel)
                if ck not in blob_cache:
                    blob_cache[ck] = blob_exists(repo_root, base_commit, rel)
                if blob_cache[ck]:
                    valid_files.append(rel)
            if not valid_files:
                continue
            if pglob:
                in_scope = [f for f in valid_files if glob_matches(f, pglob)]
                if not in_scope:
                    continue
                valid_files = in_scope

            key = (repo_root, base_commit, q, pglob)
            if key in seen:
                continue
            seen.add(key)

            repo_name = Path(repo_root).name
            rows.append(
                {
                    "id": f"ucom_{len(rows) + 1:04d}",
                    "task": f"{repo_name}_{base_commit[:8]}",
                    "repo": repo_name,
                    "repo_root": repo_root,
                    "base_commit": base_commit,
                    "fix_commit": commit_sha,
                    "split": assign_split(repo_root),
                    "mode": "scoped_commit" if pglob else "unscoped_commit",
                    "source": f"usage:{ev.get('source', '?')}",
                    "query": q,
                    "top_k": int(ev.get("top_k") or 10),
                    "path_glob": pglob,
                    "used_grep_fallback": False,
                    "qrels": [[f, 2] for f in sorted(valid_files)],
                    "refs": sorted(valid_files),
                }
            )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "queries.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    stats = {
        "final_queries": len(rows),
        "unique_repo_commits": len({r["task"] for r in rows}),
        "by_split": dict(Counter(r["split"] for r in rows)),
        "by_mode": dict(Counter(r["mode"] for r in rows)),
        "by_repo": dict(Counter(r["repo"] for r in rows)),
        "ref_extensions": dict(Counter(Path(p).suffix or "(none)" for r in rows for p in r["refs"]).most_common(12)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
