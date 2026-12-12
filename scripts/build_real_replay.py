#!/usr/bin/env python3
"""Extract a real-usage replay benchmark from local agent session transcripts.

Reads local transcripts (read-only) from:
  1. Claude Code (`~/.claude/projects/**/*.jsonl`)
  2. OpenCode (`~/.local/share/opencode/opencode.db`)
  3. Antigravity (`~/.gemini/antigravity-cli/brain/**/transcript.jsonl`)

For each real `hips` search (`search_code` MCP or `hips search` CLI), extracts:
  - exact `query`, `top_k`, `path_glob`, `repo_root`, `timestamp`, `source`
  - proxy relevance labels from subsequent tool calls in the same session
    (before the next search or window cap):
      grade 2: files edited/written (`Edit`/`Write`/`MultiEdit`/`edit_file`/`write_file`)
      grade 1: files read (`Read`/`read_file`/`view_file`)
  - whether the agent fell back to Grep/Glob between search and file open
  - git commit at or immediately before the search timestamp (`git rev-list -1 --before=...`)

Outputs strictly to `target/stage1-bench/real-replay/` (gitignored) so local
repo paths and private queries are never committed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "target" / "stage1-bench" / "real-replay"

# Window of subsequent tool calls inspected for proxy relevance labels.
MAX_LOOKAHEAD_TOOLS = 20

# Regex for extracting `hips search` invocations inside shell commands.
_HIPS_SEARCH_RE = re.compile(r"\b(?:hips|csearch)\s+search\b([^\n;&|]*)")


def find_git_root(path_str: str) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    if p.is_file():
        p = p.parent
    for cand in [p] + list(p.parents):
        if (cand / ".git").exists():
            return str(cand.resolve())
    return None


def rel_under_repo(file_path: str, repo_root: str) -> str | None:
    if not file_path or not repo_root:
        return None
    try:
        fp = Path(file_path)
        if not fp.is_absolute():
            fp = Path(repo_root) / fp
        # Resolve parent without requiring file to still exist at HEAD (it may exist at commit).
        norm = os.path.normpath(str(fp))
        rr = os.path.normpath(repo_root)
        if os.path.commonpath([rr, norm]) != rr:
            return None
        rel = os.path.relpath(norm, rr)
        if rel.startswith("..") or rel == ".":
            return None
        return rel.replace("\\", "/")
    except Exception:
        return None


def parse_hips_cli_cmd(cmd: str, default_cwd: str | None) -> dict | None:
    m = _HIPS_SEARCH_RE.search(cmd)
    if not m:
        return None
    arg_str = m.group(1)
    try:
        toks = shlex.split(arg_str)
    except ValueError:
        return None

    query = None
    root = default_cwd
    path_glob = None
    top_k = 10
    mode = "hybrid"
    i = 0
    positional: list[str] = []
    while i < len(toks):
        t = toks[i]
        if t in ("--query", "-q") and i + 1 < len(toks):
            query = toks[i + 1]
            i += 2
        elif t.startswith("--query="):
            query = t.split("=", 1)[1]
            i += 1
        elif t in ("--root", "-r") and i + 1 < len(toks):
            root = toks[i + 1]
            i += 2
        elif t.startswith("--root="):
            root = t.split("=", 1)[1]
            i += 1
        elif t in ("--path-glob", "--glob", "-g") and i + 1 < len(toks):
            path_glob = toks[i + 1]
            i += 2
        elif t.startswith("--path-glob="):
            path_glob = t.split("=", 1)[1]
            i += 1
        elif t in ("--top-k", "-k") and i + 1 < len(toks):
            try:
                top_k = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif t.startswith("--top-k="):
            try:
                top_k = int(t.split("=", 1)[1])
            except ValueError:
                pass
            i += 1
        elif t == "--mode" and i + 1 < len(toks):
            mode = toks[i + 1]
            i += 2
        elif t.startswith("-"):
            # Skip unknown flag; if next token doesn't look like a flag and flag expects value, be conservative.
            i += 1
        else:
            positional.append(t)
            i += 1

    if not query and positional:
        query = " ".join(positional)
    if not query or not query.strip():
        return None
    if root and not os.path.isabs(root) and default_cwd:
        root = str((Path(default_cwd) / root).resolve())
    return {
        "query": query.strip(),
        "root": root,
        "path_glob": path_glob,
        "top_k": top_k,
        "mode": mode,
    }


def extract_from_tool_stream(
    events: list[dict], source: str, session_id: str
) -> list[dict]:
    """Convert a chronological stream of normalized tool events into labeled search rows.

    Each event dict has:
      kind: 'search' | 'read' | 'edit' | 'grep'
      ts: ISO timestamp or epoch string
      cwd: working directory
      query, root, path_glob, top_k (for 'search')
      file_path (for 'read'/'edit')
    """
    out: list[dict] = []
    for idx, ev in enumerate(events):
        if ev["kind"] != "search":
            continue
        raw_root = ev.get("root") or ev.get("cwd") or ""
        repo_root = find_git_root(raw_root)
        if not repo_root:
            continue
        if "/tmp/" in repo_root or "/var/folders/" in repo_root or "/private/var/" in repo_root:
            continue

        # Walk forward until next search or window cap.
        labels: dict[str, int] = {}
        used_grep_fallback = False
        for nxt in events[idx + 1 : idx + 1 + MAX_LOOKAHEAD_TOOLS]:
            if nxt["kind"] == "search":
                break
            if nxt["kind"] == "grep":
                used_grep_fallback = True
                continue
            if nxt["kind"] in ("read", "edit"):
                fp = nxt.get("file_path") or ""
                rel = rel_under_repo(fp, repo_root)
                if not rel:
                    continue
                grade = 2 if nxt["kind"] == "edit" else 1
                if grade > labels.get(rel, 0):
                    labels[rel] = grade

        if not labels:
            continue

        out.append(
            {
                "source": source,
                "session_id": session_id,
                "timestamp": ev.get("ts") or "",
                "repo_root": repo_root,
                "repo_name": Path(repo_root).name,
                "query": ev["query"],
                "top_k": int(ev.get("top_k") or 10),
                "path_glob": ev.get("path_glob") or None,
                "used_grep_fallback": used_grep_fallback,
                "qrels": sorted(labels.items(), key=lambda kv: (-kv[1], kv[0])),
                "refs": sorted(labels.keys()),
            }
        )
    return out


def parse_claude_transcripts() -> list[dict]:
    claude_root = Path.home() / ".claude" / "projects"
    if not claude_root.exists():
        return []
    rows: list[dict] = []
    for jf in sorted(claude_root.rglob("*.jsonl")):
        try:
            txt = jf.read_text(errors="ignore")
        except Exception:
            continue
        if "search_code" not in txt and "hips" not in txt:
            continue
        events: list[dict] = []
        last_cwd = ""
        for line in txt.splitlines():
            if "tool_use" not in line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            cwd = obj.get("cwd") or last_cwd
            if cwd:
                last_cwd = cwd
            ts = obj.get("timestamp") or ""
            for blk in (obj.get("message") or {}).get("content") or []:
                if not isinstance(blk, dict) or blk.get("type") != "tool_use":
                    continue
                name = blk.get("name", "")
                inp = blk.get("input") or {}
                if "search_code" in name:
                    q = str(inp.get("query") or "").strip()
                    if q:
                        events.append(
                            {
                                "kind": "search",
                                "ts": ts,
                                "cwd": cwd,
                                "query": q,
                                "root": inp.get("expected_root") or cwd,
                                "path_glob": inp.get("path_glob"),
                                "top_k": inp.get("top_k") or 10,
                            }
                        )
                elif name == "Bash":
                    cmd = str(inp.get("command") or "")
                    parsed = parse_hips_cli_cmd(cmd, cwd)
                    if parsed:
                        events.append({"kind": "search", "ts": ts, "cwd": cwd, **parsed})
                elif name == "Read":
                    fp = inp.get("file_path")
                    if fp:
                        events.append({"kind": "read", "ts": ts, "cwd": cwd, "file_path": fp})
                elif name in ("Edit", "Write", "MultiEdit"):
                    fp = inp.get("file_path")
                    if fp:
                        events.append({"kind": "edit", "ts": ts, "cwd": cwd, "file_path": fp})
                elif name in ("Grep", "Glob"):
                    events.append({"kind": "grep", "ts": ts, "cwd": cwd})
        rows.extend(extract_from_tool_stream(events, "claude", jf.stem))
    return rows


def parse_opencode_db() -> list[dict]:
    db = Path.home() / ".local" / "share" / "opencode" / "opencode.db"
    if not db.exists():
        return []
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    cur = conn.cursor()

    # Map session_id -> directory from both session and session_v2.
    sess_dir: dict[str, str] = {}
    for tbl in ("session", "session_v2"):
        try:
            for sid, d in cur.execute(f"SELECT id, directory FROM {tbl}"):
                if sid and d:
                    sess_dir[sid] = d
        except Exception:
            pass

    rows: list[dict] = []
    for tbl in ("part", "session_part"):
        try:
            sids = [
                r[0]
                for r in cur.execute(
                    f"SELECT DISTINCT session_id FROM {tbl} "
                    f"WHERE data LIKE '%search_code%' OR data LIKE '%hips search%'"
                ).fetchall()
            ]
        except Exception:
            continue
        for sid in sids:
            cwd = sess_dir.get(sid, "")
            parts = cur.execute(
                f"SELECT time_created, data FROM {tbl} WHERE session_id = ? ORDER BY time_created ASC",
                (sid,),
            ).fetchall()
            events: list[dict] = []
            for tc, raw in parts:
                try:
                    d = json.loads(raw)
                except Exception:
                    continue
                if d.get("type") != "tool":
                    continue
                tool = str(d.get("tool") or d.get("name") or "")
                state = d.get("state") or {}
                inp = state.get("input") or {}
                if not isinstance(inp, dict):
                    continue
                ts = str(tc or "")
                if "search_code" in tool:
                    q = str(inp.get("query") or "").strip()
                    if q:
                        events.append(
                            {
                                "kind": "search",
                                "ts": ts,
                                "cwd": cwd,
                                "query": q,
                                "root": inp.get("expected_root") or cwd,
                                "path_glob": inp.get("path_glob"),
                                "top_k": inp.get("top_k") or 10,
                            }
                        )
                elif tool.lower() in ("bash", "shell"):
                    cmd = str(inp.get("command") or "")
                    wdir = str(inp.get("workdir") or cwd)
                    parsed = parse_hips_cli_cmd(cmd, wdir)
                    if parsed:
                        events.append({"kind": "search", "ts": ts, "cwd": wdir, **parsed})
                elif tool.lower() in ("read", "view"):
                    fp = inp.get("filePath") or inp.get("file_path") or inp.get("path")
                    if fp:
                        events.append({"kind": "read", "ts": ts, "cwd": cwd, "file_path": fp})
                elif tool.lower() in ("edit", "write", "patch", "apply_patch"):
                    fp = inp.get("filePath") or inp.get("file_path") or inp.get("path")
                    if fp:
                        events.append({"kind": "edit", "ts": ts, "cwd": cwd, "file_path": fp})
                elif tool.lower() in ("grep", "glob"):
                    events.append({"kind": "grep", "ts": ts, "cwd": cwd})
            rows.extend(extract_from_tool_stream(events, f"opencode:{tbl}", sid))
    conn.close()
    return rows


def parse_antigravity_transcripts() -> list[dict]:
    base = Path.home() / ".gemini" / "antigravity-cli" / "brain"
    if not base.exists():
        return []
    rows: list[dict] = []
    for tf in sorted(base.rglob("transcript.jsonl")):
        try:
            txt = tf.read_text(errors="ignore")
        except Exception:
            continue
        if "search_code" not in txt and "hips search" not in txt:
            continue
        events: list[dict] = []
        for line in txt.splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            ts = str(obj.get("created_at") or obj.get("timestamp") or "")
            stype = str(obj.get("type") or "")
            if stype == "MCP_TOOL_CALL" and obj.get("tool_name") == "search_code":
                margs = obj.get("arguments") or {}
                if isinstance(margs, str):
                    try:
                        margs = json.loads(margs)
                    except Exception:
                        margs = {}
                q = str(margs.get("query") or "").strip()
                if q:
                    events.append(
                        {
                            "kind": "search",
                            "ts": ts,
                            "cwd": str(ROOT),
                            "query": q,
                            "root": margs.get("expected_root") or str(ROOT),
                            "path_glob": margs.get("path_glob"),
                            "top_k": margs.get("top_k") or 10,
                        }
                    )
            elif stype == "RUN_COMMAND":
                cmd = str(obj.get("command_line") or "")
                parsed = parse_hips_cli_cmd(cmd, str(ROOT))
                if parsed:
                    events.append({"kind": "search", "ts": ts, "cwd": str(ROOT), **parsed})
            elif stype == "VIEW_FILE":
                fp = obj.get("path") or obj.get("absolute_path")
                if fp:
                    events.append({"kind": "read", "ts": ts, "cwd": str(ROOT), "file_path": fp})
            elif stype in ("REPLACE_FILE_CONTENT", "MULTI_REPLACE_FILE_CONTENT", "WRITE_TO_FILE"):
                fp = obj.get("target_file") or obj.get("path")
                if fp:
                    events.append({"kind": "edit", "ts": ts, "cwd": str(ROOT), "file_path": fp})
        rows.extend(extract_from_tool_stream(events, "antigravity", tf.parent.parent.parent.name))
    return rows


def parse_ts_epoch(ts: str) -> int | None:
    """Parse ISO-8601 or epoch-sec/ms timestamp strictly; return None if invalid."""
    if not ts:
        return None
    s = str(ts).strip()
    if s.isdigit():
        val = int(s)
        return val // 1000 if len(s) > 10 else val
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except Exception:
        return None


def resolve_commit(repo_root: str, query_epoch: int) -> tuple[str, int] | None:
    """Find latest commit with committer timestamp strictly <= query_epoch. Never falls back to HEAD."""
    try:
        res = subprocess.run(
            [
                "git",
                "-C",
                repo_root,
                "rev-list",
                "-1",
                f"--before={query_epoch}",
                "--format=%H %ct",
                "HEAD",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [l.strip() for l in res.stdout.splitlines() if l.strip() and not l.startswith("commit ")]
        if not lines:
            return None
        parts = lines[0].split()
        if len(parts) < 2:
            return None
        sha, c_ts = parts[0], int(parts[1])
        if c_ts > query_epoch:
            return None
        return sha, c_ts
    except Exception:
        return None


_UNINDEXED_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".tiff",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
    ".bin", ".exe", ".dll", ".so", ".dylib", ".a", ".o", ".pyc", ".whl",
    ".lock",
}


def filter_existing_refs_at_commit(repo_root: str, commit: str, qrels: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Keep only regular blob files (never directories/trees) that exist at `commit`."""
    kept = []
    for rel, grade in qrels:
        if Path(rel).suffix.lower() in _UNINDEXED_EXTS:
            continue
        res = subprocess.run(
            ["git", "-C", repo_root, "cat-file", "-t", f"{commit}:{rel}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip() == "blob":
            kept.append((rel, grade))
    return kept


def assign_split(repo_root: str) -> str:
    """Strict repo-family split: `search_test` always in dev; sibling forks stay together."""
    low = repo_root.lower()
    if "search_test" in low or "mycerth" in low:
        return "dev"
    if "ilias-bot-core" in low:
        return "holdout"
    if "emergenow" in low:
        return "holdout"
    # Deterministic hash on normalized repo family for remaining repos.
    h = int(hashlib.sha256(Path(repo_root).name.encode()).hexdigest()[:8], 16)
    return "holdout" if (h % 2 == 0) else "dev"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build local real-usage replay benchmark")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    raw_rows = []
    raw_rows.extend(parse_claude_transcripts())
    raw_rows.extend(parse_opencode_db())
    raw_rows.extend(parse_antigravity_transcripts())

    # Deduplicate identical (repo_root, query, path_glob, refs) rows; account for every drop.
    seen: set[tuple] = set()
    final_rows: list[dict] = []
    drop_counts: Counter = Counter()
    for r in raw_rows:
        q_epoch = parse_ts_epoch(r.get("timestamp", ""))
        if q_epoch is None:
            drop_counts["missing_or_invalid_timestamp"] += 1
            continue
        resolved = resolve_commit(r["repo_root"], q_epoch)
        if not resolved:
            drop_counts["no_commit_before_timestamp"] += 1
            continue
        commit, commit_epoch = resolved
        valid_qrels = filter_existing_refs_at_commit(r["repo_root"], commit, r["qrels"])
        if not valid_qrels:
            drop_counts["no_valid_blob_refs_at_commit"] += 1
            continue
        key = (r["repo_root"], commit, r["query"], r["path_glob"], tuple(p for p, _ in valid_qrels))
        if key in seen:
            drop_counts["duplicate_query"] += 1
            continue
        seen.add(key)

        qid = f"real_{len(final_rows) + 1:04d}"
        final_rows.append(
            {
                "id": qid,
                "task": f"{r['repo_name']}_{commit[:8]}",
                "repo": r["repo_name"],
                "repo_root": r["repo_root"],
                "base_commit": commit,
                "query_ts": q_epoch,
                "commit_ts": commit_epoch,
                "split": assign_split(r["repo_root"]),
                "mode": "real_agent",
                "source": r["source"],
                "query": r["query"],
                "top_k": r["top_k"],
                "path_glob": r["path_glob"],
                "used_grep_fallback": r["used_grep_fallback"],
                "qrels": valid_qrels,
                "refs": [p for p, _ in valid_qrels],
            }
        )

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    q_path = out_dir / "queries.jsonl"
    with q_path.open("w") as f:
        for r in final_rows:
            f.write(json.dumps(r) + "\n")

    by_repo = Counter(r["repo"] for r in final_rows)
    by_split = Counter(r["split"] for r in final_rows)
    by_src = Counter(r["source"] for r in final_rows)
    n_scoped = sum(1 for r in final_rows if r["path_glob"])
    n_fallback = sum(1 for r in final_rows if r["used_grep_fallback"])
    n_edited = sum(1 for r in final_rows if any(g == 2 for _, g in r["qrels"]))
    exts = Counter(Path(p).suffix or "(none)" for r in final_rows for p in r["refs"])

    stats = {
        "total_extracted_raw": len(raw_rows),
        "drop_reasons": dict(drop_counts),
        "final_queries": len(final_rows),
        "unique_repo_commits": len({r["task"] for r in final_rows}),
        "by_split": dict(by_split),
        "by_source": dict(by_src),
        "by_repo": dict(by_repo),
        "scoped_queries": n_scoped,
        "grep_fallback_queries": n_fallback,
        "queries_with_edited_ref": n_edited,
        "ref_extensions": dict(exts.most_common(12)),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
