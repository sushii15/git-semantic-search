#!/usr/bin/env python3
"""
git-semantic-search: Search your git commit history using natural language queries.

Uses TF-IDF with cosine similarity — zero dependencies beyond Python stdlib.
"""
import subprocess
import sys
import math
import re
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional


def run_git(args: List[str], cwd: str = ".") -> str:
    """Run a git command and return stdout (empty string on failure)."""
    result = subprocess.run(
        ["git"] + args, capture_output=True, text=True, cwd=cwd
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def tokenize(text: str) -> List[str]:
    """Lowercase and split on non-alphanumeric chars; discard tokens <= 2 chars."""
    return [w for w in re.split(r"[^a-z0-9_]", text.lower()) if len(w) > 2]


def build_index(repo_path: str = ".") -> Tuple[List[Dict], Dict[str, List[Tuple[int, float]]]]:
    """
    Walk all commits and build a TF-IDF inverted index.

    Returns:
        commits   – list of dicts with sha, author, date, subject, changed_files
        inverted  – token -> [(doc_id, tf_idf), ...]
    """
    log_out = run_git(
        ["log", "--all", "--format=%H\x1f%an\x1f%ad\x1f%s", "--date=short"],
        cwd=repo_path,
    )
    if not log_out:
        return [], {}

    commits: List[Dict] = []
    for line in log_out.split("\n"):
        if not line.strip():
            continue
        parts = line.split("\x1f")
        if len(parts) < 4:
            continue
        sha, author, date = parts[0], parts[1], parts[2]
        subject = "\x1f".join(parts[3:])

        files_out = run_git(
            ["diff-tree", "--no-commit-id", "-r", "--name-only", sha],
            cwd=repo_path,
        )
        changed_files = [f for f in files_out.split("\n") if f] if files_out else []

        text = f"{subject} {' '.join(changed_files)} {author}"
        commits.append(
            {
                "sha": sha,
                "author": author,
                "date": date,
                "subject": subject,
                "changed_files": changed_files,
                "tokens": tokenize(text),
            }
        )

    if not commits:
        return [], {}

    n = len(commits)
    df: Dict[str, int] = defaultdict(int)
    for commit in commits:
        for token in set(commit["tokens"]):
            df[token] += 1

    inverted: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for doc_id, commit in enumerate(commits):
        tf_counts = Counter(commit["tokens"])
        total = len(commit["tokens"]) or 1
        for token, count in tf_counts.items():
            tf = count / total
            idf = math.log((n + 1) / (df[token] + 1)) + 1.0
            inverted[token].append((doc_id, tf * idf))

    return commits, dict(inverted)


def search(
    query: str,
    commits: List[Dict],
    inverted: Dict[str, List[Tuple[int, float]]],
    top_k: int = 10,
) -> List[Tuple[float, Dict]]:
    """
    Rank commits by cosine similarity to the query.

    Returns a list of (score, commit) sorted descending by score.
    """
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    n = len(commits)

    # Build query TF-IDF vector
    df = {token: len(postings) for token, postings in inverted.items()}
    qtf = Counter(query_tokens)
    qtotal = len(query_tokens)
    query_vec: Dict[str, float] = {}
    for token, count in qtf.items():
        tf = count / qtotal
        idf = math.log((n + 1) / (df.get(token, 0) + 1)) + 1.0
        query_vec[token] = tf * idf

    query_norm = math.sqrt(sum(v * v for v in query_vec.values())) or 1.0

    # Accumulate dot products
    scores: Dict[int, float] = defaultdict(float)
    for token, qw in query_vec.items():
        for doc_id, dw in inverted.get(token, []):
            scores[doc_id] += qw * dw

    # Doc L2 norms
    doc_norms: Dict[int, float] = defaultdict(float)
    for postings in inverted.values():
        for doc_id, dw in postings:
            doc_norms[doc_id] += dw * dw

    results = []
    for doc_id, raw in scores.items():
        doc_norm = math.sqrt(doc_norms[doc_id]) or 1.0
        cosine = raw / (query_norm * doc_norm)
        results.append((cosine, commits[doc_id]))

    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]


def _c(text: str, code: str) -> str:
    codes = {
        "yellow": "\033[33m", "cyan": "\033[36m", "green": "\033[32m",
        "dim": "\033[2m", "bold": "\033[1m", "reset": "\033[0m",
    }
    return f"{codes.get(code,'')}{text}{codes['reset']}"


def format_result(score: float, commit: Dict, show_files: bool = True) -> str:
    sha = _c(commit["sha"][:8], "yellow")
    date = _c(commit["date"], "dim")
    author = _c(f"{commit['author'][:20]:<20}", "cyan")
    subject = _c(commit["subject"][:72], "bold")
    score_str = _c(f"({score:.3f})", "green")
    line = f"  {sha}  {date}  {author}  {subject}  {score_str}"
    if show_files and commit["changed_files"]:
        preview = commit["changed_files"][:3]
        extra = len(commit["changed_files"]) - 3
        files_str = ", ".join(preview) + (f" +{extra}" if extra > 0 else "")
        line += f"\n  {_c('  📁 ' + files_str, 'dim')}"
    return line


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="🔍 git-semantic-search — find commits with natural language"
    )
    parser.add_argument("query", nargs="?", help="Search query")
    parser.add_argument("--repo", default=".", help="Path to git repo (default: .)")
    parser.add_argument("--top", type=int, default=10, help="Results to show (default: 10)")
    parser.add_argument("--no-files", action="store_true", help="Hide changed files")
    parser.add_argument(
        "--interactive", "-i", action="store_true", help="Interactive REPL mode"
    )
    args = parser.parse_args()

    print("📚 Indexing git history…", file=sys.stderr)
    commits, inverted = build_index(args.repo)
    if not commits:
        print("❌ No commits found. Is this a git repository?", file=sys.stderr)
        sys.exit(1)
    print(
        f"✅ {len(commits)} commits indexed · {len(inverted)} unique terms\n",
        file=sys.stderr,
    )

    def _run_query(q: str) -> None:
        results = search(q, commits, inverted, top_k=args.top)
        if not results:
            print("  No results.")
        else:
            for s, c in results:
                print(format_result(s, c, show_files=not args.no_files))
        print()

    if args.interactive or not args.query:
        print("💡 Interactive mode — type a query or 'quit' to exit.\n")
        while True:
            try:
                q = input("🔍 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("quit", "exit", "q"):
                break
            if q:
                _run_query(q)
    else:
        _run_query(args.query)


if __name__ == "__main__":
    main()
