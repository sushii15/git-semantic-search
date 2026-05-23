#!/usr/bin/env python3
"""Tests for git-semantic-search."""
import math
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from git_semantic_search import tokenize, search, build_index


# ─── helpers ────────────────────────────────────────────────────────────────

def _build_mock_index():
    """Build a small in-memory TF-IDF index from fixed docs (no git needed)."""
    docs = [
        dict(sha="aaa1", author="alice", date="2024-01-01",
             subject="add user authentication with JWT tokens",
             changed_files=["auth.py", "middleware.py"]),
        dict(sha="bbb2", author="bob", date="2024-01-02",
             subject="fix payment processing bug in checkout",
             changed_files=["payment.py", "checkout.py"]),
        dict(sha="ccc3", author="carol", date="2024-01-03",
             subject="refactor database connection pooling",
             changed_files=["db.py", "pool.py"]),
        dict(sha="ddd4", author="dave", date="2024-01-04",
             subject="add rate limiting to authentication endpoint",
             changed_files=["rate_limit.py", "auth.py"]),
    ]
    for doc in docs:
        text = (
            f"{doc['subject']} {' '.join(doc['changed_files'])} {doc['author']}"
        )
        doc["tokens"] = tokenize(text)

    n = len(docs)
    df: dict = defaultdict(int)
    for d in docs:
        for t in set(d["tokens"]):
            df[t] += 1

    inverted: dict = defaultdict(list)
    for doc_id, d in enumerate(docs):
        tf_counts = Counter(d["tokens"])
        total = len(d["tokens"]) or 1
        for token, count in tf_counts.items():
            tf = count / total
            idf = math.log((n + 1) / (df[token] + 1)) + 1.0
            inverted[token].append((doc_id, tf * idf))

    return docs, dict(inverted)


# ─── tokenizer tests ─────────────────────────────────────────────────────────

class TestTokenize(unittest.TestCase):
    def test_basic(self):
        tokens = tokenize("Add authentication middleware")
        self.assertIn("add", tokens)
        self.assertIn("authentication", tokens)
        self.assertIn("middleware", tokens)

    def test_filters_short_words(self):
        tokens = tokenize("fix a bug in the app")
        for t in tokens:
            self.assertGreater(len(t), 2)

    def test_lowercase(self):
        tokens = tokenize("Fix BUG AutheNTICATION")
        for t in tokens:
            self.assertEqual(t, t.lower())

    def test_splits_special_chars(self):
        tokens = tokenize("feat: add-oauth/google.py")
        self.assertIn("feat", tokens)
        self.assertIn("add", tokens)
        self.assertIn("oauth", tokens)
        self.assertIn("google", tokens)

    def test_empty_string(self):
        self.assertEqual(tokenize(""), [])

    def test_only_short_words(self):
        self.assertEqual(tokenize("a b c"), [])


# ─── search / ranking tests ──────────────────────────────────────────────────

class TestSearch(unittest.TestCase):
    def setUp(self):
        self.commits, self.inverted = _build_mock_index()

    def test_returns_results(self):
        results = search("authentication", self.commits, self.inverted, top_k=4)
        self.assertGreater(len(results), 0)

    def test_auth_query_top_result(self):
        results = search("user authentication JWT", self.commits, self.inverted, top_k=4)
        top2_shas = [c["sha"] for _, c in results[:2]]
        self.assertIn("aaa1", top2_shas)

    def test_payment_query_top_result(self):
        results = search("payment checkout bug", self.commits, self.inverted, top_k=4)
        top2_shas = [c["sha"] for _, c in results[:2]]
        self.assertIn("bbb2", top2_shas)

    def test_scores_descending(self):
        results = search("database", self.commits, self.inverted, top_k=4)
        scores = [s for s, _ in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_empty_query(self):
        self.assertEqual(search("", self.commits, self.inverted), [])

    def test_top_k_respected(self):
        results = search("add fix refactor", self.commits, self.inverted, top_k=2)
        self.assertLessEqual(len(results), 2)

    def test_unknown_term_returns_empty_or_low(self):
        results = search("xyzzy_nonexistent_token_123", self.commits, self.inverted, top_k=4)
        # Either empty or all scores near 0
        for score, _ in results:
            self.assertLess(score, 0.5)

    def test_result_contains_required_fields(self):
        results = search("auth", self.commits, self.inverted, top_k=1)
        if results:
            _, commit = results[0]
            for field in ("sha", "author", "date", "subject", "changed_files"):
                self.assertIn(field, commit)


# ─── real git repo tests ──────────────────────────────────────────────────────

class TestBuildIndex(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        for cmd in [
            ["git", "init"],
            ["git", "config", "user.email", "test@test.com"],
            ["git", "config", "user.name", "Tester"],
        ]:
            subprocess.run(cmd, cwd=self.tmpdir, capture_output=True)

        for fname, msg in [
            ("auth.py", "add user authentication"),
            ("payment.py", "add payment processing"),
            ("db.py", "refactor database connection"),
        ]:
            with open(os.path.join(self.tmpdir, fname), "w") as f:
                f.write(f"# {fname}\n")
            subprocess.run(["git", "add", "."], cwd=self.tmpdir, capture_output=True)
            subprocess.run(
                ["git", "commit", "-m", msg], cwd=self.tmpdir, capture_output=True
            )

    def test_commit_count(self):
        commits, _ = build_index(self.tmpdir)
        self.assertEqual(len(commits), 3)

    def test_inverted_index_populated(self):
        _, inverted = build_index(self.tmpdir)
        self.assertGreater(len(inverted), 5)

    def test_search_on_real_repo(self):
        commits, inverted = build_index(self.tmpdir)
        results = search("authentication", commits, inverted, top_k=3)
        self.assertGreater(len(results), 0)
        _, top = results[0]
        self.assertIn("authentication", top["subject"])

    def test_empty_repo_returns_empty(self):
        """A path with no commits returns ([], {})."""
        empty_dir = tempfile.mkdtemp()
        subprocess.run(["git", "init"], cwd=empty_dir, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "t@t.com"], cwd=empty_dir, capture_output=True
        )
        commits, inverted = build_index(empty_dir)
        self.assertEqual(commits, [])
        self.assertEqual(inverted, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
