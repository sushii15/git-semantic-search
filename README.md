# git-semantic-search

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)]()

> **Search your entire git commit history with plain English.** No API keys. No external packages. Just Python stdlib + math.

Ever asked yourself *"when did we add rate limiting?"* or *"who broke the auth flow?"* and ended up squinting at `git log --grep`? `git-semantic-search` builds a **TF-IDF inverted index** over every commit message and changed file in your repo, then ranks results by **cosine similarity** — the same retrieval model that powers search engines.

```
$ git-semantic-search "when did we add rate limiting"

  a3f9c1d2  2024-03-15  alice                 add rate limiting to auth endpoint  (0.821)
             📁 rate_limit.py, auth.py
  b7e20041  2024-02-28  bob                   refactor middleware pipeline         (0.312)
             📁 middleware.py
```

---

## Features

- 🔍 **Natural language queries** — no exact keyword matching required
- ⚡ **Zero dependencies** — uses only Python stdlib (`subprocess`, `math`, `re`, `collections`)
- 📁 **File-aware** — indexes changed file names alongside commit messages
- 🖥️ **Interactive REPL** — live search mode for exploring history
- 🎨 **Colour output** — readable terminal formatting

---

## Install

```bash
# No install needed — just clone and run
git clone https://github.com/sushii15/git-semantic-search.git
cd git-semantic-search

# Or copy the single file into your PATH
cp git_semantic_search.py ~/bin/git-semantic-search
chmod +x ~/bin/git-semantic-search
```

**Requirements:** Python 3.8+ and `git` in `$PATH`.

---

## Usage

```bash
# Search a repository
python git_semantic_search.py "add authentication"

# Search a specific repo path
python git_semantic_search.py --repo /path/to/repo "payment bug"

# Show top 5 results
python git_semantic_search.py --top 5 "database migration"

# Interactive mode (REPL)
python git_semantic_search.py --interactive

# Pipe-friendly (no file list)
python git_semantic_search.py --no-files "deploy config"
```

### Example Output

```
📚 Indexing git history…
✅ 1,423 commits indexed · 8,201 unique terms

  f3a9b210  2024-04-01  carol                 add JWT authentication middleware    (0.874)
             📁 auth/middleware.py, auth/jwt.py +1
  a1bc3d88  2024-03-18  alice                 fix token expiry bug in auth layer   (0.612)
             📁 auth/token.py
  9e7d1230  2024-02-10  dave                  initial user auth scaffold           (0.501)
             📁 auth/__init__.py, auth/models.py
```

---

## How it works

1. **Indexing** — runs `git log` and `git diff-tree` to collect every commit's message, author, date and changed file names.
2. **TF-IDF** — for each token, computes Term Frequency × Inverse Document Frequency weight across the entire commit corpus.
3. **Query time** — tokenises your query, builds its own TF-IDF vector, then scores every commit by cosine similarity.
4. **Ranking** — returns the top-k commits sorted by descending similarity score.

---

## Contributing

Pull requests welcome! Please:
1. Fork the repo and create a feature branch.
2. Add or update tests in `test_git_semantic_search.py`.
3. Run `python test_git_semantic_search.py` — all tests must pass.
4. Open a PR with a clear description.

---

## License

MIT © 2024 sushii15

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
