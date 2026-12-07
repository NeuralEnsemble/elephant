# Instructions for AI coding agents

These rules apply to any AI agent (Claude Code, Codex, Copilot, Cursor, ...)
working on Elephant. The contributor guide is the source of truth:
https://elephant.readthedocs.io/en/latest/contribute.html (`doc/contribute.rst`).
Read it before you start. This file only summarises it.

The human you work for is the contributor. They must understand and be able to
explain every line you produce. Tell them when you are unsure about something.

## Before writing code
- Only work towards a pull request for an issue that a maintainer has approved.
  The exception is trivial changes (typos, broken links, small docstring
  fixes). If no approved issue exists, stop and tell the human to open one
  first.
- Keep the change to the scope of that issue: one topic per pull request.
- Keep the change small. Reuse existing code in Elephant before writing new
  helpers, and do not add options or "robustness" the issue does not need.

## Conventions
- Docstrings follow the NumPy docstring standard (numpydoc).
- Tests live in `elephant/test/`. Tests that are not self-explanatory get a
  structured docstring as described in "Describing tests" in the guide
  (`doc/adr/0001-test-documentation-style.md`).
- Follow `doc/style_guide.rst`. Do not reformat or refactor code that the
  issue does not concern (formatting is checked separately with ruff).
- Code adapted from elsewhere must be under a BSD-compatible license; name the
  source and its license in a comment above it.

## Checks before handing back to the human
```sh
pip install -r requirements/requirements-tests.txt
pip install -e .
pytest elephant/test/test_<module>.py   # the module you changed
pytest .                                # full suite
```
- New functionality and bug fixes need tests. Never delete, skip, or weaken
  existing tests to make them pass.
- If you changed documentation, build it (`cd doc && make html`, see
  "Building documentation" in the guide) and check for new warnings.
- Go through the self-review checklist in the guide.
- Report failures to the human instead of working around them.

## Ask the human first before
- adding or changing a dependency;
- editing CI configuration (`.github/workflows/`);
- adding, renaming, or removing public API.

## Commits, pull requests and discussions
- Do not add `Co-authored-by:` trailers for AI tools. Contributor credit is
  generated from these trailers; the human is the author.
- Fill in every section of `.github/PULL_REQUEST_TEMPLATE.md`, including the
  AI disclosure: name the tool/model and what it was used for.
- Do not open the pull request, post comments, write reviews, or reply in
  issues or pull requests for the human. They write and send those.
- Contributors may have at most two open pull requests.
- Do not add anyone to `doc/authors.rst`. Maintainers invite authors.
- Do not write release-notes entries.
