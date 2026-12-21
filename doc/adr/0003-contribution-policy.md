# ADR 3. Contribution Policy

## Context
- More and more AI-generated issues and PRs reach Elephant, many of them low-effort.
- Each one still costs maintainer time to read and review.
- The previous contributor guide (`doc/contribute.rst`) had:
	- no policy on AI-assisted contributions,
	- no requirement to open or discuss an issue before a PR,
	- no statement of what a PR must contain to be reviewed,
	- no statement of what happens to PRs that do not meet the bar,
	- automatic authorship for any PR (contributors were asked to add themselves to `doc/authors.rst`).
- Goal: raise the bar without discouraging genuine (incl. first-time) contributors; make expectations explicit and automate checks (templates, CI) where possible.
- Some cherry picked examples on how other projects handle it:
	- [numpy](https://numpy.org/contribute/): cap on open PRs for non-maintainers.
	- [scipy](https://scipy.github.io/devdocs/dev/conduct/ai_policy.html): a human must be in the loop.
	- [pandas](https://pandas.pydata.org/docs/dev/development/contributing.html): disclose tool/model and what it was used for; must not use AI to speak for you; self-review skill for contributors.
	- [mne](https://github.com/mne-tools/mne-python/blob/main/CONTRIBUTING.md): maintainers may close fully auto-generated PRs.
	- [matplotlib](https://matplotlib.org/devdocs/devel/contribute.html#use-of-generative-ai): engage deeply with one or two projects instead of many.
	- [linux kernel](https://github.com/torvalds/linux): separate instructions for coding agents.
	- [numpy changelog.py](https://github.com/numpy/numpy/blob/main/tools/changelog.py): tiered recognition, contributor lists generated from git log.

## Accepted

### AI-assisted contributions
- Human in the loop: the contributor understands and can explain every line they submit.
- Disclosure: the PR body names the tool/model and what it was used for.
- No AI-written replies in issue or PR discussions.
- Maintainers may close fully automated PRs without detailed review.
- Engage deeply with one project rather than many; PRs should be meaningful contributions.
- Self-review checklist in the guide that contributors go through before opening a PR.

### Communication
- Flow: Matrix chat (optional) -> issue -> PR.
- Matrix rooms: Elephant Support (usage questions), Elephant Feature Requests (in-depth discussion before an issue).
- The mailing list is kept.

### Before opening a PR
- Open or link an issue first and wait for maintainer agreement, marked by the `ready-for-PR` label.
- Trivial changes are exempt, defined with examples: typos, broken links, small docstring fixes.
- The guide also lists counter-examples that are not trivial even if small: algorithm optimizations, new functions/algorithms/modules, extensions to functionality, new tutorials, extensions to the unit tests.
- At most 2 open PRs per non-maintainer contributor.
- Working on someone else's issue: comment on a `ready-for-PR` issue, a maintainer assigns it and sets `in-progress`, then open the PR. Not needed for the issue's author (once agreed), maintainers, or trivial changes.
- Claims are assigned by hand by a maintainer; no `/take` bot at the current volume (pandas and scikit-learn use one).

### PR requirements
- PR template with required fields: linked issue, what/why, how it was tested, AI disclosure.
- Checkboxes: issue approved by a maintainer (or trivial), self-review checklist done (links to the checklist in the guide), test suite run locally and/or CI monitored once triggered by the PR, contributor can explain all changes.
- Statement of originality (checkbox): "I have the right to submit this work under BSD-3-Clause."
- Fast CI must pass before a review is requested (not for first-time contributors, whose CI needs maintainer approval).
- One topic per PR, "as large as necessary, as small as possible".

### After opening a PR
- PRs not meeting the requirements may be closed without review; they can be reopened once they do.
- Stale PRs: closed after 8 weeks without a response to a maintainer's question or change request.

### Recognition
- Two tiers instead of three.
- All contributors: credited in the release notes, list generated from git log (incl. `Co-authored-by:`), first-timers marked.
- `doc/authors.rst`: "Maintainers may invite you to add yourself to the authors list."; nobody adds themselves unprompted.
- Contributors can opt out of being listed in the release notes.
- At the maintainers' discretion, bug reporters and PR testers may be added to the release notes.
- The guide states open-ended example criteria for the authors list, it does not address authorship vs copyright.

### Other welcome contributions
- Listed in the guide: bug reports, documentation, tutorials, testing PRs.

### Repository files
- `CONTRIBUTING.md` at the repo root (better visibility on GitHub); it only points to the guide on Read the Docs and states the "issue first" rule.
- `doc/contribute.rst` remains the single source of the contributor guide.
- `AGENTS.md` at the repo root: short instructions for AI coding agents that summarise the guide, modelled on [mne-python's](https://github.com/mne-tools/mne-python/blob/main/AGENTS.md); start simple and add rules as needed. The guide's AI section points to it.

### Maintainer workflow (outside this repository)
- Low-effort PRs are closed with copy-pastable saved replies, not automated replies.
- The replies are kept in the elephant maintainers repo, which maintainers clean up separately; not part of this change.

## Rejected
- `ai-fixable` label: would attract more bots.
- Release-notes entry written by the contributor.
- Reviews of PRs as a contribution, including counting them towards authorship.
- Zenodo creators / citation authors process: out of scope.
- Generating `CONTRIBUTING.md` from `doc/contribute.rst` (e.g. with pandoc): the full guide is too long for GitHub's Contributing tab.

## Discussion
- [x] Should `doc/contribute.rst` state the criteria for when maintainers invite you to the authors list, or leave it open-ended?
    - welcoming intro ("We welcome contributors who put substantial time and effort into Elephant.");
    - example criteria (new function/class/module, substantial extension or improvement, sustained contributions, substantial scientific input);
    - a paragraph separating authorship from copyright (the BSD-3-Clause notice names all "Elephant authors and contributors").
	- To check: is separating authorship from copyright legally sound? Under BSD any small contribution could otherwise warrant authorship.
	- Decision: keep the welcoming intro and the example criteria. The paragraph separating authorship from copyright is removed and left unaddressed for now (see Accepted, "Recognition").
- [x] Should the guide state what we review and roughly how long a review may take?
	- Decision: no; reviews may sometimes become very complex, so the guide gives neither a review scope nor a timeline.
- [x] Agent instructions in the repo: should we have an `AGENTS.md` and/or a `CLAUDE.md`?
	- Decision: a simple `AGENTS.md` for now, extended gradually; no `CLAUDE.md` (see Accepted, "Repository files").
- [x] Location of `CONTRIBUTING.md`: `.github/` or repo root?
	- Decision: repo root, as a short pointer to the guide on Read the Docs (see Accepted, "Repository files").
- [x] What should the saved replies / standard closing messages for low-effort PRs say?
	- Decision: copy-pastable replies in the elephant maintainers repo, handled separately by the maintainers (see Accepted, "Maintainer workflow").
- [x] Should the `doc/contribute.rst` list counter-examples of what is not trivial, even if the change is small?
	- Decision: yes (see Accepted, "Before opening a PR").
- [x] Should the opt-out sentence (`doc/contribute.rst`, "Release notes: all contributors") also cover the authors list?
	- Decision: no; the opt-out covers the release notes only. The authors list is by invitation, so it needs no opt-out checkbox.
- [x] Wording of the intro above the list in `doc/authors.rst`?
	- Decision: keep the current wording.
- [x] Any other suggestions
	- Statement of originality. Decision: a PR template checkbox plus a rule in the guide (see Accepted, "PR requirements").
