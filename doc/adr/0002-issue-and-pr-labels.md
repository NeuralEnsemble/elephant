# ADR 2. Issue and Pull Request Labels
## Context
- Currently the repository has labels shared by issues and PRs.
- Some of the labels have no description and some others have outdated descriptions.


## Options
Status: `Keep` (unchanged), `Update` (new description), `Rename` (new name, and new description if given), `Remove`, `New`.
Group: labels in the same group share one colour.

| Label | Status | Group | Current description | New description |
| ----- | ------ | ----- | ------------------- | --------------- |
| `bug` | Update | Type | Indicates an unexpected problem or unintended behavior | Issue: something does not work as documented or expected |
| `bugfix` -> `fix` | Rename | Type | Fix for an indentified bug. | PR: fixes a reported bug (link the issue) |
| `enhancement` | Update | Type | Editing an existing module, improving something | Improves an existing function or module (behaviour, API, usability) |
| `feature request` | New | Type |  | Issue: request for a new feature or an improvement (Feature request / Enhancement template) |
| `new functionality` | Update | Type | New modules, functions | Adds a new scientific method (new function or module) |
| `optimization` | Update | Type |  | Improves speed or memory use without changing results |
| `documentation` | Keep | Type | Indicates a need for improvements or additions to documentation | |
| `maintenance` | Update | Type |  | Refactoring, code style or cleanup without functional change |
| `question` | Update | Type |  | Usage question; consider the Elephant Support room on Matrix |
| `breaking-changes` | Update | Impact |  | Changes public API or results; must be mentioned in the release notes |
| `build` | Update | Infrastructure | Travis, libraries, package versioning | Packaging, dependencies and versioning |
| `CI` | New | Infrastructure |  | Continuous integration: GitHub Actions workflows and CI configuration |
| `Neo related` | Update | Topic |  | Concerns Neo data structures or compatibility with Neo |
| `provenance` -> `provenance related` | Rename | Topic |  | Concerns provenance tracking of analyses |
| `needs-triage` | New | Status |  | Issue: not yet looked at by a maintainer |
| `needs-discussion` | New | Status |  | Issue: idea or scope not agreed yet |
| `ready-for-PR` | New | Status |  | Issue: agreed by a maintainer, a PR may be opened |
| `in-progress` | New | Status |  | Issue: assigned to a contributor who is working on it |
| `help wanted` | Keep | Status | Indicates that a maintainer wants help on an issue or pull request | |
| `duplicate` | Keep | Resolution | Indicates similar issues, pull requests, or discussions | |
| `wontfix` | Keep | Resolution | Indicates that work won't continue on an issue, pull request, or discussion | |
| `build html` | Remove | | This will trigger the upload of the docs html files as artifact in github actions | |

## Decision
Accepted: the label table above.
- Labels in the same group share one colour; the colours are picked when the labels are changed.
- The labels are changed on GitHub once the contributor guide pull request is accepted.

## Discussion
- [x] Also add `minor` / `major` labels for authorship scoping?
	- Linked to the authorship criteria in ADR 3.
	- Decision: no; ADR 3 keeps the authors-list criteria open-ended, so no labels are needed for it.
- [x] Any other suggestions
	- Decision: rename `bugfix` to `fix`, add a `CI` label (and take CI out of `build`), rename `provenance` to `provenance related`, give related labels one colour (see the table).
