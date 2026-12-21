# ADR 2. Issue and Pull Request Labels
## Context
- Currently the repository has labels shared by issues and PRs.
- Some of the labels have no description and some others have outdated descriptions.


## Options
Status: `Keep` (unchanged), `Update` (new description), `Rename` (new name, and new description if given), `Remove`, `New`.
Colour: one colour per label, chosen by meaning (e.g. red for a problem, green for a fix or "go"); labels that never appear together may share a colour family.

| Label | Status | Colour | Current description | New description |
| ----- | ------ | ----- | ------------------- | --------------- |
| `bug` | Update | red (`d73a4a`) | Indicates an unexpected problem or unintended behavior | Issue: something does not work as documented or expected |
| `bugfix` -> `fix` | Rename | green (`0e8a16`) | Fix for an indentified bug. | PR: fixes a reported bug (link the issue) |
| `enhancement` | Update | cyan (`a2eeef`) | Editing an existing module, improving something | Improves an existing function or module (behaviour, API, usability) |
| `feature request` | New | light blue (`bfd4f2`) |  | Issue: request for a new feature or an improvement (Feature request / Enhancement template) |
| `new functionality` | Update | blue (`1d76db`) | New modules, functions | Adds a new scientific method (new function or module) |
| `optimization` | Update | lavender (`d4c5f9`) |  | Improves speed or memory use without changing results |
| `documentation` | Keep | dark blue (`0075ca`) | Indicates a need for improvements or additions to documentation | |
| `maintenance` | Update | pale grey-blue (`c5def5`) |  | Refactoring, code style or cleanup without functional change |
| `question` | Update | pink (`d876e3`) |  | Usage question; consider the Elephant Support room on Matrix |
| `breaking-changes` | Update | dark red (`b60205`) |  | Changes public API or results; must be mentioned in the release notes |
| `build` | Update | dark teal (`006b75`) | Travis, libraries, package versioning | Packaging, dependencies and versioning |
| `CI` | New | purple (`5319e7`) |  | Continuous integration: GitHub Actions workflows and CI configuration |
| `Neo related` | Update | peach (`fad8c7`) |  | Concerns Neo data structures or compatibility with Neo |
| `provenance` -> `provenance related` | Rename | olive (`e4e669`) |  | Concerns provenance tracking of analyses |
| `needs-triage` | New | light grey (`ededed`) |  | Issue: not yet looked at by a maintainer |
| `needs-discussion` | New | orange (`f9a03f`) |  | Issue: idea or scope not agreed yet |
| `ready-for-PR` | New | bright green (`2cbe4e`) |  | Issue: agreed by a maintainer, a PR may be opened |
| `in-progress` | New | yellow (`fbca04`) |  | Issue: assigned to a contributor who is working on it |
| `help wanted` | Keep | teal (`008672`) | Indicates that a maintainer wants help on an issue or pull request | |
| `duplicate` | Keep | grey (`cfd3d7`) | Indicates similar issues, pull requests, or discussions | |
| `wontfix` | Keep | white (`ffffff`) | Indicates that work won't continue on an issue, pull request, or discussion | |
| `build html` | Remove | | This will trigger the upload of the docs html files as artifact in github actions | |

## Decision
Accepted: the label table above.
- Each label has its own colour (Colour column), chosen by meaning rather than by group.
- The labels are changed on GitHub once the contributor guide pull request is accepted.

## Discussion
- [x] Also add `minor` / `major` labels for authorship scoping?
	- Linked to the authorship criteria in ADR 3.
	- Decision: no; ADR 3 keeps the authors-list criteria open-ended, so no labels are needed for it.
- [x] One colour per group of labels, or one colour per label?
	- Decision: one colour per label, by meaning: related labels such as `bug` (problem, red) and `fix` (solution, green), or `ready-for-PR` (go) and `in-progress` (working), should look different.
- [x] Any other suggestions
	- Decision: rename `bugfix` to `fix`, add a `CI` label (and take CI out of `build`), rename `provenance` to `provenance related`, give related labels one colour (see the table).
