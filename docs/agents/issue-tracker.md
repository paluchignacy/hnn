# Issue tracker: GitHub

Issues and specs for this repo live as GitHub issues. Use the [`gh`](https://cli.github.com/) CLI for all operations.

## Conventions

- **Create an issue**: `gh issue create --title "..." --body "..."`. Use a heredoc for multi-line bodies. Pass `--body-file -` to read from stdin/editor.
- **Read an issue**: `gh issue view <number> --comments`. Use `--json <fields>` for machine-readable output.
- **List issues**: `gh issue list --json number,title,labels,...` with appropriate `--label` filters.
- **Comment on an issue**: `gh issue comment <number> --body "..."`.
- **Apply / remove labels**: `gh issue edit <number> --add-label "..."` / `--remove-label "..."`. Multiple labels can be comma-separated or by repeating the flag.
- **Close**: `gh issue close <number> --comment "..."` — unlike GitLab, `gh issue close` accepts a closing comment directly.
- **Pull requests**: Use `gh pr create`, `gh pr view`, `gh pr comment`, `gh pr diff`, etc.

Infer the repo from `git remote -v` — `gh` does this automatically when run inside a clone.

## Pull requests as a triage surface

**PRs as a request surface: no.** _(Set to `yes` if this repo treats external pull requests as feature requests; `/triage` reads this flag.)_

When set to `yes`, PRs run through the same labels and states as issues, using the `gh pr` equivalents:

- **Read a PR**: `gh pr view <number> --comments` and `gh pr diff <number>` for the diff.
- **List external PRs for triage**: `gh pr list --json number,author,...`, then keep only PRs whose author is not a project member/owner (a contributor's PR, not a maintainer's in-flight work).
- **Comment / label / close**: `gh pr comment`, `gh pr edit --add-label`/`--remove-label`, `gh pr close`.

GitHub shares one number sequence across issues and PRs per repo, so `#42` is always unambiguous — it's never simultaneously an issue and a PR.

## When a skill says "publish to the issue tracker"

Create a GitHub issue.

## When a skill says "fetch the relevant ticket"

Run `gh issue view <number> --comments`.

## Wayfinding operations

Used by `/wayfinder`. The **map** is a single issue with **child** issues as tickets.

- **Map**: a single issue labelled `wayfinder:map`, holding the Notes / Decisions-so-far / Fog body. `gh issue create --label wayfinder:map`.
- **Child ticket**: an issue carrying `Part of #<map>` at the top of its body and labels `wayfinder:<type>` (`research`/`prototype`/`grilling`/`task`). Once claimed, the ticket is assigned to the driving dev.
- **Blocking**: GitHub has no native blocking link for plain issues, so use a `Blocked by: #<n>, #<n>` line at the top of the body as the canonical representation. A ticket is unblocked when every blocker is closed.
- **Frontier query**: `gh issue list --json number,body,assignees` scoped to the map's children, drop any with an open blocker — an open issue referenced in the `Blocked by` line — or an assignee; first in map order wins.
- **Claim**: `gh issue edit <n> --add-assignee @me` — the session's first write.
- **Resolve**: `gh issue comment <n> --body "<answer>"`, then `gh issue close <n>`, then append a context pointer (gist + link) to the map's Decisions-so-far.
