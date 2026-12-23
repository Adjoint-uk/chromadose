# chromadose: rules for agents

Adjoint's maintainers keep shared agent rules in [Adjoint-uk/adjoint-ops `AGENTS.md`](https://github.com/Adjoint-uk/adjoint-ops/blob/main/AGENTS.md) (private) and report status in its `STATUS.md`. If you can't read it, this file and `chromadose/README.md` are enough. This file wins for work in this repo.

## Working here

- Python package in `chromadose/` (uv), web app in `web/`. Read `chromadose/README.md` first, then `DESIGN.md`.
- Before pushing, run what CI runs:
  - `cd chromadose && uv sync --extra dev --extra dicom`
  - `uv run ruff check src/`
  - `uv run mypy src/chromadose/`
  - `uv run pytest -v`
  - For changes to the package or the web app, also `cd web/backend && uv sync --extra dev`, then `uv run ruff check app tests`, `node --check ../frontend/app.js` and `uv run pytest -v`
- Add a `chromadose/CHANGELOG.md` entry. Dose numbers are medical physics: cite the source for any constant or method.
- Branch per task, one PR per issue, `Closes #N` in the body. Commits: short, imperative.
- PRs auto-merge once CI passes. These wait for the maintainer: PRs that touch a path in `.github/CODEOWNERS` (workflows, agent rules, legal text and the like) or outside `ALLOWED_PATHS` in `.github/workflows/auto-merge-low-risk.yml` (such as `pyproject.toml`), drafts, and PRs labelled `hold`.
- Large or risky change (dose results, file formats, public API, anything hard to undo): open the PR as a draft, add the `hold` label, then mark it ready. Only the maintainer removes `hold`.
- Merged `claude/*` and `codex/*` branches are deleted hourly by a workflow; don't delete them by hand.
- No secrets, and nothing from any employer or client.
