# chromadose: rules for agents

Adjoint's maintainers keep shared agent rules in [Adjoint-uk/adjoint-ops `AGENTS.md`](https://github.com/Adjoint-uk/adjoint-ops/blob/main/AGENTS.md) (private) and report status in its `STATUS.md`. If you can't read it, this file and the README are enough. This file wins for work in this repo.

## Working here

- Python package in `chromadose/` (uv), web app in `web/`. Read `README.md` first, then `DESIGN.md`.
- Before pushing, run what CI runs:
  - `cd chromadose && uv sync --extra dev --extra dicom`
  - `uv run ruff check src/`
  - `uv run mypy src/chromadose/`
  - `uv run pytest -v`
- Add a `chromadose/CHANGELOG.md` entry. Dose numbers are medical physics: cite the source for any constant or method.
- Branch per task, one PR per issue, `Closes #N` in the body. Commits: short, imperative, no `Co-Authored-By` trailers.
- PRs auto-merge once CI passes unless they touch a path in `.github/CODEOWNERS` (workflows, agent rules, legal text and the like): those wait for the maintainer.
- No secrets, and nothing from any employer or client.
