# ci-pipeline branch

- Added `pyproject.toml`: ruff config (line-length 100, `select = [E, F, W, I]`,
  excludes `gateway_wrapper.py`/`config.py`/`notebooks`) plus a matching
  `[tool.pylint]` section and `[tool.pytest.ini_options]`.
- Added `requirements-dev.txt`: `ruff`, `pylint`, `pytest`, `pytest-cov`.
- Reformatted all of `scripts/` with `ruff format` (whitespace/wrapping only,
  no behavior changes); `scripts/imports.py` trimmed of now-unused imports.
- `CLAUDE.md` gained a "Code Quality & Linting" section: only
  `ruff check . --fix`, `ruff format .`, `mypy .` — no flake8/black/pylint/isort.
- No actual CI pipeline (e.g. `.gitlab-ci.yml`) added yet — branch name is
  aspirational so far; tooling config is the groundwork.
