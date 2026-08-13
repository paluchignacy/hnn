# Branch: add-unit-tests

Branched from `github-migration-docs` tip (13 commits ahead of local
`main`), since this task (test suite + CI) is unrelated to that branch's
GitHub-migration-docs topic.

- **New `tests/`**: `test_physics.py` (23 tests total across both files) —
  `get_vector_potential`, `hamiltonian_dynamics`, `integrate_leapfrog`,
  `compute_true_hamiltonian`/`decompose_true_hamiltonian`, momentum
  round-trip conversions, `lorentz_force`, `cyclotron_frequency`,
  `drift_velocity`. `test_model.py` — `HamiltonianNN` forward-pass
  structure, the `q_charge=0` reduction, and the `dH/dp_can = p_mech/m`
  gradient invariant the training loop depends on. Unit-only scope: no
  test exercises the full `ml_main`/Optuna loop.
- **`pyproject.toml`**: added `[tool.mypy]` (`mypy_path = "scripts"`,
  `explicit_package_bases = true`) so `mypy .` resolves `tests/`' flat
  imports the same way `pytest`'s existing `pythonpath = ["scripts"]` does.
- **`requirements-dev.txt`**: added `mypy==2.3.0`, `scipy-stubs==1.18.0.1`
  (mypy wasn't pinned anywhere before; scipy-stubs needed for the new
  `scipy.integrate.solve_ivp` reference-comparison tests).
- **New `.github/workflows/test.yml`**: `ruff check`, `ruff format
  --check`, `mypy .` (non-blocking, see below), `pytest` — Python 3.11 to
  match `Dockerfile`. Installs CPU-only torch explicitly (default PyPI
  wheel pulls full CUDA deps).
- **Fixed real bug**: `HNN.ml_main` hardcoded
  `SummaryWriter(log_dir="/home/jovyan/logs/tb-ele01")`, ignoring the
  `HNN_TB_LOG_DIR` env var that `k8s/templates/configmap.yaml` sets and
  CLAUDE.md already documented as the override. Now builds
  `runs/<run_tag>/` (or `$HNN_TB_LOG_DIR/<run_tag>/`) from
  timestamp+E/B+hidden_dim, matching the pre-existing doc.
- **Documented, not fixed** (flagged in CLAUDE.md "Known open items" +
  `physics.py` docstring): `integrate_leapfrog` is not symplectic for
  velocity-dependent forces — any nonzero B causes kinetic energy to grow
  unboundedly over long runs/coarse timesteps (confirmed against a
  high-precision RK45 reference; ratio ~7e12 after 200 cyclotron periods
  at moderate step size). Not hit by `objective_function`'s E-sweep
  (always B=0); does affect `live_training_dashboard.py --B` runs at
  longer `--t-end`/coarser `--timestep` than the documented defaults.
  Pinned as a regression test
  (`test_integrate_leapfrog_kinetic_energy_diverges_for_long_b_field_runs`)
  so a future fix is a deliberate, visible test change.
- **Documented, not fixed**: `mypy .` has ~22 pre-existing errors, all
  predating this branch, `tests/` itself is clean. CI's mypy step is
  `continue-on-error: true` until cleared. One of the 22 is a real bug:
  `live_training_dashboard.py:88` assigns `train_loss = train(...)`, but
  `train()` (`HNN.py`) is annotated `-> None` and never returns a value —
  the live dashboard's train-loss curve has always been `None`/broken.
  Rest is missing stubs (matplotlib/optuna) and minor
  `Sequence[float]`/`ndarray` type-narrowing issues in `HNN.py`.
- No GitHub issue filed for either open item — `gh` CLI isn't installed in
  the environment that did this work (2026-08-12), even though a `github`
  remote is configured.

## Not done

- No test touches `ml_main`/`objective_function`/the Optuna loop directly.
- `integrate_leapfrog` B-field instability itself — not fixed (e.g. no
  Boris pusher), only characterized and pinned by a test.
- `live_training_dashboard.py`'s `train()`-returns-`None` bug — not fixed.
- The other ~20 pre-existing mypy errors (stubs, type-narrowing) — not
  fixed; CI stays non-blocking on mypy until they are.
