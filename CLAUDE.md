# HNN — Hamiltonian Neural Network for charged particle dynamics

Physics-informed ML: learns H(q, p_can) for a charged particle in uniform E/B
fields, then derives dq/dt, dp_can/dt from it via autograd. See README.md for
the physics derivation; this file is a code map for working in the repo.

## Layout

```
scripts/
  imports.py    shared imports, star-imported by HNN.py
  physics.py    ODE right-hand side, integrators, Hamiltonian helpers
  model.py      HamiltonianNN
  database.py   SQLite persistence (runs_minimal table)
  HNN.py        training/eval pipeline, Optuna objective
  run_study.py  entrypoint: sequential local Optuna study
  live_training_dashboard.py   entrypoint: live matplotlib training dashboard
  gateway_wrapper.py   LEGACY — Dask Gateway cluster wrapper, unused
  config.py     LEGACY — MLflow tracking config, unused
notebooks/
  submit_example.ipynb   STALE — built for the old Dask+MLflow pipeline,
                          calls objective_function_for_dask_worker which no
                          longer exists. Needs rewriting before use.
  graphics.ipynb         standalone physics visualization, unrelated to training
k8s/            declarative manifests (see "Deployment" below); k8s/README.md
                has the full install/cleanup walkthrough
Dockerfile, requirements.txt, .dockerignore   image build for k8s/
```

Runtime deps (`requirements.txt`): `torch`, `numpy`, `scipy`, `matplotlib`,
`optuna`, `tensorboard`. **Not** `mlflow`, **not** `dask` — both were
removed from the active pipeline (see `docs/notes/refactoring.md`). Local/
JupyterHub-style env assumed outside of `k8s/` (`/home/jovyan` paths show up
as legacy defaults in `database.py`).

## Core functions (scripts/physics.py)

- `hamiltonian_dynamics(t, Y, q_val, m_val, E_vec, B_vec) -> dY/dt` — ODE
  right-hand side for the true system. `Y = [q(3), p_can(3)]`.
- `integrate_leapfrog(dynamics_fn, t_eval, y0) -> trajectory[T, dim]` —
  symplectic Störmer-Verlet (kick-drift-kick) integrator, fixed step from
  `t_eval`. Used for **both** ground-truth generation and reconstructing
  HNN-predicted trajectories. Replaced `scipy.integrate.solve_ivp(RK45)`.
  Genuinely symplectic (energy-bounded) only for velocity-independent
  forces (B=0, what `objective_function`'s E-sweep uses) — see "Known open
  items" for the B-field instability.
- `compute_true_hamiltonian`, `decompose_true_hamiltonian` — analytic H from
  (q, p_can); used as training/eval targets.
- `compute_canonical_momentum` / `compute_mechanical_momentum` /
  `compute_velocity_from_canonical` — v ↔ p_can conversions via A(q).

## Model (scripts/model.py)

`HamiltonianNN` is **structured/physics-informed**, not a black-box MLP:
- `vector_potential_net`: q(3) → A(3)
- `scalar_potential_net`: q(3) → φ(1)
- `forward()` assembles `H = (p_can − q_charge·A(q))² / (2m) + q_charge·φ(q)`
  analytically — mirrors `physics.compute_true_hamiltonian` exactly.

Constructor: `HamiltonianNN(hidden_dim, q_charge, m_mass)`. `q_charge`/`m_mass`
come from `load_trajectory_data()` and must be passed through at construction.

## Training pipeline (scripts/HNN.py)

- `load_trajectory_data(t_end, timestep, E_field, B_field)` — generates
  ground truth via `integrate_leapfrog`, builds train/test `TensorDataset`s
  of `(qp_can, [dq/dt, dp_can/dt], H_true)`. `q_charge=1.0`, `m_mass=1.0` are
  hardcoded here.
- `train(...) -> avg_total_loss: float`, `test(...) -> avg_total_loss: float`
  — both log to a `SummaryWriter` (TensorBoard) and return the scalar, so
  callers can plot/collect it without re-deriving.
- `hnn_dynamics(t, y, model, device)` — ODE RHS using the model's autograd
  gradients instead of the true physics; feeds `reconstruct_trajectory_with_leapfrog`.
- `ml_main(..., output_dir="artifacts") -> (result_dict, model)` — one full
  train+eval run for a given hyperparam/E/B config. Writes TensorBoard events
  to `runs/<run_tag>/` (`run_tag` includes timestamp + E/B + hidden_dim, so
  concurrent/sequential runs don't overwrite each other's curves) and plots
  to `output_dir`. Override the TensorBoard root with `HNN_TB_LOG_DIR`.
- `objective_function(trial) -> float` — Optuna objective. Loops
  `E_values = [0.5, 1, 2, 3]` (E_x sweep, B fixed at 0), calls `ml_main`
  sequentially once per value, writes each result row to SQLite via
  `insert_run_minimal`. No Dask/MLflow involved — plain function, safe to
  call from a local sequential `study.optimize(...)`.

## Persistence (scripts/database.py)

SQLite only (`runs_minimal` table: hyperparams + physics metrics). Env vars:
`HNN_DB_PATH` (default is a stale-looking legacy path, override it),
`HNN_DB_DISABLE=1` to skip writes entirely. No client-server DB — a single
sequential process writing is the assumed usage pattern; don't assume
multi-writer safety.

## Running things

- `python scripts/run_study.py --n-trials 20` — sequential local Optuna
  study, no cluster. Pair with `tensorboard --logdir runs` in another
  terminal to watch every trial's curves live, overlaid, as they complete.
- `python scripts/live_training_dashboard.py --E 1 0 0 --B 0 0 1` — single
  standalone training run with a live matplotlib window (loss curves +
  H_pred vs H_true), no TensorBoard/Optuna/DB needed.

## Code Quality & Linting

Do NOT run flake8, black, pylint, or isort. Use ONLY these exact commands:

1. **Linting & Auto-fix:** `ruff check . --fix`
2. **Formatting:** `ruff format .`
3. **Type Checking:** `mypy .`

Rule: Run these three checks before marking any task as completed.

## Testing

`tests/` — pytest unit tests for `scripts/physics.py` and `scripts/model.py`
(pure/deterministic: dynamics RHS, the leapfrog integrator, momentum
conversions, and `HamiltonianNN`'s structural/gradient invariants). No
tests exercise the full `ml_main`/Optuna training loop — that pipeline
needs a real (if brief) training run to test meaningfully, which is slow
and was left out of scope; `tests/test_physics.py` and `tests/test_model.py`
cover the pieces it's built from.

Setup: `pip install -r requirements.txt -r requirements-dev.txt` (torch
CPU wheels are enough — install from `https://download.pytorch.org/whl/cpu`
if the default index pulls CUDA extras and blows disk quota). Run with
`pytest` (config lives in `pyproject.toml`: `pythonpath = ["scripts"]` so
`import physics` / `import model` resolve directly, matching how the
scripts import each other).

`.github/workflows/test.yml` runs `ruff check`, `ruff format --check`,
`mypy .`, and `pytest` on every push/PR.

`tests/test_physics.py`'s `integrate_leapfrog` tests double as the
regression coverage for the B-field instability in "Known open items"
below — read those tests first if that limitation ever gets fixed.

## Deployment (k8s/)

Helm chart (`k8s/` is the chart root — `Chart.yaml` + `values.yaml` +
`templates/`), installed with `helm upgrade --install hnn k8s/ -n hnn`:
- `pvc.yaml` — `hnn-data`, `ReadWriteOnce`, shared by both workloads below.
  Resolved the Postgres-vs-SQLite open decision in favor of **SQLite on this
  PVC** — zero changes to `database.py`, matches the existing
  single-sequential-writer assumption.
- `configmap.yaml` — `HNN_DB_PATH=/data/hnn_results.sqlite`,
  `HNN_TB_LOG_DIR=/data/runs`, `HNN_N_TRIALS`, `HNN_STUDY_NAME`, all sourced
  from `values.config.*`. The latter two are read by `run_study.py`'s
  `--n-trials`/`--study-name` argparse defaults (`scripts/run_study.py`),
  so trial count/study name are edited via `values.yaml` (or `helm upgrade
  --set`), not baked into the Job command or the image.
- `job-training.yaml` — runs `run_study.py` once (`restartPolicy: Never`,
  `backoffLimit: 0`). `workingDir: /data` so `runs/`/`artifacts/` (both
  relative-to-cwd in `HNN.py`) land on the PVC with no code changes.
- `deployment-tensorboard.yaml` + `service-tensorboard.yaml` — long-running
  `tensorboard --logdir /data/runs`, `ClusterIP` Service; view via
  `kubectl port-forward -n hnn svc/hnn-tensorboard 6006:6006`.

Both workloads reference `imagePullSecrets: {{ .Values.image.pullSecretName }}`
since `ghcr.io/paluchignacy/hnn` is a private GHCR package — that Secret
must be created manually in the `hnn` namespace before `helm upgrade
--install` (command in `k8s/README.md` → "Install steps"); it's not
templated by the chart since it holds credentials.

Known limitation: PVC is `ReadWriteOnce`, so the Job and the TensorBoard
Deployment can only both mount it if the scheduler colocates them on the
same node (default behavior on single-node/dev clusters). Multi-node
clusters need either a `storageClassName` supporting `ReadWriteMany` or a
`nodeSelector`/`nodeAffinity` pin.

`.github/workflows/build.yml` builds and pushes the image to GHCR on every
push to `main` (or on a tag), using `secrets.GITHUB_TOKEN` (no manual
registry credentials needed for the push side) — so the manual `docker
build`/`docker push` in `k8s/README.md` is only needed for local/off-branch
testing. `live_training_dashboard.py` is **not** containerized — it needs
an interactive matplotlib window (`plt.ion()`/`plt.show()`), stays a local
dev-only tool.

## Known open items

- **First-deploy manual step**: the `hnn-registry-credentials` image-pull
  Secret must be created by hand with a GitHub PAT (`read:packages` scope)
  before the first `helm upgrade --install` on a new cluster (command in
  `k8s/README.md`). Not automatable from here since it requires the user's
  own token — flag this to whoever runs the first deploy.
- `gateway_wrapper.py`, `config.py`, `notebooks/submit_example.ipynb` are
  orphaned leftovers from the Dask/MLflow setup — not deleted, not wired
  into anything currently.
- **`integrate_leapfrog` (`scripts/physics.py`) is unstable for nonzero B**:
  the kick-drift-kick scheme is only symplectic/energy-bounded for
  velocity-independent forces. For any nonzero B (velocity-dependent
  Lorentz force), kinetic energy grows without bound over long
  integrations or coarse timesteps, even though the true physics conserves
  it exactly — confirmed against a high-precision RK45 reference in
  `tests/test_physics.py::test_integrate_leapfrog_kinetic_energy_diverges_for_long_b_field_runs`.
  Not hit by `objective_function`'s E-sweep (always B=0), but does apply to
  `live_training_dashboard.py` runs with `--B` nonzero, especially longer
  `--t-end` or coarser `--timestep` than the documented defaults. Next
  step: try smaller/adaptive timesteps for B-field runs, or replace the
  B-field branch with a stable velocity-dependent scheme (e.g. a Boris
  pusher) — not yet filed as a tracked GitHub issue since `gh` wasn't
  available in the environment that found this (2026-08-12).
- **`mypy .` fails on ~22 pre-existing errors**, unrelated to `tests/`
  (which is fully clean). CI's mypy step (`.github/workflows/test.yml`) is
  `continue-on-error: true` until this is cleared — flip it back to
  blocking once fixed. Breakdown:
  - Missing third-party type stubs for `matplotlib`/`optuna` (cosmetic —
    fixable with `ignore_missing_imports` overrides in `pyproject.toml`).
  - A few real `Sequence[float]`/`ndarray` type mismatches and one
    optimizer-type-narrowing issue in `HNN.py` (cosmetic/minor — no
    behavior change needed, just tighter local typing).
  - **One real functional bug**: `live_training_dashboard.py:88` does
    `train_loss = train(...)`, but `train()` (`HNN.py`) is annotated `->
    None` and never returns a value — only `test()` does. The live
    dashboard's "train total loss" curve has therefore always been
    `None`/broken. Not yet fixed since it changes `live_training_dashboard.py`
    behavior (found 2026-08-12, flagged rather than fixed alongside the
    test-suite work).

## Per-branch context notes

Each branch gets a short delta doc at `.claude/context/<branch>.md`,
describing what changed on that branch relative to this file — final-state
bullets only, no bug/verification narrative (see the memory note on terse
branch summaries if unsure of the format).

**Standing instruction:** during a session, if a new user request is
substantially unrelated to the current branch's stated topic (drift, not a
follow-up or refinement), proactively:
1. Write/update `.claude/context/<current-branch>.md` summarizing the
   session's net changes so far (terse, final-state only).
2. Tell the user the topic has shifted and suggest they run `/clear` or
   start a new session before continuing — don't just silently keep going
   in the same thread.

This can only be a suggestion — there's no mechanism to end a session
unilaterally; the user has to act on it.

## Agent skills

### Issue tracker

Issues tracked as GitHub issues on github.com/paluchignacy/hnn, using the
`gh` CLI. See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context layout — `CONTEXT.md` + `docs/adr/` at repo root (created
lazily by `/domain-modeling` when needed). See `docs/agents/domain.md`.
