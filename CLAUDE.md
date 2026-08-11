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

## Deployment (k8s/)

Plain declarative manifests, no Helm, tied together with a light
`kustomization.yaml` (`kubectl apply -k k8s/`):
- `pvc.yaml` — `hnn-data`, `ReadWriteOnce`, shared by both workloads below.
  Resolved the Postgres-vs-SQLite open decision in favor of **SQLite on this
  PVC** — zero changes to `database.py`, matches the existing
  single-sequential-writer assumption.
- `configmap.yaml` — `HNN_DB_PATH=/data/hnn_results.sqlite`,
  `HNN_TB_LOG_DIR=/data/runs`, `HNN_N_TRIALS`, `HNN_STUDY_NAME`. The latter
  two are read by `run_study.py`'s `--n-trials`/`--study-name` argparse
  defaults (`scripts/run_study.py`), so trial count/study name are edited
  via the ConfigMap, not baked into the Job command or the image.
- `job-training.yaml` — runs `run_study.py` once (`restartPolicy: Never`,
  `backoffLimit: 0`). `workingDir: /data` so `runs/`/`artifacts/` (both
  relative-to-cwd in `HNN.py`) land on the PVC with no code changes.
- `deployment-tensorboard.yaml` + `service-tensorboard.yaml` — long-running
  `tensorboard --logdir /data/runs`, `ClusterIP` Service; view via
  `kubectl port-forward -n hnn svc/hnn-tensorboard 6006:6006`.

Both workloads reference `imagePullSecrets: hnn-registry-credentials` since
`registry.gitlab.com/ipaluch/hnn` is a private registry — that Secret must
be created manually in the `hnn` namespace before `kubectl apply -k k8s/`
(command in `k8s/README.md` → "Install steps"); it's not part of the
kustomization since it holds credentials.

Known limitation: PVC is `ReadWriteOnce`, so the Job and the TensorBoard
Deployment can only both mount it if the scheduler colocates them on the
same node (default behavior on single-node/dev clusters). Multi-node
clusters need either a `storageClassName` supporting `ReadWriteMany` or a
`nodeSelector`/`nodeAffinity` pin.

`.gitlab-ci.yml` builds and pushes the image via Kaniko on every push to
`refactoring` (or on a tag) — not `main`, which is still pre-refactor and has
no `Dockerfile`/`k8s/` yet — so the manual `docker build`/`docker push` is
only needed for local/off-branch testing (see `k8s/README.md` "Install
steps").
The pipeline needs `HNN_REGISTRY_PUSH_USER`/`HNN_REGISTRY_PUSH_TOKEN` CI/CD
variables (a `write_registry`-scoped deploy token), separate from the
`read_registry` token used for the cluster's `hnn-registry-credentials` pull
secret. `live_training_dashboard.py` is **not** containerized — it needs an
interactive matplotlib window (`plt.ion()`/`plt.show()`), stays a local
dev-only tool.

## Known open items

- Current blocker: the Helm chart deploys cleanly but
  pods can't start because `registry.gitlab.com/ipaluch/hnn:latest` has
  never been pushed to the registry — `.gitlab-ci.yml` now builds/pushes it
  automatically on push to `refactoring`/tags, but needs the `HNN_REGISTRY_PUSH_USER`/
  `HNN_REGISTRY_PUSH_TOKEN` CI/CD variables set (a `write_registry` deploy
  token) before it can run.
- **First-deploy manual step**: the `hnn-registry-credentials` image-pull
  Secret must be created by hand with real GitLab registry credentials
  before the first `kubectl apply -k k8s/` on a new cluster (command in
  `k8s/README.md`). Not automatable from here since it requires the user's
  own token — flag this to whoever runs the first deploy.
- `gateway_wrapper.py`, `config.py`, `notebooks/submit_example.ipynb` are
  orphaned leftovers from the Dask/MLflow setup — not deleted, not wired
  into anything currently.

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
