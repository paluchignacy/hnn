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
```

No `requirements.txt`/`pyproject.toml` exists. Runtime deps: `torch`, `numpy`,
`scipy`, `matplotlib`, `optuna`, `tensorboard`. **Not** `mlflow`, **not**
`dask` — both were removed from the active pipeline (see
`docs/notes/refactoring.md`). Target runtime is a JupyterHub-style env
(`/home/jovyan` paths show up as legacy defaults).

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

## Known open items

- Kubernetes deployment (declarative Job + DB + TensorBoard pods) — not yet
  implemented. Open decision: Postgres (proper client-server DB, needs
  `database.py` rewritten off `sqlite3`) vs SQLite on a shared PVC (zero code
  change, but only safe with one writer at a time — matches current
  sequential `run_study.py` usage).
- `README.md` describes the **pre-refactor** state (RK45 integrator,
  plain 3-layer MLP) — it predates the changes in
  `.claude/context/refactoring.md` and needs updating to match.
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
