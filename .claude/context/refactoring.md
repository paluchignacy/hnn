# Branch: refactoring

Delta against `CLAUDE.md` / the pre-branch state described in `README.md`.

- **Integrator**: RK45 → leapfrog (symplectic, `physics.integrate_leapfrog`).
  Used for both ground-truth generation and HNN trajectory reconstruction.
- **Model**: black-box MLP → structured HNN. Learns `A(q)` and `φ(q)`
  separately, assembles `H` analytically instead of learning it directly.
- **Infra**: MLflow and Dask removed. Training runs sequentially, locally
  (`scripts/run_study.py`). Metrics → SQLite (`database.py`, unchanged
  schema). Loss curves → TensorBoard, one subdir per run under `runs/`.
- **New**: `scripts/live_training_dashboard.py` — standalone live
  matplotlib window (loss curves + Hamiltonian fit) for a single run.
- **Docs workflow**: added `CLAUDE.md` (root, main context file) and
  `.claude/context/<branch>.md` (this file) for per-branch deltas. Standing
  rule in `CLAUDE.md`: on topic drift, proactively update this file and
  suggest `/clear`.

## Not done

- Kubernetes deployment.
- `README.md` update (still describes pre-branch state).
