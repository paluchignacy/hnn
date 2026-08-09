# Branch: k8s-deployment

Delta against `CLAUDE.md` (built on top of the `refactoring` branch's changes).

- **New**: `Dockerfile`, `requirements.txt`, `.dockerignore` at repo root —
  first containerization of the project (`python:3.11-slim`, deps from
  `scripts/imports.py`).
- **New**: `k8s/` — plain declarative manifests, no Helm, tied together with
  `kustomization.yaml`: `namespace.yaml`, `pvc.yaml`, `configmap.yaml`,
  `job-training.yaml` (training, run-once), `deployment-tensorboard.yaml` +
  `service-tensorboard.yaml` (long-running).
- **Decision resolved**: Postgres vs SQLite-on-PVC (previously open in
  `CLAUDE.md`) → SQLite on the shared `hnn-data` PVC. Zero changes to
  `database.py`; `HNN_DB_PATH`/`HNN_TB_LOG_DIR` env vars (already supported)
  point at the PVC mount, and `workingDir: /data` on the training Job routes
  the relative `runs/`/`artifacts/` dirs there too.
- **Scope decisions**: CPU-only (no GPU nodeSelector/resources), no CI
  pipeline yet (image build/push is manual), `live_training_dashboard.py`
  intentionally excluded from the image (needs an interactive display).
- **Known limitation**: PVC is `ReadWriteOnce` — Job and TensorBoard
  Deployment need to be colocated on the same node unless the cluster's
  storage class supports `ReadWriteMany`.
- **README.md** rewritten to drop pre-refactor references (RK45, plain MLP,
  MLflow env vars) in favor of the current leapfrog/structured-HNN state,
  plus new "Running Locally" and "Deployment (Kubernetes)" sections. This
  closes the README-staleness item that was open in `CLAUDE.md`.

- **`scripts/run_study.py`**: `--n-trials`/`--study-name` now default from
  `HNN_N_TRIALS`/`HNN_STUDY_NAME` env vars (CLI flags still override). Lets
  `job-training.yaml` drive trial count via the `hnn-config` ConfigMap
  instead of a hardcoded `--n-trials 20` in the Job command — change the
  ConfigMap, no image rebuild.
- **`imagePullSecrets: hnn-registry-credentials`** added to
  `job-training.yaml` and `deployment-tensorboard.yaml` — the registry is
  private, so both workloads need this Secret to pull the image.
- **New**: `k8s/README.md` — manifest breakdown, prerequisites, full
  install/cleanup steps (including the `kubectl create secret
  docker-registry` command), and known limitations, all moved out of the
  root `README.md`. Root `README.md`'s "Deployment (Kubernetes)" section is
  now a short pointer to it instead of a duplicate.

## Not done

- CI to build/push the container image.
- GPU support.
- Ingress/external access for TensorBoard (currently `ClusterIP` +
  port-forward only).
- The `hnn-registry-credentials` Secret itself isn't created by any
  manifest (deliberately — it holds credentials) and must be created by
  hand with real GitLab registry credentials before the first deploy on a
  new cluster.
