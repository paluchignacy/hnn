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

## Not done

- CI to build/push the container image.
- GPU support.
- Ingress/external access for TensorBoard (currently `ClusterIP` +
  port-forward only).
