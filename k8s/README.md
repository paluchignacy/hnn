# Deploying HNN on Kubernetes

Helm chart (`k8s/` is the chart root — `Chart.yaml` + `values.yaml` +
`templates/`). Install/upgrade with `helm upgrade --install`, no
`kubectl apply -k` step needed.

## Templates

- `pvc.yaml` — a shared `ReadWriteOnce` PVC (name from
  `values.persistence.claimName`, default `hnn-data`) holding the SQLite
  results DB, TensorBoard run logs, and plot artifacts. SQLite-on-PVC was
  chosen over a client-server DB (e.g. Postgres) since `database.py`
  already assumes a single sequential writer — this needed zero code
  changes.
- `configmap.yaml` — sets `HNN_DB_PATH` / `HNN_TB_LOG_DIR` to paths on the
  PVC mount, plus `HNN_N_TRIALS` / `HNN_STUDY_NAME` for `run_study.py`, all
  sourced from `values.config.*`.
- `job-training.yaml` — runs `run_study.py` once as a batch Job
  (`restartPolicy: Never`, `backoffLimit: 0` — fails loud rather than
  silently re-running against a partially-written SQLite file).
  `workingDir: /data` routes the relative `runs/`/`artifacts/` output dirs
  onto the PVC.
- `deployment-tensorboard.yaml` + `service-tensorboard.yaml` — a
  long-running TensorBoard instance reading from the same PVC, exposed as a
  Service (`values.tensorboard.service.type`, default `ClusterIP`).
- `_helpers.tpl` — shared `app: hnn` label used across all resources.

Both the Job and the Deployment reference `imagePullSecrets:
{{ .Values.image.pullSecretName }}` since the image lives in a private
registry (`registry.gitlab.com/ipaluch/hnn`). That secret is **not**
templated by the chart since it holds credentials — it's created by hand
(see step 2 of "Install steps" below).

There is no `namespace.yaml` template — the target namespace is supplied at
install time via `helm install -n <namespace> --create-namespace`.

## values.yaml — key settings

- `image.repository` / `image.tag` / `image.pullSecretName` — where the
  image comes from and which Secret to pull it with.
- `persistence.claimName` / `accessMode` / `storage` — PVC identity and
  size. `ReadWriteOnce`: the training Job and the TensorBoard Deployment
  can only both mount it if the scheduler colocates them on the same node
  (default on single-node/dev clusters). Multi-node clusters need either a
  `storageClassName` supporting `ReadWriteMany`, or a `nodeSelector`/
  `nodeAffinity` pin on both workloads. Bump `storage` if sweeping many
  Optuna trials — each trial writes its own `artifacts/trial_<n>_<timestamp>/`
  plus a `runs/<run_tag>/` TensorBoard event log.
- `config.dbPath` / `config.tbLogDir` — paths on the PVC mount that
  override `database.py`'s legacy `/home/jovyan` default and `HNN.py`'s
  relative `runs` default.
- `config.nTrials` / `config.studyName` — `run_study.py`'s
  `--n-trials`/`--study-name` defaults. Change trial count or study name
  with `helm upgrade ... --set config.nTrials=...` (or an override file),
  no image rebuild needed — just re-run the Job afterward (Jobs are
  immutable, so it needs a delete + `helm upgrade` reapply).
- `training.resources` / `tensorboard.resources` — CPU/memory
  requests/limits per workload. CPU-only, no GPU nodeSelector/resources.
- `tensorboard.replicas` / `tensorboard.service.type` / `.port`.

## Prerequisites

- `kubectl` and `helm`, pointed at the target cluster/context.
- A GitLab **deploy token** or personal access token with `read_registry`
  scope for that project — the registry is private, so the cluster needs
  credentials to pull the image (see step 2 below).
- `docker`, only if you need to build/push the image manually (see step 1) —
  not required for a normal install, since `.gitlab-ci.yml` builds and
  pushes `registry.gitlab.com/ipaluch/hnn:latest` on every push to
  `refactoring` (or on a tag).

## Install steps

1. **Build & push the image.** Normally nothing to do here — the
   `.gitlab-ci.yml` pipeline builds and pushes
   `registry.gitlab.com/ipaluch/hnn:latest` on every push to `refactoring`
   (or on a tag). To build/push manually instead (e.g. a different
   registry/tag via `--set image.repository=...`/`image.tag=...`):
   ```
   docker build -t registry.gitlab.com/ipaluch/hnn:latest .
   docker push registry.gitlab.com/ipaluch/hnn:latest
   ```

2. **Create the namespace and the image-pull secret.** The namespace must
   exist first since the secret is namespaced:
   ```
   kubectl create namespace hnn
   kubectl create secret docker-registry hnn-registry-credentials \
     --docker-server=registry.gitlab.com \
     --docker-username=<gitlab-deploy-token-username> \
     --docker-password=<gitlab-deploy-token-or-pat> \
     -n hnn
   ```

3. **Install the chart:**
   ```
   helm upgrade --install hnn k8s/ -n hnn
   ```

4. **Watch the training Job:**
   ```
   kubectl get pods -n hnn -w
   kubectl logs -n hnn -f job/hnn-training
   ```

5. **View TensorBoard:**
   ```
   kubectl port-forward -n hnn svc/hnn-tensorboard 6006:6006
   ```
   then open http://localhost:6006.
