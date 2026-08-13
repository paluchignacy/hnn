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
registry (`ghcr.io/paluchignacy/hnn`). That secret is **not**
templated by the chart since it holds credentials — it's created by hand
(see step 2 of "Install steps" below).

There is no `namespace.yaml` template — the target namespace is supplied at
install time via `helm install -n <namespace> --create-namespace`.

## values.yaml — key settings

- `image.repository` / `image.tag` / `image.pullPolicy` / `image.pullSecretName`
  — where the image comes from and which Secret to pull it with. `tag`
  defaults to an immutable git-sha (not `latest`) with `pullPolicy:
  IfNotPresent`: `latest` makes Kubernetes default `imagePullPolicy` to
  `Always`, forcing a registry round-trip on every pod even when the image
  is already cached on the node. Bump `image.tag` (`helm upgrade --set
  image.tag=<new-sha>`) after each build you want deployed.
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
- A GitHub **personal access token** with `read:packages` scope — the GHCR
  package is private, so the cluster needs credentials to pull the image
  (see step 2 below).
- `docker`, only if you need to build/push the image manually (see step 1) —
  not required for a normal install, since `.github/workflows/build.yml`
  builds and pushes `ghcr.io/paluchignacy/hnn:latest` on every push to
  `main` (or on a tag).

## Install steps

1. **Build & push the image.** Normally nothing to do here — the
   `.github/workflows/build.yml` GitHub Actions workflow builds and pushes
   both `ghcr.io/paluchignacy/hnn:latest` and
   `ghcr.io/paluchignacy/hnn:<git-sha>` on every push to `main` (or on a
   tag). To deploy a given build, point `values.yaml`'s `image.tag` (or
   `--set image.tag=<sha>`) at its git-sha tag — see the `image.tag` note
   above for why `latest` is avoided. To build/push manually instead (e.g.
   a different registry/tag via `--set image.repository=...`/`image.tag=...`):
   ```
   docker build -t ghcr.io/paluchignacy/hnn:<tag> .
   docker push ghcr.io/paluchignacy/hnn:<tag>
   ```

2. **Create the namespace and the image-pull secret.** The namespace must
   exist first since the secret is namespaced:
   ```
   kubectl create namespace hnn
   kubectl create secret docker-registry hnn-registry-credentials \
     --docker-server=ghcr.io \
     --docker-username=<github-username> \
     --docker-password=<github-pat-with-read:packages> \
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
