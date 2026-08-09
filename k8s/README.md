# Deploying HNN on Kubernetes

Plain declarative manifests (no Helm), tied together with `kustomization.yaml`.
Apply everything with `kubectl apply -k k8s/` — see "Install steps" below for
the full sequence including one-time setup.

## Manifests

- `namespace.yaml` — the `hnn` namespace everything else lives in.
- `pvc.yaml` — a shared `ReadWriteOnce` PVC (`hnn-data`) holding the SQLite
  results DB, TensorBoard run logs, and plot artifacts. SQLite-on-PVC was
  chosen over a client-server DB (e.g. Postgres) since `database.py`
  already assumes a single sequential writer — this needed zero code
  changes.
- `configmap.yaml` — sets `HNN_DB_PATH` / `HNN_TB_LOG_DIR` to paths on the
  PVC mount, plus `HNN_N_TRIALS` / `HNN_STUDY_NAME` for `run_study.py`.
- `job-training.yaml` — runs `run_study.py` once as a batch Job
  (`restartPolicy: Never`, no retries — fails loud rather than silently
  re-running against a partially-written SQLite file). `workingDir: /data`
  routes the relative `runs/`/`artifacts/` output dirs onto the PVC.
- `deployment-tensorboard.yaml` + `service-tensorboard.yaml` — a
  long-running TensorBoard instance reading from the same PVC, exposed as a
  `ClusterIP` Service.

Both `job-training.yaml` and `deployment-tensorboard.yaml` reference
`imagePullSecrets: hnn-registry-credentials`, since the image lives in a
private registry (`registry.gitlab.com/ipaluch/hnn`). That secret isn't
part of the kustomization since it holds credentials — it's created by hand
in step 2 below.

## Prerequisites

- `kubectl`, pointed at the target cluster/context.
- `docker`, with push access to `registry.gitlab.com/ipaluch/hnn` (or
  whatever registry you retarget the image to).
- A GitLab **deploy token** or personal access token with `read_registry`
  scope for that project — the registry is private, so the cluster needs
  credentials to pull the image (see step 2 below).

## Install steps

1. **Build & push the image:**
   ```
   docker build -t registry.gitlab.com/ipaluch/hnn:latest .
   docker push registry.gitlab.com/ipaluch/hnn:latest
   ```
   (Override the tag via the `images:` transformer in
   `k8s/kustomization.yaml` if you're using a different registry/tag.)

2. **Create the namespace and the image-pull secret.** The namespace must
   exist first since the secret is namespaced; the Job/Deployment manifests
   already reference this secret name via `imagePullSecrets`:
   ```
   kubectl apply -f k8s/namespace.yaml
   kubectl create secret docker-registry hnn-registry-credentials \
     --docker-server=registry.gitlab.com \
     --docker-username=<gitlab-deploy-token-username> \
     --docker-password=<gitlab-deploy-token-or-pat> \
     -n hnn
   ```

3. **Apply everything else:**
   ```
   kubectl apply -k k8s/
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

## Changing trial count / study name

Edit the `hnn-config` ConfigMap (`HNN_N_TRIALS` / `HNN_STUDY_NAME`), then
re-run the Job — no image rebuild needed:
```
kubectl edit configmap hnn-config -n hnn
kubectl delete job hnn-training -n hnn   # Jobs are immutable; delete + reapply
kubectl apply -k k8s/
```

## Cleanup

```
kubectl delete -k k8s/
kubectl delete secret hnn-registry-credentials -n hnn
kubectl delete namespace hnn   # also removes the PVC and its data
```

## Known limitations

- PVC is `ReadWriteOnce`, so the Job and the TensorBoard Deployment can
  only both mount it if the scheduler colocates them on the same node
  (default behavior on single-node/dev clusters). Multi-node clusters need
  either a `storageClassName` supporting `ReadWriteMany` or a
  `nodeSelector`/`nodeAffinity` pin.
- CPU-only — no GPU nodeSelector/resources.
- No CI yet — build/push (step 1 above) is a manual step.
