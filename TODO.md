# TODO

## `.gitlab-ci.yml` for build/push (updated, 2026-08-09)

- Added `.gitlab-ci.yml`: a Kaniko `build-image` job, triggered on pushes to
  `refactoring` and on tags (not `main` — `main` is still pre-refactor, no
  `Dockerfile`/`k8s/` there yet; `refactoring` is where this rebuild started
  and where the k8s/Helm work is being targeted for now), pushing
  `registry.gitlab.com/ipaluch/hnn:<tag or latest>` and `:<short sha>`.
  Reads `HNN_REGISTRY_PUSH_USER`/`HNN_REGISTRY_PUSH_TOKEN` CI/CD variables
  (a `write_registry`-scoped deploy token, separate from the cluster's
  `read_registry` pull token).
- `k8s/README.md` "Install steps" #1 and `CLAUDE.md`'s "Known open items"/
  "Deployment" now point at the pipeline; manual `docker build`/`push` is
  documented as a fallback only.
- `.gitlab-ci.yml` itself was untracked/never committed until now — that's
  why the pipeline had never run and the image was never on the registry,
  independent of the branch-targeting question above.
- **Still needed before the pipeline can run**: create the
  `HNN_REGISTRY_PUSH_USER`/`HNN_REGISTRY_PUSH_TOKEN` CI/CD variables in
  GitLab (Settings > CI/CD > Variables, masked + protected) from a
  `write_registry` deploy token for `registry.gitlab.com/ipaluch/hnn`. Not
  automatable from here — requires the user's own GitLab access.

## Helm chart install — image blocker (2026-08-09, status update)

- `helm lint k8s/` passes; chart templates are structurally correct
  (verified via a prior `helm install`).
- `docker build -t registry.gitlab.com/ipaluch/hnn:latest .` now succeeds
  locally (verified 2026-08-09) — the blocker was host-side (this user
  account wasn't in the `docker` group), not a Dockerfile issue. Fixed by
  adding the account to `docker` group.
- **Still not done: `docker push`.** The image is only local for now — not
  yet pushed to `registry.gitlab.com/ipaluch/hnn`. Until either the manual
  push runs or the CI job above exists, the `hnn-training` Job / 
  `hnn-tensorboard` Deployment pods will stay in `ImagePullBackOff`
  (`registry.gitlab.com/ipaluch/hnn:latest: not found`).
  - Fix: `docker push registry.gitlab.com/ipaluch/hnn:latest`, then
    `kubectl delete job hnn-training -n hnn && helm upgrade --install hnn
    k8s/ -n hnn` (Jobs are immutable, need delete + reapply; the
    Deployment recovers on its own once the image resolves).
- Correction to a prior note: the k3s cluster is **native to this host**
  (`systemctl status k3s`, single node `ignacy`), not multipass-backed —
  `kubectl get nodes`/`get jobs` work fine. The `cp`/`worker1`/`worker2`
  multipass VMs seen on this host are an unrelated resource. What actually
  caused `kubectl`/`helm` flakiness: this host's RAM/swap are frequently
  close to saturated (RAM ~85-90% used, swap near-full), so anything
  memory-heavy running concurrently (e.g. a `docker build`) can starve the
  k3s API server enough that pod-level queries (`get pods`, `describe
  node`) time out even though node/job-level queries succeed. Avoid running
  heavy local builds and cluster verification at the same time; stopping
  idle multipass VMs frees some headroom but isn't the root cause.
- Unrelated: `kube-system/metrics-server` is crash-looping on this cluster
  independent of the hnn chart — pre-existing, not caused by this work.

## Helm install verified end-to-end except the image itself (2026-08-09)

- Stale `kubectl apply -k`-era resources in namespace `hnn` (from before the
  kustomize→Helm migration) blocked `helm install` with an ownership-
  metadata conflict; deleted the namespace and reinstalled cleanly via
  `helm upgrade --install hnn k8s/ -n hnn --create-namespace`. Chart itself
  is confirmed structurally sound (PVC binds, ConfigMap/Job/Deployment/
  Service all create correctly).
- `hnn-registry-credentials` created manually in `hnn` from a real
  `read_registry` GitLab deploy token — confirmed working (the
  `FailedToRetrieveImagePullSecret` event is gone; pull failures are now
  purely `... registry.gitlab.com/ipaluch/hnn:latest: not found`).
- Remaining blocker is only the image itself: `.gitlab-ci.yml` was
  untracked/never pushed (see above), so the pipeline has never run once.
  Once it's committed/pushed to `refactoring` with the
  `HNN_REGISTRY_PUSH_USER`/`HNN_REGISTRY_PUSH_TOKEN` CI/CD variables set,
  the existing pods should self-recover (Deployment retries automatically;
  the Job needs `kubectl delete job hnn-training -n hnn && helm upgrade
  --install hnn k8s/ -n hnn` since Jobs are immutable).
- A one-off `sudo systemctl restart k3s` was needed mid-session to recover
  the API server (embedded sqlite datastore's `kine.sock` had gone stale —
  every namespaced `kubectl` call was timing out while `get nodes` still
  worked). Restarting reset `/etc/rancher/k3s/k3s.yaml` to root-only perms;
  `~/.kube/config` (a separate copy) still works fine, no change needed
  there.
