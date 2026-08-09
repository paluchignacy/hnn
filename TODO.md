# TODO

## Add `.gitlab-ci.yml` to build/push the training image (next task)

- `k8s/README.md` "Install steps" #1 still documents a manual
  `docker build` + `docker push registry.gitlab.com/ipaluch/hnn:latest`.
  Automate this in CI so a new image is built/pushed on every push to
  `main` (or on tag), removing the manual step and the local-Docker-access
  requirement.
- Needs a GitLab CI/CD variable (or the project's deploy token) with
  `write_registry` scope for `registry.gitlab.com/ipaluch/hnn` — separate
  from the `read_registry` deploy token already used for the cluster's
  `hnn-registry-credentials` pull secret (see `k8s/README.md`).
- Once this exists, update `k8s/README.md` "Install steps" #1 to point at
  the pipeline instead of the manual commands, and fold the "CI pipeline to
  build/push the image" item out of `CLAUDE.md`'s "Known open items".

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
