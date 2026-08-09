# Hamiltonian Neural Networks (HNN)

A physics-informed neural network framework for learning Hamiltonian dynamics of charged particles in electromagnetic fields.

## Overview

This project implements **Hamiltonian Neural Networks** - a deep learning approach that leverages automatic differentiation to discover conserved Hamiltonian structure from trajectory data. The network learns to predict the total energy (Hamiltonian) of a system, from which physical equations of motion are automatically derived.

### Key Features

- **Physics-Informed Learning**: Network explicitly enforces Hamiltonian structure through automatic differentiation
- **Electromagnetic Dynamics**: Simulates charged particle motion in uniform electric (E) and magnetic (B) fields
- **Canonical Coordinates**: Works with generalized coordinates (q) and canonical momenta (p_can)
- **Symplectic Integration**: Uses a fixed-step leapfrog (Störmer-Verlet) integrator for both ground-truth generation and reconstructing learned trajectories — conserves energy over long trajectories instead of drifting
- **Structured (Physics-Informed) Model**: The network doesn't learn H directly; it learns the vector potential A(q) and scalar potential φ(q) separately and assembles H analytically
- **Comprehensive Loss Functions**: Multi-component training with dynamics, Hamiltonian, and direction losses
- **Result Tracking**: SQLite database for experiment logging and hyperparameter optimization
- **Kubernetes Deployment**: Declarative manifests (`k8s/`) for running training as a batch Job with TensorBoard served alongside it

## Physics Background

### Hamiltonian Formulation

The system uses the Hamiltonian formulation for a charged particle in electromagnetic fields:

$$H(q, p_{can}) = \frac{(p_{can} - q\mathbf{A}(q))^2}{2m} + q\phi(q)$$

where:
- $q$ = position coordinates [x, y, z]
- $p_{can}$ = canonical momentum
- $\mathbf{A}(q)$ = vector potential (symmetric gauge: $\mathbf{A} = 0.5 \times (\mathbf{B} \times \mathbf{r})$)
- $\phi(q)$ = scalar potential (uniform field: $\phi = -\mathbf{E} \cdot q$)
- $m$ = particle mass, $q$ = particle charge

### Equations of Motion

Derived automatically from Hamilton's equations:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p_{can}}, \quad \frac{dp_{can}}{dt} = -\frac{\partial H}{\partial q}$$

The network predicts $H(q, p_{can})$ and automatic differentiation computes the dynamics.

## Core Components

### 1. **HamiltonianNN Model** (`model.py`)

A **structured**, physics-informed network — not a black-box MLP. It learns
the vector potential A(q) and scalar potential φ(q) separately, each via a
small tanh MLP, then assembles H analytically:

```python
q(3) → vector_potential_net → A(3)
q(3) → scalar_potential_net → φ(1)
H = (p_can − q_charge·A(q))² / (2·m_mass) + q_charge·φ(q)
```

**Architecture Details:**
- **Input**: 6-dimensional state vector [q_x, q_y, q_z, p_x, p_y, p_z], split into q and p_can inside `forward()`
- **Two sub-networks**: `vector_potential_net` (q → A, 3D) and `scalar_potential_net` (q → φ, scalar), each 2 hidden layers of `hidden_dim` neurons with Tanh activation
- **Output**: Scalar Hamiltonian value, assembled analytically (mirrors `physics.compute_true_hamiltonian` exactly) rather than learned end-to-end
- **Constructor**: `HamiltonianNN(hidden_dim, q_charge, m_mass)` — `q_charge`/`m_mass` come from the trajectory data generator and must match it
- **No explicit derivatives for dynamics**: dq/dt, dp_can/dt still come from `∂H/∂p_can`, `-∂H/∂q` via automatic differentiation

### 2. **Training Pipeline** (`HNN.py`)

#### Data Generation (`load_trajectory_data`)
- Generates ground truth trajectories using the fixed-step leapfrog integrator (`physics.integrate_leapfrog`)
- Adaptive initial velocity selection based on E and B magnitudes
- 80/20 train/test split
- Computes canonical momentum and true Hamiltonian values
- Generates target derivatives for dynamics supervision

#### Training Loop (`train`)
- **Dynamics Loss**: MSE between predicted and true state derivatives
- **Hamiltonian Loss**: MSE of centered Hamiltonian values
- **Direction Loss**: Cosine similarity penalty to prevent velocity reversal
- **Gradient Clipping**: Max norm = 1.0 for stability

#### Validation (`test`)
- Evaluates on held-out test set
- Computes dynamics and Hamiltonian losses
- Returns total test loss for model selection

#### Trajectory Reconstruction (`reconstruct_trajectory_with_leapfrog`)
- Uses trained model dynamics via `hnn_dynamics`
- Same fixed-step leapfrog integrator as ground-truth generation, so predicted and true trajectories are directly comparable step-for-step
- Validates long-term stability of learned dynamics

### 3. **Physics Utilities** (`physics.py`)

#### Vector Potential (`get_vector_potential`)
- Implements symmetric gauge: $\mathbf{A} = 0.5(\mathbf{B} \times \mathbf{r})$
- Batch-compatible (single or multiple positions)
- Float64 precision for numerical stability

#### Hamiltonian Dynamics (`hamiltonian_dynamics`)
- Ground truth ODE for trajectory generation
- Computes Lorentz force: $\mathbf{F} = q(\mathbf{E} + \mathbf{v} \times \mathbf{B})$
- Integrates canonical momentum rate

#### Leapfrog Integrator (`integrate_leapfrog`)
- Symplectic, fixed-step kick-drift-kick (Störmer-Verlet) scheme
- Takes any `dynamics_fn(t, y) -> [dq/dt, dp/dt]` and a `t_eval` grid
- Used for both ground-truth generation and HNN trajectory reconstruction, so both integrate the same way — replaced `scipy.integrate.solve_ivp(RK45)`

## Training Process

### Loss Functions

**Total Loss:**
$$L_{total} = L_{dynamics} + w_H \cdot L_H + w_{dir} \cdot L_{dir}$$

**Components:**

1. **Dynamics Loss** (MSE on state derivatives):
   $$L_{dynamics} = \text{MSE}([\dot{q}, \dot{p}_{pred}], [\dot{q}_{true}, \dot{p}_{true}])$$

2. **Hamiltonian Loss** (centered values):
   $$L_H = \text{MSE}(H_{pred} - \bar{H}_{pred}, H_{true} - \bar{H}_{true})$$

### Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_dim` | 128 | Network hidden layer size |
| `epochs` | Variable | Training iterations |
| `learning_rate` | Variable | Optimizer learning rate |
| `batch_size` | Variable | Training batch size |
| `hamiltonian_loss_weight` | 0.01-1.0 | H loss multiplier |
| `direction_loss_weight` | 0.05 | Velocity direction penalty |
| `grad_clip_max_norm` | 1.0 | Gradient clipping threshold |

## Result Logging

### Database Schema (`runs_minimal` table)

Tracks experiment results in SQLite:

```sql
- timestamp_utc: Experiment timestamp
- t_end, timestep: Simulation parameters
- epochs, learning_rate, batch_size, optimizer: Training config
- hnn_hidden_dim: Network size
- final_test_loss_mse: Test MSE
- hamiltonian_error: H prediction error
- trajectory_mse_max: Max trajectory divergence
- hamiltonian_drift: True H conservation error
- hamiltonian_drift_pred: Predicted H conservation error
- E_x, E_y, E_z: Electric field components
- B_x, B_y, B_z: Magnetic field components
- init_vx, init_vy, init_vz: Initial velocity
```

### Environment Variables

- `HNN_DB_PATH`: SQLite database location (default is a stale legacy path — override it)
- `HNN_DB_DISABLE`: Set to "1" to skip database logging
- `HNN_TB_LOG_DIR`: TensorBoard log root (default `"runs"`, relative to cwd)

MLflow and Dask were removed from the pipeline; there are no MLflow-related
env vars anymore.

### Visualization

See [notebooks/graphics.ipynb](graphics.ipynb) for:
- 3D trajectory visualization
- Hamiltonian conservation analysis
- Vector field plots
- Comparative analysis of true vs predicted dynamics
- Autodifferentiation and parallel HPO scheme diagrams

## Running Locally

No cluster or containers needed — this is the primary dev workflow.

- `python scripts/run_study.py --n-trials 20` — sequential local Optuna
  study. Pair with `tensorboard --logdir runs` in another terminal to watch
  every trial's curves live, overlaid, as they complete.
- `python scripts/live_training_dashboard.py --E 1 0 0 --B 0 0 1` — single
  standalone training run with a live matplotlib window (loss curves +
  H_pred vs H_true), no TensorBoard/Optuna/DB needed. Requires an
  interactive display — not meant to run headless or in a container.

Runtime dependencies are pinned in `requirements.txt` (`torch`, `numpy`,
`scipy`, `matplotlib`, `optuna`, `tensorboard`).

## Deployment (Kubernetes)

`k8s/` holds plain declarative manifests (no Helm), tied together with
`kustomization.yaml`:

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
  `ClusterIP` Service. View it with:
  ```
  kubectl port-forward -n hnn svc/hnn-tensorboard 6006:6006
  ```

### Prerequisites

- `kubectl`, pointed at the target cluster/context.
- `docker`, with push access to `registry.gitlab.com/ipaluch/hnn` (or
  whatever registry you retarget the image to).
- A GitLab **deploy token** or personal access token with `read_registry`
  scope for that project — the registry is private, so the cluster needs
  credentials to pull the image (see step 2 below).

### Install steps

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

There's no CI pipeline yet, so building and pushing the image is a manual
step. CPU-only for now — no GPU nodeSelector/resources. The PVC is
`ReadWriteOnce`, so the training Job and the TensorBoard Deployment can
only both mount it if the scheduler colocates them on the same node
(default on single-node/dev clusters); multi-node clusters need either a
`storageClassName` supporting `ReadWriteMany` or a `nodeSelector`/
`nodeAffinity` pin.

## Physical Scenarios

The framework can simulate:

1. **Uniform Electric Field Only**
   - Linear motion perpendicular to field
   - Parabolic trajectories

2. **Uniform Magnetic Field Only**
   - Circular cyclotron motion
   - Constant energy (H is conserved)

3. **Combined E and B Fields**
   - Cycloidal motion (cycloid + drift)
   - E×B drift velocity: $\mathbf{v}_d = \frac{\mathbf{E} \times \mathbf{B}}{B^2}$

4. **Helical Trajectories**
   - Parallel velocity component (along B)
   - Perpendicular cycloid motion

## Performance Metrics

- **Trajectory MSE**: Position prediction error over time
- **Hamiltonian Error**: Deviation of predicted H from true value
- **Hamiltonian Drift**: Energy conservation error (should remain near 0)
- **Time to Tolerance**: How long trajectory stays within error threshold

## Technical Details

### Numerical Precision

- **Physics calculations**: Float64 for stability
- **Torch tensors**: Float32 for efficiency
- **Leapfrog integration**: Fixed step (from `t_eval`), symplectic — trades adaptive-step accuracy for long-term energy conservation, used for both reference and reconstructed trajectories

### Automatic Differentiation

The model uses PyTorch's autodiff to compute:

```python
dq_dt = ∂H/∂p_can    (via torch.autograd.grad)
dp_dt = -∂H/∂q       (via torch.autograd.grad)
```

This ensures the learned Hamiltonian is physically meaningful.

### Canonical Coordinates

Works in canonical (generalized) coordinates to handle vector potential correctly:

- **Position**: q = [x, y, z]
- **Canonical momentum**: p_can = p_mech + q·A(q)
- **Mechanical momentum**: p_mech = m·v


## References

Implements concepts from:
- "Hamiltonian Neural Networks" (Greydanus et al., 2019)
- Charge particle dynamics in electromagnetic fields
- Symplectic integrators and structure preservation

## Author

Ignacy Paluch

Gdansk University of Technology

Faculty of Applied Physics and Mathematics

Supercomputer Centre CI TASK
