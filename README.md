# Hamiltonian Neural Networks (HNN)

A physics-informed neural network framework for learning Hamiltonian dynamics of charged particles in electromagnetic fields.

## Overview

This project implements **Hamiltonian Neural Networks** - a deep learning approach that leverages automatic differentiation to discover conserved Hamiltonian structure from trajectory data. The network learns to predict the total energy (Hamiltonian) of a system, from which physical equations of motion are automatically derived.

### Key Features

- **Physics-Informed Learning**: Network explicitly enforces Hamiltonian structure through automatic differentiation
- **Electromagnetic Dynamics**: Simulates charged particle motion in uniform electric (E) and magnetic (B) fields
- **Canonical Coordinates**: Works with generalized coordinates (q) and canonical momenta (p_can)
- **High-Precision Integration**: Uses RK45 solver for trajectory generation and validation
- **Comprehensive Loss Functions**: Multi-component training with dynamics, Hamiltonian, and direction losses
- **Result Tracking**: SQLite database for experiment logging and hyperparameter optimization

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

A 3-layer neural network with tanh activation functions:

```python
Input (6D) → Linear(128) → Tanh → Linear(128) → Tanh → Linear(128) → Tanh → Linear(1) → H(q,p)
```

**Architecture Details:**
- **Input**: 6-dimensional state vector [q_x, q_y, q_z, p_x, p_y, p_z]
- **Hidden layers**: 128 neurons with Tanh activation
- **Output**: Scalar Hamiltonian value
- **No explicit derivatives**: Physical derivatives computed via automatic differentiation

### 2. **Training Pipeline** (`HNN.py`)

#### Data Generation (`load_trajectory_data`)
- Generates ground truth trajectories using RK45 integrator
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

#### Trajectory Reconstruction (`reconstruct_trajectory_with_rk45`)
- Uses trained model dynamics via `hnn_dynamics_for_solve_ivp`
- RK45 integration with tight tolerance (rtol=1e-9, atol=1e-9)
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

## Training Process

### Loss Functions

**Total Loss:**
$$L_{total} = L_{dynamics} + w_H \cdot L_H + w_{dir} \cdot L_{dir}$$

**Components:**

1. **Dynamics Loss** (MSE on state derivatives):
   $$L_{dynamics} = \text{MSE}([\dot{q}, \dot{p}_{pred}], [\dot{q}_{true}, \dot{p}_{true}])$$

2. **Hamiltonian Loss** (centered values):
   $$L_H = \text{MSE}(H_{pred} - \bar{H}_{pred}, H_{true} - \bar{H}_{true})$$

3. **Direction Loss** (velocity alignment):
   $$L_{dir} = \text{mean}(1 - \text{cosine\_sim}(\dot{q}_{pred}, \dot{q}_{true}))$$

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

- `HNN_DB_PATH`: SQLite database location
- `HNN_DB_DISABLE`: Set to "1" to skip database logging
- `MLFLOW_PROJECT_ID`: MLflow project identifier
- `MLFLOW_TRACKING_TOKEN`: MLflow API token

## Usage Example

### Basic Training

```python
from HNN import *

# Load trajectory data for E-field in y-direction
train_data, test_data, t_eval, q, m, E, B, v_init = load_trajectory_data(
    t_end=10.0,
    timestep=0.01,
    E_field=[0.0, 1.0, 0.0],
    B_field=[0.0, 0.0, 0.0]
)

# Initialize model and training
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = HamiltonianNN(input_dim=6, hidden_dim=128).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Create dataloaders
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# Training loop
for epoch in range(200):
    train(train_loader, model, optimizer, device, writer, epoch, 
          hamiltonian_loss_weight=0.1)
    test(test_loader, model, device, writer, epoch, 
       hamiltonian_loss_weight=0.1)

# Reconstruct trajectory with learned model
y0 = np.concatenate([initial_position, initial_p_can])
pred_trajectory = reconstruct_trajectory_with_rk45(model, y0, t_eval, device)
```

### Visualization

See [notebooks/graphics.ipynb](wykresy.ipynb) for:
- 3D trajectory visualization
- Hamiltonian conservation analysis
- Vector field plots
- Comparative analysis of true vs predicted dynamics
- Autodifferentiation and parallel HPO scheme diagrams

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
- **RK45 integration**: Tight tolerance (1e-9) for reference trajectories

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

## Dependencies

- **PyTorch**: Deep learning framework with autodiff
- **NumPy**: Numerical computations
- **SciPy**: RK45 ODE solver
- **TensorBoard**: Training visualization
- **SQLite**: Result logging
- **Matplotlib**: Visualization
- **Graphviz**: Diagram generation

## References

Implements concepts from:
- "Hamiltonian Neural Networks" (Greydanus et al., 2019)
- Charge particle dynamics in electromagnetic fields
- Symplectic integrators and structure preservation

## License

Academic use

## Author

BSc Project - Physics-Informed Machine Learning
