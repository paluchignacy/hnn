# Hyperparameter Optimization with Dask & Optuna

Distributed hyperparameter optimization framework for Hamiltonian Neural Networks using **Dask** for distributed computing and **Optuna** for intelligent hyperparameter search.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Jupyter Notebook                          │
│  (submit_example.ipynb - Main Orchestrator)                 │
└─────────────────────────────────────────────────────────────┘
                            │
                            ▼
        ┌───────────────────────────────────────┐
        │      Dask Gateway + GatewayWrapper    │
        │  (Kubernetes Cluster Management)      │
        └───────────────────────────────────────┘
                            │
              ┌─────────────┼─────────────┐
              ▼             ▼             ▼
        ┌─────────┐   ┌─────────┐   ┌─────────┐
        │ Worker1 │   │ Worker2 │   │ Worker3 │
        │ (Dask)  │   │ (Dask)  │   │ (Dask)  │
        └─────────┘   └─────────┘   └─────────┘
              │             │             │
              └─────────────┼─────────────┘
                            │
                    Optuna Study (DaskStorage)
                    + TPE Sampler
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
    HNN Training 1     HNN Training 2     HNN Training 3
    (E_field: 0.5)     (E_field: 1.0)     (E_field: 2.0)
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                  MLflow + SQLite Logging
```

## Components

### 1. **GatewayWrapper** (`gateway_wrapper.py`)

Simplifies Dask Gateway cluster interaction for Kubernetes environments.

**Key Methods:**
- `__init__()` - Initialize cluster with resource specs
- `get_client()` - Get Dask distributed client
- `scale(num_workers)` - Dynamically scale workers
- `submit(function, *args)` - Submit work to cluster
- `shutdown()` - Clean up cluster resources

**Usage:**
```python
gateway = gateway_wrapper.GatewayWrapper(
    username=os.environ["JUPYTERHUB_USER"],
    number_of_workers=4,           # Number of parallel workers
    worker_cores=2,                 # CPU cores per worker
    worker_memory=2,                # GB RAM per worker
    worker_gpu_enabled=False        # GPU support
)
```

### 2. **Optuna Study with DaskStorage**

Distributed hyperparameter search using Tree-structured Parzen Estimator (TPE) sampler.

**Configuration:**
```python
from optuna.integration.dask import DaskStorage

storage = DaskStorage()
study = optuna.create_study(
    storage=storage,                          # Distributed storage
    direction='minimize',                      # Minimize loss
    sampler=optuna.samplers.TPESampler(
        n_startup_trials=15,                  # Initial random trials
        prior_weight=1.3,                     # Prior knowledge weight
        consider_endpoints=True,              # Check parameter boundaries
        multivariate=True                     # Consider relationships
    ),
    study_name="hnn_hyperparameter_optimization"
)
```

### 3. **Objective Function** (`objective_function_for_dask_worker`)

Defines the optimization target - returns scalar metric to minimize.

**Search Space:**
```
- epochs: [40, 60]
- learning_rate: [1e-5, 1.2e-3] (log scale)
- batch_size: [128, 256]
- optimizer: ['Adam']
- hnn_hidden_dim: [256]
- hamiltonian_loss_weight: [0.03, 0.1] (log scale)
```

**Per Trial Evaluation:**
- Trains HNN model for multiple E-field configurations
- Tests on various electromagnetic field combinations
- Logs metrics to MLflow for tracking
- Stores results in SQLite database
- Returns final test loss (minimization target)

### 4. **MLflow Integration**

Automatic experiment tracking for all trials.

**Logged Parameters:**
- Hyperparameters: `epochs`, `learning_rate`, `batch_size`, etc.
- Field configuration: `E_values_x`, `B_fixed_z`
- Model specs: `hnn_hidden_dim`

**Logged Metrics:**
- `final_test_loss_mse` - Primary optimization metric
- `hamiltonian_error` - Physics consistency
- `trajectory_mse_max` - Position prediction error
- `hamiltonian_drift` - Energy conservation error
- `time_to_tolerance` - Accuracy breakdown point

**Run Tracking:**
- Each trial generates unique `mlflow_run_id`
- Artifacts saved (plots, configs)
- Study results aggregated in experiment

## References

- [Optuna Documentation](https://optuna.readthedocs.io/)
- [Dask Distributed](https://distributed.dask.org/)
- [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking.html)
- [Dask Gateway](https://gateway.dask.org/)


