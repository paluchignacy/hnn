from database import *
from imports import *
from model import HamiltonianNN
from physics import (
    PHYSICS_DTYPE,
    compute_true_hamiltonian,
    decompose_true_hamiltonian,
    get_vector_potential,
    hamiltonian_dynamics,
    integrate_leapfrog,
)

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.35,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
)

MLResultDict = typing.Dict[str, typing.Union[str, float, typing.Dict]]

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

DEBUG_HAMILTONIAN = True

DIRECTION_LOSS_WEIGHT = 0.05
GRAD_CLIP_MAX_NORM = 1.0


def hamiltonian_loss_function(predicted_H: torch.Tensor, true_H: torch.Tensor) -> torch.Tensor:
    """
    Loss function for Hamiltonian prediction.
    Uses centered values to avoid trivial solutions.
    """
    predicted_H_centered = predicted_H - predicted_H.mean()
    true_H_centered = true_H - true_H.mean()
    return nn.MSELoss()(predicted_H_centered, true_H_centered)


# Data & training
def load_trajectory_data(
    t_end: float,
    timestep: float,
    *,
    E_field: typing.Sequence[float] = (0.0, 1.0, 0.0),
    B_field: typing.Sequence[float] = (0.0, 0.0, 0.0),
):
    logging.getLogger(__name__).info(
        "Generating trajectory data for a charged particle using leapfrog..."
    )

    q_charge = 1.0
    m_mass = 1.0
    E_field = np.array(E_field, dtype=PHYSICS_DTYPE)
    B_field = np.array(B_field, dtype=PHYSICS_DTYPE)

    # Adaptive perpendicular velocity
    E_mag = float(np.linalg.norm(E_field))
    B_mag = float(np.linalg.norm(B_field)) + 1e-12
    v_perp_target = 0.8 * np.pi * E_mag / B_mag
    v_perp = float(np.clip(v_perp_target, 0.05, 0.30))
    initial_position = np.array([0.0, 0.0, 0.0], dtype=PHYSICS_DTYPE)
    initial_velocity = np.array([0.3, v_perp, 0.0], dtype=PHYSICS_DTYPE)

    initial_p_mech = m_mass * initial_velocity
    initial_A = get_vector_potential(initial_position, B_field).flatten()
    initial_p_can = initial_p_mech + q_charge * initial_A
    initial_state = np.concatenate((initial_position, initial_p_can))

    t_span = (0.0, t_end)
    n_steps = int(np.floor(t_end / timestep)) + 1
    t_eval = np.linspace(0.0, t_end, n_steps, dtype=PHYSICS_DTYPE)

    logger.error(
        f"Simulation time span: {t_span[0]} to {t_span[1]} s, dt = {timestep} s, "
        f"steps = {len(t_eval)}."
    )
    trajectory = integrate_leapfrog(
        partial(hamiltonian_dynamics, q_val=q_charge, m_val=m_mass, E_vec=E_field, B_vec=B_field),
        t_eval,
        initial_state,
    )

    solution_y = trajectory.T
    q_data = solution_y[:3, :].T.astype(PHYSICS_DTYPE)
    p_can_data = solution_y[3:, :].T.astype(PHYSICS_DTYPE)

    true_H_data = compute_true_hamiltonian(
        torch.from_numpy(q_data).float(),
        torch.from_numpy(p_can_data).float(),
        q_charge,
        m_mass,
        E_field,
        B_field,
    )

    # Derivative targets
    q_dot_p_can_dot_targets_list = []
    for i in range(len(t_eval)):
        Y_current = solution_y[:, i]
        dY_dt = hamiltonian_dynamics(t_eval[i], Y_current, q_charge, m_mass, E_field, B_field)
        q_dot_p_can_dot_targets_list.append(torch.from_numpy(dY_dt).float())
    q_dot_p_can_dot_targets = torch.stack(q_dot_p_can_dot_targets_list)

    qp_can_inputs = torch.from_numpy(np.concatenate((q_data, p_can_data), axis=1)).float()

    split_idx = int(0.8 * len(t_eval))
    training_data = TensorDataset(
        qp_can_inputs[:split_idx], q_dot_p_can_dot_targets[:split_idx], true_H_data[:split_idx]
    )
    test_data = TensorDataset(
        qp_can_inputs[split_idx:], q_dot_p_can_dot_targets[split_idx:], true_H_data[split_idx:]
    )

    logger.error(
        f"Generated {len(training_data)} training samples and {len(test_data)} test samples."
    )
    return training_data, test_data, t_eval, q_charge, m_mass, E_field, B_field, initial_velocity


def train(
    dataloader: torch.utils.data.DataLoader,
    model: HamiltonianNN,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    writer: SummaryWriter,
    epoch: int,
    hamiltonian_loss_weight: float,
    direction_loss_weight: float = DIRECTION_LOSS_WEIGHT,
) -> None:
    model.train()
    total_dynamics_loss = 0.0
    total_hamiltonian_loss = 0.0
    total_direction_loss = 0.0
    num_batches = 0
    dynamics_loss_function = nn.MSELoss()

    for batch_idx, (qp_can_inputs_batch, q_dot_p_can_dot_targets_batch, true_H_batch) in enumerate(
        dataloader
    ):
        qp_can_inputs_batch = qp_can_inputs_batch.to(device)
        q_dot_p_can_dot_targets_batch = q_dot_p_can_dot_targets_batch.to(device)
        true_H_batch = true_H_batch.to(device)

        q_batch = qp_can_inputs_batch[:, :3].clone().requires_grad_(True)
        p_can_batch = qp_can_inputs_batch[:, 3:].clone().requires_grad_(True)

        model_input = torch.cat((q_batch, p_can_batch), dim=1)
        H_pred = model(model_input)

        dq_dt_pred = torch.autograd.grad(
            H_pred.sum(), p_can_batch, create_graph=True, retain_graph=True
        )[0]
        dH_dq = torch.autograd.grad(H_pred.sum(), q_batch, create_graph=True, retain_graph=True)[0]
        dp_can_dt_pred = -dH_dq

        predicted_dynamics = torch.cat((dq_dt_pred, dp_can_dt_pred), dim=1)
        dynamics_loss = dynamics_loss_function(predicted_dynamics, q_dot_p_can_dot_targets_batch)
        hamiltonian_loss = hamiltonian_loss_function(H_pred.squeeze(), true_H_batch)

        # Direction penalty
        dq_true = q_dot_p_can_dot_targets_batch[:, :3]
        cos_sim = torch.nn.functional.cosine_similarity(
            dq_dt_pred.reshape(dq_dt_pred.size(0), -1),
            dq_true.reshape(dq_true.size(0), -1),
            dim=1,
            eps=1e-8,
        )
        direction_loss = torch.mean(1.0 - cos_sim)

        total_loss = (
            dynamics_loss
            + hamiltonian_loss_weight * hamiltonian_loss
            + direction_loss_weight * direction_loss
        )

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_MAX_NORM)
        optimizer.step()

        total_dynamics_loss += dynamics_loss.item()
        total_hamiltonian_loss += hamiltonian_loss.item()
        total_direction_loss += direction_loss.item()
        num_batches += 1

    avg_dynamics_loss = total_dynamics_loss / num_batches
    avg_hamiltonian_loss = total_hamiltonian_loss / num_batches
    avg_direction_loss = total_direction_loss / num_batches
    avg_total_loss = (
        avg_dynamics_loss
        + hamiltonian_loss_weight * avg_hamiltonian_loss
        + direction_loss_weight * avg_direction_loss
    )

    logger.error(
        f"Train - Dyn: {avg_dynamics_loss:.4f}, H: {avg_hamiltonian_loss:.4f}, "
        f"Dir: {avg_direction_loss:.4f}, Total: {avg_total_loss:.4f}"
    )
    writer.add_scalar("Loss/train_dynamics", avg_dynamics_loss, epoch)
    writer.add_scalar("Loss/train_hamiltonian", avg_hamiltonian_loss, epoch)
    writer.add_scalar("Loss/train_direction", avg_direction_loss, epoch)
    writer.add_scalar("Loss/train_total", avg_total_loss, epoch)


def test(
    dataloader: torch.utils.data.DataLoader,
    model: HamiltonianNN,
    device: torch.device,
    writer: SummaryWriter,
    epoch: int,
    hamiltonian_loss_weight: float,
) -> float:
    model.eval()
    total_testing_dynamics_loss: float = 0.0
    total_testing_hamiltonian_loss: float = 0.0
    num_batches: int = len(dataloader)
    dynamics_loss_function = nn.MSELoss()

    for qp_can_inputs_batch, q_dot_p_can_dot_targets_batch, true_H_batch in dataloader:
        qp_can_inputs_batch = qp_can_inputs_batch.to(device)
        q_dot_p_can_dot_targets_batch = qp_can_inputs_batch.new_tensor(
            q_dot_p_can_dot_targets_batch
        ).to(device)
        true_H_batch = true_H_batch.to(device)

        q_batch_test = qp_can_inputs_batch[:, :3].clone().requires_grad_(True)
        p_can_batch_test = qp_can_inputs_batch[:, 3:].clone().requires_grad_(True)

        model_input_test = torch.cat((q_batch_test, p_can_batch_test), dim=1)
        H_pred = model(model_input_test)

        dq_dt_pred_test = torch.autograd.grad(
            H_pred.sum(), p_can_batch_test, create_graph=False, retain_graph=True
        )[0]
        dH_dq_test = torch.autograd.grad(
            H_pred.sum(), q_batch_test, create_graph=False, retain_graph=False
        )[0]
        dp_can_dt_pred_test = -dH_dq_test

        predicted_dynamics_test = torch.cat((dq_dt_pred_test, dp_can_dt_pred_test), dim=1)

        with torch.no_grad():
            dynamics_loss = dynamics_loss_function(
                predicted_dynamics_test, q_dot_p_can_dot_targets_batch
            ).item()
            hamiltonian_loss = hamiltonian_loss_function(H_pred.squeeze(), true_H_batch).item()

            total_testing_dynamics_loss += dynamics_loss
            total_testing_hamiltonian_loss += hamiltonian_loss

    avg_testing_dynamics_loss = total_testing_dynamics_loss / num_batches
    avg_testing_hamiltonian_loss = total_testing_hamiltonian_loss / num_batches
    avg_total_loss = (
        avg_testing_dynamics_loss + hamiltonian_loss_weight * avg_testing_hamiltonian_loss
    )

    logger.error(
        f"Test - Dyn: {avg_testing_dynamics_loss:.4f}, "
        f"H: {avg_testing_hamiltonian_loss:.4f}, Total: {avg_total_loss:.4f}"
    )
    writer.add_scalar("Loss/test_dynamics", avg_testing_dynamics_loss, epoch)
    writer.add_scalar("Loss/test_hamiltonian", avg_testing_hamiltonian_loss, epoch)
    writer.add_scalar("Loss/test_total", avg_total_loss, epoch)

    return avg_total_loss


# Auxiliary functions
def get_predicted_dynamics(
    model: HamiltonianNN, qp_can_inputs: torch.Tensor, device: torch.device
) -> np.ndarray:
    model.eval()
    model.to(device)
    q_batch_grad = qp_can_inputs[:, :3].clone().detach().requires_grad_(True)
    p_can_batch_grad = qp_can_inputs[:, 3:].clone().detach().requires_grad_(True)
    model_input_for_grad = torch.cat((q_batch_grad, p_can_batch_grad), dim=1)
    H_for_grad = model(model_input_for_grad)
    dq_dt_pred = torch.autograd.grad(
        H_for_grad.sum(), p_can_batch_grad, create_graph=False, retain_graph=True
    )[0]
    dH_dq = torch.autograd.grad(
        H_for_grad.sum(), q_batch_grad, create_graph=False, retain_graph=False
    )[0]
    dp_can_dt_pred = -dH_dq
    predicted_dynamics = torch.cat((dq_dt_pred, dp_can_dt_pred), dim=1).cpu().numpy()
    return predicted_dynamics


def hnn_dynamics(t, y, model, device):
    model.eval()
    y_tensor = torch.from_numpy(y).float().to(device).requires_grad_(True)
    q = y_tensor[:3]
    p = y_tensor[3:]
    model_input = torch.cat((q, p)).unsqueeze(0)
    H = model(model_input)
    dq_dt = torch.autograd.grad(H.sum(), p, create_graph=False, retain_graph=True)[0]
    dH_dq = torch.autograd.grad(H.sum(), q, create_graph=False, retain_graph=False)[0]
    dp_dt = -dH_dq
    return torch.cat((dq_dt, dp_dt)).detach().cpu().numpy().flatten()


def reconstruct_trajectory_with_leapfrog(
    model: HamiltonianNN, y0: np.ndarray, t_eval: np.ndarray, device: torch.device
) -> np.ndarray:
    try:
        trajectory = integrate_leapfrog(
            partial(hnn_dynamics, model=model, device=device), t_eval, y0
        )
    except Exception as exc:
        logger.error(f"Leapfrog integration failed: {exc}")
        return np.full((len(t_eval), len(y0)), np.nan)
    return trajectory


def compute_time_to_tolerance(
    t_eval: np.ndarray, mse_over_time: np.ndarray, tolerance: float = 0.1
) -> float:
    exceed_indices = np.where(mse_over_time > tolerance)[0]
    if len(exceed_indices) > 0:
        first_exceed_index = exceed_indices[0]
        return t_eval[first_exceed_index]
    else:
        return t_eval[-1]


def _align_hamiltonians(H_pred: np.ndarray, H_true: np.ndarray, mode: str = "mean"):
    if mode == "none":
        return H_pred, H_true
    if mode == "first":
        delta = H_pred[0] - H_true[0]
    elif mode == "mean":
        delta = float(np.mean(H_pred - H_true))
    else:
        raise ValueError(f"Unknown align mode: {mode}")
    return H_pred - delta, H_true


def _maybe_decimate(x: np.ndarray, y: np.ndarray, max_points: int = 20000):
    n = len(x)
    if n <= max_points:
        return x, y
    step = int(np.ceil(n / max_points))
    if y.ndim == 1:
        return x[::step], y[::step]
    else:
        return x[::step], y[::step, ...]


# Plotting & logging
def generate_and_log_plots(
    coords_pred: np.ndarray,
    coords_true: np.ndarray,
    H_pred: np.ndarray,
    H_true: np.ndarray,
    B_field: np.ndarray,
    E_field: np.ndarray,
    qp_pred: typing.Optional[np.ndarray] = None,
    qp_true: typing.Optional[np.ndarray] = None,
    h_true_offset: float = 0.0,
    h_pred_offset: float = 0.0,
    h_align_mode: str = "mean",
    output_dir: str = "artifacts",
    t_axis: typing.Optional[np.ndarray] = None,
    time_to_tolerance: typing.Optional[float] = None,
    *,
    x_mode: str = "index",
):
    os.makedirs(output_dir, exist_ok=True)

    # Field labels and slugs
    E = np.asarray(E_field, dtype=float)
    names = ("E_x", "E_y", "E_z")
    parts = [f"{n}={E[i]:g}" for i, n in enumerate(names) if abs(E[i]) > 1e-12]
    field_label = ", ".join(parts) if parts else "E=0"
    slug = "_".join(s.replace("=", "") for s in parts) if parts else "E0"  # <- FIX

    B_mag = float(np.linalg.norm(np.asarray(B_field, dtype=float)))
    B_label = f"{B_mag:g}"

    # Trajectories 2D
    plt.figure(figsize=(6, 6))
    qx_t, qy_t = coords_true[:, 0], coords_true[:, 1]
    qx_p, qy_p = coords_pred[:, 0], coords_pred[:, 1]
    plt.plot(qx_t, qy_t, label="Ground truth", linewidth=1.4, alpha=0.95)
    plt.plot(qx_p, qy_p, label="HNN prediction", linewidth=1.2, alpha=0.9)

    plt.scatter(qx_t[0], qy_t[0], c="k", s=24, marker="o", zorder=5)
    plt.scatter(qx_t[-1], qy_t[-1], c="k", s=24, marker="x", zorder=5)
    plt.scatter(qx_p[0], qy_p[0], c="r", s=22, marker="o", zorder=5)
    plt.scatter(qx_p[-1], qy_p[-1], c="r", s=22, marker="x", zorder=5)

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Trajectory comparison")
    ax = plt.gca()
    try:
        ax.set_box_aspect(1)
    except Exception:
        ax.set_aspect("equal", adjustable="box")

    # Kwadratowe limity: ten sam zakres po obu osiach
    xmin = min(qx_t.min(), qx_p.min())
    xmax = max(qx_t.max(), qx_p.max())
    ymin = min(qy_t.min(), qy_p.min())
    ymax = max(qy_t.max(), qy_p.max())
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    half = 0.55 * max(xmax - xmin, ymax - ymin) + 1e-12  # mały padding
    plt.xlim(cx - half, cx + half)
    plt.ylim(cy - half, cy + half)
    plt.legend()
    traj2d_path = os.path.join(output_dir, f"trajectory_xy_{slug}_B{B_label}.png")
    plt.savefig(traj2d_path)
    plt.close()
    try:
        mlflow.log_artifact(traj2d_path)
    except Exception:
        pass

    # Phase space plots
    if qp_pred is not None and qp_true is not None:
        labels = [("x", 0), ("y", 1), ("z", 2)]
        for axis_label, idx in labels:
            q_true = qp_true[:, idx]
            p_true = qp_true[:, 3 + idx]
            q_pred = qp_pred[:, idx]
            p_pred = qp_pred[:, 3 + idx]

            plt.figure(figsize=(6, 6))
            plt.plot(q_true, p_true, label="Ground truth", linewidth=1.3)
            plt.plot(q_pred, p_pred, label=f"HNN prediction ({field_label})", linewidth=1.3)

            plt.scatter(q_true[0], p_true[0], c="k", s=18)
            plt.scatter(q_pred[0], p_pred[0], c="r", s=18)

            plt.xlabel(f"$q_{axis_label}$")
            plt.ylabel(f"$p_{axis_label}$")
            plt.title(
                f"Phase space: ($q_{axis_label}$, $p_{axis_label}$)  {field_label}, |B|={B_label}"
            )
            plt.legend()

            fpath = os.path.join(
                output_dir, f"phase_space_2d_q{axis_label}_p{axis_label}_{slug}_B{B_label}.png"
            )
            plt.savefig(fpath)
            plt.close()
            try:
                mlflow.log_artifact(fpath)
            except Exception:
                pass


def make_combined_plots(
    runs: dict[str, dict[str, np.ndarray]],
    output_dir: str = "artifacts",
    add_hamiltonian_error_plot: bool = True,
):
    """Constant color map per E configuration."""
    import math
    import re

    os.makedirs(output_dir, exist_ok=True)

    # Color map per configuration
    keys = sorted(runs.keys())
    base_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = {k: base_colors[i % len(base_colors)] for i, k in enumerate(keys)}

    def _legend_label_for_E(k: str) -> str:
        """Compute |E| from key and return legend label."""
        if k == "E0":
            e_mag = 0.0
        else:
            ex = ey = ez = 0.0
            for axis, val in re.findall(r"E_([xyz])([+-]?\d*\.?\d+(?:e[+-]?\d+)?)", k):
                v = float(val)
                if axis == "x":
                    ex = v
                elif axis == "y":
                    ey = v
                else:
                    ez = v
            e_mag = math.sqrt(ex * ex + ey * ey + ez * ez)
        return f"HNN prediction (E={e_mag:g}V)"

    # Hamiltonian plot (aligned)
    plt.figure(figsize=(7.5, 4.5))

    if keys:
        k0 = keys[0]
        plt.plot(
            runs[k0]["x_index"],
            runs[k0]["H_true_aligned"],
            label="Ground truth",
            linewidth=1.3,
            color="black",
        )

    # HNN predictions
    for k in keys:
        s = runs[k]
        plt.plot(
            s["x_index"],
            s["H_pred_aligned"],
            linewidth=1.2,
            color=color_map[k],
            label=_legend_label_for_E(k),
        )

    plt.xlabel("Timestep")
    plt.ylabel("Hamiltonian")
    plt.title("Total energy")
    plt.legend()
    pA = os.path.join(output_dir, "combined_hamiltonian_aligned_true_pred.png")
    plt.savefig(pA)
    plt.close()
    try:
        mlflow.log_artifact(pA)
    except Exception:
        pass

    plt.figure(figsize=(7.5, 4.5))
    for k in keys:
        s = runs[k]
        plt.plot(
            s["x_index"],
            s["mse_over_time"],
            linewidth=1.2,
            color=color_map[k],
            label=_legend_label_for_E(k),
        )
    plt.xlabel("Timestep")
    plt.ylabel("MSE(q_true, q_pred)")
    plt.title("MSE between positions")
    plt.legend()
    pB = os.path.join(output_dir, "combined_mse_positions.png")
    plt.savefig(pB)
    plt.close()
    try:
        mlflow.log_artifact(pB)
    except Exception:
        pass

    if add_hamiltonian_error_plot:
        plt.figure(figsize=(7.5, 4.5))
        for k in keys:
            s = runs[k]
            plt.plot(
                s["x_index"],
                np.abs(s["dH"]),
                linewidth=1.2,
                color=color_map[k],
                label=_legend_label_for_E(k),
            )
        plt.xlabel("Timestep")
        plt.ylabel("|H_pred − H_true|")
        plt.title("Hamiltonian absolute error")
        plt.legend()
        pC = os.path.join(output_dir, "combined_hamiltonian_abs_error.png")
        plt.savefig(pC)
        plt.close()
        try:
            mlflow.log_artifact(pC)
        except Exception:
            pass


def reset_artifacts_dir(path: str = "artifacts"):
    if os.path.isdir(path):
        try:
            shutil.rmtree(path)
        except Exception as e:
            logger.warning(f"Could not remove artifacts dir: {e}")
    try:
        os.makedirs(path, exist_ok=True)
    except Exception as e:
        logger.warning(f"Could not create artifacts dir: {e}")


def ml_main(
    epochs: int,
    learning_rate: float,
    batch_size: int,
    optimizer: str,
    hnn_hidden_dim: int,
    timestamp_str: str,
    timestep: float,
    t_end: float,
    trial: typing.Optional[optuna.trial.Trial] = None,
    hamiltonian_loss_weight: float = 0.5,
    *,
    E_field_vec: typing.Sequence[float] = (0.0, 1.0, 0.0),
    B_field_vec: typing.Sequence[float] = (0.0, 0.0, 0.0),
    series_sink: typing.Optional[dict] = None,
) -> tuple[MLResultDict, typing.Any]:
    total_start_time: float = time.time()

    training_data, test_data, t_eval, q_charge, m_mass, E_field, B_field, init_v = (
        load_trajectory_data(
            t_end=t_end, timestep=timestep, E_field=E_field_vec, B_field=B_field_vec
        )
    )

    sample_input = training_data[0][0].reshape(1, -1)

    train_dataloader = DataLoader(
        training_data, batch_size=batch_size, shuffle=True, pin_memory=True
    )
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, pin_memory=True)

    device_name = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    logger.error(f"Using device: {device}")

    model = HamiltonianNN(hidden_dim=hnn_hidden_dim, q_charge=q_charge, m_mass=m_mass).to(device)

    if optimizer == "SGD":
        optimizer_instance = torch.optim.SGD(model.parameters(), lr=learning_rate)
    elif optimizer == "Adam":
        optimizer_instance = torch.optim.Adam(model.parameters(), lr=learning_rate)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")

    writer = SummaryWriter(log_dir="/home/jovyan/logs/tb-ele01")
    writer.add_graph(model, sample_input.to(device))

    training_start_time: float = time.time()

    # --- Trening/Test ---
    for epoch in range(epochs):
        logger.error(f"Epoch {epoch + 1}/{epochs}")
        writer.add_scalar("Loss/ham_weight", float(hamiltonian_loss_weight), epoch)
        train(
            train_dataloader,
            model,
            optimizer_instance,
            device,
            writer,
            epoch,
            hamiltonian_loss_weight=hamiltonian_loss_weight,
            direction_loss_weight=DIRECTION_LOSS_WEIGHT,
        )
        testing_loss = test(
            test_dataloader,
            model,
            device,
            writer,
            epoch,
            hamiltonian_loss_weight=hamiltonian_loss_weight,
        )

    writer.close()
    training_end_time: float = time.time()

    # Eval
    model.eval()
    train_inputs, _, _ = training_data.tensors
    test_inputs, _, _ = test_data.tensors

    split_idx = len(train_inputs)
    t_eval_test = t_eval[split_idx:]

    y0_test = test_inputs[0].cpu().numpy()

    pred_qp_can_traj_test = reconstruct_trajectory_with_leapfrog(
        model, y0_test, t_eval_test, device
    )  # [T_test, 6]

    T_test = min(len(test_inputs), len(pred_qp_can_traj_test))
    qp_can_true_test = test_inputs[:T_test].cpu().numpy()
    qp_can_pred_test = pred_qp_can_traj_test[:T_test, :]
    coords_true = qp_can_true_test[:, :3]
    coords_pred = qp_can_pred_test[:, :3]

    # MSE
    mse_over_time = np.mean((coords_true - coords_pred) ** 2, axis=1)
    timesteps_idx = np.arange(T_test, dtype=int)
    time_to_tolerance = compute_time_to_tolerance(timesteps_idx, mse_over_time, tolerance=0.01)
    trajectory_mse_max = float(np.max(mse_over_time)) if mse_over_time.size else float("nan")

    # GT Hamiltonians
    H_pred_test_on_GT = (
        model(torch.from_numpy(qp_can_true_test).float().to(device))
        .cpu()
        .detach()
        .numpy()
        .flatten()
    )
    H_true_test_t = torch.from_numpy(qp_can_true_test[:, :3]).float()
    H_true_test_p = torch.from_numpy(qp_can_true_test[:, 3:]).float()
    H_true_test = (
        compute_true_hamiltonian(H_true_test_t, H_true_test_p, q_charge, m_mass, E_field, B_field)
        .numpy()
        .flatten()
    )

    if DEBUG_HAMILTONIAN:
        kin, pot = decompose_true_hamiltonian(
            H_true_test_t, H_true_test_p, q_charge, m_mass, E_field, B_field
        )
        logger.error(
            f"[DIAG] H_true min/max/mean = {H_true_test.min():.6g} / "
            f"{H_true_test.max():.6g} / {H_true_test.mean():.6g} | "
            f"Kinetic min/max/mean = {kin.min():.6g} / {kin.max():.6g} / {kin.mean():.6g} | "
            f"Potential min/max/mean = {pot.min():.6g} / {pot.max():.6g} / {pot.mean():.6g}"
        )

    hamiltonian_error = float(np.mean((H_pred_test_on_GT - H_true_test) ** 2))

    # Test Hamiltonians
    H_pred_on_pred_traj = (
        model(torch.from_numpy(qp_can_pred_test).float().to(device))
        .cpu()
        .detach()
        .numpy()
        .flatten()
    )
    H_true_on_pred_traj = (
        compute_true_hamiltonian(
            torch.from_numpy(qp_can_pred_test[:, :3]).float(),
            torch.from_numpy(qp_can_pred_test[:, 3:]).float(),
            q_charge,
            m_mass,
            E_field,
            B_field,
        )
        .numpy()
        .flatten()
    )
    hamiltonian_mse_on_pred_traj = float(np.mean((H_pred_on_pred_traj - H_true_on_pred_traj) ** 2))

    # Test Drift
    true_H_start = float(H_true_test[0])
    true_H_end = float(H_true_test[-1])
    hamiltonian_drift = float(np.abs(true_H_end - true_H_start))
    pred_H_start = float(H_pred_test_on_GT[0])
    pred_H_end = float(H_pred_test_on_GT[-1])
    hamiltonian_drift_pred = float(np.abs(pred_H_end - pred_H_start))

    generate_and_log_plots(
        coords_pred=coords_pred,
        coords_true=coords_true,
        H_pred=H_pred_test_on_GT,
        H_true=H_true_test,
        B_field=B_field,
        E_field=E_field,
        qp_pred=qp_can_pred_test,
        qp_true=qp_can_true_test,
        h_true_offset=0.0,
        h_pred_offset=0.0,
        h_align_mode="mean",
        output_dir="artifacts",
        t_axis=None,
        time_to_tolerance=time_to_tolerance,
        x_mode="index",
    )

    E = np.asarray(E_field, dtype=float)
    names = ("E_x", "E_y", "E_z")
    parts = [f"{n}={E[i]:g}" for i, n in enumerate(names) if abs(E[i]) > 1e-12]
    legend_slug = "_".join(s.replace("=", "") for s in parts) if parts else "E0"  # <- FIX

    H_pred_aligned, H_true_aligned = _align_hamiltonians(
        H_pred_test_on_GT, H_true_test, mode="mean"
    )
    dH_full = H_pred_aligned - H_true_aligned
    eps = 1e-12
    rel_err_full = np.abs(dH_full) / np.maximum(np.abs(H_true_aligned), eps)
    if series_sink is not None:
        series_sink[legend_slug] = {
            "x_index": np.arange(T_test, dtype=int),
            "H_true_aligned": H_true_aligned,
            "H_pred_aligned": H_pred_aligned,
            "dH": dH_full,
            "rel_err": rel_err_full,
            "mse_over_time": mse_over_time,
        }

    total_end_time: float = time.time()

    result: MLResultDict = {
        "device": "cpu" if str(device) == "cpu" else "gpu",
        "training_time_s": round(training_end_time - training_start_time, 2),
        "total_run_time_s": round(total_end_time - total_start_time, 2),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "optimizer": optimizer,
        "hnn_hidden_dim": hnn_hidden_dim,
        "final_test_loss_mse": testing_loss,
        "time_to_tolerance": time_to_tolerance,
        "hamiltonian_error": hamiltonian_error,
        "trajectory_mse_max": trajectory_mse_max,
        "hamiltonian_drift": hamiltonian_drift,
        "hamiltonian_drift_pred": hamiltonian_drift_pred,
        "hamiltonian_mse_on_pred_traj": hamiltonian_mse_on_pred_traj,
        "E_x": float(E_field[0]),
        "E_y": float(E_field[1]),
        "E_z": float(E_field[2]),
        "B_x": float(B_field[0]),
        "B_y": float(B_field[1]),
        "B_z": float(B_field[2]),
        "init_vx": float(init_v[0]),
        "init_vy": float(init_v[1]),
        "init_vz": float(init_v[2]),
    }

    return result, model


def objective_function_for_dask_worker(
    trial: optuna.trial.Trial, mlflow_project_id: str, mlflow_tracking_token: str
) -> float:
    os.environ["MLFLOW_TRACKING_URI"] = (
        f"https://projects.task.gda.pl/api/v4/projects/{mlflow_project_id}/ml/mlflow/"
    )
    os.environ["MLFLOW_TRACKING_TOKEN"] = mlflow_tracking_token

    optuna_mlflow_experiment_name = "staticfields-E01"
    mlflow.set_experiment(optuna_mlflow_experiment_name)

    epochs = trial.suggest_int("epochs", 40, 60)
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1.2e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [128, 256])
    optimizer = trial.suggest_categorical("optimizer", ["Adam"])
    hnn_hidden_dim = trial.suggest_categorical("hnn_hidden_dim", [256])
    hamiltonian_loss_weight = trial.suggest_float("hamiltonian_loss_weight", 0.03, 0.1, log=True)

    fixed_timestep = 1e-3
    t_end = 10.0
    E_values = [0.5, 1, 2, 3]

    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    init_db()

    with mlflow.start_run(run_name=f"trial_{trial.number}_{timestamp_str}") as run:
        reset_artifacts_dir("artifacts")

        run_id = run.info.run_id
        trial.set_user_attr("mlflow_run_id", run_id)

        mlflow.log_params(
            {
                "optuna/epochs": epochs,
                "optuna/learning_rate": learning_rate,
                "optuna/batch_size": batch_size,
                "optuna/optimizer": optimizer,
                "optuna/hnn_hidden_dim": hnn_hidden_dim,
                "optuna/hamiltonian_loss_weight": hamiltonian_loss_weight,
                "t_end": t_end,
                "timestep": fixed_timestep,
                "E_values_x": ",".join(str(e) for e in E_values),
                "B_fixed_z": 0.0,
            }
        )
        mlflow.set_tag("optuna_study_name", trial.study.study_name)

        series_map: dict[str, dict[str, np.ndarray]] = {}
        losses = []

        for Ex in E_values:
            E_vec = (Ex, 0.0, 0.0)
            B_vec = (0.0, 0.0, 0.0)

            result, model = ml_main(
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                optimizer=optimizer,
                hnn_hidden_dim=hnn_hidden_dim,
                timestamp_str=timestamp_str,
                timestep=fixed_timestep,
                t_end=t_end,
                trial=trial,
                hamiltonian_loss_weight=hamiltonian_loss_weight,
                E_field_vec=E_vec,
                B_field_vec=B_vec,
                series_sink=series_map,
            )
            losses.append(result["final_test_loss_mse"])

            insert_run_minimal(
                t_end=t_end,
                timestep=fixed_timestep,
                epochs=epochs,
                learning_rate=learning_rate,
                batch_size=batch_size,
                optimizer=optimizer,
                hnn_hidden_dim=hnn_hidden_dim,
                final_test_loss_mse=result["final_test_loss_mse"],
                time_to_tolerance=result["time_to_tolerance"],
                hamiltonian_error=result["hamiltonian_error"],
                trajectory_mse_max=result["trajectory_mse_max"],
                hamiltonian_drift=result["hamiltonian_drift"],
                hamiltonian_drift_pred=result["hamiltonian_drift_pred"],
                hamiltonian_loss_weight=hamiltonian_loss_weight,
                E_x=result["E_x"],
                E_y=result["E_y"],
                E_z=result["E_z"],
                B_x=result["B_x"],
                B_y=result["B_y"],
                B_z=result["B_z"],
                init_vx=result["init_vx"],
                init_vy=result["init_vy"],
                init_vz=result["init_vz"],
            )

            mlflow.log_metrics(
                {f"{k}_Ex{Ex:g}": v for k, v in result.items() if isinstance(v, (int, float))}
            )

        if len(series_map) > 0:
            make_combined_plots(series_map, output_dir="artifacts")
        else:
            logger.warning("series_map is empty — skipping combined plots.")

        return losses[-1] if len(losses) > 0 else float("nan")
