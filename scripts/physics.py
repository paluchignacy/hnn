from typing import Callable, Tuple

import numpy as np
import torch

PHYSICS_DTYPE = np.float64


def get_vector_potential(q: np.ndarray, B_vec: np.ndarray) -> np.ndarray:
    """
    Symmetric gauge for uniform B: A = 0.5 * (B x r).
    q: [N,3] lub [3], B_vec: [3]
    """
    q = np.atleast_2d(q).astype(PHYSICS_DTYPE)
    B = np.asarray(B_vec, dtype=PHYSICS_DTYPE).reshape(1, 3)
    B_b = np.broadcast_to(B, q.shape)
    A = 0.5 * np.cross(B_b, q)
    return A


def hamiltonian_dynamics(
    t: float, Y: np.ndarray, q_val: float, m_val: float, E_vec: np.ndarray, B_vec: np.ndarray
) -> np.ndarray:
    """
    ODE for charged particle in electromagnetic fields using canonical coordinates.

    dq/dt = ∂H/∂p_can = p_mech/m = (p_can - q*A)/m
    dp_can/dt = -∂H/∂q = q*(E + v × B)
    """
    q_vec = Y[:3]
    p_can_vec = Y[3:]
    A_vec = get_vector_potential(q_vec, B_vec).reshape(-1)
    p_mech_vec = p_can_vec - q_val * A_vec
    v_vec = p_mech_vec / m_val
    dq_dt = v_vec
    dp_can_dt = q_val * (np.asarray(E_vec) + np.cross(v_vec, np.asarray(B_vec)))
    return np.concatenate((dq_dt, dp_can_dt))


def integrate_leapfrog(
    dynamics_fn: Callable[[float, np.ndarray], np.ndarray], t_eval: np.ndarray, y0: np.ndarray
) -> np.ndarray:
    """
    Symplectic leapfrog (kick-drift-kick / Stormer-Verlet) integration of
    Hamilton's equations y = (q, p). Requires dynamics_fn(t, y) to return the
    concatenated (dq/dt, dp/dt) and the state to split evenly into q/p halves.

    Unlike RK45, the step is fixed (taken from t_eval) rather than adaptive.
    For velocity-independent forces (dp/dt depends only on q -- e.g. a
    uniform E field with B=0, what HNN.objective_function's E-sweep uses)
    this is a genuine symplectic integrator and holds energy essentially
    constant over long trajectories instead of drifting.

    KNOWN LIMITATION: for velocity-dependent forces (dp/dt also depends on
    p/velocity -- any nonzero B, via the v x B Lorentz term) this
    kick-drift-kick form is NOT symplectic. Kinetic energy grows without
    bound over long integrations or coarse timesteps, even though the true
    physics conserves it exactly (a magnetic field does no work). It's
    accurate for short B-field runs at small timestep (see
    tests/test_physics.py), but a scheme designed for velocity-dependent
    forces (e.g. the Boris pusher) would be needed for long-duration or
    large-|B| trajectories. See CLAUDE.md "Known open items".
    """
    n_steps = len(t_eval)
    half = len(y0) // 2
    y = np.empty((n_steps, len(y0)), dtype=y0.dtype)
    y[0] = y0

    for i in range(n_steps - 1):
        t = t_eval[i]
        dt = t_eval[i + 1] - t
        q, p = y[i, :half], y[i, half:]

        dp_dt = dynamics_fn(t, y[i])[half:]
        p_half = p + 0.5 * dt * dp_dt

        dq_dt = dynamics_fn(t + 0.5 * dt, np.concatenate((q, p_half)))[:half]
        q_next = q + dt * dq_dt

        dp_dt_end = dynamics_fn(t + dt, np.concatenate((q_next, p_half)))[half:]
        p_next = p_half + 0.5 * dt * dp_dt_end

        y[i + 1] = np.concatenate((q_next, p_next))

    return y


def compute_true_hamiltonian(
    q_tensor: torch.Tensor,
    p_can_tensor: torch.Tensor,
    q_charge: float,
    m_mass: float,
    E_field: np.ndarray,
    B_field: np.ndarray,
) -> torch.Tensor:
    """
    Compute true Hamiltonian: H(q,p_can) = (p_can - q*A(q))^2/(2m) + q*phi(q)
    where phi(q) = -E·q (scalar potential for uniform E field).

    Calculations in float64 for numerical stability.
    """
    q = q_tensor.detach().cpu().numpy().astype(PHYSICS_DTYPE)
    p_can = p_can_tensor.detach().cpu().numpy().astype(PHYSICS_DTYPE)
    E = np.asarray(E_field, dtype=PHYSICS_DTYPE)
    B = np.asarray(B_field, dtype=PHYSICS_DTYPE)

    A = get_vector_potential(q, B)
    p_mech = p_can - q_charge * A
    kinetic_energy = 0.5 * np.sum(p_mech**2, axis=1) / m_mass
    phi_q = -(E[0] * q[:, 0] + E[1] * q[:, 1] + E[2] * q[:, 2])
    H_values = kinetic_energy + q_charge * phi_q
    return torch.from_numpy(H_values.astype(np.float32))


def decompose_true_hamiltonian(
    q_tensor: torch.Tensor,
    p_can_tensor: torch.Tensor,
    q_charge: float,
    m_mass: float,
    E_field: np.ndarray,
    B_field: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Decompose Hamiltonian into kinetic and potential energy components.
    Returns (kinetic_energy, potential_energy).
    """
    q = q_tensor.detach().cpu().numpy().astype(PHYSICS_DTYPE)
    p_can = p_can_tensor.detach().cpu().numpy().astype(PHYSICS_DTYPE)
    E = np.asarray(E_field, dtype=PHYSICS_DTYPE)
    B = np.asarray(B_field, dtype=PHYSICS_DTYPE)
    A = get_vector_potential(q, B)
    p_mech = p_can - q_charge * A
    kinetic = 0.5 * np.sum(p_mech**2, axis=1) / m_mass
    potential = q_charge * (-(E[0] * q[:, 0] + E[1] * q[:, 1] + E[2] * q[:, 2]))
    return kinetic, potential


def compute_canonical_momentum(
    position: np.ndarray, velocity: np.ndarray, q_charge: float, m_mass: float, B_field: np.ndarray
) -> np.ndarray:
    """
    Convert mechanical momentum to canonical momentum.
    p_can = m*v + q*A(r)
    """
    p_mech = m_mass * velocity
    A = get_vector_potential(position, B_field).reshape(-1)
    p_can = p_mech + q_charge * A
    return p_can


def compute_mechanical_momentum(
    p_can: np.ndarray, position: np.ndarray, q_charge: float, B_field: np.ndarray
) -> np.ndarray:
    """
    Convert canonical momentum to mechanical momentum.
    p_mech = p_can - q*A(r)
    """
    A = get_vector_potential(position, B_field).reshape(-1)
    p_mech = p_can - q_charge * A
    return p_mech


def compute_velocity_from_canonical(
    p_can: np.ndarray, q_charge: float, m_mass: float, B_field: np.ndarray, position: np.ndarray
) -> np.ndarray:
    """
    Compute velocity from canonical momentum.
    v = (p_can - q*A(r))/m
    """
    p_mech = compute_mechanical_momentum(p_can, position, q_charge, B_field)
    return p_mech / m_mass


def lorentz_force(
    velocity: np.ndarray, E_field: np.ndarray, B_field: np.ndarray, q_charge: float = 1.0
) -> np.ndarray:
    """
    Compute Lorentz force: F = q*(E + v × B)
    """
    E = np.asarray(E_field, dtype=PHYSICS_DTYPE)
    B = np.asarray(B_field, dtype=PHYSICS_DTYPE)
    v = np.asarray(velocity, dtype=PHYSICS_DTYPE)
    return q_charge * (E + np.cross(v, B))


def cyclotron_frequency(B_magnitude: float, q_charge: float = 1.0, m_mass: float = 1.0) -> float:
    """
    Compute cyclotron (Larmor) frequency: ω = q*B/m
    """
    return q_charge * B_magnitude / m_mass


def drift_velocity(E_field: np.ndarray, B_field: np.ndarray) -> np.ndarray:
    """
    Compute E×B drift velocity: v_d = (E × B) / B²
    """
    E = np.asarray(E_field, dtype=PHYSICS_DTYPE)
    B = np.asarray(B_field, dtype=PHYSICS_DTYPE)
    B_mag_sq = np.sum(B**2)
    if B_mag_sq < 1e-12:
        return np.zeros(3, dtype=PHYSICS_DTYPE)
    return np.cross(E, B) / B_mag_sq
