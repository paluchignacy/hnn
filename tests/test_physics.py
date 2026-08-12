import numpy as np
import pytest
import torch
from physics import (
    compute_canonical_momentum,
    compute_mechanical_momentum,
    compute_true_hamiltonian,
    compute_velocity_from_canonical,
    cyclotron_frequency,
    decompose_true_hamiltonian,
    drift_velocity,
    get_vector_potential,
    hamiltonian_dynamics,
    integrate_leapfrog,
    lorentz_force,
)
from scipy.integrate import solve_ivp

# get_vector_potential


def test_get_vector_potential_known_cross_product():
    q = np.array([1.0, 0.0, 0.0])
    B = np.array([0.0, 0.0, 1.0])
    A = get_vector_potential(q, B)
    np.testing.assert_allclose(A, [[0.0, 0.5, 0.0]])


def test_get_vector_potential_zero_field_is_zero():
    q = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = np.array([0.0, 0.0, 0.0])
    A = get_vector_potential(q, B)
    np.testing.assert_allclose(A, np.zeros((2, 3)))


def test_get_vector_potential_batched_matches_single():
    B = np.array([0.1, -0.2, 0.3])
    q_batch = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
    A_batch = get_vector_potential(q_batch, B)
    for i in range(len(q_batch)):
        A_single = get_vector_potential(q_batch[i], B)
        np.testing.assert_allclose(A_batch[i], A_single[0])


# hamiltonian_dynamics


def test_hamiltonian_dynamics_pure_e_field_no_b():
    q_val, m_val = 1.0, 1.0
    E_vec = np.array([2.0, -1.0, 0.5])
    B_vec = np.array([0.0, 0.0, 0.0])
    q_pos = np.array([0.3, 0.1, -0.2])
    p_can = np.array([0.5, -0.4, 0.1])
    Y = np.concatenate((q_pos, p_can))

    dY_dt = hamiltonian_dynamics(0.0, Y, q_val, m_val, E_vec, B_vec)

    # A = 0 everywhere when B = 0, so dq/dt = p_can / m and dp_can/dt = q * E
    np.testing.assert_allclose(dY_dt[:3], p_can / m_val)
    np.testing.assert_allclose(dY_dt[3:], q_val * E_vec)


def test_hamiltonian_dynamics_matches_lorentz_force():
    """dp_can/dt from the ODE RHS must agree with the independently
    implemented lorentz_force for the same velocity."""
    q_val, m_val = 1.5, 2.0
    E_vec = np.array([0.1, 0.2, -0.3])
    B_vec = np.array([0.0, 0.0, 0.7])
    q_pos = np.array([0.3, -0.1, 0.2])
    p_can = np.array([0.6, 0.2, -0.1])
    Y = np.concatenate((q_pos, p_can))

    dY_dt = hamiltonian_dynamics(0.0, Y, q_val, m_val, E_vec, B_vec)
    v = dY_dt[:3]

    expected_force = lorentz_force(v, E_vec, B_vec, q_charge=q_val)
    np.testing.assert_allclose(dY_dt[3:], expected_force)


# integrate_leapfrog


def test_integrate_leapfrog_zero_force_is_straight_line():
    """With E = B = 0, dp/dt = 0, so leapfrog should be exact for straight-
    line motion regardless of step size."""
    q_val, m_val = 1.0, 1.0
    E_vec = np.array([0.0, 0.0, 0.0])
    B_vec = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.3, -0.2, 0.1])
    y0 = np.concatenate((np.zeros(3), v0 * m_val))

    t_eval = np.linspace(0.0, 5.0, 51)
    traj = integrate_leapfrog(
        lambda t, y: hamiltonian_dynamics(t, y, q_val, m_val, E_vec, B_vec), t_eval, y0
    )

    expected_q = np.outer(t_eval, v0)
    np.testing.assert_allclose(traj[:, :3], expected_q, atol=1e-10)


def test_integrate_leapfrog_conserves_energy_for_e_field_only():
    """B=0 is what HNN.objective_function's E-sweep actually uses in
    production. dp_can/dt then depends only on q (not on p/velocity), so
    the kick-drift-kick scheme is a genuine symplectic Stormer-Verlet and
    total energy (kinetic + potential) should stay essentially constant
    over a long run."""
    q_val, m_val = 1.0, 1.0
    E_vec = np.array([0.5, 0.0, 0.0])
    B_vec = np.array([0.0, 0.0, 0.0])
    v0 = np.array([0.3, 0.2, 0.0])
    y0 = np.concatenate((np.zeros(3), v0 * m_val))

    t_eval = np.linspace(0.0, 50.0, 20000)
    traj = integrate_leapfrog(
        lambda t, y: hamiltonian_dynamics(t, y, q_val, m_val, E_vec, B_vec), t_eval, y0
    )

    q_tensor = torch.from_numpy(traj[:, :3]).float()
    p_tensor = torch.from_numpy(traj[:, 3:]).float()
    H = compute_true_hamiltonian(q_tensor, p_tensor, q_val, m_val, E_vec, B_vec).numpy()

    np.testing.assert_allclose(H, H[0], atol=1e-3)


def test_integrate_leapfrog_matches_high_precision_reference_short_run():
    """For a short run at a small timestep, leapfrog should track a
    high-precision adaptive RK45 reference closely, in both the E-only and
    combined E+B cases -- this is what the production defaults documented
    in CLAUDE.md (timestep=1e-3, t_end=10, --B 0 0 1) actually rely on."""
    q_val, m_val = 1.0, 1.0
    E_vec = np.array([1.0, 0.0, 0.0])
    B_vec = np.array([0.0, 0.0, 1.0])
    y0 = np.concatenate((np.zeros(3), np.array([0.3, 0.2, 0.0])))

    t_end = 10.0
    timestep = 1e-3
    n_steps = int(np.floor(t_end / timestep)) + 1
    t_eval = np.linspace(0.0, t_end, n_steps)

    traj = integrate_leapfrog(
        lambda t, y: hamiltonian_dynamics(t, y, q_val, m_val, E_vec, B_vec), t_eval, y0
    )

    ref = solve_ivp(
        lambda t, y: hamiltonian_dynamics(t, y, q_val, m_val, E_vec, B_vec),
        (0.0, t_end),
        y0,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )

    np.testing.assert_allclose(traj[-1, :3], ref.y[:3, -1], atol=5e-3)


def test_integrate_leapfrog_kinetic_energy_diverges_for_long_b_field_runs():
    """KNOWN LIMITATION (see CLAUDE.md "Known open items"): for a
    velocity-dependent force (any nonzero B), this kick-drift-kick scheme
    is NOT symplectic -- unlike the true physics, where a magnetic field
    does no work and speed is exactly conserved (verified independently
    here against a high-precision RK45 reference), leapfrog's kinetic
    energy grows without bound over long integrations. This test pins that
    behavior so a future fix (e.g. a Boris pusher) is a visible, deliberate
    change to this test, not a silent regression the other way."""
    q_val, m_val = 1.0, 1.0
    Bz = 1.0
    B_vec = np.array([0.0, 0.0, Bz])
    E_vec = np.array([0.0, 0.0, 0.0])
    v_perp = 0.2
    y0 = np.concatenate((np.zeros(3), np.array([v_perp, 0.0, 0.0])))

    n_periods = 200
    period = 2 * np.pi / cyclotron_frequency(Bz, q_val, m_val)
    steps_per_period = 200  # coarser than the CLAUDE.md-documented defaults
    t_eval = np.linspace(0.0, n_periods * period, n_periods * steps_per_period)

    ref = solve_ivp(
        lambda t, y: hamiltonian_dynamics(t, y, q_val, m_val, E_vec, B_vec),
        (0.0, t_eval[-1]),
        y0,
        method="RK45",
        rtol=1e-10,
        atol=1e-12,
    )
    ref_speed_end = np.linalg.norm(ref.y[3:, -1] / m_val)
    # True physics: magnetic force does no work, speed is unchanged.
    assert ref_speed_end == pytest.approx(v_perp, rel=1e-6)

    traj = integrate_leapfrog(
        lambda t, y: hamiltonian_dynamics(t, y, q_val, m_val, E_vec, B_vec), t_eval, y0
    )
    p_can = traj[:, 3:]
    A = get_vector_potential(traj[:, :3], B_vec)
    kinetic = 0.5 * np.sum((p_can - q_val * A) ** 2, axis=1) / m_val

    # Documents the bug: leapfrog's kinetic energy blows up well past the
    # (conserved) true value instead of tracking it.
    assert kinetic[-1] > 100 * kinetic[0]


# compute_true_hamiltonian / decompose_true_hamiltonian


def test_decompose_true_hamiltonian_sums_to_total():
    q_charge, m_mass = 1.0, 1.0
    E_field = np.array([0.5, 0.0, 0.0])
    B_field = np.array([0.0, 0.0, 1.0])
    q_tensor = torch.tensor([[0.1, 0.2, 0.3], [1.0, -1.0, 0.5]], dtype=torch.float32)
    p_tensor = torch.tensor([[0.4, -0.1, 0.2], [0.0, 0.3, -0.2]], dtype=torch.float32)

    H_total = compute_true_hamiltonian(q_tensor, p_tensor, q_charge, m_mass, E_field, B_field)
    kinetic, potential = decompose_true_hamiltonian(
        q_tensor, p_tensor, q_charge, m_mass, E_field, B_field
    )

    np.testing.assert_allclose(kinetic + potential, H_total.numpy(), atol=1e-6)


def test_compute_true_hamiltonian_matches_manual_calc_zero_fields():
    q_charge, m_mass = 1.0, 1.0
    E_field = np.array([0.0, 0.0, 0.0])
    B_field = np.array([0.0, 0.0, 0.0])
    q_tensor = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    p_tensor = torch.tensor([[1.0, 2.0, 2.0]], dtype=torch.float32)

    # A = 0, phi = 0 -> H = |p|^2 / (2m) = (1+4+4)/2 = 4.5
    H = compute_true_hamiltonian(q_tensor, p_tensor, q_charge, m_mass, E_field, B_field)
    np.testing.assert_allclose(H.numpy(), [4.5], atol=1e-6)


# momentum conversions (round trip)


@pytest.mark.parametrize(
    "position,velocity,B_field",
    [
        (np.array([0.0, 0.0, 0.0]), np.array([0.3, -0.2, 0.1]), np.array([0.0, 0.0, 0.0])),
        (np.array([1.0, -1.0, 0.5]), np.array([0.1, 0.2, -0.3]), np.array([0.0, 0.0, 1.0])),
        (np.array([2.0, 0.0, -1.0]), np.array([-0.5, 0.4, 0.0]), np.array([0.2, -0.1, 0.5])),
    ],
)
def test_momentum_conversion_round_trip(position, velocity, B_field):
    q_charge, m_mass = 1.3, 0.7

    p_can = compute_canonical_momentum(position, velocity, q_charge, m_mass, B_field)
    p_mech = compute_mechanical_momentum(p_can, position, q_charge, B_field)
    v_recovered = compute_velocity_from_canonical(p_can, q_charge, m_mass, B_field, position)

    np.testing.assert_allclose(p_mech / m_mass, velocity, atol=1e-10)
    np.testing.assert_allclose(v_recovered, velocity, atol=1e-10)


# lorentz_force / cyclotron_frequency / drift_velocity


def test_lorentz_force_known_values():
    v = np.array([1.0, 0.0, 0.0])
    E = np.array([0.0, 1.0, 0.0])
    B = np.array([0.0, 0.0, 1.0])
    # v x B = (1,0,0) x (0,0,1) = (0*1-0*0, 0*0-1*1, 1*0-0*0) = (0,-1,0)
    F = lorentz_force(v, E, B, q_charge=2.0)
    np.testing.assert_allclose(F, [0.0, 0.0, 0.0])


def test_cyclotron_frequency_formula():
    assert cyclotron_frequency(B_magnitude=4.0, q_charge=2.0, m_mass=1.0) == pytest.approx(8.0)


def test_drift_velocity_known_value():
    E = np.array([1.0, 0.0, 0.0])
    B = np.array([0.0, 0.0, 1.0])
    v_d = drift_velocity(E, B)
    np.testing.assert_allclose(v_d, [0.0, -1.0, 0.0])


def test_drift_velocity_zero_b_field():
    E = np.array([1.0, 2.0, 3.0])
    B = np.array([0.0, 0.0, 0.0])
    v_d = drift_velocity(E, B)
    np.testing.assert_allclose(v_d, [0.0, 0.0, 0.0])
