import torch
from model import HamiltonianNN


def test_forward_output_shape():
    torch.manual_seed(0)
    model = HamiltonianNN(hidden_dim=8, q_charge=1.0, m_mass=1.0)
    qp = torch.randn(5, 6)
    H = model(qp)
    assert H.shape == (5, 1)


def test_forward_matches_manual_assembly_from_submodules():
    """forward() must assemble H = (p - q*A(q))^2/(2m) + q*phi(q) exactly
    from the two subnets' raw outputs -- not just be *some* function of q,p."""
    torch.manual_seed(1)
    q_charge, m_mass = 1.7, 0.9
    model = HamiltonianNN(hidden_dim=8, q_charge=q_charge, m_mass=m_mass)
    model.eval()

    qp = torch.randn(4, 6)
    q, p_can = qp[:, :3], qp[:, 3:]

    with torch.no_grad():
        A = model.vector_potential_net(q)
        phi = model.scalar_potential_net(q)
        p_mech = p_can - q_charge * A
        expected_H = 0.5 * (p_mech**2).sum(dim=1, keepdim=True) / m_mass + q_charge * phi

        actual_H = model(qp)

    torch.testing.assert_close(actual_H, expected_H)


def test_zero_charge_reduces_to_free_particle_kinetic_energy():
    """With q_charge=0, the A and phi contributions must vanish from H even
    though the subnets still produce nonzero outputs -- this is the
    structural guarantee the physics-informed design is built on."""
    torch.manual_seed(2)
    m_mass = 1.3
    model = HamiltonianNN(hidden_dim=8, q_charge=0.0, m_mass=m_mass)
    model.eval()

    qp = torch.randn(6, 6)
    p_can = qp[:, 3:]
    expected_H = 0.5 * (p_can**2).sum(dim=1, keepdim=True) / m_mass

    with torch.no_grad():
        actual_H = model(qp)

    torch.testing.assert_close(actual_H, expected_H)


def test_gradient_wrt_p_can_equals_mechanical_velocity():
    """Core physics-informed invariant used throughout HNN.py's training
    loop: dH/dp_can must equal p_mech/m = (p_can - q*A(q))/m, by
    construction, for *any* untrained weights -- not just after training."""
    torch.manual_seed(3)
    q_charge, m_mass = 1.2, 0.8
    model = HamiltonianNN(hidden_dim=8, q_charge=q_charge, m_mass=m_mass)
    model.eval()

    q = torch.randn(3, 3, requires_grad=True)
    p_can = torch.randn(3, 3, requires_grad=True)
    qp = torch.cat((q, p_can), dim=1)

    H = model(qp)
    dH_dp = torch.autograd.grad(H.sum(), p_can, create_graph=False)[0]

    with torch.no_grad():
        A = model.vector_potential_net(q)
        expected_dH_dp = (p_can - q_charge * A) / m_mass

    torch.testing.assert_close(dH_dp, expected_dH_dp, atol=1e-5, rtol=1e-4)


def test_forward_is_differentiable_wrt_q():
    """dH/dq must exist and be finite -- HNN.py's training loop relies on
    this gradient for dp_can/dt = -dH/dq."""
    torch.manual_seed(4)
    model = HamiltonianNN(hidden_dim=8, q_charge=1.0, m_mass=1.0)

    q = torch.randn(2, 3, requires_grad=True)
    p_can = torch.randn(2, 3, requires_grad=True)
    qp = torch.cat((q, p_can), dim=1)

    H = model(qp)
    dH_dq = torch.autograd.grad(H.sum(), q)[0]

    assert torch.isfinite(dH_dq).all()
    assert dH_dq.shape == q.shape
