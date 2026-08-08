import torch
from torch import nn

class HamiltonianNN(nn.Module):
    """
    Structured (physics-informed) Hamiltonian network for a charged particle
    in electromagnetic fields. Instead of learning H(q, p) as a black box,
    it learns the vector potential A(q) and scalar potential phi(q) and
    assembles H = (p - q_charge*A(q))^2 / (2*m_mass) + q_charge*phi(q)
    analytically, matching physics.compute_true_hamiltonian.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        q_charge: float = 1.0,
        m_mass: float = 1.0
    ):
        super().__init__()
        self.q_charge = q_charge
        self.m_mass = m_mass
        self.vector_potential_net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 3)
        )
        self.scalar_potential_net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, qp_tensor: torch.Tensor) -> torch.Tensor:
        q = qp_tensor[:, :3]
        p_can = qp_tensor[:, 3:]
        A = self.vector_potential_net(q)
        phi = self.scalar_potential_net(q)
        p_mech = p_can - self.q_charge * A
        kinetic = 0.5 * (p_mech ** 2).sum(dim=1, keepdim=True) / self.m_mass
        return kinetic + self.q_charge * phi
