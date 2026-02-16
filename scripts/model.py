import torch
from torch import nn

# ---------------- Model ----------------
class HamiltonianNN(nn.Module):
    def __init__(self, input_dim: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, qp_tensor: torch.Tensor) -> torch.Tensor:
        return self.net(qp_tensor)
