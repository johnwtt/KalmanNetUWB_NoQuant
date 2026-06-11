import torch
import torch.nn as nn
import numpy as np

class CustomDatasetSysModel(nn.Module):
    """
    Simple 2D Position Model:
    State: [x, y]^T
    Obs: [x, y]^T
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.m = 2 # State dim (changed from 4 to match 2D GT)
        self.n = 2 # Obs dim

        # F Matrix: State Transition (Identity - simple random walk or static)
        self.F = torch.eye(self.m, dtype=torch.float32, device=device)
        
        # H Matrix: Observation (Identity - we observe position)
        self.H = torch.eye(self.n, dtype=torch.float32, device=device)
        
    def f(self, x: torch.Tensor) -> torch.Tensor:
        # x_{t+1} = F * x_t
        return torch.matmul(self.F, x)

    def h(self, x: torch.Tensor) -> torch.Tensor:
        # y_t = H * x_t
        return torch.matmul(self.H, x)

    @staticmethod
    def build(device='cpu'):
        model = CustomDatasetSysModel(device=device)
        return model

    def to(self, device):
        self.device = device
        self.F = self.F.to(device)
        self.H = self.H.to(device)
        return super().to(device)
