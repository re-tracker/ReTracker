import torch
import torch.nn as nn


class CosKernel(nn.Module):  # similar to softmax kernel
    def __init__(self, T: float) -> None:
        super().__init__()
        self.T = float(T)

    def __call__(self, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # x: [B, N, D], y: [B, M, D] -> c: [B, N, M]
        dot = torch.bmm(x, y.transpose(1, 2))
        x_norm = x.norm(dim=-1).to(dtype=dot.dtype)
        y_norm = y.norm(dim=-1).to(dtype=dot.dtype)
        denom = x_norm.unsqueeze(-1) * y_norm.unsqueeze(-2)
        c = dot / (denom + eps)
        return torch.exp((c - 1.0) / self.T)

