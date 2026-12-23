"""
MedRestore Gen — Phase 4.3: Model Conditioning Embeddings
Module: scripts/phase4/models/embeddings.py

Implements sinusoidal position embeddings and multi-layer perceptron projections
for diffusion timesteps t and experimental incident photon-count fractions d.
"""

import math
import torch
import torch.nn as nn


class SinusoidalEmbedding(nn.Module):
    """
    Standard sinusoidal embedding module.
    Maps 1D scalar inputs of shape (B,) or (B, 1) to continuous sinusoidal
    frequency feature vectors of shape (B, dim).
    """
    def __init__(self, dim: int):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Embedding dimension must be even, got {dim}")
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B,) or (B, 1) containing scalar values (e.g. timesteps or dose fractions).
        Returns:
            Tensor of shape (B, dim) with interleaved sin/cos representations.
        """
        if x.ndim == 2 and x.shape[1] == 1:
            x = x.squeeze(1)
        elif x.ndim != 1:
            x = x.view(-1)

        device = x.device
        half_dim = self.dim // 2
        freq_factor = math.log(10000.0) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -freq_factor)
        args = x.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


class ConditioningMLP(nn.Module):
    """
    Projection MLP with SiLU activation to map sinusoidal representations
    into model conditioning space.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalEmbedding(dim),
            nn.Linear(dim, dim),
            nn.SiLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class DualConditioningModule(nn.Module):
    """
    Computes combined conditioning vector:
        e_block = e_time(t) + e_dose(d) in R^dim
    where d is strictly restricted to valid experimental photon fractions (e.g. 0.10, 0.25).
    """
    def __init__(self, dim: int = 128, allowed_doses=(0.10, 0.25)):
        super().__init__()
        self.dim = dim
        self.allowed_doses = tuple(allowed_doses)
        self.time_embed = ConditioningMLP(dim)
        self.dose_embed = ConditioningMLP(dim)

    def forward(self, t: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: Diffusion timestep tensor of shape (B,) in [1, T].
            d: Dose fraction tensor of shape (B,) with values in allowed_doses.
        Returns:
            Combined conditioning vector of shape (B, dim).
        """
        t_emb = self.time_embed(t)
        d_emb = self.dose_embed(d)
        return t_emb + d_emb
