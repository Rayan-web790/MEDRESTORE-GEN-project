"""
MedRestore Gen — Phase 4.3: Diffusion Schedule & Samplers
Module: scripts/phase4/models/diffusion.py

Implements linear Gaussian diffusion forward processes, clean-sample reconstruction
equations, standard stochastic DDPM reverse sampling, and accelerated deterministic DDIM sampling.
"""

import math
import torch
import torch.nn as nn
import numpy as np


class GaussianDiffusion(nn.Module):
    """
    Manages linear noise schedules, forward diffusion sampling, and sampling inference
    for both image-intensity and residual diffusion.
    """
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end

        # Linear beta schedule
        betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=torch.float32), alphas_cumprod[:-1]], dim=0)

        # Register schedule buffers
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)

        # Calculations for forward diffusion q(x_t | x_0)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(torch.clamp(posterior_variance, min=1e-20)))
        
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
        """Extract coefficients at specified timesteps t and reshape to broadcast."""
        b = t.shape[0]
        out = a.gather(0, t.long())
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> tuple:
        """
        Forward diffusion process:
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        x_noisy = sqrt_alpha * x_start + sqrt_one_minus_alpha * noise
        return x_noisy, noise

    def predict_clean_sample(self, x_t: torch.Tensor, t: torch.Tensor, eps_pred: torch.Tensor) -> torch.Tensor:
        """
        Standard DDPM epsilon-to-clean-sample reconstruction formula:
            x_0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_pred) / sqrt(alpha_bar_t)
        """
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        return (x_t - sqrt_one_minus_alpha * eps_pred) / sqrt_alpha

    def q_posterior_mean_variance(self, x_start: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor):
        """Compute mean and variance of the posterior distribution q(x_{t-1} | x_t, x_0)."""
        coef1 = self._extract(self.posterior_mean_coef1, t, x_t.shape)
        coef2 = self._extract(self.posterior_mean_coef2, t, x_t.shape)
        posterior_mean = coef1 * x_start + coef2 * x_t
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, y: torch.Tensor, t: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Single-step reverse DDPM transition from t to t-1."""
        model_input = torch.cat([x_t, y], dim=1)
        eps_pred = model(model_input, t, d)
        x_start_pred = self.predict_clean_sample(x_t, t, eps_pred)
        mean, _, log_variance = self.q_posterior_mean_variance(x_start_pred, x_t, t)

        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().reshape(-1, *((1,) * (len(x_t.shape) - 1)))
        return mean + nonzero_mask * torch.exp(0.5 * log_variance) * noise

    @torch.no_grad()
    def ddpm_sample(
        self,
        model: nn.Module,
        y: torch.Tensor,
        d: torch.Tensor,
        is_residual: bool = True
    ) -> torch.Tensor:
        """
        Full stochastic DDPM sampling loop (T -> 0).
        """
        b, _, h, w = y.shape
        device = y.device
        x_t = torch.randn(b, 1, h, w, device=device)

        for step in reversed(range(self.num_timesteps)):
            t = torch.full((b,), step, device=device, dtype=torch.long)
            x_t = self.p_sample(model, x_t, y, t, d)

        if is_residual:
            return torch.clamp(y + x_t, -1.0, 1.0)
        else:
            return torch.clamp(x_t, -1.0, 1.0)

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        y: torch.Tensor,
        d: torch.Tensor,
        num_steps: int = 50,
        is_residual: bool = True,
        eta: float = 0.0
    ) -> torch.Tensor:
        """
        Accelerated deterministic DDIM sampling over a sub-sequence of timesteps.
        """
        b, _, h, w = y.shape
        device = y.device
        x_t = torch.randn(b, 1, h, w, device=device)

        # Uniform step stride
        times = torch.linspace(0, self.num_timesteps - 1, num_steps).long().to(device)
        times_prev = torch.cat([torch.tensor([-1], device=device), times[:-1]])

        for i in reversed(range(num_steps)):
            t_curr = torch.full((b,), times[i], device=device, dtype=torch.long)
            t_prev = times_prev[i]

            model_input = torch.cat([x_t, y], dim=1)
            eps_pred = model(model_input, t_curr, d)

            # Predict clean sample x_0
            alpha_bar_curr = self._extract(self.alphas_cumprod, t_curr, x_t.shape)
            x_0_pred = (x_t - torch.sqrt(1.0 - alpha_bar_curr) * eps_pred) / torch.sqrt(alpha_bar_curr)

            if t_prev >= 0:
                t_prev_tensor = torch.full((b,), t_prev, device=device, dtype=torch.long)
                alpha_bar_prev = self._extract(self.alphas_cumprod, t_prev_tensor, x_t.shape)
            else:
                alpha_bar_prev = torch.ones_like(alpha_bar_curr)

            sigma = eta * torch.sqrt((1.0 - alpha_bar_prev) / (1.0 - alpha_bar_curr) * (1.0 - alpha_bar_curr / alpha_bar_prev))
            dir_xt = torch.sqrt(1.0 - alpha_bar_prev - sigma**2) * eps_pred
            noise = torch.randn_like(x_t) if eta > 0.0 else 0.0
            x_t = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt + sigma * noise

        if is_residual:
            return torch.clamp(y + x_t, -1.0, 1.0)
        else:
            return torch.clamp(x_t, -1.0, 1.0)
