"""
MedRestore Gen — Phase 4.3: Model Variants & Restoration Pipelines
Module: scripts/phase4/models/variants.py

High-level modular wrappers for:
- Model A: Conditional DDPM (image-intensity diffusion)
- Model B: Conditional Residual DDPM (residual diffusion)
- Model C: Contour-Preserving Residual DDPM
- Baseline P2: Direct-Regression U-Net (Option A: 1-channel with dose conditioning)
- Baseline P1: Non-Local Means (classical filter)
"""

import torch
import torch.nn as nn
import numpy as np
from skimage.restoration import denoise_nl_means, estimate_sigma
from scripts.phase4.models.unet import LightweightUNet
from scripts.phase4.models.diffusion import GaussianDiffusion
from scripts.phase4.models.losses import (
    ContourWeightedDiffusionLoss,
    StandardL1Loss,
    SmoothL1LossAblation
)


class ModelA_ConditionalDDPM(nn.Module):
    """
    Model A: Conditional DDPM operating on normalized CT image intensities.
    Input: [x_t, y] in R^(2 x H x W), t in [0, T-1], d in {0.10, 0.25}.
    Output: Predicted noise eps_hat in R^(1 x H x W).
    """
    def __init__(self, base_ch: int = 64, time_dim: int = 128, num_timesteps: int = 1000):
        super().__init__()
        self.is_residual = False
        self.unet = LightweightUNet(
            in_channels=2,
            out_channels=1,
            base_ch=base_ch,
            time_dim=time_dim,
            include_time_embed=True
        )
        self.diffusion = GaussianDiffusion(num_timesteps=num_timesteps)
        self.mse_loss = nn.MSELoss()

    def forward_loss(self, x_full: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Computes training loss for random timestep t."""
        b = x_full.shape[0]
        device = x_full.device
        t = torch.randint(0, self.diffusion.num_timesteps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(x_full)
        x_t, _ = self.diffusion.q_sample(x_full, t, noise)

        model_input = torch.cat([x_t, y], dim=1)
        eps_pred = self.unet(model_input, t, d)
        return self.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def restore(self, y: torch.Tensor, d: torch.Tensor, num_steps: int = 50, use_ddim: bool = True) -> torch.Tensor:
        """Inference restoration from degraded slice y."""
        if use_ddim:
            return self.diffusion.ddim_sample(self.unet, y, d, num_steps=num_steps, is_residual=False)
        else:
            return self.diffusion.ddpm_sample(self.unet, y, d, is_residual=False)


class ModelB_ConditionalResidualDDPM(nn.Module):
    """
    Model B: Conditional Residual DDPM operating on residual r = x_full - y.
    Input: [r_t, y] in R^(2 x H x W), t in [0, T-1], d in {0.10, 0.25}.
    Output: Predicted noise eps_hat in R^(1 x H x W).
    """
    def __init__(self, base_ch: int = 64, time_dim: int = 128, num_timesteps: int = 1000):
        super().__init__()
        self.is_residual = True
        self.unet = LightweightUNet(
            in_channels=2,
            out_channels=1,
            base_ch=base_ch,
            time_dim=time_dim,
            include_time_embed=True
        )
        self.diffusion = GaussianDiffusion(num_timesteps=num_timesteps)
        self.mse_loss = nn.MSELoss()

    def forward_loss(self, x_full: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """Computes residual diffusion training loss."""
        r_0 = x_full - y
        b = r_0.shape[0]
        device = r_0.device
        t = torch.randint(0, self.diffusion.num_timesteps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(r_0)
        r_t, _ = self.diffusion.q_sample(r_0, t, noise)

        model_input = torch.cat([r_t, y], dim=1)
        eps_pred = self.unet(model_input, t, d)
        return self.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def restore(self, y: torch.Tensor, d: torch.Tensor, num_steps: int = 50, use_ddim: bool = True) -> torch.Tensor:
        """Inference restoration: recovers x_hat = clip(y + r_hat, -1, 1)."""
        if use_ddim:
            return self.diffusion.ddim_sample(self.unet, y, d, num_steps=num_steps, is_residual=True)
        else:
            return self.diffusion.ddpm_sample(self.unet, y, d, is_residual=True)


class ModelC_ContourResidualDDPM(nn.Module):
    """
    Model C: Residual DDPM with Anatomical Contour Preservation Loss.
    """
    def __init__(
        self,
        base_ch: int = 64,
        time_dim: int = 128,
        num_timesteps: int = 1000,
        lambda_contour: float = 0.10
    ):
        super().__init__()
        self.is_residual = True
        self.unet = LightweightUNet(
            in_channels=2,
            out_channels=1,
            base_ch=base_ch,
            time_dim=time_dim,
            include_time_embed=True
        )
        self.diffusion = GaussianDiffusion(num_timesteps=num_timesteps)
        self.loss_fn = ContourWeightedDiffusionLoss(lambda_contour=lambda_contour)

    def forward_loss(self, x_full: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> tuple:
        """Computes joint noise MSE and cumulative-signal-weighted contour loss."""
        r_0 = x_full - y
        b = r_0.shape[0]
        device = r_0.device
        t = torch.randint(0, self.diffusion.num_timesteps, (b,), device=device, dtype=torch.long)
        noise = torch.randn_like(r_0)
        r_t, _ = self.diffusion.q_sample(r_0, t, noise)

        model_input = torch.cat([r_t, y], dim=1)
        eps_pred = self.unet(model_input, t, d)

        # Standard DDPM clean sample reconstruction
        r_0_hat = self.diffusion.predict_clean_sample(r_t, t, eps_pred)
        x_0_hat = y + r_0_hat

        alpha_bar_t = self.diffusion.alphas_cumprod[t]
        total_loss, mse_val, cnt_val = self.loss_fn(
            eps_pred=eps_pred,
            eps_target=noise,
            pred_clean=x_0_hat,
            target_clean=x_full,
            alpha_bar_t=alpha_bar_t
        )
        return total_loss, mse_val, cnt_val

    @torch.no_grad()
    def restore(self, y: torch.Tensor, d: torch.Tensor, num_steps: int = 50, use_ddim: bool = True) -> torch.Tensor:
        if use_ddim:
            return self.diffusion.ddim_sample(self.unet, y, d, num_steps=num_steps, is_residual=True)
        else:
            return self.diffusion.ddpm_sample(self.unet, y, d, is_residual=True)


class BaselineP2_DirectRegressionUNet(nn.Module):
    """
    Baseline P2: One-channel direct-regression U-Net with dose conditioning (Option A).
    8,259,905 parameters (0.206% difference from diffusion backbone, immaterial).
    """
    def __init__(self, base_ch: int = 64, time_dim: int = 128, use_smooth_l1: bool = False):
        super().__init__()
        self.unet = LightweightUNet(
            in_channels=1,
            out_channels=1,
            base_ch=base_ch,
            time_dim=time_dim,
            include_time_embed=False
        )
        self.loss_fn = SmoothL1LossAblation() if use_smooth_l1 else StandardL1Loss()

    def forward(self, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        out = self.unet(y, d=d)
        return torch.clamp(out, -1.0, 1.0)

    def forward_loss(self, x_full: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        pred = self.forward(y, d)
        return self.loss_fn(pred, x_full)

    @torch.no_grad()
    def restore(self, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        return self.forward(y, d)


class BaselineP1_NonLocalMeans:
    """
    Baseline P1: Classical algorithmic Non-Local Means (NLM) filter from skimage.
    Zero learned parameters.
    """
    def __init__(self, patch_size: int = 7, patch_distance: int = 11, h_factor: float = 1.0):
        self.patch_size = patch_size
        self.patch_distance = patch_distance
        self.h_factor = h_factor

    def denoise_slice(self, image_norm: np.ndarray) -> np.ndarray:
        """
        Denoises a 2D normalized image slice in [-1, 1].
        """
        # Rescale [-1, 1] to [0, 1] for skimage numerical stability
        img_01 = (image_norm + 1.0) / 2.0
        sigma_est = np.mean(estimate_sigma(img_01, channel_axis=None))
        denoised_01 = denoise_nl_means(
            img_01,
            h=self.h_factor * sigma_est,
            patch_size=self.patch_size,
            patch_distance=self.patch_distance,
            fast_mode=True
        )
        # Rescale back to [-1, 1]
        denoised_norm = denoised_01 * 2.0 - 1.0
        return np.clip(denoised_norm, -1.0, 1.0)
