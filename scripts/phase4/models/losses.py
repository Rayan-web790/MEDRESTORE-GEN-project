"""
MedRestore Gen — Phase 4.3: Objective Functions & Contour Losses
Module: scripts/phase4/models/losses.py

Implements differentiable directional Sobel gradient operators, contour-preservation loss,
cumulative signal variance weighting, and standard L1 / Smooth L1 regression losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelOperators(nn.Module):
    """
    Fixed 2D Sobel gradient kernels for horizontal and vertical spatial derivatives.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        kx = torch.tensor([[-1.0, 0.0, 1.0],
                           [-2.0, 0.0, 2.0],
                           [-1.0, 0.0, 1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0],
                           [ 0.0,  0.0,  0.0],
                           [ 1.0,  2.0,  1.0]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: Input tensor of shape (B, 1, H, W).
        Returns:
            gx: Horizontal gradient map (B, 1, H, W).
            gy: Vertical gradient map (B, 1, H, W).
            mag: Gradient magnitude map (B, 1, H, W).
        """
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        mag = torch.sqrt(gx**2 + gy**2 + self.eps)
        return gx, gy, mag


class ContourLoss(nn.Module):
    """
    Anatomical differential contour-preservation loss:
    Penalizes both gradient magnitude discrepancies and directional gradient deviations.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.sobel = SobelOperators(eps=eps)

    def forward(self, pred_clean: torch.Tensor, target_clean: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_clean: Reconstructed clean image x_hat_0 of shape (B, 1, H, W).
            target_clean: Full-dose ground truth reference x_full of shape (B, 1, H, W).
        Returns:
            Scalar contour loss.
        """
        pred_gx, pred_gy, pred_mag = self.sobel(pred_clean)
        tgt_gx, tgt_gy, tgt_mag = self.sobel(target_clean)

        l_mag = torch.mean(torch.abs(pred_mag - tgt_mag))
        l_dir = 0.5 * (torch.mean(torch.abs(pred_gx - tgt_gx)) + torch.mean(torch.abs(pred_gy - tgt_gy)))
        return l_mag + l_dir


class ContourWeightedDiffusionLoss(nn.Module):
    """
    Combines standard noise MSE with cumulative signal variance weighted contour loss:
        L_total = ||eps - eps_hat||_2^2 + lambda * alpha_bar_t * L_contour(x_hat_0, x_full)
    """
    def __init__(self, lambda_contour: float = 0.10):
        super().__init__()
        self.lambda_contour = lambda_contour
        self.mse = nn.MSELoss()
        self.contour_loss = ContourLoss()

    def forward(
        self,
        eps_pred: torch.Tensor,
        eps_target: torch.Tensor,
        pred_clean: torch.Tensor,
        target_clean: torch.Tensor,
        alpha_bar_t: torch.Tensor
    ) -> tuple:
        """
        Args:
            eps_pred: Predicted noise (B, 1, H, W).
            eps_target: Target Gaussian noise (B, 1, H, W).
            pred_clean: Reconstructed clean image (B, 1, H, W).
            target_clean: Clean full-dose reference (B, 1, H, W).
            alpha_bar_t: Cumulative alpha product tensor (B,) or (B, 1, 1, 1).
        Returns:
            total_loss, mse_loss, contour_loss_val
        """
        l_mse = self.mse(eps_pred, eps_target)

        if self.lambda_contour > 0.0:
            l_cnt = self.contour_loss(pred_clean, target_clean)
            # Reshape alpha_bar_t to scalar or batch broadcast
            if alpha_bar_t.ndim != 0 and alpha_bar_t.numel() > 1:
                weight = torch.mean(alpha_bar_t.float())
            else:
                weight = alpha_bar_t.float().squeeze()
            l_weighted_cnt = self.lambda_contour * weight * l_cnt
            total_loss = l_mse + l_weighted_cnt
            return total_loss, l_mse, l_cnt
        else:
            return l_mse, l_mse, torch.tensor(0.0, device=eps_pred.device)


class StandardL1Loss(nn.Module):
    """
    Mandatory regression baseline loss: Mean Absolute Error.
    """
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.l1(pred, target)


class SmoothL1LossAblation(nn.Module):
    """
    Optional secondary regression baseline loss: Huber / Smooth L1 loss (beta = 1.0).
    """
    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.smooth_l1 = nn.SmoothL1Loss(beta=beta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.smooth_l1(pred, target)
