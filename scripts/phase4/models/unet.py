"""
MedRestore Gen — Phase 4.3: Unified Lightweight U-Net Backbone
Module: scripts/phase4/models/unet.py

Implements the unified lightweight U-Net architecture for conditional diffusion
and direct regression CT restoration. Verified footprint on NVIDIA GTX 1060 6GB.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from scripts.phase4.models.embeddings import DualConditioningModule, ConditioningMLP


class ResBlock(nn.Module):
    """
    Residual block with Group Normalization, SiLU non-linearities, and additive
    time/dose conditioning injection.
    """
    def __init__(self, in_ch: int, out_ch: int, time_emb_dim: int, num_groups: int = 32):
        super().__init__()
        gn1_groups = min(num_groups, in_ch)
        while in_ch % gn1_groups != 0:
            gn1_groups -= 1

        gn2_groups = min(num_groups, out_ch)
        while out_ch % gn2_groups != 0:
            gn2_groups -= 1

        self.gn1 = nn.GroupNorm(gn1_groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.gn2 = nn.GroupNorm(gn2_groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input feature map of shape (B, in_ch, H, W).
            cond_emb: Conditioning embedding vector of shape (B, time_emb_dim).
        Returns:
            Output feature map of shape (B, out_ch, H, W).
        """
        h = F.silu(self.gn1(x))
        h = self.conv1(h)
        h = h + self.time_mlp(F.silu(cond_emb))[:, :, None, None]
        h = F.silu(self.gn2(h))
        h = self.conv2(h)
        return h + self.shortcut(x)


class SelfAttention2D(nn.Module):
    """
    2D Multi-Head Self-Attention applied at the bottleneck feature map.
    """
    def __init__(self, channels: int, num_heads: int = 4, num_groups: int = 32):
        super().__init__()
        gn_groups = min(num_groups, channels)
        while channels % gn_groups != 0:
            gn_groups -= 1

        self.gn = nn.GroupNorm(gn_groups, channels)
        self.mha = nn.MultiheadAttention(channels, num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_norm = self.gn(x).reshape(b, c, h * w).permute(0, 2, 1)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        attn_out = attn_out.permute(0, 2, 1).reshape(b, c, h, w)
        return x + attn_out


class LightweightUNet(nn.Module):
    """
    Lightweight U-Net backbone supporting both 2-channel diffusion input [z_t, y]
    and 1-channel direct-regression input [y].
    """
    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_ch: int = 64,
        time_dim: int = 128,
        include_time_embed: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_ch = base_ch
        self.time_dim = time_dim
        self.include_time_embed = include_time_embed

        # Conditioning modules
        if include_time_embed:
            self.cond_module = DualConditioningModule(dim=time_dim)
        else:
            # Option A Direct Regression: dose conditioning only
            self.dose_embed = ConditioningMLP(dim=time_dim)

        # Initial convolution
        self.init_conv = nn.Conv2d(in_channels, base_ch, kernel_size=3, padding=1)

        # Encoder: 3 stages
        self.enc1 = ResBlock(base_ch, base_ch, time_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1)

        self.enc2 = ResBlock(base_ch * 2, base_ch * 2, time_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1)

        self.enc3 = ResBlock(base_ch * 4, base_ch * 4, time_dim)
        self.down3 = nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=3, stride=2, padding=1)

        # Bottleneck with self-attention
        self.bot_res1 = ResBlock(base_ch * 4, base_ch * 4, time_dim)
        self.bot_attn = SelfAttention2D(base_ch * 4, num_heads=4)
        self.bot_res2 = ResBlock(base_ch * 4, base_ch * 4, time_dim)

        # Decoder: 3 stages with skip connections
        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = ResBlock(base_ch * 8, base_ch * 4, time_dim)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = ResBlock(base_ch * 4, base_ch * 2, time_dim)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = ResBlock(base_ch * 2, base_ch, time_dim)

        # Output projection
        self.out_conv = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor = None,
        d: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, in_channels, H, W).
            t: Diffusion timesteps of shape (B,) or None if regression.
            d: Dose condition fractions of shape (B,) with values in {0.10, 0.25}.
        Returns:
            Output prediction tensor of shape (B, out_channels, H, W).
        """
        if self.include_time_embed:
            if t is None:
                raise ValueError("Diffusion backbone requires timestep tensor t")
            if d is None:
                raise ValueError("Conditioned diffusion backbone requires dose tensor d")
            cond_emb = self.cond_module(t, d)
        else:
            if d is None:
                raise ValueError("Conditioned regression backbone requires dose tensor d")
            cond_emb = self.dose_embed(d)

        # Encoder path
        h0 = self.init_conv(x)
        h1 = self.enc1(h0, cond_emb)
        h2 = self.enc2(self.down1(h1), cond_emb)
        h3 = self.enc3(self.down2(h2), cond_emb)

        # Bottleneck path
        bot = self.bot_res1(self.down3(h3), cond_emb)
        bot = self.bot_attn(bot)
        bot = self.bot_res2(bot, cond_emb)

        # Decoder path with skip connections
        up3 = self.up3(bot)
        cat3 = torch.cat([up3, h3], dim=1)
        d3 = self.dec3(cat3, cond_emb)

        up2 = self.up2(d3)
        cat2 = torch.cat([up2, h2], dim=1)
        d2 = self.dec2(cat2, cond_emb)

        up1 = self.up1(d2)
        cat1 = torch.cat([up1, h1], dim=1)
        d1 = self.dec1(cat1, cond_emb)

        return self.out_conv(d1)
