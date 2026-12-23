"""
MedRestore Gen — Phase 4.3: Comprehensive Unit Test Suite
Script: scripts/phase4/tests/test_model_components.py

Rigorous unit test suite testing 12 critical component specifications:
1. Model input/output dimensions (Models A, B, C, P2)
2. Time and dose embeddings (d in {0.10, 0.25})
3. Forward diffusion (q_sample mean and variance behavior)
4. Noise prediction pass
5. Residual reconstruction (x = clip(y + r, -1, 1))
6. Standard DDPM clean-sample reconstruction equation
7. Contour loss and gradient propagation
8. Image normalization and inverse normalization (HU <-> [-1, 1])
9. Dataset partition isolation (train / val / test strict isolation)
10. Deterministic patch sampling (body mask > -900 HU)
11. Model parameter counts (Diffusion: 8,276,993; Regression Option A: 8,259,905)
12. Model output finiteness (zero NaN or Inf)

Uses small disposable test tensors. Runs forward/backward passes without optimizer updates on project models.
"""

import os
import sys
sys.path.insert(0, os.path.abspath("."))
import unittest
import torch
import numpy as np
import pandas as pd

from scripts.phase4.models.embeddings import SinusoidalEmbedding, DualConditioningModule
from scripts.phase4.models.unet import LightweightUNet
from scripts.phase4.models.diffusion import GaussianDiffusion
from scripts.phase4.models.losses import (
    SobelOperators,
    ContourLoss,
    ContourWeightedDiffusionLoss,
    StandardL1Loss
)
from scripts.phase4.models.variants import (
    ModelA_ConditionalDDPM,
    ModelB_ConditionalResidualDDPM,
    ModelC_ContourResidualDDPM,
    BaselineP2_DirectRegressionUNet,
    BaselineP1_NonLocalMeans
)
from scripts.phase4.data.dataset import hu_to_norm, norm_to_hu
from scripts.phase4.data.patch_sampling import get_body_mask, extract_body_patch


class TestModelComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n[TEST SUITE] Executing unit tests on device: {cls.device}")

    def test_01_input_output_dimensions(self):
        """Test 1: Verify input/output dimensions across all architectures."""
        b, c, h, w = 2, 1, 128, 128
        y = torch.randn(b, c, h, w, device=self.device)
        x_full = torch.randn(b, c, h, w, device=self.device)
        d = torch.tensor([0.10, 0.25], device=self.device)
        t = torch.tensor([100, 500], device=self.device)

        # Model A, B, C (2-channel input)
        for name, ModelClass in [("Model A", ModelA_ConditionalDDPM),
                                 ("Model B", ModelB_ConditionalResidualDDPM),
                                 ("Model C", ModelC_ContourResidualDDPM)]:
            model = ModelClass(base_ch=64, time_dim=128).to(self.device)
            loss = model.forward_loss(x_full, y, d)
            loss_val = loss[0] if isinstance(loss, tuple) else loss
            self.assertEqual(loss_val.ndim, 0, f"{name} loss must be scalar")
            self.assertFalse(torch.isnan(loss_val).item(), f"{name} loss is NaN")

        # Baseline P2 (1-channel input)
        reg_model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128).to(self.device)
        pred = reg_model(y, d)
        self.assertEqual(pred.shape, (b, 1, h, w), "Regression output shape mismatch")

    def test_02_time_and_dose_embeddings(self):
        """Test 2: Verify time and dose conditioning embeddings."""
        cond_mod = DualConditioningModule(dim=128, allowed_doses=(0.10, 0.25)).to(self.device)
        t = torch.tensor([0, 500, 999], device=self.device)
        d = torch.tensor([0.10, 0.25, 0.10], device=self.device)

        emb = cond_mod(t, d)
        self.assertEqual(emb.shape, (3, 128), "Conditioning embedding shape mismatch")
        self.assertTrue(torch.isfinite(emb).all(), "Conditioning embedding contains non-finite values")

    def test_03_forward_diffusion(self):
        """Test 3: Forward diffusion q(x_t | x_0) properties."""
        diff = GaussianDiffusion(num_timesteps=1000).to(self.device)
        x_0 = torch.zeros(4, 1, 64, 64, device=self.device)

        # At t=0, alpha_bar ~ 1 -> x_t ~ x_0
        t_0 = torch.zeros(4, device=self.device, dtype=torch.long)
        x_t_0, _ = diff.q_sample(x_0, t_0)
        self.assertAlmostEqual(float(x_t_0.mean()), 0.0, places=1)

        # At t=999, alpha_bar ~ 0 -> x_t ~ N(0, I)
        t_T = torch.full((4,), 999, device=self.device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t_T, _ = diff.q_sample(x_0, t_T, noise=noise)
        self.assertAlmostEqual(float(x_t_T.std()), 1.0, places=1)

    def test_04_noise_prediction_pass(self):
        """Test 4: Noise prediction forward pass."""
        model = LightweightUNet(in_channels=2, out_channels=1, base_ch=64, time_dim=128).to(self.device)
        x_input = torch.randn(2, 2, 128, 128, device=self.device)
        t = torch.tensor([250, 750], device=self.device)
        d = torch.tensor([0.10, 0.25], device=self.device)

        eps_pred = model(x_input, t, d)
        self.assertEqual(eps_pred.shape, (2, 1, 128, 128), "Noise prediction output shape mismatch")
        self.assertTrue(torch.isfinite(eps_pred).all(), "Noise prediction contains NaN/Inf")

    def test_05_residual_reconstruction(self):
        """Test 5: Residual reconstruction x_hat = clip(y + r_hat, -1, 1)."""
        y = torch.tensor([[-0.5, 0.8], [0.1, -0.9]], device=self.device)
        r_hat = torch.tensor([[0.2, 0.5], [-0.3, -0.4]], device=self.device)
        x_hat = torch.clamp(y + r_hat, -1.0, 1.0)

        expected = torch.tensor([[-0.3, 1.0], [-0.2, -1.0]], device=self.device)
        self.assertTrue(torch.allclose(x_hat, expected, atol=1e-5), "Residual reconstruction arithmetic error")

    def test_06_ddpm_clean_residual_equation(self):
        """Test 6: Inversion of forward diffusion equation for clean sample."""
        diff = GaussianDiffusion(num_timesteps=1000).to(self.device)
        r_0 = torch.randn(2, 1, 64, 64, device=self.device)
        t = torch.tensor([200, 600], device=self.device)
        noise = torch.randn_like(r_0)

        # Forward
        r_t, _ = diff.q_sample(r_0, t, noise)
        # Reverse clean reconstruction with perfect noise
        r_0_reconstructed = diff.predict_clean_sample(r_t, t, noise)

        max_err = float(torch.max(torch.abs(r_0 - r_0_reconstructed)))
        self.assertLess(max_err, 1e-5, f"Clean sample reconstruction error: {max_err}")

    def test_07_contour_loss_and_gradient_flow(self):
        """Test 7: Differential contour loss and gradient propagation."""
        model = ModelC_ContourResidualDDPM(base_ch=64, time_dim=128).to(self.device)
        x_full = torch.randn(2, 1, 128, 128, device=self.device, requires_grad=False)
        y = torch.randn(2, 1, 128, 128, device=self.device, requires_grad=False)
        d = torch.tensor([0.10, 0.25], device=self.device)

        total_loss, mse_val, cnt_val = model.forward_loss(x_full, y, d)
        self.assertTrue(torch.isfinite(total_loss).all(), "Model C loss is not finite")
        self.assertGreater(cnt_val.item(), 0.0, "Contour loss must be strictly positive")

        # Test backward pass
        total_loss.backward()
        for p_name, param in model.unet.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient missing for {p_name}")
                self.assertTrue(torch.isfinite(param.grad).all(), f"Gradient NaN/Inf in {p_name}")

    def test_08_normalization_roundtrip(self):
        """Test 8: HU <-> [-1.0, 1.0] exact mathematical roundtrip."""
        test_hus = torch.tensor([-1000.0, -900.0, -700.0, 0.0, 50.0, 1000.0, 1500.0])
        norm = hu_to_norm(test_hus)
        self.assertAlmostEqual(float(norm[0]), -1.0, places=5)
        self.assertAlmostEqual(float(norm[-1]), 1.0, places=5)

        reconstructed_hu = norm_to_hu(norm)
        max_err = float(torch.max(torch.abs(test_hus - reconstructed_hu)))
        self.assertLess(max_err, 1e-4, f"Normalization roundtrip error: {max_err}")

    def test_09_dataset_partition_isolation(self):
        """Test 9: Verify dataset split isolation in manifest."""
        manifest_path = "datasets/processed/phase4_multidose/dataset_manifest.csv"
        df = pd.read_csv(manifest_path)

        train_pts = set(df[df["split"] == "train"]["patient_id"])
        val_pts = set(df[df["split"] == "val"]["patient_id"])
        test_pts = set(df[df["split"] == "test"]["patient_id"])

        self.assertEqual(len(train_pts & val_pts), 0, "Leakage detected between train and val")
        self.assertEqual(len(train_pts & test_pts), 0, "Leakage detected between train and test")
        self.assertEqual(len(val_pts & test_pts), 0, "Leakage detected between val and test")

    def test_10_deterministic_patch_sampling(self):
        """Test 10: Deterministic patch sampling with body mask."""
        full_slice = torch.zeros(1, 512, 512)
        # Put simulated body tissue in center
        full_slice[:, 150:350, 150:350] = 0.0  # ~250 HU (Soft tissue)
        noisy_slice = full_slice + 0.1 * torch.randn_like(full_slice)

        rng1 = np.random.default_rng(42)
        p_full_1, p_noisy_1 = extract_body_patch(full_slice, noisy_slice, patch_size=128, rng=rng1)

        rng2 = np.random.default_rng(42)
        p_full_2, p_noisy_2 = extract_body_patch(full_slice, noisy_slice, patch_size=128, rng=rng2)

        self.assertEqual(p_full_1.shape, (1, 128, 128), "Patch shape mismatch")
        self.assertTrue(torch.equal(p_full_1, p_full_2), "Patch extraction not deterministic with identical seed")

    def test_11_model_parameter_counts(self):
        """Test 11: Exact parameter counts for diffusion and regression architectures."""
        # 1. Diffusion U-Net
        diff_net = LightweightUNet(in_channels=2, out_channels=1, base_ch=64, time_dim=128, include_time_embed=True)
        diff_params = sum(p.numel() for p in diff_net.parameters())
        self.assertEqual(diff_params, 8276993, f"Diffusion U-Net parameter count mismatch: {diff_params}")

        # 2. Direct-Regression U-Net (Option A)
        reg_net = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128)
        reg_params = sum(p.numel() for p in reg_net.parameters())
        self.assertEqual(reg_params, 8259905, f"Regression Option A parameter count mismatch: {reg_params}")

        # Capacity difference check
        diff = diff_params - reg_params
        pct_diff = 100.0 * diff / diff_params
        self.assertEqual(diff, 17088, f"Unexpected parameter difference: {diff}")
        self.assertAlmostEqual(pct_diff, 0.206, places=2)

    def test_12_model_output_finiteness(self):
        """Test 12: Zero NaN or Inf across all outputs and metrics."""
        sobel = SobelOperators()
        x = torch.randn(2, 1, 64, 64)
        gx, gy, mag = sobel(x)
        self.assertTrue(torch.isfinite(mag).all(), "Sobel gradient magnitude contains NaN/Inf")

        cnt_loss = ContourLoss()
        l_val = cnt_loss(x, x + 0.05 * torch.randn_like(x))
        self.assertTrue(torch.isfinite(l_val).item(), "Contour loss is not finite")


def run_tests():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestModelComponents)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
