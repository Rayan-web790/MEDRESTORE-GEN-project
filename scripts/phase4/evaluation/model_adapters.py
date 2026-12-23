"""
MedRestore Gen - Phase 4.11.4 model adapters.

Loads only the fixed registry checkpoints, verifies SHA-256 before loading,
and exposes separate inference functions so metric computation stays outside
the model call. CUDA is required by default; there is no silent CPU fallback.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch

from scripts.phase4.evaluation.checkpoint_registry import (
    DOWNSTREAM_CHECKPOINTS,
    RESTORATION_CHECKPOINTS,
    verify_registry_hashes,
)
from scripts.phase4.evaluation.test_guards import verify_file_sha256


class ModelAdapterError(RuntimeError):
    __test__ = False


def require_cuda(device: str = "cuda:0") -> torch.device:
    if not torch.cuda.is_available():
        raise ModelAdapterError("CUDA is required but unavailable; CPU fallback is disabled")
    if torch.cuda.device_count() < 1:
        raise ModelAdapterError("CUDA device 0 is not present; CPU fallback is disabled")
    return torch.device(device)


def _load_checkpoint(path: str, expected_sha256: str) -> dict:
    verify_file_sha256(path, expected_sha256, label="checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in payload:
        raise ModelAdapterError("checkpoint %s has no model_state_dict" % path)
    return payload


def load_restoration_model(name: str,
                           device: str = "cuda:0",
                           require_cuda_device: bool = True):
    if name not in RESTORATION_CHECKPOINTS:
        raise ModelAdapterError("unknown restoration model %r" % (name,))
    entry = RESTORATION_CHECKPOINTS[name]
    payload = _load_checkpoint(entry["path"], entry["sha256"])

    from scripts.phase4.models.variants import (
        BaselineP2_DirectRegressionUNet,
        ModelA_ConditionalDDPM,
        ModelC_ContourResidualDDPM,
    )

    try:
        if name == "A":
            model = ModelA_ConditionalDDPM(base_ch=64, time_dim=128, num_timesteps=1000)
        elif name == "C_lambda_0.05":
            model = ModelC_ContourResidualDDPM(base_ch=64, time_dim=128,
                                               num_timesteps=1000, lambda_contour=0.05)
        elif name == "C_lambda_0.10":
            model = ModelC_ContourResidualDDPM(base_ch=64, time_dim=128,
                                               num_timesteps=1000, lambda_contour=0.10)
        elif name == "P2":
            model = BaselineP2_DirectRegressionUNet(base_ch=64, time_dim=128,
                                                    use_smooth_l1=False)
        else:  # pragma: no cover - guarded by registry
            raise ModelAdapterError("unhandled restoration model %r" % (name,))
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ModelAdapterError("architecture/state_dict mismatch for %s: %s"
                                % (name, exc)) from exc

    target = require_cuda(device) if require_cuda_device else torch.device(device)
    model = model.to(target).eval()
    return model, target


def run_restoration_model(name: str,
                          model,
                          noisy: torch.Tensor,
                          dose_fraction: torch.Tensor,
                          seed: int,
                          device: torch.device,
                          num_steps: int = 50) -> torch.Tensor:
    """Run one model call only. Metrics are deliberately not computed here."""
    if tuple(noisy.shape) != (1, 512, 512):
        raise ModelAdapterError("noisy shape %s != (1,512,512)" % (tuple(noisy.shape),))
    if noisy.dtype != torch.float32:
        raise ModelAdapterError("noisy dtype %s != float32" % noisy.dtype)
    if not torch.isfinite(noisy).all():
        raise ModelAdapterError("noisy contains non-finite values")

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed(int(seed))
        torch.cuda.synchronize(device)

    y = noisy.unsqueeze(0).to(device)
    d = dose_fraction.reshape(1).to(device)
    with torch.no_grad():
        if name == "P2":
            out = model.restore(y, d)
        else:
            out = model.restore(y, d, num_steps=int(num_steps), use_ddim=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    if not torch.is_tensor(out) or tuple(out.shape) != (1, 1, 512, 512):
        raise ModelAdapterError("model output shape %s != (1,1,512,512)"
                                % (tuple(getattr(out, "shape", ())),))
    if out.dtype != torch.float32:
        raise ModelAdapterError("model output dtype %s != float32" % out.dtype)
    if not torch.isfinite(out).all():
        raise ModelAdapterError("model output contains non-finite values")
    return out.detach().cpu()


class NLMAdapter:
    """Classical NLM, fixed patch 7 / distance 11 / h=2sigma, CPU."""

    def __init__(self):
        from scripts.phase4.models.variants import BaselineP1_NonLocalMeans
        self.model = BaselineP1_NonLocalMeans(patch_size=7, patch_distance=11,
                                              h_factor=2.0)

    def denoise(self, noisy: torch.Tensor) -> torch.Tensor:
        if tuple(noisy.shape) != (1, 512, 512):
            raise ModelAdapterError("NLM input shape %s != (1,512,512)"
                                    % (tuple(noisy.shape),))
        arr = noisy.squeeze(0).detach().cpu().numpy()
        out = self.model.denoise_slice(arr)
        tensor = torch.from_numpy(np.asarray(out, dtype=np.float32)).unsqueeze(0)
        if not torch.isfinite(tensor).all():
            raise ModelAdapterError("NLM produced non-finite values")
        return tensor


def load_segmentation_model(condition: str,
                            seed: int,
                            device: str = "cuda:0",
                            require_cuda_device: bool = True):
    key = (str(condition), int(seed))
    if key not in DOWNSTREAM_CHECKPOINTS:
        raise ModelAdapterError("unknown downstream checkpoint %s" % (key,))
    entry = DOWNSTREAM_CHECKPOINTS[key]
    payload = _load_checkpoint(entry["path"], entry["sha256"])

    from scripts.phase4.training.train_downstream_segmentation import (
        DownstreamSegmentationUNet,
    )
    try:
        model = DownstreamSegmentationUNet(in_channels=1, num_classes=4,
                                            base_channels=32)
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ModelAdapterError("segmentation architecture/state_dict mismatch: %s"
                                % exc) from exc

    target = require_cuda(device) if require_cuda_device else torch.device(device)
    model = model.to(target).eval()
    return model, target


def run_segmentation_model(model,
                           image: torch.Tensor,
                           device: torch.device) -> torch.Tensor:
    if tuple(image.shape) != (1, 512, 512):
        raise ModelAdapterError("segmentation input shape %s != (1,512,512)"
                                % (tuple(image.shape),))
    if image.dtype != torch.float32:
        raise ModelAdapterError("segmentation input dtype %s != float32" % image.dtype)
    if not torch.isfinite(image).all():
        raise ModelAdapterError("segmentation input contains non-finite values")
    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
    if tuple(logits.shape) != (1, 4, 512, 512):
        raise ModelAdapterError("segmentation logits shape %s != (1,4,512,512)"
                                % (tuple(logits.shape),))
    if not torch.isfinite(logits).all():
        raise ModelAdapterError("segmentation logits contain non-finite values")
    return torch.argmax(logits, dim=1).squeeze(0).detach().cpu()


def verify_all_registry_hashes() -> None:
    mismatches = verify_registry_hashes()
    if mismatches:
        raise ModelAdapterError("registry hash mismatches: %s" % (mismatches,))
