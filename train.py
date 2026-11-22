"""
Complete Training Pipeline for SwinTransformer_SR (Sentinel-2 10m -> 2m, 5x).
Google Colab Edition with:
  - FP32-safe composite losses + automatic bfloat16 AMP
  - Exponential Moving Average (EMA) weights for higher Val PSNR & less overfitting
  - Configurable weight decay, DropPath, warmup, and --finetune-from support
  - Automatic 4-scene x 5-panel visual comparison grids saved every N epochs to Drive
"""

import argparse
import copy
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import COLAB_DATA_ROOT, Config, get_config
from datasets.paired_satellite_dataset import (
    PairedSatelliteSRDataset,
    SatelliteNormalizer,
    compute_normalization_stats,
    discover_paired_files,
    inspect_dataset_metadata,
)
from models.swin_transformer_sr import build_model, verify_model_pipeline


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA) of Model Weights
# ---------------------------------------------------------------------------
class ModelEMA:
    """Smooths parameter trajectories to improve generalization and stabilize Val PSNR."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# ---------------------------------------------------------------------------
# Remote-Sensing-Aware Composite Loss Functions (Strictly FP32)
# ---------------------------------------------------------------------------
def _masked_mean(
    tensor: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    t = tensor.float()
    m = mask.float()
    if m.shape[1] == 1 and t.shape[1] > 1:
        m = m.expand_as(t)
    num = (t * m).sum(dtype=torch.float32)
    denom = m.sum(dtype=torch.float32).clamp_min(eps)
    return num / denom


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps_sq = eps * eps

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        diff = torch.sqrt((pred.float() - target.float()) ** 2 + self.eps_sq)
        return _masked_mean(diff, mask)


class DifferentiableSSIMLoss(nn.Module):
    def __init__(
        self,
        channels: int,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
    ):
        super().__init__()
        self.channels = channels
        self.window_size = window_size
        self.data_range = data_range

        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords**2) / (2 * sigma**2))
        g = g / g.sum()
        window_2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("window", window_2d.repeat(channels, 1, 1, 1))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        pred_f = pred.float()
        target_f = target.float()
        mask_f = mask.float()
        window = self.window.to(device=pred.device, dtype=torch.float32)
        pad = self.window_size // 2

        mu1 = F.conv2d(pred_f, window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(target_f, window, padding=pad, groups=self.channels)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = (
            F.conv2d(pred_f * pred_f, window, padding=pad, groups=self.channels)
            - mu1_sq
        ).clamp_min(0.0)
        sigma2_sq = (
            F.conv2d(target_f * target_f, window, padding=pad, groups=self.channels)
            - mu2_sq
        ).clamp_min(0.0)
        sigma12 = (
            F.conv2d(pred_f * target_f, window, padding=pad, groups=self.channels)
            - mu1_mu2
        )

        c1 = (0.01 * self.data_range) ** 2
        c2 = (0.03 * self.data_range) ** 2
        denom = ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)).clamp_min(1e-6)
        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / denom
        ssim_val = _masked_mean(ssim_map.clamp(-1.0, 1.0), mask_f)
        return 1.0 - ssim_val


class SobelGradientLoss(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        kx = (
            torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                dtype=torch.float32,
            )
            / 4.0
        )
        ky = (
            torch.tensor(
                [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                dtype=torch.float32,
            )
            / 4.0
        )
        self.register_buffer("kx", kx.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))
        self.register_buffer("ky", ky.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        pred_f, target_f, mask_f = pred.float(), target.float(), mask.float()
        kx = self.kx.to(device=pred.device, dtype=torch.float32)
        ky = self.ky.to(device=pred.device, dtype=torch.float32)

        gx_p = F.conv2d(pred_f, kx, padding=1, groups=self.channels)
        gy_p = F.conv2d(pred_f, ky, padding=1, groups=self.channels)
        gx_t = F.conv2d(target_f, kx, padding=1, groups=self.channels)
        gy_t = F.conv2d(target_f, ky, padding=1, groups=self.channels)

        mask_eroded = (
            F.avg_pool2d(mask_f, kernel_size=3, stride=1, padding=1) > 0.99
        ).float()

        diff = (gx_p - gx_t).abs() + (gy_p - gy_t).abs()
        return _masked_mean(diff, mask_eroded)


class SpectralAngleLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        pred_f, target_f = pred.float(), target.float()
        dot = (pred_f * target_f).sum(dim=1, keepdim=True)
        norm_p = torch.sqrt((pred_f**2).sum(dim=1, keepdim=True) + self.eps)
        norm_t = torch.sqrt((target_f**2).sum(dim=1, keepdim=True) + self.eps)
        cos_sim = (dot / (norm_p * norm_t)).clamp(-1.0, 1.0)
        return _masked_mean(1.0 - cos_sim, mask.float())


class CompositeSRLoss(nn.Module):
    def __init__(self, loss_cfg, out_chans: int, norm_mode: str = "percentile"):
        super().__init__()
        self.cfg = loss_cfg
        self.out_chans = out_chans
        self.norm_mode = norm_mode

        if loss_cfg.pixel_loss_type == "charbonnier":
            self.pixel_loss = CharbonnierLoss(eps=loss_cfg.charbonnier_eps)
        elif loss_cfg.pixel_loss_type == "l1":
            self.pixel_loss = None
        else:
            raise ValueError(f"Unsupported pixel_loss_type: {loss_cfg.pixel_loss_type}")

        data_range = 6.0 if norm_mode == "zscore" else 1.0
        self.ssim_loss = (
            DifferentiableSSIMLoss(channels=out_chans, data_range=data_range)
            if loss_cfg.w_ssim > 0
            else None
        )
        self.grad_loss = (
            SobelGradientLoss(channels=out_chans) if loss_cfg.w_grad > 0 else None
        )
        self.spec_loss = (
            SpectralAngleLoss()
            if (loss_cfg.w_spectral > 0 and out_chans >= 2)
            else None
        )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        assert (
            pred.shape == target.shape
        ), f"Dimension mismatch: pred={tuple(pred.shape)} vs target={tuple(target.shape)}"

        pred_f, target_f, mask_f = pred.float(), target.float(), valid_mask.float()
        logs: Dict[str, float] = {}

        if self.pixel_loss is not None:
            l_pix = self.pixel_loss(pred_f, target_f, mask_f)
        else:
            l_pix = _masked_mean((pred_f - target_f).abs(), mask_f)

        total = self.cfg.w_pixel * l_pix
        logs["pixel"] = float(l_pix.detach().item())

        if self.ssim_loss is not None:
            l_ssim = self.ssim_loss(pred_f, target_f, mask_f)
            total = total + self.cfg.w_ssim * l_ssim
            logs["ssim"] = float(l_ssim.detach().item())

        if self.grad_loss is not None:
            l_grad = self.grad_loss(pred_f, target_f, mask_f)
            total = total + self.cfg.w_grad * l_grad
            logs["grad"] = float(l_grad.detach().item())

        if self.spec_loss is not None:
            l_spec = self.spec_loss(pred_f, target_f, mask_f)
            total = total + self.cfg.w_spectral * l_spec
            logs["spectral"] = float(l_spec.detach().item())

        logs["total"] = float(total.detach().item())
        return total, logs


# ---------------------------------------------------------------------------
# Optimizer & Scheduler
# ---------------------------------------------------------------------------
def build_optimizer(model: nn.Module, train_cfg) -> torch.optim.Optimizer:
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name
            or "relative_position_bias" in name
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": train_cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=train_cfg.lr, betas=train_cfg.betas)


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg):
    if train_cfg.scheduler == "cosine":
        warmup = max(0, train_cfg.warmup_epochs)
        total = max(1, train_cfg.epochs)

        def lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            progress = float(epoch - warmup) / float(max(1, total - warmup))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            min_ratio = train_cfg.min_lr / train_cfg.lr
            return min_ratio + (1.0 - min_ratio) * cosine

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    elif train_cfg.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=train_cfg.min_lr
        )
    raise ValueError(f"Unsupported scheduler: {train_cfg.scheduler}")


# ---------------------------------------------------------------------------
# Periodic Visual Comparison Grid (Every N Epochs on Fixed Validation Patches)
# ---------------------------------------------------------------------------
def _stretch_rgb(
    img_chw: np.ndarray,
    rgb_idx: List[int],
    p_low: Optional[np.ndarray] = None,
    p_high: Optional[np.ndarray] = None,
) -> np.ndarray:
    rgb = img_chw[[min(i, img_chw.shape[0] - 1) for i in rgb_idx[:3]]]
    if p_low is None or p_high is None:
        p_low = np.percentile(rgb, 2, axis=(1, 2), keepdims=True)
        p_high = np.percentile(rgb, 98, axis=(1, 2), keepdims=True)
    out = (rgb - p_low) / np.maximum(p_high - p_low, 1e-6)
    return np.clip(np.transpose(out, (1, 2, 0)), 0.0, 1.0)


@torch.no_grad()
def save_epoch_comparison_grid(
    model: nn.Module,
    val_ds: PairedSatelliteSRDataset,
    normalizer: SatelliteNormalizer,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    epoch: int,
    save_dir: Path,
    num_samples: int = 4,
) -> Path:
    """
    Runs inference on `num_samples` fixed evenly spaced validation patches and saves a
    clean (num_samples x 5) comparison image:
      [Sentinel-2 10m | Bicubic 5x (2m) | SwinSR 2m (Epoch E) | Ground Truth 2m | |Pred - GT|]
    """
    model.eval()
    save_dir.mkdir(parents=True, exist_ok=True)

    indices = np.linspace(
        0, len(val_ds) - 1, min(num_samples, len(val_ds)), dtype=int
    ).tolist()
    samples = [val_ds[i] for i in indices]

    lr_batch = torch.stack([s["lr"] for s in samples]).to(device)
    hr_batch = torch.stack([s["hr"] for s in samples]).to(device)
    mask_batch = torch.stack([s["valid_mask_hr"] for s in samples]).to(device)
    patch_ids = [s["patch_id"] for s in samples]

    with torch.amp.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
    ):
        pred_norm = model(lr_batch).float()

    # Sentinel-2 [B2, B3, B4, B8] -> RGB indices [2, 1, 0]; HR is RGB [0, 1, 2]
    lr_rgb_idx = [2, 1, 0] if normalizer.in_chans == 4 else [0, 1, 2]
    hr_rgb_idx = [0, 1, 2]
    bic_idx = lr_rgb_idx[: normalizer.out_chans]

    bic_norm = F.interpolate(
        lr_batch[:, bic_idx, :, :].float(),
        size=hr_batch.shape[-2:],
        mode="bicubic",
        align_corners=False,
    )

    data_range = normalizer.get_hr_physical_data_range()
    hr_is_uint8 = normalizer.stats.get("hr", {}).get("dtype", "") == "uint8"
    ssim_helper = DifferentiableSSIMLoss(
        channels=normalizer.out_chans, data_range=data_range
    ).to(device)

    lr_phys = normalizer.denormalize_lr(lr_batch.float().cpu().numpy())
    pred_phys_np = normalizer.denormalize_hr(pred_norm.cpu().numpy())
    bic_phys_np = normalizer.denormalize_hr(bic_norm.cpu().numpy())
    gt_phys_np = normalizer.denormalize_hr(hr_batch.float().cpu().numpy())

    if hr_is_uint8:
        pred_phys_np = np.clip(pred_phys_np, 0.0, 255.0)
        bic_phys_np = np.clip(bic_phys_np, 0.0, 255.0)
        gt_phys_np = np.clip(gt_phys_np, 0.0, 255.0)

    n = len(samples)
    fig, axes = plt.subplots(n, 5, figsize=(22, 4.4 * n))
    if n == 1:
        axes = axes[None, :]

    for r in range(n):
        v_mask = mask_batch[r, 0].cpu().numpy() > 0.5
        p_t = torch.from_numpy(pred_phys_np[r : r + 1]).to(device)
        b_t = torch.from_numpy(bic_phys_np[r : r + 1]).to(device)
        g_t = torch.from_numpy(gt_phys_np[r : r + 1]).to(device)
        m_t = mask_batch[r : r + 1]

        mse_pred = _masked_mean((p_t - g_t) ** 2, m_t).item()
        psnr_pred = 10.0 * math.log10((data_range**2) / max(mse_pred, 1e-10))
        ssim_pred = 1.0 - ssim_helper(p_t, g_t, m_t).item()

        mse_bic = _masked_mean((b_t - g_t) ** 2, m_t).item()
        psnr_bic = 10.0 * math.log10((data_range**2) / max(mse_bic, 1e-10))

        # Shared GT radiometric stretch so Bicubic, SwinSR, and GT are directly comparable
        gt_rgb = gt_phys_np[r][hr_rgb_idx]
        valid_gt = gt_rgb[:, v_mask] if np.any(v_mask) else gt_rgb.reshape(3, -1)
        p_low = np.percentile(valid_gt, 2, axis=1)[:, None, None]
        p_high = np.percentile(valid_gt, 98, axis=1)[:, None, None]

        lr_disp = _stretch_rgb(lr_phys[r], lr_rgb_idx)
        bic_disp = _stretch_rgb(bic_phys_np[r], hr_rgb_idx, p_low, p_high)
        pred_disp = _stretch_rgb(pred_phys_np[r], hr_rgb_idx, p_low, p_high)
        gt_disp = _stretch_rgb(gt_phys_np[r], hr_rgb_idx, p_low, p_high)

        diff_map = np.mean(np.abs(pred_phys_np[r] - gt_phys_np[r]), axis=0)
        diff_map = np.where(v_mask, diff_map, 0.0)
        mae_val = float(np.mean(diff_map[v_mask])) if np.any(v_mask) else 0.0
        vmax = float(np.percentile(diff_map[v_mask], 98)) if np.any(v_mask) else 1.0

        axes[r, 0].imshow(lr_disp, interpolation="nearest")
        axes[r, 0].set_title(f"Sentinel-2 10m\n{patch_ids[r][:22]}", fontsize=9)

        axes[r, 1].imshow(bic_disp)
        axes[r, 1].set_title(f"Bicubic 5x (2m)\nPSNR: {psnr_bic:.2f} dB", fontsize=9)

        axes[r, 2].imshow(pred_disp)
        axes[r, 2].set_title(
            f"SwinSR 2m (Ep {epoch:03d})\nPSNR: {psnr_pred:.2f} dB | SSIM: {ssim_pred:.4f}",
            fontsize=9,
            fontweight="bold",
        )

        axes[r, 3].imshow(gt_disp)
        axes[r, 3].set_title("Ground Truth (2m)", fontsize=9)

        im = axes[r, 4].imshow(diff_map, cmap="inferno", vmin=0.0, vmax=max(vmax, 1e-6))
        axes[r, 4].set_title(f"|Pred - GT|\nMAE: {mae_val:.2f}", fontsize=9)
        plt.colorbar(im, ax=axes[r, 4], fraction=0.046, pad=0.03)

        for c in range(5):
            axes[r, c].axis("off")

    fig.suptitle(
        f"SwinSatelliteSR Validation Visual Progress — Epoch {epoch:03d}",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = save_dir / f"epoch_{epoch:03d}_comparison.png"
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved visual comparison grid: {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Fast Validation Metrics (PSNR & SSIM in Physical Domain, Strictly FP32)
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: CompositeSRLoss,
    normalizer: SatelliteNormalizer,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    psnr_list = []
    ssim_list = []
    n_batches = 0

    data_range = normalizer.get_hr_physical_data_range()
    hr_is_uint8 = normalizer.stats.get("hr", {}).get("dtype", "") == "uint8"
    ssim_helper = DifferentiableSSIMLoss(
        channels=normalizer.out_chans, data_range=data_range
    ).to(device)

    for batch in val_loader:
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"].to(device, non_blocking=True)
        mask = batch["valid_mask_hr"].to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            pred = model(lr)

        loss, _ = criterion(pred.float(), hr.float(), mask.float())
        if not torch.isfinite(loss):
            continue

        total_loss += float(loss.item())
        n_batches += 1

        pred_np = normalizer.denormalize_hr(pred.float().cpu().numpy())
        hr_np = normalizer.denormalize_hr(hr.float().cpu().numpy())
        if hr_is_uint8:
            pred_np = np.clip(pred_np, 0.0, 255.0)
            hr_np = np.clip(hr_np, 0.0, 255.0)

        pred_phys = torch.from_numpy(pred_np).to(device)
        hr_phys = torch.from_numpy(hr_np).to(device)

        for i in range(pred_phys.shape[0]):
            m_i = mask[i : i + 1]
            if m_i.sum() < 10:
                continue
            mse = _masked_mean(
                (pred_phys[i : i + 1] - hr_phys[i : i + 1]) ** 2, m_i
            ).item()
            if not math.isfinite(mse):
                continue
            psnr = 10.0 * math.log10((data_range**2) / max(mse, 1e-10))
            ssim_val = (
                1.0 - ssim_helper(pred_phys[i : i + 1], hr_phys[i : i + 1], m_i).item()
            )
            if math.isfinite(psnr) and math.isfinite(ssim_val):
                psnr_list.append(psnr)
                ssim_list.append(ssim_val)

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "val_psnr": float(np.mean(psnr_list)) if psnr_list else 0.0,
        "val_ssim": float(np.mean(ssim_list)) if ssim_list else 0.0,
    }


def _load_history_from_csv(csv_path: Path) -> Dict[str, list]:
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_ssim": [],
    }
    if not csv_path.exists():
        return history
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                history["epoch"].append(int(row["epoch"]))
                history["train_loss"].append(float(row["train_loss"]))
                history["val_loss"].append(float(row["val_loss"]))
                history["val_psnr"].append(float(row["val_psnr"]))
                history["val_ssim"].append(float(row["val_ssim"]))
            except (KeyError, ValueError):
                continue
    return history


def plot_training_curves(history: Dict[str, list], save_path: Path) -> None:
    epochs = history["epoch"]
    if len(epochs) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["val_psnr"], color="tab:green", label="Val PSNR (dB)")
    axes[1].set_title("Validation PSNR (dB)")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(epochs, history["val_ssim"], color="tab:purple", label="Val SSIM")
    axes[2].set_title("Validation SSIM")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI Arguments
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train SwinSatelliteSR (Sentinel-2 10m -> 2m, 5x) on Google Colab"
    )
    p.add_argument("--data-root", type=str, default=COLAB_DATA_ROOT)
    p.add_argument(
        "--preset", type=str, default="base", choices=["light", "base", "deep"]
    )
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument(
        "--lr",
        type=float,
        default=8e-5,
        help="Peak learning rate (8e-5 recommended for base + 69k patches)",
    )
    p.add_argument(
        "--weight-decay",
        type=float,
        default=1e-2,
        help="AdamW weight decay (1e-2 prevents Transformer overfitting)",
    )
    p.add_argument(
        "--warmup-epochs",
        type=int,
        default=1,
        help="Warmup epochs (1 epoch = 2182 steps)",
    )
    p.add_argument(
        "--drop-path",
        type=float,
        default=0.15,
        help="Stochastic depth regularization rate",
    )
    p.add_argument(
        "--use-ema",
        action="store_true",
        help="Enable Exponential Moving Average (EMA) weights",
    )
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument(
        "--vis-every",
        type=int,
        default=5,
        help="Save visual comparison grid every N epochs (0=disable)",
    )
    p.add_argument(
        "--vis-samples",
        type=int,
        default=4,
        help="Number of validation patches in visual comparison grid",
    )
    p.add_argument(
        "--norm-mode",
        type=str,
        default="percentile",
        choices=["percentile", "zscore", "fixed_scale"],
    )
    p.add_argument(
        "--pixel-loss", type=str, default="charbonnier", choices=["charbonnier", "l1"]
    )
    p.add_argument("--w-ssim", type=float, default=0.15)
    p.add_argument("--w-grad", type=float, default=0.10)
    p.add_argument("--w-spectral", type=float, default=0.05)
    p.add_argument("--in-chans", type=int, default=None)
    p.add_argument("--out-chans", type=int, default=None)
    p.add_argument("--use-checkpoint", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--online-augment", action="store_true")
    p.add_argument("--recompute-stats", action="store_true")
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--log-dir", type=str, default=None)
    p.add_argument("--stats-path", type=str, default=None)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint .pth file, or 'auto' to resume full training state from last_model.pth",
    )
    p.add_argument(
        "--finetune-from",
        type=str,
        default=None,
        help="Load trained model weights only (fresh optimizer, new LR/weight_decay/EMA)",
    )
    p.add_argument("--inspect-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(args.preset)

    cfg.data.data_root = args.data_root
    cfg.data.norm_mode = args.norm_mode
    cfg.data.num_workers = args.num_workers
    if args.stats_path is not None:
        cfg.data.stats_path = args.stats_path

    cfg.model.use_checkpoint = args.use_checkpoint
    cfg.model.drop_path_rate = args.drop_path

    cfg.loss.pixel_loss_type = args.pixel_loss
    cfg.loss.w_ssim = args.w_ssim
    cfg.loss.w_grad = args.w_grad
    cfg.loss.w_spectral = args.w_spectral

    cfg.train.epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.grad_accum_steps = args.grad_accum
    cfg.train.lr = args.lr
    cfg.train.weight_decay = args.weight_decay
    cfg.train.warmup_epochs = args.warmup_epochs
    cfg.train.use_amp = not args.no_amp
    cfg.train.seed = args.seed
    if args.checkpoint_dir is not None:
        cfg.train.checkpoint_dir = args.checkpoint_dir
    if args.log_dir is not None:
        cfg.train.log_dir = args.log_dir
    if args.save_every is not None:
        cfg.train.save_every = args.save_every

    seed_everything(cfg.train.seed, deterministic=cfg.train.deterministic)
    Path(cfg.train.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.train.log_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.data.stats_path).parent.mkdir(parents=True, exist_ok=True)

    resume_path: Optional[Path] = None
    if args.resume is not None and args.finetune_from is None:
        if args.resume.lower() == "auto":
            candidate = Path(cfg.train.checkpoint_dir) / "last_model.pth"
            if candidate.exists():
                resume_path = candidate
                print(f"[AUTO-RESUME] Found checkpoint: {resume_path}")
            else:
                print(
                    f"[AUTO-RESUME] No existing checkpoint at {candidate}; starting fresh."
                )
        else:
            resume_path = Path(args.resume)
            if not resume_path.exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.train.use_amp and device.type == "cuda"
    use_bf16 = amp_enabled and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = amp_enabled and (not use_bf16)

    print(f"Using device: {device}")
    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)} | AMP={amp_enabled} | dtype={amp_dtype} | "
            f"EMA={args.use_ema} | WD={cfg.train.weight_decay} | DropPath={cfg.model.drop_path_rate}"
        )

    # 1. Inspect metadata
    meta = inspect_dataset_metadata(
        cfg.data.data_root, cfg.data.lr_subdir, cfg.data.hr_subdir
    )
    in_chans = args.in_chans if args.in_chans is not None else meta["in_chans"]
    out_chans = args.out_chans if args.out_chans is not None else meta["out_chans"]
    cfg.sync_channels(in_chans=in_chans, out_chans=out_chans)
    print(
        f"Configured model channels: in_chans={cfg.model.in_chans}, out_chans={cfg.model.out_chans}"
    )

    # 2. Build model & dummy verification
    model = build_model(cfg.model)
    verify_model_pipeline(
        model,
        batch_size=min(cfg.train.batch_size, 2),
        device=device,
        use_amp=amp_enabled,
    )
    model = model.to(device)

    if args.inspect_only:
        return

    # Load checkpoint if resuming or fine-tuning
    ckpt = None
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    elif args.finetune_from is not None:
        ft_path = Path(args.finetune_from)
        if not ft_path.exists():
            raise FileNotFoundError(f"Fine-tune checkpoint not found: {ft_path}")
        ckpt = torch.load(ft_path, map_location=device, weights_only=False)
        print(
            f"[FINETUNE] Loaded pretrained weights from: {ft_path} (fresh optimizer, LR={cfg.train.lr})"
        )

    # 3. Load normalization stats
    stats_file = Path(cfg.data.stats_path)
    if ckpt is not None and "norm_stats" in ckpt and not args.recompute_stats:
        normalizer = SatelliteNormalizer(ckpt["norm_stats"])
        print("[NORM] Loaded normalization statistics from checkpoint.")
    elif stats_file.exists() and not args.recompute_stats:
        normalizer = SatelliteNormalizer.load(str(stats_file))
        print(
            f"[NORM] Loaded cached normalization statistics from: {stats_file.resolve()}"
        )
    else:
        train_pairs = discover_paired_files(
            Path(cfg.data.data_root) / "train", cfg.data.lr_subdir, cfg.data.hr_subdir
        )
        normalizer = compute_normalization_stats(
            train_pairs=train_pairs,
            mode=cfg.data.norm_mode,
            percentile_low=cfg.data.percentile_low,
            percentile_high=cfg.data.percentile_high,
            lr_fixed_scale=cfg.data.lr_fixed_scale,
            hr_fixed_scale=cfg.data.hr_fixed_scale,
            clip_normalized=cfg.data.clip_normalized,
            treat_all_zero_as_nodata=cfg.data.treat_all_zero_as_nodata,
            lr_nodata_override=cfg.data.lr_nodata_override,
            hr_nodata_override=cfg.data.hr_nodata_override,
            save_path=cfg.data.stats_path,
            target_out_chans=cfg.model.out_chans,
        )

    assert (
        normalizer.in_chans == cfg.model.in_chans
        and normalizer.out_chans == cfg.model.out_chans
    ), (
        f"Stats channels ({normalizer.in_chans}->{normalizer.out_chans}) != "
        f"model channels ({cfg.model.in_chans}->{cfg.model.out_chans})"
    )
    hr_spans = [
        round(h - l, 4)
        for l, h in zip(normalizer.stats["hr"]["low"], normalizer.stats["hr"]["high"])
    ]
    assert all(
        s > 1e-3 for s in hr_spans
    ), f"Constant/Alpha HR band detected: {hr_spans}"
    print(
        f"[NORM] Verified channels: LR={normalizer.in_chans} -> HR={normalizer.out_chans} | HR spans={hr_spans}"
    )

    cfg.save(str(Path(cfg.train.log_dir) / "train_config.json"))

    # 4. Datasets & DataLoaders
    train_ds = PairedSatelliteSRDataset(
        data_root=cfg.data.data_root,
        split="train",
        normalizer=normalizer,
        lr_subdir=cfg.data.lr_subdir,
        hr_subdir=cfg.data.hr_subdir,
        lr_size=cfg.data.lr_size,
        hr_size=cfg.data.hr_size,
        augment=args.online_augment,
        treat_all_zero_as_nodata=cfg.data.treat_all_zero_as_nodata,
        lr_nodata_override=cfg.data.lr_nodata_override,
        hr_nodata_override=cfg.data.hr_nodata_override,
    )
    val_ds = PairedSatelliteSRDataset(
        data_root=cfg.data.data_root,
        split="val",
        normalizer=normalizer,
        lr_subdir=cfg.data.lr_subdir,
        hr_subdir=cfg.data.hr_subdir,
        lr_size=cfg.data.lr_size,
        hr_size=cfg.data.hr_size,
        augment=False,
        treat_all_zero_as_nodata=cfg.data.treat_all_zero_as_nodata,
        lr_nodata_override=cfg.data.lr_nodata_override,
        hr_nodata_override=cfg.data.hr_nodata_override,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and device.type == "cuda",
        drop_last=True,
        persistent_workers=cfg.data.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory and device.type == "cuda",
        drop_last=False,
        persistent_workers=cfg.data.num_workers > 0,
    )

    # 5. Loss, Optimizer, Scheduler, Scaler, EMA
    criterion = CompositeSRLoss(
        cfg.loss, out_chans=cfg.model.out_chans, norm_mode=cfg.data.norm_mode
    ).to(device)
    optimizer = build_optimizer(model, cfg.train)
    scheduler = build_scheduler(optimizer, cfg.train)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    best_metric = -float("inf") if cfg.train.select_best_by == "psnr" else float("inf")

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"])
        if resume_path is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt and use_scaler and ckpt["scaler_state_dict"]:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = ckpt["epoch"] + 1
            best_metric = ckpt.get("best_metric", best_metric)
            print(
                f"Resumed full training state from {resume_path} at epoch {start_epoch}."
            )
        else:
            best_metric = ckpt.get("best_metric", best_metric)
            print(
                f"Initialized fine-tuning from epoch {ckpt.get('epoch', '?')} (prev best PSNR={best_metric:.4f})."
            )

    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None
    if (
        ema is not None
        and resume_path is not None
        and ckpt is not None
        and "ema_state_dict" in ckpt
    ):
        ema.ema.load_state_dict(ckpt["ema_state_dict"])
        ema.num_updates = ckpt.get("ema_num_updates", 0)
        print(f"Restored EMA state (updates={ema.num_updates}).")

    # CSV Logger & curve history
    csv_path = Path(cfg.train.log_dir) / "training_log.csv"
    vis_dir = Path(cfg.train.log_dir) / "epoch_visuals"
    if resume_path is not None and csv_path.exists():
        history = _load_history_from_csv(csv_path)
    else:
        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "val_psnr": [],
            "val_ssim": [],
        }
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "epoch",
                    "lr",
                    "train_loss",
                    "val_loss",
                    "val_psnr",
                    "val_ssim",
                    "epoch_time_s",
                ]
            )

    # 6. Training Loop
    print(
        f"\nStarting training (epochs {start_epoch}->{cfg.train.epochs}) | "
        f"Train pairs: {len(train_ds):,} | Val pairs: {len(val_ds):,} | Visuals every {args.vis_every} ep"
    )
    print(f"Checkpoints -> {cfg.train.checkpoint_dir}")
    print(f"Logs/Plots  -> {cfg.train.log_dir}")
    print(f"Visuals     -> {vis_dir}")

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_steps = 0
        skipped_steps = 0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader),
            desc=f"Epoch {epoch:03d}/{cfg.train.epochs}",
        )
        for step, batch in pbar:
            lr = batch["lr"].to(device, non_blocking=True)
            hr = batch["hr"].to(device, non_blocking=True)
            mask = batch["valid_mask_hr"].to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                pred = model(lr)

            loss, loss_dict = criterion(pred.float(), hr.float(), mask.float())
            if not torch.isfinite(loss):
                skipped_steps += 1
                optimizer.zero_grad(set_to_none=True)
                if skipped_steps >= 5:
                    raise RuntimeError(
                        f"Aborting: {skipped_steps} non-finite losses in epoch {epoch}."
                    )
                continue

            loss_scaled = loss / cfg.train.grad_accum_steps
            scaler.scale(loss_scaled).backward()

            if step % cfg.train.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                if cfg.train.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.train.grad_clip_norm
                    )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

            running_loss += loss_dict["total"]
            n_steps += 1
            pbar.set_postfix(loss=f"{running_loss / n_steps:.4f}")

        train_loss = running_loss / max(n_steps, 1)
        current_lr = optimizer.param_groups[0]["lr"]

        # Validate using EMA weights when enabled
        eval_model = ema.ema if ema is not None else model
        val_metrics = validate(
            eval_model,
            val_loader,
            criterion,
            normalizer,
            device,
            amp_enabled,
            amp_dtype,
        )

        if cfg.train.scheduler == "plateau":
            scheduler.step(val_metrics["val_loss"])
        else:
            scheduler.step()

        elapsed = time.time() - t0
        tag = " (EMA)" if ema is not None else ""
        print(
            f"Epoch {epoch:03d}{tag} | LR: {current_lr:.2e} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['val_loss']:.4f} | Val PSNR: {val_metrics['val_psnr']:.2f} dB | "
            f"Val SSIM: {val_metrics['val_ssim']:.4f} | Time: {elapsed:.1f}s"
        )

        # Save visual comparison grid at Epoch 1 and every `vis_every` epochs (e.g., 5, 10, 15...)
        if args.vis_every > 0 and (
            epoch == 1 or epoch % args.vis_every == 0 or epoch == cfg.train.epochs
        ):
            save_epoch_comparison_grid(
                model=eval_model,
                val_ds=val_ds,
                normalizer=normalizer,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                epoch=epoch,
                save_dir=vis_dir,
                num_samples=args.vis_samples,
            )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    f"{current_lr:.6e}",
                    f"{train_loss:.6f}",
                    f"{val_metrics['val_loss']:.6f}",
                    f"{val_metrics['val_psnr']:.4f}",
                    f"{val_metrics['val_ssim']:.5f}",
                    f"{elapsed:.2f}",
                ]
            )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["val_loss"])
        history["val_psnr"].append(val_metrics["val_psnr"])
        history["val_ssim"].append(val_metrics["val_ssim"])
        plot_training_curves(history, Path(cfg.train.log_dir) / "training_curves.png")

        is_best = (
            val_metrics["val_psnr"] > best_metric
            if cfg.train.select_best_by == "psnr"
            else val_metrics["val_loss"] < best_metric
        )
        if is_best:
            best_metric = (
                val_metrics["val_psnr"]
                if cfg.train.select_best_by == "psnr"
                else val_metrics["val_loss"]
            )

        # Save last_model.pth with raw training weights + EMA weights (for exact resume)
        last_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_metric": best_metric,
            "val_metrics": val_metrics,
            "config": cfg.to_dict(),
            "norm_stats": normalizer.stats,
        }
        if ema is not None:
            last_payload["ema_state_dict"] = ema.ema.state_dict()
            last_payload["ema_num_updates"] = ema.num_updates
        torch.save(last_payload, Path(cfg.train.checkpoint_dir) / "last_model.pth")

        # Save best_model.pth with EMA weights directly as model_state_dict (seamless for evaluate.py/inference.py)
        if is_best:
            best_payload = dict(last_payload)
            best_payload["model_state_dict"] = eval_model.state_dict()
            torch.save(best_payload, Path(cfg.train.checkpoint_dir) / "best_model.pth")
            print(
                f"  -> Saved new best checkpoint (best {cfg.train.select_best_by}: {best_metric:.4f})"
            )

        if epoch % cfg.train.save_every == 0:
            torch.save(
                last_payload, Path(cfg.train.checkpoint_dir) / f"epoch_{epoch:03d}.pth"
            )


if __name__ == "__main__":
    main()
