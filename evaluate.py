"""
Independent Test-Set Evaluation & Baseline Comparison for SwinTransformer_SR (Colab Ready).
Evaluates the trained Swin Transformer 5x model against a Bicubic 5x baseline using:
  - PSNR (dB)
  - SSIM
  - MAE
  - RMSE
  - Spectral Angle Mapper (SAM, degrees)
  - ERGAS (scale ratio h/l = 2m/10m = 0.2)

Generates 5-panel visual comparisons:
  1. Original Sentinel-2 10m input
  2. Bicubic 2m reconstruction
  3. Swin Transformer 2m prediction
  4. Actual 2m ground truth
  5. Difference map |Prediction - Ground Truth|
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Ensure sibling modules (config.py, datasets/, models/) resolve when invoked from /content
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as skimage_ssim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config
from datasets.paired_satellite_dataset import (
    PairedSatelliteSRDataset,
    SatelliteNormalizer,
)
from models.swin_transformer_sr import build_model

DEFAULT_RESULTS_DIR = (
    "/content/drive/MyDrive/RokanHulu_SwinSR/results"
    if Path("/content/drive/MyDrive").exists()
    else "results"
)


# ---------------------------------------------------------------------------
# Remote Sensing Quantitative Metrics (Computed on Physical Scale, Valid Mask)
# ---------------------------------------------------------------------------
def compute_patch_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    valid_mask: np.ndarray,
    data_range: float,
    scale_factor: int = 5,
) -> Dict[str, float]:
    """
    Args:
        pred: [C, H, W] float32 in HR physical domain
        gt:   [C, H, W] float32 in HR physical domain
        valid_mask: [H, W] boolean mask (True = valid)
        data_range: dynamic range (MAX_I) for PSNR & SSIM
        scale_factor: 5 (10m / 2m)
    """
    C = gt.shape[0]
    if not np.any(valid_mask):
        return {
            k: float("nan") for k in ("psnr", "ssim", "mae", "rmse", "sam_deg", "ergas")
        }

    pred = np.nan_to_num(pred, nan=0.0, posinf=data_range, neginf=0.0)
    gt = np.nan_to_num(gt, nan=0.0, posinf=data_range, neginf=0.0)

    diff = pred[:, valid_mask] - gt[:, valid_mask]  # [C, N_valid]
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff**2))
    rmse = float(math.sqrt(max(mse, 0.0)))
    psnr = float(10.0 * math.log10((data_range**2) / max(mse, 1e-10)))

    # SSIM (fill invalid pixels with gt values so borders don't distort sliding window)
    pred_clean = np.where(valid_mask[None, :, :], pred, gt)
    ssim_bands = []
    for c in range(C):
        s = skimage_ssim(
            gt[c],
            pred_clean[c],
            data_range=data_range,
            gaussian_weights=True,
            sigma=1.5,
        )
        ssim_bands.append(float(s))
    ssim_val = float(np.mean(ssim_bands))

    # Spectral Angle Mapper (SAM in degrees) - meaningful when C >= 2
    if C >= 2:
        p_vec = np.maximum(pred[:, valid_mask], 0.0)  # [C, N]
        g_vec = np.maximum(gt[:, valid_mask], 0.0)    # [C, N]
        p_norm = np.linalg.norm(p_vec, axis=0)
        g_norm = np.linalg.norm(g_vec, axis=0)
        nz = (p_norm > 1e-6) & (g_norm > 1e-6)
        if np.any(nz):
            cos_theta = np.sum(p_vec[:, nz] * g_vec[:, nz], axis=0) / (
                p_norm[nz] * g_norm[nz]
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            sam_deg = float(np.mean(np.degrees(np.arccos(cos_theta))))
        else:
            sam_deg = float("nan")
    else:
        sam_deg = float("nan")

    # ERGAS = 100 * (h / l) * sqrt( (1/K) * sum_k (RMSE_k / mean_k)^2 )
    rel_sq = []
    for c in range(C):
        gt_c = gt[c, valid_mask]
        mean_c = float(np.mean(gt_c))
        if abs(mean_c) > 1e-6:
            rmse_c = float(math.sqrt(np.mean((pred[c, valid_mask] - gt_c) ** 2)))
            rel_sq.append((rmse_c / mean_c) ** 2)
    if rel_sq:
        ergas = float(100.0 * (1.0 / scale_factor) * math.sqrt(np.mean(rel_sq)))
    else:
        ergas = float("nan")

    return {
        "psnr": psnr,
        "ssim": ssim_val,
        "mae": mae,
        "rmse": rmse,
        "sam_deg": sam_deg,
        "ergas": ergas,
    }


# ---------------------------------------------------------------------------
# Visualization Helpers
# ---------------------------------------------------------------------------
def _to_rgb_display(
    img_chw: np.ndarray,
    rgb_indices: List[int],
    p_low: Optional[np.ndarray] = None,
    p_high: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Converts [C, H, W] satellite array to [H, W, 3] in [0, 1] using consistent percentile stretch."""
    C = img_chw.shape[0]
    if C == 1:
        rgb = np.repeat(img_chw, 3, axis=0)
    else:
        idx = [min(i, C - 1) for i in rgb_indices[:3]]
        while len(idx) < 3:
            idx.append(idx[-1])
        rgb = img_chw[idx]  # [3, H, W]

    if p_low is None or p_high is None:
        p_low = np.percentile(rgb, 2, axis=(1, 2), keepdims=True)
        p_high = np.percentile(rgb, 98, axis=(1, 2), keepdims=True)

    stretched = (rgb - p_low) / np.maximum(p_high - p_low, 1e-6)
    return np.clip(np.transpose(stretched, (1, 2, 0)), 0.0, 1.0)


def save_comparison_figure(
    patch_id: str,
    lr_phys: np.ndarray,
    bicubic_phys: np.ndarray,
    pred_phys: np.ndarray,
    gt_phys: np.ndarray,
    valid_mask: np.ndarray,
    swin_metrics: Dict[str, float],
    bic_metrics: Dict[str, float],
    lr_rgb_idx: List[int],
    hr_rgb_idx: List[int],
    save_path: Path,
) -> None:
    """Saves the 5-panel comparison: S2 10m | Bicubic 2m | SwinSR 2m | GT 2m | |Pred - GT|."""
    gt_rgb_raw = gt_phys[[min(i, gt_phys.shape[0] - 1) for i in hr_rgb_idx[:3]]]
    valid_gt = (
        gt_rgb_raw[:, valid_mask] if np.any(valid_mask) else gt_rgb_raw.reshape(3, -1)
    )
    p_low = np.percentile(valid_gt, 2, axis=1)[:, None, None]
    p_high = np.percentile(valid_gt, 98, axis=1)[:, None, None]

    lr_disp = _to_rgb_display(lr_phys, lr_rgb_idx)
    bic_disp = _to_rgb_display(bicubic_phys, hr_rgb_idx, p_low, p_high)
    pred_disp = _to_rgb_display(pred_phys, hr_rgb_idx, p_low, p_high)
    gt_disp = _to_rgb_display(gt_phys, hr_rgb_idx, p_low, p_high)

    # Mean absolute error map across spectral bands
    diff_map = np.mean(np.abs(pred_phys - gt_phys), axis=0)
    diff_map = np.where(valid_mask, diff_map, 0.0)
    vmax = float(np.percentile(diff_map[valid_mask], 98)) if np.any(valid_mask) else 1.0

    fig, axes = plt.subplots(1, 5, figsize=(24, 5))

    axes[0].imshow(lr_disp, interpolation="nearest")
    axes[0].set_title(
        f"1. Sentinel-2 10m Input\n({lr_phys.shape[1]}x{lr_phys.shape[2]})"
    )
    axes[0].axis("off")

    axes[1].imshow(bic_disp)
    axes[1].set_title(
        f"2. Bicubic 5x (2m)\nPSNR: {bic_metrics['psnr']:.2f} dB | SSIM: {bic_metrics['ssim']:.4f}"
    )
    axes[1].axis("off")

    axes[2].imshow(pred_disp)
    axes[2].set_title(
        f"3. SwinSatelliteSR (2m)\nPSNR: {swin_metrics['psnr']:.2f} dB | SSIM: {swin_metrics['ssim']:.4f}"
    )
    axes[2].axis("off")

    axes[3].imshow(gt_disp)
    axes[3].set_title(f"4. Ground Truth (2m)\n({gt_phys.shape[1]}x{gt_phys.shape[2]})")
    axes[3].axis("off")

    im = axes[4].imshow(diff_map, cmap="inferno", vmin=0.0, vmax=max(vmax, 1e-6))
    axes[4].set_title(
        f"5. |Prediction - GT|\nMAE: {swin_metrics['mae']:.2f} | SAM: {swin_metrics['sam_deg']:.2f}°"
    )
    axes[4].axis("off")
    plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

    fig.suptitle(f"Patch ID: {patch_id}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Evaluation Script
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate SwinSatelliteSR on Independent Test Set"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained checkpoint (best_model.pth)",
    )
    p.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override data_root saved in checkpoint",
    )
    p.add_argument("--results-dir", type=str, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--num-vis",
        type=int,
        default=12,
        help="Number of 5-panel comparison images to export",
    )
    p.add_argument(
        "--bicubic-band-indices",
        type=int,
        nargs="+",
        default=None,
        help="0-based Sentinel-2 band indices matching HR bands (auto-defaults to [2, 1, 0] for S2 B2/B3/B4/B8 -> RGB)",
    )
    p.add_argument(
        "--lr-rgb-indices",
        type=int,
        nargs=3,
        default=None,
        help="0-based RGB indices in LR (auto-defaults to [2, 1, 0] for S2 B2/B3/B4/B8)",
    )
    p.add_argument(
        "--hr-rgb-indices",
        type=int,
        nargs=3,
        default=[0, 1, 2],
        help="0-based RGB indices in HR",
    )
    p.add_argument(
        "--data-range",
        type=float,
        default=None,
        help="Override physical dynamic range for PSNR/SSIM",
    )
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (amp_enabled and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    normalizer = SatelliteNormalizer(ckpt["norm_stats"])

    if args.data_root is not None:
        cfg.data.data_root = args.data_root

    results_dir = Path(args.results_dir)
    vis_dir = results_dir / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = build_model(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"Loaded checkpoint '{args.checkpoint}' (epoch {ckpt.get('epoch', '?')}) "
        f"on {device} | AMP dtype={amp_dtype} | Channels: {cfg.model.in_chans}->{cfg.model.out_chans}"
    )

    # Load independent test dataset
    test_ds = PairedSatelliteSRDataset(
        data_root=cfg.data.data_root,
        split="test",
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
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=amp_enabled,
    )

    data_range = (
        args.data_range
        if args.data_range is not None
        else normalizer.get_hr_physical_data_range()
    )
    hr_is_uint8 = normalizer.stats.get("hr", {}).get("dtype", "") == "uint8"

    # Auto-align Sentinel-2 [B2(Blue), B3(Green), B4(Red), B8(NIR)] -> HR [R, G, B]
    bic_idx = args.bicubic_band_indices
    if bic_idx is None:
        if cfg.model.in_chans == 4 and cfg.model.out_chans == 3:
            bic_idx = [2, 1, 0]
        elif cfg.model.in_chans >= cfg.model.out_chans:
            bic_idx = list(range(cfg.model.out_chans))
        else:
            bic_idx = [i % cfg.model.in_chans for i in range(cfg.model.out_chans)]
    assert len(bic_idx) == cfg.model.out_chans, (
        f"--bicubic-band-indices length ({len(bic_idx)}) must equal out_chans ({cfg.model.out_chans})"
    )

    lr_rgb_idx = args.lr_rgb_indices
    if lr_rgb_idx is None:
        lr_rgb_idx = [2, 1, 0] if cfg.model.in_chans == 4 else [0, 1, 2]

    print(
        f"Evaluating {len(test_ds):,} test patches | data_range={data_range:.2f} | "
        f"bicubic_bands={bic_idx} | lr_rgb={lr_rgb_idx} | hr_rgb={args.hr_rgb_indices}"
    )

    swin_records: List[Dict[str, float]] = []
    bic_records: List[Dict[str, float]] = []
    per_patch_rows = []
    vis_saved = 0

    for batch in tqdm(test_loader, desc="Evaluating Test Set"):
        lr = batch["lr"].to(device, non_blocking=True)
        hr = batch["hr"]
        mask = batch["valid_mask_hr"].numpy()  # [B, 1, 640, 640]
        patch_ids = batch["patch_id"]

        # Swin Transformer 5x prediction (BF16/FP16 AMP -> FP32)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=amp_enabled
        ):
            pred_norm = model(lr).float().cpu().numpy()

        # Bicubic 5x baseline in normalized domain -> mapped to HR domain for fair cross-sensor comparison
        lr_selected = lr[:, bic_idx, :, :].float()
        bic_norm = (
            F.interpolate(
                lr_selected,
                size=(cfg.data.hr_size, cfg.data.hr_size),
                mode="bicubic",
                align_corners=False,
            )
            .cpu()
            .numpy()
        )

        lr_phys_batch = normalizer.denormalize_lr(lr.float().cpu().numpy())
        pred_phys_batch = normalizer.denormalize_hr(pred_norm)
        bic_phys_batch = normalizer.denormalize_hr(bic_norm)
        gt_phys_batch = normalizer.denormalize_hr(hr.float().numpy())

        # Clip uint8 HR domain predictions to physical [0, 255] bounds
        if hr_is_uint8:
            pred_phys_batch = np.clip(pred_phys_batch, 0.0, 255.0)
            bic_phys_batch = np.clip(bic_phys_batch, 0.0, 255.0)
            gt_phys_batch = np.clip(gt_phys_batch, 0.0, 255.0)

        for i in range(len(patch_ids)):
            pid = patch_ids[i]
            v_mask = mask[i, 0] > 0.5

            m_swin = compute_patch_metrics(
                pred_phys_batch[i],
                gt_phys_batch[i],
                v_mask,
                data_range,
                cfg.data.scale_factor,
            )
            m_bic = compute_patch_metrics(
                bic_phys_batch[i],
                gt_phys_batch[i],
                v_mask,
                data_range,
                cfg.data.scale_factor,
            )

            swin_records.append(m_swin)
            bic_records.append(m_bic)
            per_patch_rows.append(
                {
                    "patch_id": pid,
                    **{f"swin_{k}": v for k, v in m_swin.items()},
                    **{f"bicubic_{k}": v for k, v in m_bic.items()},
                }
            )

            if vis_saved < args.num_vis and np.any(v_mask):
                save_comparison_figure(
                    patch_id=pid,
                    lr_phys=lr_phys_batch[i],
                    bicubic_phys=bic_phys_batch[i],
                    pred_phys=pred_phys_batch[i],
                    gt_phys=gt_phys_batch[i],
                    valid_mask=v_mask,
                    swin_metrics=m_swin,
                    bic_metrics=m_bic,
                    lr_rgb_idx=lr_rgb_idx,
                    hr_rgb_idx=args.hr_rgb_indices,
                    save_path=vis_dir / f"compare_{vis_saved:03d}_{pid}.png",
                )
                vis_saved += 1

    # Aggregate statistics
    def _aggregate(records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        keys = ("psnr", "ssim", "mae", "rmse", "sam_deg", "ergas")
        agg = {}
        for k in keys:
            vals = [r[k] for r in records if not np.isnan(r[k])]
            agg[k] = {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
            }
        return agg

    summary = {
        "checkpoint": args.checkpoint,
        "num_test_patches": len(test_ds),
        "physical_data_range": data_range,
        "bicubic_lr_band_indices": bic_idx,
        "lr_rgb_indices": lr_rgb_idx,
        "hr_rgb_indices": args.hr_rgb_indices,
        "swin_transformer_sr": _aggregate(swin_records),
        "bicubic_5x_baseline": _aggregate(bic_records),
    }

    # Save JSON summary and per-patch CSV
    with open(results_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_path = results_dir / "per_patch_metrics.csv"
    if per_patch_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(per_patch_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_patch_rows)

    # Print formatted comparison table
    print("\n" + "=" * 78)
    print(f"INDEPENDENT TEST SET EVALUATION SUMMARY ({len(test_ds):,} patches)")
    print("=" * 78)
    print(
        f"{'Metric':<18} | {'Bicubic 5x Baseline':<24} | {'SwinSatelliteSR (5x)':<24}"
    )
    print("-" * 78)
    labels = [
        ("PSNR (dB) ↑", "psnr"),
        ("SSIM ↑", "ssim"),
        ("MAE ↓", "mae"),
        ("RMSE ↓", "rmse"),
        ("SAM (deg) ↓", "sam_deg"),
        ("ERGAS ↓", "ergas"),
    ]
    for label, key in labels:
        b = summary["bicubic_5x_baseline"][key]
        s = summary["swin_transformer_sr"][key]
        print(
            f"{label:<18} | {b['mean']:8.4f} ± {b['std']:<11.4f} | {s['mean']:8.4f} ± {s['std']:<11.4f}"
        )
    print("=" * 78)
    print(f"Saved summary       : {results_dir / 'evaluation_summary.json'}")
    print(f"Saved per-patch CSV : {csv_path}")
    print(f"Saved {vis_saved} 5-panel comparisons to: {vis_dir}")


if __name__ == "__main__":
    main()