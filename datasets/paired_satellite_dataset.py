"""
Paired Multispectral Satellite Dataset & Normalization Pipeline (Google Colab Configured).
Reads paired Sentinel-2 (10m, 128x128) and High-Resolution (2m, 640x640) GeoTIFF rasters
from pre-separated train/val/test directories without ever mixing splits.

Colab Paths:
- Local fast SSD dataset : /content/RokanHulu_Paired_Patches
- Google Drive backups   : /content/drive/MyDrive/RokanHulu_Dataset
- Saved norm statistics  : /content/drive/MyDrive/RokanHulu_Dataset/norm_stats_4to3.json
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

# ============================================================================
# GOOGLE COLAB DEFAULT PATHS
# ============================================================================
COLAB_DATA_ROOT = "/content/RokanHulu_Paired_Patches"
COLAB_DRIVE_DIR = "/content/drive/MyDrive/RokanHulu_Dataset"
DEFAULT_STATS_PATH = f"{COLAB_DRIVE_DIR}/norm_stats_4to3.json"

VALID_RASTER_EXTS = {".tif", ".tiff"}


def _extract_patch_id(filename: str) -> str:
    """
    Normalizes filenames to extract a canonical patch ID for robust pairing.
    Supports both identical names (e.g., 'patch_001.tif' <-> 'patch_001.tif') and
    sensor-prefixed/suffixed names (e.g., 's2_10m_001.tif' <-> 'hr_2m_001.tif').
    """
    stem = Path(filename).stem
    cleaned = re.sub(
        r"(?i)^(sentinel2|sentinel_2|s2|lr|highres|high_res|hr|gt|ref|10m|2m)[_\-]+",
        "",
        stem,
    )
    cleaned = re.sub(
        r"(?i)[_\-]+(sentinel2|sentinel_2|s2|lr|highres|high_res|hr|gt|ref|10m|2m)$",
        "",
        cleaned,
    )
    return cleaned if cleaned else stem


def discover_paired_files(
    split_dir: Path,
    lr_subdir: str = "sentinel2_10m",
    hr_subdir: str = "highres_2m",
) -> List[Tuple[str, Path, Path]]:
    """
    Discovers and pairs Sentinel-2 LR and 2m HR rasters inside a single split directory.
    Returns a sorted list of (patch_id, lr_path, hr_path).
    """
    split_dir = Path(split_dir)
    lr_dir = split_dir / lr_subdir
    hr_dir = split_dir / hr_subdir
    if not lr_dir.exists():
        raise FileNotFoundError(
            f"LR directory not found: {lr_dir}\n"
            f"Make sure you unzipped {COLAB_DRIVE_DIR}/*.zip into {COLAB_DATA_ROOT}."
        )
    if not hr_dir.exists():
        raise FileNotFoundError(
            f"HR directory not found: {hr_dir}\n"
            f"Make sure you unzipped {COLAB_DRIVE_DIR}/*.zip into {COLAB_DATA_ROOT}."
        )

    lr_files = sorted(
        [
            p
            for p in lr_dir.iterdir()
            if p.is_file()
            and not p.name.startswith("._")
            and p.suffix.lower() in VALID_RASTER_EXTS
        ]
    )
    hr_files = sorted(
        [
            p
            for p in hr_dir.iterdir()
            if p.is_file()
            and not p.name.startswith("._")
            and p.suffix.lower() in VALID_RASTER_EXTS
        ]
    )

    if not lr_files or not hr_files:
        raise RuntimeError(
            f"No GeoTIFF files found in {lr_dir} ({len(lr_files)}) or {hr_dir} ({len(hr_files)})."
        )

    # First attempt exact stem matching
    lr_by_stem = {p.stem: p for p in lr_files}
    hr_by_stem = {p.stem: p for p in hr_files}
    exact_common = sorted(set(lr_by_stem.keys()) & set(hr_by_stem.keys()))

    if len(exact_common) == len(lr_files) == len(hr_files):
        return [(pid, lr_by_stem[pid], hr_by_stem[pid]) for pid in exact_common]

    # Fallback: normalized patch-ID matching
    lr_by_id: Dict[str, Path] = {}
    for p in lr_files:
        pid = _extract_patch_id(p.name)
        if pid in lr_by_id:
            raise ValueError(
                f"Duplicate normalized LR patch ID '{pid}' in {lr_dir}: {lr_by_id[pid]} vs {p}"
            )
        lr_by_id[pid] = p

    hr_by_id: Dict[str, Path] = {}
    for p in hr_files:
        pid = _extract_patch_id(p.name)
        if pid in hr_by_id:
            raise ValueError(
                f"Duplicate normalized HR patch ID '{pid}' in {hr_dir}: {hr_by_id[pid]} vs {p}"
            )
        hr_by_id[pid] = p

    common_ids = sorted(set(lr_by_id.keys()) & set(hr_by_id.keys()))
    if not common_ids:
        raise RuntimeError(
            f"Failed to match any LR and HR patch IDs in {split_dir}. "
            f"Sample LR: {[p.name for p in lr_files[:3]]}, Sample HR: {[p.name for p in hr_files[:3]]}"
        )

    unmatched_lr = len(lr_by_id) - len(common_ids)
    unmatched_hr = len(hr_by_id) - len(common_ids)
    if unmatched_lr > 0 or unmatched_hr > 0:
        print(
            f"[WARNING] Split '{split_dir.name}': Matched {len(common_ids)} pairs "
            f"(unmatched LR: {unmatched_lr}, unmatched HR: {unmatched_hr})."
        )

    return [(pid, lr_by_id[pid], hr_by_id[pid]) for pid in common_ids]


def inspect_dataset_metadata(
    data_root: str = COLAB_DATA_ROOT,
    lr_subdir: str = "sentinel2_10m",
    hr_subdir: str = "highres_2m",
    max_samples_per_split: int = 25,
) -> Dict[str, Any]:
    """
    Inspects raster metadata across train/, val/, and test/ splits prior to model configuration.
    Verifies band counts, pixel dimensions, CRS, spatial resolutions, NoData values, and bounds alignment.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset root not found: {root}\n"
            f"Extract your Google Drive zips from {COLAB_DRIVE_DIR} to {COLAB_DATA_ROOT} first."
        )

    summary: Dict[str, Any] = {"splits": {}}

    print("=" * 72)
    print(f"RASTER METADATA INSPECTION: {root.resolve()}")
    print("=" * 72)

    detected_in_chans = set()
    detected_out_chans = set()
    detected_lr_dtypes = set()
    detected_hr_dtypes = set()
    detected_lr_nodata = set()
    detected_hr_nodata = set()

    for split in ("train", "val", "test"):
        split_dir = root / split
        if not split_dir.exists():
            print(f"[WARNING] Split folder missing: {split_dir}")
            continue

        pairs = discover_paired_files(split_dir, lr_subdir, hr_subdir)
        sample_pairs = pairs[:max_samples_per_split]

        lr_shapes, hr_shapes = set(), set()
        lr_res, hr_res = set(), set()
        crs_set = set()
        max_bounds_diff = 0.0

        for pid, lr_path, hr_path in sample_pairs:
            with rasterio.open(lr_path) as src_lr, rasterio.open(hr_path) as src_hr:
                detected_in_chans.add(src_lr.count)
                detected_out_chans.add(src_hr.count)
                detected_lr_dtypes.add(src_lr.dtypes[0])
                detected_hr_dtypes.add(src_hr.dtypes[0])
                detected_lr_nodata.add(src_lr.nodata)
                detected_hr_nodata.add(src_hr.nodata)

                lr_shapes.add((src_lr.count, src_lr.height, src_lr.width))
                hr_shapes.add((src_hr.count, src_hr.height, src_hr.width))
                lr_res.add(tuple(round(r, 6) for r in src_lr.res))
                hr_res.add(tuple(round(r, 6) for r in src_hr.res))
                crs_set.add((str(src_lr.crs), str(src_hr.crs)))

                b_lr, b_hr = src_lr.bounds, src_hr.bounds
                diff = max(
                    abs(b_lr.left - b_hr.left),
                    abs(b_lr.right - b_hr.right),
                    abs(b_lr.top - b_hr.top),
                    abs(b_lr.bottom - b_hr.bottom),
                )
                max_bounds_diff = max(max_bounds_diff, diff)

        summary["splits"][split] = {
            "num_pairs": len(pairs),
            "lr_shapes": [list(s) for s in lr_shapes],
            "hr_shapes": [list(s) for s in hr_shapes],
            "lr_res": [list(r) for r in lr_res],
            "hr_res": [list(r) for r in hr_res],
            "max_bounds_diff": max_bounds_diff,
        }
        print(
            f"[{split.upper():5s}] Pairs: {len(pairs):5d} | LR(C,H,W): {lr_shapes} res={lr_res} | "
            f"HR(C,H,W): {hr_shapes} res={hr_res} | MaxBoundsDiff: {max_bounds_diff:.4f}"
        )

    if len(detected_in_chans) != 1 or len(detected_out_chans) != 1:
        raise RuntimeError(
            f"Inconsistent band counts detected! LR bands={detected_in_chans}, HR bands={detected_out_chans}"
        )

    summary["in_chans"] = next(iter(detected_in_chans))
    summary["out_chans"] = next(iter(detected_out_chans))
    summary["lr_dtypes"] = sorted(detected_lr_dtypes)
    summary["hr_dtypes"] = sorted(detected_hr_dtypes)
    summary["lr_nodata"] = [x for x in detected_lr_nodata if x is not None]
    summary["hr_nodata"] = [x for x in detected_hr_nodata if x is not None]

    print("-" * 72)
    print(
        f"Detected Sentinel-2 LR  : {summary['in_chans']} bands | dtype={summary['lr_dtypes']} | nodata={summary['lr_nodata']}"
    )
    print(
        f"Detected High-Res 2m HR : {summary['out_chans']} bands | dtype={summary['hr_dtypes']} | nodata={summary['hr_nodata']}"
    )
    print("=" * 72)
    return summary


def build_valid_mask(
    arr: np.ndarray,
    nodata_val: Optional[float] = None,
    treat_all_zero_as_nodata: bool = True,
) -> np.ndarray:
    """
    Computes a 2D boolean valid-pixel mask [H, W] for a [C, H, W] raster array.
    Marks NaN, Inf, raster all-band NoData, and optionally all-zero border pixels as invalid (False),
    while preserving valid dark canopy shadows where only a single band equals 0.
    """
    valid = np.all(np.isfinite(arr), axis=0)
    if nodata_val is not None and not np.isnan(nodata_val):
        valid &= ~np.all(arr == nodata_val, axis=0)
    if treat_all_zero_as_nodata:
        valid &= ~np.all(arr == 0, axis=0)
    return valid


class SatelliteNormalizer:
    """
    Consistent multispectral normalizer fitted strictly on training-set statistics.
    Supports independent normalization for Sentinel-2 LR and High-Resolution 2m HR sensors,
    with constant-band protection and outlier clamping for numerical stability.
    """

    def __init__(self, stats: Dict[str, Any]):
        self.stats = stats
        self.mode: str = stats["mode"]
        self.in_chans: int = int(stats["in_chans"])
        self.out_chans: int = int(stats["out_chans"])
        self.clip_normalized: bool = bool(stats.get("clip_normalized", False))

        self.lr_low = np.array(stats["lr"]["low"], dtype=np.float32)[:, None, None]
        self.lr_high = np.array(stats["lr"]["high"], dtype=np.float32)[:, None, None]
        self.lr_mean = np.array(stats["lr"]["mean"], dtype=np.float32)[:, None, None]
        self.lr_std = np.array(stats["lr"]["std"], dtype=np.float32)[:, None, None]
        self.lr_scale = float(stats["lr"].get("fixed_scale", 10000.0))

        self.hr_low = np.array(stats["hr"]["low"], dtype=np.float32)[:, None, None]
        self.hr_high = np.array(stats["hr"]["high"], dtype=np.float32)[:, None, None]
        self.hr_mean = np.array(stats["hr"]["mean"], dtype=np.float32)[:, None, None]
        self.hr_std = np.array(stats["hr"]["std"], dtype=np.float32)[:, None, None]
        self.hr_scale = float(stats["hr"].get("fixed_scale", 255.0))

    def normalize_lr(
        self, x: np.ndarray, valid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        x = x.astype(np.float32, copy=True)
        if valid_mask is not None and not np.all(valid_mask):
            for c in range(x.shape[0]):
                x[c][~valid_mask] = self.lr_mean[c, 0, 0]

        if self.mode == "percentile":
            span = self.lr_high - self.lr_low
            denom = np.where(span < 1e-4, max(self.lr_scale, 1.0), span)
            out = (x - self.lr_low) / denom
        elif self.mode == "zscore":
            out = (x - self.lr_mean) / np.maximum(self.lr_std, 1e-4)
        elif self.mode == "fixed_scale":
            out = x / self.lr_scale
        else:
            raise ValueError(f"Unsupported norm_mode: {self.mode}")

        if self.clip_normalized and self.mode in ("percentile", "fixed_scale"):
            out = np.clip(out, 0.0, 1.0)

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        out = np.clip(out, -10.0, 10.0)
        return out.astype(np.float32)

    def normalize_hr(
        self, y: np.ndarray, valid_mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        y = y.astype(np.float32, copy=True)
        if valid_mask is not None and not np.all(valid_mask):
            for c in range(y.shape[0]):
                y[c][~valid_mask] = self.hr_mean[c, 0, 0]

        if self.mode == "percentile":
            span = self.hr_high - self.hr_low
            denom = np.where(span < 1e-3, max(self.hr_scale, 1.0), span)
            out = (y - self.hr_low) / denom
        elif self.mode == "zscore":
            out = (y - self.hr_mean) / np.maximum(self.hr_std, 1e-3)
        elif self.mode == "fixed_scale":
            out = y / self.hr_scale
        else:
            raise ValueError(f"Unsupported norm_mode: {self.mode}")

        if self.clip_normalized and self.mode in ("percentile", "fixed_scale"):
            out = np.clip(out, 0.0, 1.0)

        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        out = np.clip(out, -10.0, 10.0)
        return out.astype(np.float32)

    def denormalize_hr(self, y_norm: np.ndarray) -> np.ndarray:
        """Converts normalized model output [C, H, W] or [B, C, H, W] back to HR physical scale."""
        is_batched = y_norm.ndim == 4
        low = self.hr_low[None] if is_batched else self.hr_low
        high = self.hr_high[None] if is_batched else self.hr_high
        mean = self.hr_mean[None] if is_batched else self.hr_mean
        std = self.hr_std[None] if is_batched else self.hr_std

        if self.mode == "percentile":
            span = high - low
            denom = np.where(span < 1e-3, max(self.hr_scale, 1.0), span)
            return y_norm * denom + low
        elif self.mode == "zscore":
            return y_norm * np.maximum(std, 1e-3) + mean
        elif self.mode == "fixed_scale":
            return y_norm * self.hr_scale
        raise ValueError(f"Unsupported norm_mode: {self.mode}")

    def denormalize_lr(self, x_norm: np.ndarray) -> np.ndarray:
        is_batched = x_norm.ndim == 4
        low = self.lr_low[None] if is_batched else self.lr_low
        high = self.lr_high[None] if is_batched else self.lr_high
        mean = self.lr_mean[None] if is_batched else self.lr_mean
        std = self.lr_std[None] if is_batched else self.lr_std

        if self.mode == "percentile":
            span = high - low
            denom = np.where(span < 1e-4, max(self.lr_scale, 1.0), span)
            return x_norm * denom + low
        elif self.mode == "zscore":
            return x_norm * np.maximum(std, 1e-4) + mean
        elif self.mode == "fixed_scale":
            return x_norm * self.lr_scale
        raise ValueError(f"Unsupported norm_mode: {self.mode}")

    def get_hr_physical_data_range(self) -> float:
        """Estimates appropriate dynamic range (MAX_I) for PSNR/SSIM in HR physical domain."""
        hr_dtype = self.stats.get("hr", {}).get("dtype", "float32")
        if self.mode == "fixed_scale":
            return float(self.hr_scale)
        if hr_dtype == "uint8":
            return 255.0
        p_span = float(np.mean(self.hr_high - self.hr_low))
        return max(p_span, 1.0)

    def save(self, path: str = DEFAULT_STATS_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.stats, f, indent=2)

    @classmethod
    def load(cls, path: str = DEFAULT_STATS_PATH) -> "SatelliteNormalizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))


def compute_normalization_stats(
    train_pairs: List[Tuple[str, Path, Path]],
    mode: str = "percentile",
    percentile_low: float = 1.0,
    percentile_high: float = 99.0,
    lr_fixed_scale: float = 10000.0,
    hr_fixed_scale: float = 255.0,
    clip_normalized: bool = False,
    treat_all_zero_as_nodata: bool = True,
    lr_nodata_override: Optional[float] = None,
    hr_nodata_override: Optional[float] = None,
    max_pixels_per_band: int = 2_000_000,
    save_path: Optional[str] = DEFAULT_STATS_PATH,
    originals_only: bool = True,
    target_out_chans: Optional[int] = 3,
) -> SatelliteNormalizer:
    """
    Computes per-band mean, std, and percentiles STRICTLY from the training set valid pixels.
    Skips offline '_aug_' geometric copies by default (identical pixel values, 6x faster).
    If target_out_chans == 3 and HR rasters are 4-band RGBA, drops Band 4 (Alpha) and uses
    it as the valid-pixel mask.
    """
    if originals_only:
        orig_pairs = [p for p in train_pairs if "_aug_" not in p[1].name]
        if orig_pairs:
            print(
                f"Filtering offline augmentations for stats: using {len(orig_pairs):,} original pairs "
                f"(skipped {len(train_pairs) - len(orig_pairs):,} geometric copies)."
            )
            train_pairs = orig_pairs

    rng = np.random.default_rng(42)
    n_pairs = len(train_pairs)
    samples_per_img = max(256, max_pixels_per_band // max(n_pairs, 1))

    lr_samples: Optional[List[List[np.ndarray]]] = None
    hr_samples: Optional[List[List[np.ndarray]]] = None
    lr_sum = lr_sq_sum = None
    hr_sum = hr_sq_sum = None
    lr_count = hr_count = 0
    lr_dtype = hr_dtype = "float32"

    print(
        f"Computing training-set normalization statistics over {n_pairs:,} pairs (mode='{mode}')..."
    )

    for _, lr_path, hr_path in train_pairs:
        with rasterio.open(lr_path) as src_lr:
            lr_arr = src_lr.read().astype(np.float64)
            lr_nd = (
                lr_nodata_override if lr_nodata_override is not None else src_lr.nodata
            )
            lr_dtype = src_lr.dtypes[0]
        with rasterio.open(hr_path) as src_hr:
            hr_all = src_hr.read().astype(np.float64)
            hr_nd = (
                hr_nodata_override if hr_nodata_override is not None else src_hr.nodata
            )
            hr_dtype = src_hr.dtypes[0]

        if target_out_chans == 3 and hr_all.shape[0] == 4:
            alpha_valid = hr_all[3] > 0
            hr_arr = hr_all[:3]
            hr_valid = build_valid_mask(hr_arr, hr_nd, treat_all_zero_as_nodata) & alpha_valid
        else:
            hr_arr = hr_all
            hr_valid = build_valid_mask(hr_arr, hr_nd, treat_all_zero_as_nodata)

        c_lr, c_hr = lr_arr.shape[0], hr_arr.shape[0]
        if lr_samples is None:
            lr_samples = [[] for _ in range(c_lr)]
            hr_samples = [[] for _ in range(c_hr)]
            lr_sum = np.zeros(c_lr, dtype=np.float64)
            lr_sq_sum = np.zeros(c_lr, dtype=np.float64)
            hr_sum = np.zeros(c_hr, dtype=np.float64)
            hr_sq_sum = np.zeros(c_hr, dtype=np.float64)

        lr_valid = build_valid_mask(lr_arr, lr_nd, treat_all_zero_as_nodata)

        if np.any(lr_valid):
            vals = lr_arr[:, lr_valid]
            lr_sum += vals.sum(axis=1)
            lr_sq_sum += (vals**2).sum(axis=1)
            lr_count += vals.shape[1]
            k = min(samples_per_img, vals.shape[1])
            idx = rng.choice(vals.shape[1], size=k, replace=False)
            for c in range(c_lr):
                lr_samples[c].append(vals[c, idx].astype(np.float32))

        if np.any(hr_valid):
            vals = hr_arr[:, hr_valid]
            hr_sum += vals.sum(axis=1)
            hr_sq_sum += (vals**2).sum(axis=1)
            hr_count += vals.shape[1]
            k = min(samples_per_img, vals.shape[1])
            idx = rng.choice(vals.shape[1], size=k, replace=False)
            for c in range(c_hr):
                hr_samples[c].append(vals[c, idx].astype(np.float32))

    if lr_count == 0 or hr_count == 0:
        raise RuntimeError("No valid (non-NoData) pixels found in training dataset!")

    lr_mean = lr_sum / lr_count
    lr_std = np.sqrt(np.maximum(lr_sq_sum / lr_count - lr_mean**2, 1e-8))
    hr_mean = hr_sum / hr_count
    hr_std = np.sqrt(np.maximum(hr_sq_sum / hr_count - hr_mean**2, 1e-8))

    lr_low = [
        float(np.percentile(np.concatenate(s), percentile_low)) for s in lr_samples
    ]
    lr_high = [
        float(np.percentile(np.concatenate(s), percentile_high)) for s in lr_samples
    ]
    hr_low = [
        float(np.percentile(np.concatenate(s), percentile_low)) for s in hr_samples
    ]
    hr_high = [
        float(np.percentile(np.concatenate(s), percentile_high)) for s in hr_samples
    ]

    stats = {
        "mode": mode,
        "percentile_low": percentile_low,
        "percentile_high": percentile_high,
        "clip_normalized": clip_normalized,
        "in_chans": len(lr_mean),
        "out_chans": len(hr_mean),
        "lr": {
            "mean": lr_mean.tolist(),
            "std": lr_std.tolist(),
            "low": lr_low,
            "high": lr_high,
            "fixed_scale": lr_fixed_scale,
            "dtype": lr_dtype,
        },
        "hr": {
            "mean": hr_mean.tolist(),
            "std": hr_std.tolist(),
            "low": hr_low,
            "high": hr_high,
            "fixed_scale": hr_fixed_scale,
            "dtype": hr_dtype,
        },
    }

    normalizer = SatelliteNormalizer(stats)
    if save_path is not None:
        normalizer.save(save_path)
        print(f"Saved training normalization statistics to: {save_path}")
    return normalizer


def load_or_compute_normalizer(
    data_root: str = COLAB_DATA_ROOT,
    stats_path: str = DEFAULT_STATS_PATH,
    mode: str = "percentile",
    **kwargs,
) -> SatelliteNormalizer:
    """
    Loads cached normalization stats from Google Drive if present;
    otherwise computes them from the training split and saves to Drive.
    """
    if Path(stats_path).exists():
        print(f"Loaded cached normalization stats from: {stats_path}")
        return SatelliteNormalizer.load(stats_path)

    train_pairs = discover_paired_files(Path(data_root) / "train")
    return compute_normalization_stats(
        train_pairs=train_pairs,
        mode=mode,
        save_path=stats_path,
        **kwargs,
    )


class PairedSatelliteSRDataset(Dataset):
    """
    PyTorch Dataset for paired Sentinel-2 (10m, 128x128) and HR (2m, 640x640) rasters.
    Automatically slices RGBA Band 4 (Alpha) when normalizer.out_chans == 3 and uses it
    as an exact valid-pixel mask without modifying GeoTIFF files on disk.
    """

    def __init__(
        self,
        data_root: str = COLAB_DATA_ROOT,
        split: str = "train",
        normalizer: Optional[SatelliteNormalizer] = None,
        lr_subdir: str = "sentinel2_10m",
        hr_subdir: str = "highres_2m",
        lr_size: int = 128,
        hr_size: int = 640,
        augment: bool = False,
        treat_all_zero_as_nodata: bool = True,
        lr_nodata_override: Optional[float] = None,
        hr_nodata_override: Optional[float] = None,
    ):
        super().__init__()
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.split = split
        if normalizer is None:
            if not Path(DEFAULT_STATS_PATH).exists():
                raise ValueError(
                    f"No normalizer passed and {DEFAULT_STATS_PATH} does not exist yet. "
                    "Call load_or_compute_normalizer() first."
                )
            normalizer = SatelliteNormalizer.load(DEFAULT_STATS_PATH)
        self.normalizer = normalizer
        self.lr_size = lr_size
        self.hr_size = hr_size
        self.scale = hr_size // lr_size
        assert (
            hr_size == lr_size * 5
        ), f"Expected exact 5x ratio (128->640), got {lr_size}->{hr_size}."

        self.augment = augment and (split == "train")
        self.treat_all_zero_as_nodata = treat_all_zero_as_nodata
        self.lr_nodata_override = lr_nodata_override
        self.hr_nodata_override = hr_nodata_override

        split_dir = Path(data_root) / split
        self.pairs = discover_paired_files(split_dir, lr_subdir, hr_subdir)

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _sync_d4_augment(
        lr: np.ndarray,
        hr: np.ndarray,
        mask_lr: np.ndarray,
        mask_hr: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Lossless synchronized flips & 90-degree rotations preserving exact 5x alignment."""
        if np.random.rand() < 0.5:
            lr = np.flip(lr, axis=2)
            hr = np.flip(hr, axis=2)
            mask_lr = np.flip(mask_lr, axis=1)
            mask_hr = np.flip(mask_hr, axis=1)

        if np.random.rand() < 0.5:
            lr = np.flip(lr, axis=1)
            hr = np.flip(hr, axis=1)
            mask_lr = np.flip(mask_lr, axis=0)
            mask_hr = np.flip(mask_hr, axis=0)

        k = np.random.randint(0, 4)
        if k > 0:
            lr = np.rot90(lr, k=k, axes=(1, 2))
            hr = np.rot90(hr, k=k, axes=(1, 2))
            mask_lr = np.rot90(mask_lr, k=k, axes=(0, 1))
            mask_hr = np.rot90(mask_hr, k=k, axes=(0, 1))

        return (
            np.ascontiguousarray(lr),
            np.ascontiguousarray(hr),
            np.ascontiguousarray(mask_lr),
            np.ascontiguousarray(mask_hr),
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        patch_id, lr_path, hr_path = self.pairs[idx]

        with rasterio.open(lr_path) as src_lr:
            lr_raw = src_lr.read().astype(np.float32)
            lr_nd = (
                self.lr_nodata_override
                if self.lr_nodata_override is not None
                else src_lr.nodata
            )

        with rasterio.open(hr_path) as src_hr:
            hr_all = src_hr.read().astype(np.float32)
            hr_nd = (
                self.hr_nodata_override
                if self.hr_nodata_override is not None
                else src_hr.nodata
            )

        if lr_raw.shape[1:] != (self.lr_size, self.lr_size):
            raise ValueError(
                f"LR patch {lr_path} has shape {lr_raw.shape[1:]}, expected ({self.lr_size}, {self.lr_size})."
            )
        if hr_all.shape[1:] != (self.hr_size, self.hr_size):
            raise ValueError(
                f"HR patch {hr_path} has shape {hr_all.shape[1:]}, expected ({self.hr_size}, {self.hr_size})."
            )

        # Drop RGBA Alpha channel (Band 4) and use it directly as valid-pixel mask
        if hr_all.shape[0] == 4 and self.normalizer.out_chans == 3:
            alpha_valid = hr_all[3] > 0
            hr_raw = hr_all[:3]
            mask_hr = (
                build_valid_mask(hr_raw, hr_nd, self.treat_all_zero_as_nodata)
                & alpha_valid
            )
        else:
            hr_raw = hr_all
            mask_hr = build_valid_mask(hr_raw, hr_nd, self.treat_all_zero_as_nodata)

        if lr_raw.shape[0] != self.normalizer.in_chans:
            raise ValueError(
                f"LR band count ({lr_raw.shape[0]}) != normalizer.in_chans ({self.normalizer.in_chans})."
            )
        if hr_raw.shape[0] != self.normalizer.out_chans:
            raise ValueError(
                f"HR band count ({hr_raw.shape[0]}) != normalizer.out_chans ({self.normalizer.out_chans})."
            )

        mask_lr = build_valid_mask(lr_raw, lr_nd, self.treat_all_zero_as_nodata)
        mask_lr_up = np.repeat(
            np.repeat(mask_lr, self.scale, axis=0), self.scale, axis=1
        )
        combined_mask_hr = mask_hr & mask_lr_up

        lr_norm = self.normalizer.normalize_lr(lr_raw, valid_mask=mask_lr)
        hr_norm = self.normalizer.normalize_hr(hr_raw, valid_mask=combined_mask_hr)

        if self.augment:
            lr_norm, hr_norm, mask_lr, combined_mask_hr = self._sync_d4_augment(
                lr_norm, hr_norm, mask_lr, combined_mask_hr
            )

        return {
            "lr": torch.from_numpy(lr_norm),
            "hr": torch.from_numpy(hr_norm),
            "valid_mask_lr": torch.from_numpy(mask_lr.astype(np.float32)).unsqueeze(0),
            "valid_mask_hr": torch.from_numpy(
                combined_mask_hr.astype(np.float32)
            ).unsqueeze(0),
            "patch_id": patch_id,
            "lr_path": str(lr_path),
            "hr_path": str(hr_path),
        }


if __name__ == "__main__":
    meta = inspect_dataset_metadata(COLAB_DATA_ROOT)
    normalizer = load_or_compute_normalizer(
        data_root=COLAB_DATA_ROOT,
        stats_path=DEFAULT_STATS_PATH,
        mode="percentile",
        target_out_chans=3,
    )

    train_ds = PairedSatelliteSRDataset(COLAB_DATA_ROOT, "train", normalizer, augment=False)
    val_ds = PairedSatelliteSRDataset(COLAB_DATA_ROOT, "val", normalizer, augment=False)
    test_ds = PairedSatelliteSRDataset(COLAB_DATA_ROOT, "test", normalizer, augment=False)

    sample = train_ds[0]
    print(f"Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
    print(
        f"Sample '{sample['patch_id']}' -> LR: {tuple(sample['lr'].shape)}, "
        f"HR: {tuple(sample['hr'].shape)}, valid={sample['valid_mask_hr'].mean()*100:.1f}%"
    )