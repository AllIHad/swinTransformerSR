"""
Geospatial Inference & QGIS-Ready GeoTIFF Export Pipeline for SwinTransformer_SR (Google Colab Configured).
Transforms new Sentinel-2 10m GeoTIFF imagery (either single 128x128 patches or
large multi-kilometer scenes) into exact 2m resolution GeoTIFF rasters (5x upscaling).

Preserves:
- Coordinate Reference System (CRS)
- Exact geographic spatial bounds
- Exact 2m Affine geotransform (src.transform * Affine.scale(1/5, 1/5))
- Output spectral band count & raster dtype
- NoData masking and LZW-compressed tiled BigTIFF/GeoTIFF output for QGIS
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Ensure sibling modules (config.py, datasets/, models/) resolve when called from /content
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch
from tqdm import tqdm

from config import Config, COLAB_DATA_ROOT, COLAB_DRIVE_RUN_DIR
from datasets.paired_satellite_dataset import SatelliteNormalizer, build_valid_mask
from models.swin_transformer_sr import build_model

# ============================================================================
# GOOGLE COLAB DEFAULT INFERENCE PATHS
# ============================================================================
DEFAULT_CHECKPOINT = f"{COLAB_DRIVE_RUN_DIR}/checkpoints/best_model.pth"
DEFAULT_INPUT = f"{COLAB_DATA_ROOT}/test/sentinel2_10m"
DEFAULT_OUTPUT = f"{COLAB_DRIVE_RUN_DIR}/results/inference_2m"


def _make_2d_hann_weight(size: int, margin: int = 8) -> np.ndarray:
    """Smooth 2D cosine taper weights to eliminate tile boundary seams during mosaic blending."""
    if margin <= 0 or margin * 2 >= size:
        return np.ones((size, size), dtype=np.float32)
    ramp = 0.5 * (
        1.0 - np.cos(np.pi * np.arange(1, margin + 1, dtype=np.float32) / (margin + 1))
    )
    w1d = np.ones(size, dtype=np.float32)
    w1d[:margin] = ramp
    w1d[-margin:] = ramp[::-1]
    return np.outer(w1d, w1d).astype(np.float32)


def _compute_tile_starts(length: int, tile_size: int, overlap: int) -> List[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    assert stride > 0, "tile_overlap must be smaller than tile_size"
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] + tile_size < length:
        starts.append(length - tile_size)
    return starts


def _cast_output_array(
    arr: np.ndarray,
    output_dtype: str,
    valid_mask_hr: np.ndarray,
    nodata_val: Optional[float],
) -> Tuple[np.ndarray, Optional[float]]:
    if output_dtype == "uint8":
        out = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        nd = 0 if nodata_val is None else int(nodata_val)
    elif output_dtype == "uint16":
        out = np.clip(np.rint(arr), 0, 65535).astype(np.uint16)
        nd = 0 if nodata_val is None else int(nodata_val)
    elif output_dtype == "float32":
        out = arr.astype(np.float32)
        nd = -9999.0 if nodata_val is None else float(nodata_val)
    else:
        raise ValueError(f"Unsupported output_dtype: {output_dtype}")

    if not np.all(valid_mask_hr) and nd is not None:
        out[:, ~valid_mask_hr] = nd
    return out, nd


@torch.no_grad()
def super_resolve_geotiff(
    input_path: Path,
    output_path: Path,
    model: torch.nn.Module,
    normalizer: SatelliteNormalizer,
    cfg: Config,
    device: torch.device,
    tile_size: int = 128,
    tile_overlap: int = 16,
    batch_size: int = 4,
    output_dtype: str = "float32",
    nodata_val: Optional[float] = None,
    use_amp: bool = True,
) -> None:
    scale = cfg.model.upscale
    assert scale == 5, f"Expected 5x model upscale, got {scale}"

    with rasterio.open(input_path) as src:
        lr_raw = src.read().astype(np.float32)  # [C_in, H, W]
        src_crs = src.crs
        src_transform = src.transform
        src_nodata = src.nodata
        src_bounds = src.bounds

    C_in, H, W = lr_raw.shape
    if C_in != cfg.model.in_chans:
        raise ValueError(
            f"Input raster {input_path.name} has {C_in} bands, but model expects {cfg.model.in_chans} bands."
        )

    H_hr, W_hr = H * scale, W * scale
    C_out = cfg.model.out_chans

    # Valid mask & normalization
    valid_lr = build_valid_mask(lr_raw, src_nodata, cfg.data.treat_all_zero_as_nodata)
    valid_hr = np.repeat(np.repeat(valid_lr, scale, axis=0), scale, axis=1)
    lr_norm = normalizer.normalize_lr(lr_raw, valid_mask=valid_lr)

    amp_enabled = use_amp and device.type == "cuda"

    # Fast single-pass inference if image fits cleanly in one tile (e.g., 128x128 patch)
    if H <= tile_size and W <= tile_size:
        x = torch.from_numpy(lr_norm).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            pred_norm = model(x).float().cpu().numpy()[0]  # [C_out, H*5, W*5]
    else:
        # Seamless overlapping tiled inference for large Sentinel-2 scenes
        pad_h = max(0, tile_size - H)
        pad_w = max(0, tile_size - W)
        if pad_h > 0 or pad_w > 0:
            lr_work = np.pad(lr_norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        else:
            lr_work = lr_norm

        H_w, W_w = lr_work.shape[1], lr_work.shape[2]
        y_starts = _compute_tile_starts(H_w, tile_size, tile_overlap)
        x_starts = _compute_tile_starts(W_w, tile_size, tile_overlap)
        coords = [(y, x) for y in y_starts for x in x_starts]

        tile_hr = tile_size * scale
        weight_2d = _make_2d_hann_weight(tile_hr, margin=(tile_overlap * scale) // 2)

        accum = np.zeros((C_out, H_w * scale, W_w * scale), dtype=np.float32)
        w_sum = np.zeros((1, H_w * scale, W_w * scale), dtype=np.float32)

        for i in tqdm(
            range(0, len(coords), batch_size),
            desc=f"Tiling {input_path.name}",
            leave=False,
        ):
            batch_coords = coords[i : i + batch_size]
            tiles = np.stack(
                [
                    lr_work[:, y : y + tile_size, x : x + tile_size]
                    for y, x in batch_coords
                ],
                axis=0,
            )
            tensor = torch.from_numpy(tiles).to(device)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                preds = model(tensor).float().cpu().numpy()

            for (y, x), pred_tile in zip(batch_coords, preds):
                yh, xh = y * scale, x * scale
                accum[:, yh : yh + tile_hr, xh : xh + tile_hr] += (
                    pred_tile * weight_2d[None, :, :]
                )
                w_sum[:, yh : yh + tile_hr, xh : xh + tile_hr] += weight_2d[None, :, :]

        pred_norm = (accum / np.maximum(w_sum, 1e-6))[:, :H_hr, :W_hr]

    # Denormalize back to HR physical scale
    pred_phys = normalizer.denormalize_hr(pred_norm)
    out_arr, final_nodata = _cast_output_array(
        pred_phys, output_dtype, valid_hr, nodata_val
    )

    # Exact 2m geotransform: preserves top-left origin and exact outer spatial bounds
    hr_transform = src_transform * Affine.scale(1.0 / scale, 1.0 / scale)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": H_hr,
        "width": W_hr,
        "count": C_out,
        "dtype": output_dtype,
        "crs": src_crs,
        "transform": hr_transform,
        "nodata": final_nodata,
        "compress": "LZW",
        "tiled": True,
        "blockxsize": 256 if W_hr >= 256 else 64,
        "blockysize": 256 if H_hr >= 256 else 64,
        "BIGTIFF": "IF_SAFER",
    }

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(out_arr)
        dst_bounds = dst.bounds
        dst_res = dst.res

    # Verify exact spatial bounds preservation
    bounds_err = max(
        abs(src_bounds.left - dst_bounds.left),
        abs(src_bounds.right - dst_bounds.right),
        abs(src_bounds.top - dst_bounds.top),
        abs(src_bounds.bottom - dst_bounds.bottom),
    )
    print(
        f"[EXPORTED] {output_path.name} | ({C_in}x{H}x{W}) -> ({C_out}x{H_hr}x{W_hr}) | "
        f"Res: {dst_res[0]:.2f}m x {dst_res[1]:.2f}m | CRS: {src_crs} | BoundsErr: {bounds_err:.6f}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Geospatial 5x Super-Resolution Inference (Sentinel-2 10m -> 2m GeoTIFF)"
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_CHECKPOINT,
        help=f"Path to trained checkpoint (default: {DEFAULT_CHECKPOINT})",
    )
    p.add_argument(
        "--input",
        type=str,
        default=DEFAULT_INPUT,
        help=f"Input Sentinel-2 GeoTIFF file OR folder (default: {DEFAULT_INPUT})",
    )
    p.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Output 2m GeoTIFF file OR folder (default: {DEFAULT_OUTPUT})",
    )
    p.add_argument("--tile-size", type=int, default=128)
    p.add_argument("--tile-overlap", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--output-dtype",
        type=str,
        default="float32",
        choices=["float32", "uint16", "uint8"],
    )
    p.add_argument(
        "--nodata",
        type=float,
        default=None,
        help="Output NoData value (defaults by dtype)",
    )
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Verify Google Drive is mounted and training has saved a checkpoint."
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    normalizer = SatelliteNormalizer(ckpt["norm_stats"])

    model = build_model(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(
        f"Loaded SwinSatelliteSR from '{ckpt_path}' on {device} | Expects {cfg.model.in_chans} -> {cfg.model.out_chans} bands"
    )

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_file():
        target = (
            out_path
            if out_path.suffix.lower() in (".tif", ".tiff")
            else out_path / f"{in_path.stem}_2m_sr.tif"
        )
        super_resolve_geotiff(
            input_path=in_path,
            output_path=target,
            model=model,
            normalizer=normalizer,
            cfg=cfg,
            device=device,
            tile_size=args.tile_size,
            tile_overlap=args.tile_overlap,
            batch_size=args.batch_size,
            output_dtype=args.output_dtype,
            nodata_val=args.nodata,
            use_amp=not args.no_amp,
        )
    elif in_path.is_dir():
        tif_files = sorted(
            [
                p
                for p in in_path.iterdir()
                if p.is_file()
                and not p.name.startswith("._")
                and p.suffix.lower() in (".tif", ".tiff")
            ]
        )
        if not tif_files:
            raise FileNotFoundError(f"No .tif/.tiff files found in {in_path}")
        out_path.mkdir(parents=True, exist_ok=True)
        for tif in tif_files:
            target = out_path / f"{tif.stem}_2m_sr.tif"
            super_resolve_geotiff(
                input_path=tif,
                output_path=target,
                model=model,
                normalizer=normalizer,
                cfg=cfg,
                device=device,
                tile_size=args.tile_size,
                tile_overlap=args.tile_overlap,
                batch_size=args.batch_size,
                output_dtype=args.output_dtype,
                nodata_val=args.nodata,
                use_amp=not args.no_amp,
            )
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")


if __name__ == "__main__":
    main()