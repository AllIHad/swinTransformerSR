"""
Configuration management for SwinTransformer_SR (Sentinel-2 10m -> 2m, 5x SR).
Configured for Google Colab:
- Reads unzipped patches from fast local SSD (/content/RokanHulu_Paired_Patches)
- Persists norm stats, checkpoints, logs, and results to Google Drive
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json

# ============================================================================
# GOOGLE COLAB DEFAULT PATHS
# ============================================================================
COLAB_DATA_ROOT = "/content/RokanHulu_Paired_Patches"
COLAB_DRIVE_DATASET_DIR = "/content/drive/MyDrive/RokanHulu_Dataset"
COLAB_DRIVE_RUN_DIR = "/content/drive/MyDrive/RokanHulu_SwinSR"


@dataclass
class DataConfig:
    data_root: str = COLAB_DATA_ROOT
    lr_subdir: str = "sentinel2_10m"
    hr_subdir: str = "highres_2m"

    # Expected spatial dimensions (128 * 5 = 640)
    lr_size: int = 128
    hr_size: int = 640
    scale_factor: int = 5

    # Spectral band configuration (can be auto-detected from raster metadata)
    in_chans: int = 4  # e.g., Sentinel-2 10m bands (B2, B3, B4, B8) or 10/12 bands
    out_chans: int = 3  # e.g., High-res 2m RGB (3) or RGBN (4)
    auto_detect_bands: bool = True

    # Normalization strategy computed strictly on train/ split:
    # 'percentile' (recommended for cross-sensor satellite data), 'zscore', or 'fixed_scale'
    norm_mode: str = "percentile"
    percentile_low: float = 1.0
    percentile_high: float = 99.0
    lr_fixed_scale: float = 10000.0  # Typical Sentinel-2 L2A reflectance scale
    hr_fixed_scale: float = (
        255.0  # Typical 8-bit HR (set 10000.0 for 16-bit reflectance)
    )
    clip_normalized: bool = (
        False  # Keep False during training to preserve bright roof/canopy peaks
    )

    # NoData handling
    treat_all_zero_as_nodata: bool = True
    lr_nodata_override: Optional[float] = None
    hr_nodata_override: Optional[float] = None

    # DataLoader settings
    num_workers: int = 4
    pin_memory: bool = True
    stats_path: str = f"{COLAB_DRIVE_DATASET_DIR}/norm_stats.json"


@dataclass
class ModelConfig:
    preset: str = "light"  # 'light', 'base', or 'deep'
    in_chans: int = 4
    out_chans: int = 3
    img_size: int = 128
    upscale: int = 5
    window_size: int = 8  # 128 / 8 = 16 windows per axis (exact division)
    embed_dim: int = 64
    depths: Tuple[int, ...] = (4, 4, 4)
    num_heads: Tuple[int, ...] = (4, 4, 4)
    mlp_ratio: float = 2.0
    num_feat: int = 64  # Feature channels inside 5x reconstruction head
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.1
    use_checkpoint: bool = False  # Enable to reduce VRAM by ~65-75%
    multi_scale_shallow: bool = True


@dataclass
class LossConfig:
    # Primary pixel reconstruction loss: 'charbonnier' or 'l1'
    pixel_loss_type: str = "charbonnier"
    charbonnier_eps: float = 1e-3
    w_pixel: float = 1.0

    # Structural similarity loss (1 - SSIM)
    w_ssim: float = 0.15

    # Spatial gradient / edge preservation loss (Sobel L1)
    w_grad: float = 0.10

    # Spectral fidelity loss (differentiable Spectral Angle Mapper)
    # Automatically skipped if out_chans < 2
    w_spectral: float = 0.05


@dataclass
class TrainConfig:
    seed: int = 42
    deterministic: bool = False
    epochs: int = 150
    batch_size: int = 4
    grad_accum_steps: int = 1

    # Optimizer & LR schedule
    lr: float = 2e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.99)
    scheduler: str = "cosine"  # 'cosine' or 'plateau'
    warmup_epochs: int = 5

    # Stability & Precision
    use_amp: bool = True
    grad_clip_norm: float = 1.0

    # Logging & Checkpoints (stored on Google Drive to survive Colab disconnects)
    checkpoint_dir: str = f"{COLAB_DRIVE_RUN_DIR}/checkpoints"
    log_dir: str = f"{COLAB_DRIVE_RUN_DIR}/logs"
    save_every: int = 1
    val_every: int = 1
    select_best_by: str = "psnr"  # 'psnr' or 'loss'


@dataclass
class EvalConfig:
    results_dir: str = f"{COLAB_DRIVE_RUN_DIR}/results"
    batch_size: int = 2
    # Band indices in Sentinel-2 LR that correspond to HR bands for the Bicubic 5x baseline
    # Example: if S2 is [B2(Blue), B3(Green), B4(Red), B8(NIR)] and HR is [R, G, B],
    # set bicubic_lr_band_indices = [2, 1, 0]. None = first `out_chans` bands.
    bicubic_lr_band_indices: Optional[List[int]] = None
    # RGB indices (0-based) for visualization panels
    lr_vis_rgb_indices: List[int] = field(default_factory=lambda: [0, 1, 2])
    hr_vis_rgb_indices: List[int] = field(default_factory=lambda: [0, 1, 2])
    num_visualizations: int = 12
    # Dynamic range for PSNR/SSIM in physical scale (None = auto-inferred from HR dtype/stats)
    physical_data_range: Optional[float] = None


@dataclass
class InferenceConfig:
    tile_size: int = 128  # Sentinel-2 LR tile size (must match training patch size)
    tile_overlap: int = 16  # LR overlap pixels (80 px at 2m) for seamless blending
    batch_size: int = 4
    output_dtype: str = "float32"  # 'float32', 'uint16', or 'uint8'
    compress: str = "LZW"
    nodata_value: Optional[float] = None
    use_amp: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def sync_channels(self, in_chans: int, out_chans: int) -> None:
        self.data.in_chans = in_chans
        self.data.out_chans = out_chans
        self.model.in_chans = in_chans
        self.model.out_chans = out_chans

    def ensure_dirs(self) -> None:
        """Creates Google Drive output directories if they do not exist yet."""
        for p in (
            self.train.checkpoint_dir,
            self.train.log_dir,
            self.eval.results_dir,
            str(Path(self.data.stats_path).parent),
        ):
            Path(p).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        model_d = dict(d.get("model", {}))
        if "depths" in model_d:
            model_d["depths"] = tuple(model_d["depths"])
        if "num_heads" in model_d:
            model_d["num_heads"] = tuple(model_d["num_heads"])

        train_d = dict(d.get("train", {}))
        if "betas" in train_d:
            train_d["betas"] = tuple(train_d["betas"])

        return cls(
            data=DataConfig(**d.get("data", {})),
            model=ModelConfig(**model_d),
            loss=LossConfig(**d.get("loss", {})),
            train=TrainConfig(**train_d),
            eval=EvalConfig(**d.get("eval", {})),
            inference=InferenceConfig(**d.get("inference", {})),
        )


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "light": {
        "embed_dim": 64,
        "depths": (4, 4, 4),
        "num_heads": (4, 4, 4),
        "mlp_ratio": 2.0,
        "num_feat": 64,
        "drop_path_rate": 0.05,
    },
    "base": {
        "embed_dim": 96,
        "depths": (6, 6, 6, 6),
        "num_heads": (6, 6, 6, 6),
        "mlp_ratio": 2.0,
        "num_feat": 64,
        "drop_path_rate": 0.1,
    },
    "deep": {
        "embed_dim": 128,
        "depths": (6, 6, 6, 6, 6, 6),
        "num_heads": (8, 8, 8, 8, 8, 8),
        "mlp_ratio": 4.0,
        "num_feat": 96,
        "drop_path_rate": 0.15,
    },
}


def get_config(preset: str = "light") -> Config:
    if preset not in MODEL_PRESETS:
        raise ValueError(
            f"Unknown preset '{preset}'. Choose from {list(MODEL_PRESETS.keys())}."
        )
    cfg = Config()
    cfg.model.preset = preset
    for k, v in MODEL_PRESETS[preset].items():
        setattr(cfg.model, k, v)
    return cfg