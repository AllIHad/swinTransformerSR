"""
Custom Swin Transformer Super-Resolution Architecture for Multispectral Satellite Imagery.
Transforms Sentinel-2 10m (128x128) -> High-Resolution 2m (640x640) via an exact
learnable 5x spatial upsampling head (ICNR-initialized Conv2d + PixelShuffle(5)).

Pure PyTorch implementation (no external timm/einops dependency required).
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    """Stochastic Depth per sample."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


def icnr_init_(weight: torch.Tensor, scale: int = 5, nonlinearity: str = "leaky_relu", a: float = 0.2) -> None:
    """
    ICNR initialization (Aitken et al., 2017) for the Conv2d preceding nn.PixelShuffle(scale).
    Ensures all scale^2 sub-pixel channels within each output feature channel start identically,
    dramatically reducing 5x5 periodic checkerboard artifacts in satellite textures.
    """
    out_channels, in_channels, kh, kw = weight.shape
    r2 = scale * scale
    if out_channels % r2 != 0:
        raise ValueError(f"ICNR requires out_channels ({out_channels}) divisible by scale^2 ({r2}).")
    base_channels = out_channels // r2
    subkernel = torch.empty((base_channels, in_channels, kh, kw), dtype=weight.dtype, device=weight.device)
    nn.init.kaiming_normal_(subkernel, a=a, mode="fan_out", nonlinearity=nonlinearity)
    # PyTorch PixelShuffle groups r^2 contiguous channels per output channel -> repeat_interleave
    kernel = subkernel.repeat_interleave(r2, dim=0)
    with torch.no_grad():
        weight.copy_(kernel)


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    Args:
        x: [B, H, W, C]
        window_size: int
    Returns:
        windows: [B * num_windows, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Args:
        windows: [B * num_windows, window_size, window_size, C]
    Returns:
        x: [B, H, W, C]
    """
    B = int(windows.shape[0] / ((H // window_size) * (W // window_size)))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class WindowAttention(nn.Module):
    """Window-based Multi-Head Self-Attention (W-MSA / SW-MSA) with relative position bias."""

    def __init__(
        self,
        dim: int,
        window_size: Tuple[int, int],
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        wh, ww = window_size
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * wh - 1) * (2 * ww - 1), num_heads)
        )

        # Pairwise relative position index for tokens inside a window
        coords_h = torch.arange(wh)
        coords_w = torch.arange(ww)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # [2, Wh, Ww]
        coords_flatten = torch.flatten(coords, 1)  # [2, Wh*Ww]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # [2, N, N]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # [N, N, 2]
        relative_coords[:, :, 0] += wh - 1
        relative_coords[:, :, 1] += ww - 1
        relative_coords[:, :, 0] *= 2 * ww - 1
        relative_position_index = relative_coords.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", relative_position_index, persistent=False)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: [num_windows * B, N, C]
            mask: [num_windows, N, N] or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            N, N, -1
        )
        rel_bias = rel_bias.permute(2, 0, 1).contiguous()  # [num_heads, N, N]
        attn = attn + rel_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """Single Swin Transformer Block with W-MSA or SW-MSA and dynamic resolution support."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 8,
        shift_size: int = 0,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        assert 0 <= self.shift_size < self.window_size, "shift_size must be in [0, window_size)"

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim=dim,
            window_size=(window_size, window_size),
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

        self._mask_cache: Dict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _get_attn_mask(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
        if self.shift_size == 0:
            return None
        key = (H, W, device, dtype)
        if key not in self._mask_cache:
            img_mask = torch.zeros((1, H, W, 1), device=device, dtype=dtype)
            h_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            w_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = window_partition(img_mask, self.window_size)  # [nW, ws, ws, 1]
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(
                attn_mask == 0, float(0.0)
            )
            self._mask_cache[key] = attn_mask
        return self._mask_cache[key]

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            x: [B, H*W, C]
            x_size: (H, W)
        """
        H, W = x_size
        B, L, C = x.shape
        assert L == H * W, f"Token length {L} does not match H*W ({H}*{W})"

        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = self._get_attn_mask(H, W, x.device, x.dtype)
        else:
            shifted_x = x
            attn_mask = None

        # Partition windows -> Window Attention -> Merge windows
        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        # Reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class ChannelAttentionSE(nn.Module):
    """Lightweight spectral-channel reweighting (Squeeze-and-Excitation)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(mid, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class MultiScaleConvRefinement(nn.Module):
    """
    Multi-scale spatial + spectral convolutional refinement at the end of each RSTB.
    Combines 3x3 local canopy texture (30m footprint) with dilated 3x3 (50m footprint)
    and channel attention to maintain plantation & vegetation structure.
    """

    def __init__(self, dim: int):
        super().__init__()
        half = dim // 2
        self.branch_local = nn.Conv2d(dim, half, kernel_size=3, padding=1)
        self.branch_context = nn.Conv2d(dim, dim - half, kernel_size=3, padding=2, dilation=2)
        self.act = nn.GELU()
        self.fuse = nn.Conv2d(dim, dim, kernel_size=1)
        self.se = ChannelAttentionSE(dim, reduction=8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.cat([self.branch_local(x), self.branch_context(x)], dim=1)
        f = self.fuse(self.act(f))
        return self.se(f)


class ResidualSwinTransformerBlock(nn.Module):
    """
    Residual Swin Transformer Block (RSTB):
    Sequence of W-MSA / SW-MSA Swin blocks followed by multi-scale conv refinement + residual skip.
    """

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int = 8,
        mlp_ratio: float = 2.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: Tuple[float, ...] = (0.0,),
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, (list, tuple)) else drop_path,
            )
            for i in range(depth)
        ])
        self.conv_refine = MultiScaleConvRefinement(dim)

    def forward(self, x: torch.Tensor, x_size: Tuple[int, int]) -> torch.Tensor:
        """
        Args:
            x: [B, H*W, C]
            x_size: (H, W)
        """
        H, W = x_size
        B, L, C = x.shape
        residual = x

        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint(blk, x, x_size, use_reentrant=False)
            else:
                x = blk(x, x_size)

        # Reshape to 2D feature map for multi-scale convolutional refinement
        x_2d = x.transpose(1, 2).contiguous().view(B, C, H, W)
        x_2d = self.conv_refine(x_2d)
        x = x_2d.flatten(2).transpose(1, 2).contiguous()

        return x + residual


class MultiScaleShallowExtractor(nn.Module):
    """
    Shallow spatial-spectral feature extractor preserving 128x128 resolution.
    Supports arbitrary Sentinel-2 input band counts.
    """

    def __init__(self, in_chans: int, embed_dim: int, multi_scale: bool = True):
        super().__init__()
        self.multi_scale = multi_scale
        if multi_scale:
            half = embed_dim // 2
            self.conv_3x3 = nn.Conv2d(in_chans, half, kernel_size=3, padding=1)
            self.conv_dilated = nn.Conv2d(in_chans, embed_dim - half, kernel_size=3, padding=2, dilation=2)
            self.act = nn.GELU()
            self.fuse = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
            self.refine = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)
        else:
            self.conv_first = nn.Conv2d(in_chans, embed_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.multi_scale:
            f = torch.cat([self.conv_3x3(x), self.conv_dilated(x)], dim=1)
            f = self.fuse(self.act(f))
            return self.refine(f)
        return self.conv_first(x)


class LearnableUpsample5xHead(nn.Module):
    """
    Exact learnable 5x spatial reconstruction head:
        [B, embed_dim, H, W] -> [B, out_chans, 5*H, 5*W]
    Uses ICNR-initialized Conv2d + nn.PixelShuffle(5) + residual 2m HR refinement.
    """

    def __init__(self, embed_dim: int, num_feat: int, out_chans: int, upscale: int = 5):
        super().__init__()
        assert upscale == 5, f"This reconstruction head is specialized for exact 5x upscaling, got {upscale}."
        self.upscale = upscale

        self.conv_before_upsample = nn.Sequential(
            nn.Conv2d(embed_dim, num_feat, kernel_size=3, padding=1),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

        # Learnable 5x sub-pixel convolution (num_feat -> num_feat * 25)
        self.upsample_conv = nn.Conv2d(num_feat, num_feat * (upscale * upscale), kernel_size=3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(upscale)
        self.up_act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        # Residual spatial refinement at full 2m (640x640) resolution
        self.hr_refine_1 = nn.Conv2d(num_feat, num_feat, kernel_size=3, padding=1)
        self.hr_act = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        self.hr_refine_2 = nn.Conv2d(num_feat, num_feat, kernel_size=3, padding=1)

        # Final projection to target HR spectral bands
        self.conv_last = nn.Conv2d(num_feat, out_chans, kernel_size=3, padding=1)

        # Apply ICNR initialization to prevent 5x5 periodic checkerboard artifacts
        icnr_init_(self.upsample_conv.weight, scale=upscale, nonlinearity="leaky_relu", a=0.2)
        if self.upsample_conv.bias is not None:
            nn.init.zeros_(self.upsample_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_before_upsample(x)               # [B, num_feat, 128, 128]
        up = self.pixel_shuffle(self.upsample_conv(feat)) # [B, num_feat, 640, 640]
        up = self.up_act(up)
        # Residual HR refinement preserves crisp edges & radiometric consistency
        hr = up + self.hr_refine_2(self.hr_act(self.hr_refine_1(up)))
        out = self.conv_last(self.hr_act(hr))             # [B, out_chans, 640, 640]
        return out


class SwinSatelliteSR(nn.Module):
    """
    Swin Transformer Super-Resolution Network for Satellite Imagery (10m -> 2m, 5x).

    Input:  [B, in_chans, 128, 128]
    Output: [B, out_chans, 640, 640]
    """

    def __init__(
        self,
        in_chans: int = 4,
        out_chans: int = 3,
        img_size: int = 128,
        upscale: int = 5,
        window_size: int = 8,
        embed_dim: int = 64,
        depths: Tuple[int, ...] = (4, 4, 4),
        num_heads: Tuple[int, ...] = (4, 4, 4),
        mlp_ratio: float = 2.0,
        num_feat: int = 64,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        use_checkpoint: bool = False,
        multi_scale_shallow: bool = True,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.img_size = img_size
        self.upscale = upscale
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_heads = num_heads
        self.num_feat = num_feat
        self.use_checkpoint = use_checkpoint

        # A. Shallow Feature Extraction (preserves 128x128)
        self.shallow_extractor = MultiScaleShallowExtractor(
            in_chans=in_chans,
            embed_dim=embed_dim,
            multi_scale=multi_scale_shallow,
        )

        # B. Deep Feature Extraction: Swin Transformer Backbone (RSTBs)
        self.pos_drop = nn.Dropout(p=drop_rate)
        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        self.layers = nn.ModuleList()
        idx = 0
        for depth, heads in zip(depths, num_heads):
            layer = ResidualSwinTransformerBlock(
                dim=embed_dim,
                depth=depth,
                num_heads=heads,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=tuple(dpr[idx: idx + depth]),
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)
            idx += depth

        self.norm_after_body = nn.LayerNorm(embed_dim)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)

        # C. High-Resolution Exact 5x Reconstruction Module
        self.reconstruction = LearnableUpsample5xHead(
            embed_dim=embed_dim,
            num_feat=num_feat,
            out_chans=out_chans,
            upscale=upscale,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                # Do not overwrite ICNR initialization on upsample_conv
                if name.endswith("upsample_conv"):
                    continue
                nn.init.kaiming_normal_(m.weight, a=0.2, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _pad_to_window(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, H, W = x.shape
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        if pad_b > 0 or pad_r > 0:
            x = F.pad(x, (0, pad_r, 0, pad_b), mode="reflect")
        return x, H, W

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()  # [B, H*W, C]
        tokens = self.pos_drop(tokens)

        for layer in self.layers:
            tokens = layer(tokens, (H, W))

        tokens = self.norm_after_body(tokens)
        deep_feat = tokens.transpose(1, 2).contiguous().view(B, C, H, W)
        return self.conv_after_body(deep_feat)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_padded, orig_h, orig_w = self._pad_to_window(x)

        # Shallow features (128x128)
        shallow = self.shallow_extractor(x_padded)

        # Deep Swin features + global residual connection (128x128)
        deep = self.forward_features(shallow)
        fused = shallow + deep

        # Exact 5x learnable reconstruction (640x640)
        out = self.reconstruction(fused)

        # Unpad if input dimensions were not multiples of window_size
        return out[:, :, : orig_h * self.upscale, : orig_w * self.upscale]

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        shallow = sum(p.numel() for p in self.shallow_extractor.parameters() if p.requires_grad)
        deep = (
            sum(p.numel() for p in self.layers.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.norm_after_body.parameters() if p.requires_grad)
            + sum(p.numel() for p in self.conv_after_body.parameters() if p.requires_grad)
        )
        recon = sum(p.numel() for p in self.reconstruction.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "shallow": shallow,
            "swin_backbone": deep,
            "recon_5x_head": recon,
        }

    def estimate_gpu_memory(self, batch_size: int = 4, amp: bool = True) -> Dict[str, float]:
        """Estimates training VRAM footprint (MB & GB) for 128x128 -> 640x640."""
        params = self.count_parameters()["trainable"]
        # FP32 weights + FP32 grads + AdamW m/v (16 bytes) + AMP FP16 master copy (+2 bytes)
        param_opt_bytes = params * (18 if amp else 16)
        bpe = 2 if amp else 4

        H = W = self.img_size
        H_hr, W_hr = H * self.upscale, W * self.upscale
        num_blocks = sum(self.depths)
        avg_heads = sum(d * h for d, h in zip(self.depths, self.num_heads)) / max(num_blocks, 1)
        n_win = (H // self.window_size) * (W // self.window_size)
        win_tokens = self.window_size * self.window_size

        per_block_elems = (
            H * W * self.embed_dim * 13
            + n_win * avg_heads * win_tokens * win_tokens * 2
        )
        if self.use_checkpoint:
            swin_act_elems = len(self.depths) * H * W * self.embed_dim * 2 + per_block_elems * 2
        else:
            swin_act_elems = num_blocks * per_block_elems

        recon_act_elems = (
            H * W * self.num_feat
            + H * W * self.num_feat * (self.upscale ** 2)
            + H_hr * W_hr * self.num_feat * 4
        )
        act_bytes = batch_size * (swin_act_elems + recon_act_elems) * bpe
        total_mb = (param_opt_bytes + act_bytes) * 1.25 / (1024 ** 2)
        return {
            "params_and_optimizer_mb": param_opt_bytes / (1024 ** 2),
            "activations_mb": act_bytes / (1024 ** 2),
            "estimated_peak_vram_mb": total_mb,
            "estimated_peak_vram_gb": total_mb / 1024.0,
        }


def build_model(model_cfg) -> SwinSatelliteSR:
    return SwinSatelliteSR(
        in_chans=model_cfg.in_chans,
        out_chans=model_cfg.out_chans,
        img_size=model_cfg.img_size,
        upscale=model_cfg.upscale,
        window_size=model_cfg.window_size,
        embed_dim=model_cfg.embed_dim,
        depths=tuple(model_cfg.depths),
        num_heads=tuple(model_cfg.num_heads),
        mlp_ratio=model_cfg.mlp_ratio,
        num_feat=model_cfg.num_feat,
        drop_rate=model_cfg.drop_rate,
        attn_drop_rate=model_cfg.attn_drop_rate,
        drop_path_rate=model_cfg.drop_path_rate,
        use_checkpoint=model_cfg.use_checkpoint,
        multi_scale_shallow=model_cfg.multi_scale_shallow,
    )


def verify_model_pipeline(
    model: SwinSatelliteSR,
    batch_size: int = 2,
    device: Optional[torch.device] = None,
    use_amp: bool = True,
) -> Dict[str, object]:
    """
    Performs a mandatory dummy forward & backward pass before training to verify:
      - Input shape:  [B, in_chans, 128, 128]
      - Output shape: [B, out_chans, 640, 640]
      - Compatible ground-truth shape
      - Successful loss calculation and gradient propagation across all modules
      - Trainable parameter counts and estimated GPU memory footprint
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.train()

    lr_dummy = torch.randn(batch_size, model.in_chans, model.img_size, model.img_size, device=device)
    hr_dummy = torch.randn(
        batch_size,
        model.out_chans,
        model.img_size * model.upscale,
        model.img_size * model.upscale,
        device=device,
    )

    model.zero_grad(set_to_none=True)
    amp_enabled = use_amp and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
        pred = model(lr_dummy)
        assert pred.shape == hr_dummy.shape, (
            f"Output shape {tuple(pred.shape)} != Ground truth shape {tuple(hr_dummy.shape)}"
        )
        loss = F.l1_loss(pred, hr_dummy)

    assert torch.isfinite(loss), f"Dummy loss is not finite: {loss.item()}"
    loss.backward()

    # Verify gradients propagated to all trainable parameters
    missing_grads = [
        name for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
    ]
    assert len(missing_grads) == 0, f"Missing or non-finite gradients in: {missing_grads[:5]}"

    param_stats = model.count_parameters()
    mem_stats = model.estimate_gpu_memory(batch_size=batch_size, amp=use_amp)

    print("=" * 72)
    print("PRE-TRAINING MODEL VERIFICATION (DUMMY FORWARD & BACKWARD PASS)")
    print("=" * 72)
    print(f"Device                  : {device}")
    print(f"Input Tensor Shape      : {tuple(lr_dummy.shape)}  (10m Sentinel-2)")
    print(f"Output Tensor Shape     : {tuple(pred.shape)}  (2m Reconstructed)")
    print(f"Ground Truth Shape      : {tuple(hr_dummy.shape)}  (2m Reference)")
    print(f"Upscaling Factor        : {pred.shape[-1] // lr_dummy.shape[-1]}x (Exact Learnable PixelShuffle(5))")
    print(f"Dummy L1 Loss           : {loss.item():.6f}")
    print(f"Gradient Propagation    : PASSED ({len(list(model.parameters()))} tensors verified)")
    print("-" * 72)
    print(f"Total Trainable Params  : {param_stats['trainable']:,} ({param_stats['trainable']/1e6:.2f} M)")
    print(f"  - Shallow Extractor   : {param_stats['shallow']:,}")
    print(f"  - Swin Backbone       : {param_stats['swin_backbone']:,}")
    print(f"  - 5x Recon Head       : {param_stats['recon_5x_head']:,}")
    print("-" * 72)
    print(f"Est. Peak VRAM (B={batch_size}, AMP={use_amp}, Ckpt={model.use_checkpoint}): "
        f"{mem_stats['estimated_peak_vram_gb']:.2f} GB "
        f"(Params+Opt: {mem_stats['params_and_optimizer_mb']:.1f} MB, "
        f"Activations: {mem_stats['activations_mb']:.1f} MB)")
    print("=" * 72)

    model.zero_grad(set_to_none=True)
    return {"params": param_stats, "memory": mem_stats, "dummy_loss": float(loss.item())}


if __name__ == "__main__":
    # Standalone verification test across all presets
    from config import get_config

    for preset_name in ("light", "base", "deep"):
        print(f"\n>>> Verifying preset: '{preset_name}'")
        cfg = get_config(preset_name)
        cfg.sync_channels(in_chans=4, out_chans=3)
        net = build_model(cfg.model)
        verify_model_pipeline(net, batch_size=2, device=torch.device("cpu"), use_amp=False)