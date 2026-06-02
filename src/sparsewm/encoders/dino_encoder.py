from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparsewm.data.preprocess import resize_float_rgb
from sparsewm.utils.tensor import assert_shape, infer_grid_hw

LOG = logging.getLogger(__name__)

DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class MockDinoBackbone(nn.Module):
    def __init__(self, emb_dim: int = 384, patch_grid: int = 16):
        super().__init__()
        self.num_features = emb_dim
        self.patch_size = 14
        self.patch_grid = patch_grid
        self.proj = nn.Linear(3, emb_dim, bias=False)
        gen = torch.Generator().manual_seed(17)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(emb_dim, 3, generator=gen) * 0.05)
        for param in self.parameters():
            param.requires_grad_(False)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = F.adaptive_avg_pool2d(x, (self.patch_grid, self.patch_grid))
        patches = pooled.flatten(2).transpose(1, 2)
        return {"x_norm_patchtokens": self.proj(patches), "x_norm_clstoken": self.proj(pooled.mean(dim=(2, 3)))}


@dataclass
class DinoOutputSpec:
    num_patches: int
    dim: int
    patch_grid_hw: tuple[int, int]
    uses_mock: bool


class DinoV2PatchEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        img_size: int = 224,
        patch_downsample: int | None = None,
        freeze: bool = True,
        feature_key: str = "x_norm_patchtokens",
        force_mock: bool = False,
        allow_fallback: bool = True,
    ):
        super().__init__()
        assert model_name in {"dinov2_vits14", "dinov2_vitb14"}, f"unsupported DINOv2 model {model_name}"
        assert img_size % 14 == 0, f"DINOv2/14 expects img_size multiple of 14, got {img_size}"
        self.model_name = model_name
        self.img_size = int(img_size)
        self.patch_downsample = patch_downsample
        self.feature_key = feature_key
        self.uses_mock = force_mock
        if force_mock:
            emb_dim = 384 if model_name == "dinov2_vits14" else 768
            self.backbone = MockDinoBackbone(emb_dim=emb_dim, patch_grid=img_size // 14)
        else:
            try:
                torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
                self.backbone = torch.hub.load("facebookresearch/dinov2", model_name)
            except Exception as exc:
                if not allow_fallback:
                    raise
                LOG.warning("Falling back to MockDinoBackbone because DINOv2 load failed: %s", exc)
                emb_dim = 384 if model_name == "dinov2_vits14" else 768
                self.backbone = MockDinoBackbone(emb_dim=emb_dim, patch_grid=img_size // 14)
                self.uses_mock = True
        self.emb_dim = int(getattr(self.backbone, "num_features", 384 if model_name == "dinov2_vits14" else 768))
        self.patch_size = int(getattr(self.backbone, "patch_size", 14))
        if freeze:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        LOG.debug("Initialized DinoV2PatchEncoder model=%s dim=%s mock=%s", model_name, self.emb_dim, self.uses_mock)

    @property
    def output_spec(self) -> DinoOutputSpec:
        side = self.img_size // self.patch_size
        if self.patch_downsample:
            side = side // int(self.patch_downsample)
        return DinoOutputSpec(side * side, self.emb_dim, (side, side), self.uses_mock)

    def _preprocess(self, obs: torch.Tensor) -> torch.Tensor:
        assert obs.dim() == 4, f"obs must be [B,C,H,W] or [B,H,W,C], got {obs.shape}"
        x = resize_float_rgb(obs, self.img_size)
        mean = DINO_MEAN.to(device=x.device, dtype=x.dtype)
        std = DINO_STD.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def _downsample_patches(self, patches: torch.Tensor) -> torch.Tensor:
        if self.patch_downsample in (None, 1):
            return patches
        b, n, d = patches.shape
        h, w = infer_grid_hw(n)
        ds = int(self.patch_downsample)
        assert h % ds == 0 and w % ds == 0, f"patch grid {(h, w)} not divisible by {ds}"
        grid = patches.transpose(1, 2).reshape(b, d, h, w)
        grid = F.avg_pool2d(grid, kernel_size=ds, stride=ds)
        out = grid.flatten(2).transpose(1, 2).contiguous()
        assert out.shape[1] == (h // ds) * (w // ds)
        return out

    @torch.no_grad()
    def extract_patch_features(self, obs: torch.Tensor) -> torch.Tensor:
        self.backbone.eval()
        x = self._preprocess(obs)
        feats = self.backbone.forward_features(x)
        patches = feats[self.feature_key] if isinstance(feats, dict) else feats
        if patches.dim() == 2:
            patches = patches.unsqueeze(1)
        assert_shape(patches, (x.shape[0], None, self.emb_dim), "dino_patch_features")
        patches = self._downsample_patches(patches)
        LOG.debug("DINO patch features obs=%s out=%s", tuple(obs.shape), tuple(patches.shape))
        return patches

    @torch.no_grad()
    def extract_sequence_features(self, obs_seq: torch.Tensor) -> torch.Tensor:
        assert obs_seq.dim() == 5, f"obs_seq must be [B,T,C,H,W] or [B,T,H,W,C], got {obs_seq.shape}"
        b, t = obs_seq.shape[:2]
        flat = obs_seq.reshape(b * t, *obs_seq.shape[2:])
        patches = self.extract_patch_features(flat)
        out = patches.reshape(b, t, patches.shape[1], patches.shape[2])
        assert_shape(out, (b, t, None, self.emb_dim), "dino_sequence_features")
        return out

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.extract_patch_features(obs)
