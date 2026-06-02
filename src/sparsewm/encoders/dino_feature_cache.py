from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sparsewm.encoders.dino_encoder import DinoV2PatchEncoder


def cache_dino_features(
    input_path: str | Path,
    out_path: str | Path,
    model: str = "dinov2_vits14",
    img_size: int = 224,
    patch_downsample: int | None = 2,
    batch_size: int = 32,
    device: str = "cuda:0",
    force_mock: bool = False,
    keep_observations: bool = False,
) -> Path:
    input_path = Path(input_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = torch.load(input_path, map_location="cpu", weights_only=False)
    observations = raw.get("observations", raw.get("frames"))
    assert observations is not None, f"{input_path} must contain observations or frames"
    assert observations.shape[0] == raw["actions"].shape[0] + 1, (
        f"feature/action alignment expects observations S+1 and actions S, got {observations.shape[0]} "
        f"vs {raw['actions'].shape[0]}"
    )
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    encoder = DinoV2PatchEncoder(
        model_name=model,
        img_size=img_size,
        patch_downsample=patch_downsample,
        force_mock=force_mock,
    ).to(device)
    chunks = []
    for start in range(0, observations.shape[0], batch_size):
        batch = observations[start : start + batch_size].to(device)
        chunks.append(encoder.extract_patch_features(batch).cpu())
        print(f"cached {min(start + batch_size, observations.shape[0])}/{observations.shape[0]}")
    features = torch.cat(chunks, dim=0)
    assert features.shape[0] == observations.shape[0]
    out = {
        "dino_features": features,
        "actions": raw["actions"].long(),
        "rewards": raw["rewards"].float(),
        "dones": raw["dones"].bool(),
        "episode_ids": raw.get("episode_ids", torch.zeros(observations.shape[0], dtype=torch.long)),
        "step_ids": raw.get("step_ids", torch.arange(observations.shape[0])),
        "num_actions": int(raw.get("num_actions", 6)),
        "model_name": model,
        "img_size": img_size,
        "patch_downsample": patch_downsample,
        "uses_mock_dino": encoder.uses_mock,
    }
    if keep_observations:
        out["observations"] = observations
    torch.save(out, out_path)
    print(f"Saved DINO feature cache to {out_path} with shape {tuple(features.shape)}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="dinov2_vits14")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--patch_downsample", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--keep_observations", action="store_true")
    args = parser.parse_args()
    cache_dino_features(
        input_path=args.input,
        out_path=args.out,
        model=args.model,
        img_size=args.img_size,
        patch_downsample=args.patch_downsample,
        batch_size=args.batch_size,
        device=args.device,
        force_mock=args.mock,
        keep_observations=args.keep_observations,
    )


if __name__ == "__main__":
    main()
