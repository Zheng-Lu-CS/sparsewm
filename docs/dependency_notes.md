# Dependency Notes

`requirements.txt` is intentionally cleaned up from the original local environment files. Duplicate entries were removed, and large environment-specific constraints were avoided.

## PyTorch and CUDA

Install PyTorch according to the target server's CUDA version. Do not assume the generic `pip install torch` command will match a multi-GPU training machine. Use the official selector:

<https://pytorch.org/get-started/locally/>

The repository keeps `torch`, `torchvision`, and `torchaudio` in `requirements.txt` as a reminder, but CUDA-specific wheels may need a separate install command before or instead of the generic line.

## Atari

The project uses Gymnasium Atari tooling:

- `gymnasium[atari,accept-rom-license]`
- `ale-py`
- `autorom`
- `AutoROM.accept-rom-license`

You may need:

```bash
AutoROM --accept-license
```

## DINO

The DINO encoder uses `torch.hub.load("facebookresearch/dinov2", ...)`, so the first run may need network access or a pre-populated torch hub cache. The code can fall back to a mock DINO backbone for shape tests and synthetic smoke runs.

## Optional Tools

`wandb`, `tensorboard`, `moviepy`, and `imageio` are included because the local project has training logs, visualization, and media utilities. They are not always required for minimal unit tests.
