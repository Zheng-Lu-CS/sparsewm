import torch

from sparsewm.encoders.dino_encoder import DinoV2PatchEncoder


def test_dino_patch_downsample_shape():
    encoder = DinoV2PatchEncoder(force_mock=True, patch_downsample=2)
    obs = torch.randint(0, 255, (2, 3, 84, 84), dtype=torch.uint8)
    features = encoder.extract_patch_features(obs)
    assert features.shape == (2, 64, encoder.emb_dim)


def test_dino_sequence_shape():
    encoder = DinoV2PatchEncoder(force_mock=True, patch_downsample=2)
    obs = torch.randint(0, 255, (2, 3, 3, 84, 84), dtype=torch.uint8)
    features = encoder.extract_sequence_features(obs)
    assert features.shape == (2, 3, 64, encoder.emb_dim)
