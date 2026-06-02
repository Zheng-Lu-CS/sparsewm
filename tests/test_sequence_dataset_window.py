import torch

from sparsewm.data.sequence_dataset import CachedFeatureSequenceDataset, make_synthetic_feature_cache


def test_feature_window_returns_suffix_without_changing_start(tmp_path):
    path = tmp_path / "cache.pt"
    make_synthetic_feature_cache(path, num_steps=80, num_patches=4, dino_dim=8, seed=3)
    full = CachedFeatureSequenceDataset(path, sequence_length=16)
    windowed = full.with_feature_window(5)

    item = windowed[0]
    start = full.starts[0]
    stop = start + full.sequence_length
    frame_start = stop + 1 - 5

    assert item["start"].item() == start
    assert item["features"].shape == (5, 4, 8)
    assert item["actions"].shape == (4,)
    assert torch.equal(item["features"], full.features[frame_start : stop + 1])
    assert torch.equal(item["actions"], full.actions[frame_start:stop])
