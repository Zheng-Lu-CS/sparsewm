import torch

from sparsewm.models.sparsewm_agent import SparseWMModel


def test_sparsewm_forward_shapes():
    model = SparseWMModel(
        dino_dim=32,
        num_patches=16,
        num_actions=6,
        d_model=512,
        adapter_hidden=128,
        history_length=2,
        sparse_k=4,
        transformer_depth=1,
        transformer_heads=8,
    )
    features = torch.randn(2, 4, 16, 32)
    actions = torch.randint(0, 6, (2, 3))
    rewards = torch.zeros(2, 3)
    dones = torch.zeros(2, 3, dtype=torch.bool)
    out = model(features, actions, rewards=rewards, dones=dones)
    assert out["pred_next_features"].shape == (2, 16, 512)
    assert out["reward"].shape == (2, 255)
    assert out["continue"].shape == (2, 1)
    assert out["value"].shape == (2, 255)
    assert out["policy"].shape == (2, 6)
