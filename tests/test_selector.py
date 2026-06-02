import torch

from sparsewm.models.selector import QuotaSelector


def test_selector_fixed_k_and_bounds():
    selector = QuotaSelector(sparse_k=24)
    features = torch.randn(2, 4, 64, 32)
    dones = torch.zeros(2, 4, dtype=torch.bool)
    out = selector(features, dones=dones, progress=0.5, patch_grid_hw=(8, 8))
    assert out.selected_indices.shape == (2, 4, 24)
    assert out.selected_types.shape == (2, 4, 24)
    assert out.selected_scores.shape == (2, 4, 24)
    assert int(out.selected_indices.min()) >= 0
    assert int(out.selected_indices.max()) < 64


def test_quota_schedule():
    selector = QuotaSelector(sparse_k=24)
    assert selector.quota_for_progress(0.1)["structural"] == 20
    assert selector.quota_for_progress(0.3)["uncertainty"] == 8
    assert selector.quota_for_progress(0.5)["value"] == 6
    assert selector.quota_for_progress(0.8)["policy"] == 2


def test_score_ema_boundary_reset():
    selector = QuotaSelector(sparse_k=4, score_ema_tau=0.95)
    raw = torch.zeros(1, 4, 3)
    raw[:, 1] = 1
    raw[:, 2] = 10
    dones = torch.zeros(1, 4, dtype=torch.bool)
    dones[:, 1] = True
    ema = selector._apply_score_ema(raw, dones)
    assert torch.allclose(ema[:, 2], raw[:, 2])
