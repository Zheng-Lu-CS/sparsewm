import torch

from sparsewm.models.memory import SparseMemoryBuilder
from sparsewm.models.sparsewm_agent import SparseWMModel
from sparsewm.train.train_wm import _open_loop_feature_loss, _rollout_feature_error, _rollout_feature_error_fixed_indices


def test_memory_builder_uses_no_future_features():
    builder = SparseMemoryBuilder(num_patches=4, d_model=8, history_length=2, sparse_k=1, num_actions=3)
    features = torch.randn(1, 4, 4, 8)
    indices = torch.zeros(1, 4, 1, dtype=torch.long)
    types = torch.full((1, 4, 1), 6)
    scores = torch.zeros(1, 4, 1)
    actions = torch.zeros(1, 4, dtype=torch.long)
    out = builder(features, indices, types, scores, actions, current_t=2)
    assert max(out.metadata["used_feature_indices"]) <= 2
    assert 3 not in out.metadata["used_feature_indices"]


def test_model_forward_excludes_target_next_feature_from_memory():
    model = SparseWMModel(dino_dim=8, num_patches=4, num_actions=3, d_model=16, adapter_hidden=32, history_length=2, sparse_k=1)
    features = torch.randn(2, 4, 4, 8)
    actions = torch.zeros(2, 3, dtype=torch.long)
    out = model(features, actions)

    assert out["memory"]["current_t"] == 2
    assert max(out["memory"]["used_feature_indices"]) <= 2
    assert 3 not in out["memory"]["used_feature_indices"]


def test_rollout_appends_predicted_features_not_true_future(monkeypatch):
    model = SparseWMModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=4,
        adapter_hidden=8,
        history_length=2,
        sparse_k=0,
        transformer_heads=1,
    )
    features = torch.zeros(1, 5, 4, 4)
    features[:, 2:] = 1000.0
    batch = {
        "features": features,
        "actions": torch.zeros(1, 4, dtype=torch.long),
        "dones": torch.zeros(1, 4, dtype=torch.bool),
    }
    model.adapter = torch.nn.Identity()
    seen_lengths = []
    seen_max_values = []

    def fake_forward_adapted(adapted_context, actions, dones=None, progress=1.0):
        seen_lengths.append(adapted_context.shape[1])
        seen_max_values.append(float(adapted_context.detach().max()))
        pred = torch.ones(1, 4, 4)
        return {"pred_next_features": pred}

    monkeypatch.setattr(model, "forward_adapted", fake_forward_adapted)
    _rollout_feature_error(model, batch, torch.device("cpu"), {"memory": {"history_length": 2}}, horizon=3)

    assert seen_lengths == [2, 3, 4]
    assert seen_max_values == [0.0, 1.0, 1.0]


def test_training_multistep_loss_appends_predicted_features_not_true_future(monkeypatch):
    model = SparseWMModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=4,
        adapter_hidden=8,
        history_length=2,
        sparse_k=0,
        transformer_heads=1,
    )
    model.adapter = torch.nn.Identity()
    features = torch.zeros(1, 8, 4, 4)
    features[:, 3:] = 1000.0
    actions = torch.zeros(1, 7, dtype=torch.long)
    dones = torch.zeros(1, 7, dtype=torch.bool)
    seen_lengths = []
    seen_max_values = []

    def fake_forward_adapted(adapted_context, actions, dones=None, progress=1.0):
        seen_lengths.append(adapted_context.shape[1])
        seen_max_values.append(float(adapted_context.detach().max()))
        pred = torch.ones(1, 4, 4, requires_grad=True)
        return {"pred_next_features": pred}

    monkeypatch.setattr(model, "forward_adapted", fake_forward_adapted)
    loss = _open_loop_feature_loss(model, features, actions, dones, horizon=5, prefix_len=3)

    assert torch.isfinite(loss)
    assert seen_lengths == [3, 4, 5, 6, 7]
    assert seen_max_values == [0.0, 1.0, 1.0, 1.0, 1.0]


def test_fixed_indices_rollout_runs_without_future_memory():
    model = SparseWMModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=8,
        adapter_hidden=16,
        history_length=2,
        sparse_k=1,
        transformer_heads=1,
    )
    batch = {
        "features": torch.randn(2, 6, 4, 4),
        "actions": torch.zeros(2, 5, dtype=torch.long),
        "dones": torch.zeros(2, 5, dtype=torch.bool),
    }

    loss = _rollout_feature_error_fixed_indices(model, batch, torch.device("cpu"), {"memory": {"history_length": 2}}, horizon=3)

    assert torch.isfinite(loss)


def test_fixed_indices_rollout_reuses_start_indices(monkeypatch):
    model = SparseWMModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=8,
        adapter_hidden=16,
        history_length=2,
        sparse_k=1,
        transformer_heads=1,
    )
    batch = {
        "features": torch.randn(2, 6, 4, 4),
        "actions": torch.zeros(2, 5, dtype=torch.long),
        "dones": torch.zeros(2, 5, dtype=torch.bool),
    }
    seen_indices = []
    original_memory_forward = model.memory.forward

    def wrapped_memory_forward(adapted_features, selected_indices, selected_types, selected_scores, actions, current_t=None):
        if current_t == 2 and selected_indices.shape[1] == 3:
            seen_indices.append(selected_indices.detach().clone())
        return original_memory_forward(adapted_features, selected_indices, selected_types, selected_scores, actions, current_t=current_t)

    monkeypatch.setattr(model.memory, "forward", wrapped_memory_forward)
    loss = _rollout_feature_error_fixed_indices(model, batch, torch.device("cpu"), {"memory": {"history_length": 2}}, horizon=3)

    assert torch.isfinite(loss)
    assert len(seen_indices) == 3
    initial_indices, step1_indices, step2_indices = seen_indices
    fixed = initial_indices[:, -1:]
    assert torch.equal(step1_indices[:, -1:], fixed)
    assert torch.equal(step2_indices[:, -2:], fixed.expand_as(step2_indices[:, -2:]))
