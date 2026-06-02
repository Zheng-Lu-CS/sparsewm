import torch

from sparsewm.models.slot_memory_wm import SlotMemoryWorldModel
from sparsewm.eval.memory_ablation import _apply_memory_ablation
from sparsewm.train.train_slot_final import _rollout_feature_error


def test_slot_memory_forward_shapes_and_tokens():
    model = SlotMemoryWorldModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=8,
        adapter_hidden=16,
        dynamic_slots=3,
        global_slots=2,
        transformer_depth=1,
        transformer_heads=1,
        reward_output_dim=5,
        value_output_dim=5,
    )
    features = torch.randn(2, 5, 4, 4)
    actions = torch.zeros(2, 4, dtype=torch.long)
    out = model(features, actions)

    assert out["pred_next_features"].shape == (2, 4, 8)
    assert out["reward"].shape == (2, 5)
    assert out["continue"].shape == (2, 1)
    assert out["value"].shape == (2, 5)
    assert out["memory"]["total_tokens"] == 4 + 3 + 2 + 1 + 3
    assert out["attn_s"].shape == (2, 3, 4)
    assert out["attn_g"].shape == (2, 2, 4)


def test_slot_rollout_updates_memory_from_predictions_not_true_future(monkeypatch):
    model = SlotMemoryWorldModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=4,
        adapter_hidden=8,
        dynamic_slots=2,
        global_slots=1,
        transformer_depth=1,
        transformer_heads=1,
    )
    model.adapter = torch.nn.Identity()
    features = torch.zeros(1, 6, 4, 4)
    features[:, 3:] = 1000.0
    batch = {
        "features": features,
        "actions": torch.zeros(1, 5, dtype=torch.long),
        "dones": torch.zeros(1, 5, dtype=torch.bool),
    }
    seen_update_max = []

    def fake_update_memory(patches, slots, global_slots):
        seen_update_max.append(float(patches.detach().max()))
        attn_s = torch.full((1, 2, 4), 0.25)
        attn_g = torch.full((1, 1, 4), 0.25)
        return slots, global_slots, attn_s, attn_g

    def fake_predict_step(current, slots, global_slots, actions):
        return {"pred_next_features": torch.ones(1, 4, 4)}

    monkeypatch.setattr(model, "update_memory", fake_update_memory)
    monkeypatch.setattr(model, "predict_step", fake_predict_step)
    loss = _rollout_feature_error(model, batch, torch.device("cpu"), {"eval": {"rollout_horizons": [3]}}, horizon=3)

    assert torch.isfinite(loss)
    assert seen_update_max == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_memory_ablation_modes_apply_only_predictor_inputs():
    model = SlotMemoryWorldModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=4,
        adapter_hidden=8,
        dynamic_slots=2,
        global_slots=1,
        transformer_depth=1,
        transformer_heads=1,
    )
    slots = torch.arange(2 * 2 * 4, dtype=torch.float32).view(2, 2, 4)
    global_slots = torch.arange(2 * 1 * 4, dtype=torch.float32).view(2, 1, 4) + 100
    perm = torch.tensor([1, 0])

    s_zero, g_keep = _apply_memory_ablation(model, slots, global_slots, "zero_S", perm)
    assert torch.equal(s_zero, torch.zeros_like(slots))
    assert torch.equal(g_keep, global_slots)

    s_keep, g_zero = _apply_memory_ablation(model, slots, global_slots, "zero_g", perm)
    assert torch.equal(s_keep, slots)
    assert torch.equal(g_zero, torch.zeros_like(global_slots))

    s_shuffle, g_shuffle = _apply_memory_ablation(model, slots, global_slots, "shuffle_Sg", perm)
    assert torch.equal(s_shuffle, slots[perm])
    assert torch.equal(g_shuffle, global_slots[perm])

    s_init, g_init = _apply_memory_ablation(model, slots, global_slots, "init_Sg", perm)
    expected_s, expected_g = model.initial_memory(2, slots.device)
    assert torch.equal(s_init, expected_s)
    assert torch.equal(g_init, expected_g)
    assert torch.equal(slots, torch.arange(2 * 2 * 4, dtype=torch.float32).view(2, 2, 4))
