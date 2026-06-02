import torch

from sparsewm.eval.memory_ablation_v2 import _apply_memory_ablation
from sparsewm.models.slot_memory_v2_competitive import CompetitiveSlotUpdater, SlotMemoryV2CompetitiveWorldModel
from sparsewm.train.train_slot_v2 import _rollout_feature_error


def test_competitive_slot_attention_sums_per_slot():
    updater = CompetitiveSlotUpdater(num_patches=4, d_model=8, num_slots=3, mlp_ratio=1.0)
    prev_slots = updater.initial(2, torch.device("cpu"))
    patches = torch.randn(2, 4, 8)
    spatial_pos = torch.randn(4, 8)
    new_slots, attn = updater(prev_slots, patches, spatial_pos)

    assert new_slots.shape == (2, 3, 8)
    assert attn.shape == (2, 3, 4)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 3), atol=1e-5)


def test_slot_v2_forward_shapes_tokens_and_dropout_modes():
    model = SlotMemoryV2CompetitiveWorldModel(
        dino_dim=4,
        num_patches=4,
        num_actions=3,
        d_model=8,
        adapter_hidden=16,
        dynamic_slots=2,
        global_slots=1,
        transformer_depth=1,
        transformer_heads=1,
        reward_output_dim=5,
        value_output_dim=5,
        current_patch_dropout=1.0,
    )
    features = torch.randn(2, 5, 4, 4)
    actions = torch.zeros(2, 4, dtype=torch.long)

    model.train()
    out = model(features, actions)
    assert out["pred_next_features"].shape == (2, 4, 8)
    assert out["reward"].shape == (2, 5)
    assert out["continue"].shape == (2, 1)
    assert out["value"].shape == (2, 5)
    assert out["pred_global_next"].shape == (2, 8)
    assert out["memory"]["total_tokens"] == 4 + 2 + 1 + 1 + 3
    assert 0.0 < float(out["current_patch_dropout_rate"]) < 1.0

    model.eval()
    out_eval = model(features, actions)
    assert float(out_eval["current_patch_dropout_rate"]) == 0.0


def test_slot_v2_rollout_updates_memory_from_predictions_not_true_future(monkeypatch):
    model = SlotMemoryV2CompetitiveWorldModel(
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
        return slots, global_slots, attn_s, None

    def fake_predict_step(current, slots, global_slots, actions, patch_dropout=0.0):
        return {"pred_next_features": torch.ones(1, 4, 4)}

    monkeypatch.setattr(model, "update_memory", fake_update_memory)
    monkeypatch.setattr(model, "predict_step", fake_predict_step)
    loss = _rollout_feature_error(model, batch, torch.device("cpu"), {"eval": {"rollout_horizons": [3]}}, horizon=3)

    assert torch.isfinite(loss)
    assert seen_update_max == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_slot_v2_ablation_modes():
    model = SlotMemoryV2CompetitiveWorldModel(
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
    shifted = (slots + 1000, global_slots + 1000)

    s_zero, g_zero = _apply_memory_ablation(model, slots, global_slots, "zero_Sg", perm)
    assert torch.equal(s_zero, torch.zeros_like(slots))
    assert torch.equal(g_zero, torch.zeros_like(global_slots))

    s_shuffle, g_shuffle = _apply_memory_ablation(model, slots, global_slots, "shuffle_Sg", perm)
    assert torch.equal(s_shuffle, slots[perm])
    assert torch.equal(g_shuffle, global_slots[perm])

    s_mean, g_mean = _apply_memory_ablation(model, slots, global_slots, "mean_Sg", perm)
    assert torch.allclose(s_mean[0], slots.mean(dim=0))
    assert torch.allclose(g_mean[1], global_slots.mean(dim=0))

    s_shift, g_shift = _apply_memory_ablation(model, slots, global_slots, "time_shift_Sg", perm, shifted)
    assert torch.equal(s_shift, shifted[0])
    assert torch.equal(g_shift, shifted[1])
