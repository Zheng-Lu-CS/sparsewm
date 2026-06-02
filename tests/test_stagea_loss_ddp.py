import torch

from sparsewm.losses.symlog_twohot import SymLogTwoHot
from sparsewm.models.sparsewm_agent import SparseWMModel
from sparsewm.train.train_wm import _loss_bundle


def test_stagea_zero_weight_policy_term_keeps_policy_head_in_graph():
    model = SparseWMModel(dino_dim=8, num_patches=4, num_actions=3, d_model=16, adapter_hidden=32, history_length=2, sparse_k=0)
    features = torch.randn(2, 4, 4, 8)
    actions = torch.zeros(2, 3, dtype=torch.long)
    rewards = torch.zeros(2, 3)
    dones = torch.zeros(2, 3, dtype=torch.bool)
    cfg = {
        "loss": {
            "feature_weight": 1.0,
            "corr_feature_weight": 0.2,
            "reward_weight": 1.0,
            "continue_weight": 1.0,
            "value_weight": 0.5,
            "local_corr_radius": 1,
            "local_corr_lambda_pos": 0.05,
        }
    }

    outputs = model(features, actions, rewards=rewards, dones=dones)
    losses = _loss_bundle(model, outputs, features, rewards, dones, cfg, SymLogTwoHot())
    losses["total"].backward()

    policy_grads = [param.grad for param in model.heads["policy"].parameters()]
    assert policy_grads
    assert all(grad is not None for grad in policy_grads)
