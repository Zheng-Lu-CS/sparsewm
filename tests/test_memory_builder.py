import torch

from sparsewm.models.memory import CurrentOnlyMemoryBuilder, SparseMemoryBuilder


def test_memory_builder_lengths_and_actions():
    builder = SparseMemoryBuilder(num_patches=16, d_model=64, history_length=2, sparse_k=4, num_actions=6)
    features = torch.randn(2, 3, 16, 64)
    indices = torch.randint(0, 16, (2, 3, 4))
    types = torch.full((2, 3, 4), 6)
    scores = torch.rand(2, 3, 4)
    actions = torch.randint(0, 6, (2, 3))
    out = builder(features, indices, types, scores, actions)
    expected = 4 + 16 + 2 * (1 + 4) + 3
    assert out.tokens.shape == (2, expected, 64)
    assert out.metadata["num_action_tokens"] == 3
    assert out.metadata["total_tokens"] == expected


def test_memory_score_embedding_is_rank_only():
    builder = SparseMemoryBuilder(num_patches=4, d_model=8, history_length=1, sparse_k=2, num_actions=3)
    assert builder.score_emb.in_features == 1


def test_current_only_memory_has_no_history_tokens():
    builder = CurrentOnlyMemoryBuilder(num_patches=4, d_model=8, history_length=2, sparse_k=0, num_actions=3)
    features = torch.randn(2, 3, 4, 8)
    empty_idx = torch.empty(2, 3, 0, dtype=torch.long)
    empty_scores = torch.empty(2, 3, 0)
    actions = torch.zeros(2, 3, dtype=torch.long)
    out = builder(features, empty_idx, empty_idx.clone(), empty_scores, actions)

    assert out.metadata["memory_mode"] == "current_only"
    assert out.metadata["num_history_tokens"] == 0
    assert out.metadata["used_feature_indices"] == [2]
    assert out.tokens.shape == (2, 4 + 4 + 1, 8)
