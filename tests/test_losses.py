import torch

from sparsewm.losses.feature_losses import cosine_feature_loss, local_correspondence_loss
from sparsewm.losses.symlog_twohot import SymLogTwoHot


def test_feature_losses_finite():
    pred = torch.randn(2, 16, 32)
    target = torch.randn(2, 16, 32)
    assert torch.isfinite(cosine_feature_loss(pred, target))
    assert torch.isfinite(local_correspondence_loss(pred, target, radius=1))


def test_symlog_twohot_finite():
    twohot = SymLogTwoHot(255)
    target = torch.tensor([-1.0, 0.0, 2.0])
    logits = torch.zeros(3, 255)
    loss = twohot.loss(logits, target)
    decoded = twohot.decode(logits)
    assert torch.isfinite(loss)
    assert torch.isfinite(decoded).all()
