"""Unit tests for the CAPS loss (CPU, small tensors). Run: CAPS_SAUX_DIR=... python -m pytest tests/ -q"""
import os
import torch
import pytest

from nnunetv2.training.loss.caps import (CAPSLoss, morphological_boundary, regions_from_labels,
                                         regions_from_probabilities, soft_dice_loss)

pytestmark = pytest.mark.skipif('CAPS_SAUX_DIR' not in os.environ, reason='CAPS_SAUX_DIR not set')
CPU = torch.device('cpu')


def test_regions_and_boundary():
    mask = torch.zeros(1, 1, 9, 9, 9, dtype=torch.long)
    mask[0, 0, 2:7, 2:7, 2:7] = 2
    mask[0, 0, 3:6, 3:6, 3:6] = 1
    mask[0, 0, 4, 4, 4] = 3
    r = regions_from_labels(mask)
    assert r[0, 0].sum() == 125 and r[0, 1].sum() == 27 and r[0, 2].sum() == 1
    b = morphological_boundary(r[:, :1])
    # boundary of a 5^3 cube with a 3^3 kernel: dilated 7^3 minus eroded 3^3
    assert b.sum() == 7 ** 3 - 3 ** 3
    probs = torch.zeros(1, 4, 2, 2, 2); probs[:, 3] = 1
    assert torch.allclose(regions_from_probabilities(probs), torch.ones(1, 3, 2, 2, 2))


def test_soft_dice_perfect_and_ignore():
    g = torch.zeros(2, 3, 8, 8, 8); g[:, :, 2:5, 2:5, 2:5] = 1
    valid = torch.ones(2, 1, 8, 8, 8)
    assert soft_dice_loss(g.clone(), g, valid) < 1e-6
    p = g.clone(); p[:, :, 6:, 6:, 6:] = 1           # false positives only inside the ignored region
    valid[:, :, 6:, 6:, 6:] = 0
    assert soft_dice_loss(p, g, valid) < 1e-6


def test_caps_loss_gradients_and_freezing():
    torch.manual_seed(0)
    loss = CAPSLoss('t1c', device=CPU)
    target = torch.randn(1, 1, 32, 64, 48)                 # odd sizes exercise the centre padding
    pred = (target + 0.3 * torch.randn_like(target)).requires_grad_(True)
    mask = torch.zeros(1, 1, 32, 64, 48, dtype=torch.int16)
    mask[..., 10:20, 20:40, 10:30] = 2; mask[..., 12:18, 25:35, 15:25] = 3; mask[..., :2, :, :] = -1
    total = loss(pred, target, mask)
    c = loss.last_components
    assert set(c) == {'l1', 'afp', 'dice', 'boundary_dice'}
    assert abs(total.item() - sum(c.values())) < 1e-4
    assert 0 <= c['dice'] <= 1 and 0 <= c['boundary_dice'] <= 1 and c['afp'] > 0
    total.backward()
    assert pred.grad is not None and pred.grad.abs().sum() > 0
    assert all(p.grad is None for p in loss.saux.parameters())
    assert all(not p.requires_grad for p in loss.saux.parameters())
    # identical prediction and target: L1 and AFP vanish
    loss(target.clone(), target, mask)
    assert loss.last_components['l1'] == 0 and loss.last_components['afp'] < 1e-6
