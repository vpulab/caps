"""Unit tests for the tumor-weighted L1 loss and its trainer (CPU). Run: python -m pytest tests/ -q"""
import os

import torch

from nnunetv2.training.loss.tumor_l1 import TumorWeightedL1


def _case(seed=0):
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(2, 1, 8, 10, 12, generator=g)
    pred = target + 0.5 * torch.randn(2, 1, 8, 10, 12, generator=g)
    mask = torch.zeros(2, 1, 8, 10, 12, dtype=torch.int16)
    mask[0, 0, 2:5, 3:6, 4:8] = 2
    mask[0, 0, 3, 4, 5] = 3
    mask[1, 0, 1:3, 1:3, 1:3] = 1
    mask[1, 0, 6:, :, :] = -1                      # patch padding
    return pred, target, mask


def test_identical_prediction_is_zero():
    _, target, mask = _case()
    assert TumorWeightedL1()(target.clone(), target, mask).item() == 0


def test_equals_explicit_voxel_weights():
    pred, target, mask = _case()
    total = TumorWeightedL1()(pred, target, mask)
    tumor = (mask > 0).float()
    n, n_t = mask.numel(), tumor.sum()
    weights = 1.0 / n + tumor / n_t                # 1/N everywhere, + 1/N_tumor on tumor voxels
    assert torch.allclose(total, (weights * (pred - target).abs()).sum(), atol=1e-6)


def test_padding_and_background_are_not_tumor():
    pred, target, mask = _case()
    loss = TumorWeightedL1()
    loss(pred, target, mask)
    tumor = mask > 0
    expected = (pred - target).abs()[tumor].mean().item()
    assert abs(loss.last_components['l1_tumor'] - expected) < 1e-6
    assert abs(loss.last_components['tumor_fraction'] - tumor.float().mean().item()) < 1e-9


def test_no_tumor_reduces_to_plain_l1():
    pred, target, _ = _case()
    empty = torch.zeros(2, 1, 8, 10, 12, dtype=torch.int16)
    total = TumorWeightedL1()(pred, target, empty)
    assert torch.allclose(total, (pred - target).abs().mean())


def test_gradient_weights():
    pred, target, mask = _case()
    pred.requires_grad_(True)
    TumorWeightedL1()(pred, target, mask).backward()
    sign = torch.sign(pred.detach() - target)
    tumor = (mask > 0).float()
    expected = sign * (1.0 / mask.numel() + tumor / tumor.sum())
    assert torch.allclose(pred.grad, expected, atol=1e-9)


def test_half_precision_inputs_computed_in_float32():
    pred, target, mask = _case()
    full = TumorWeightedL1()(pred, target, mask)
    half = TumorWeightedL1()(pred.half(), target.half(), mask)
    assert half.dtype == torch.float32
    assert abs(full.item() - half.item()) < 1e-2


def test_trainer_found_and_needs_no_auxiliary_segmenter():
    import nnunetv2
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    root = os.path.join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer')
    cls = recursive_find_python_class(root, 'nnUNetTrainerMRCT_L1_TumorL1', 'nnunetv2.training.nnUNetTrainer')
    assert cls is not None
    saved = os.environ.pop('CAPS_SAUX_DIR', None)
    try:
        assert isinstance(cls._build_loss(object.__new__(cls)), TumorWeightedL1)
    finally:
        if saved is not None:
            os.environ['CAPS_SAUX_DIR'] = saved
    for name in ['nnUNetTrainerMRCT_CAPS', 'nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore']:
        assert recursive_find_python_class(root, name, 'nnunetv2.training.nnUNetTrainer') is not None
