"""Silent-error checks on real training batches of a mask-supervised synthesis dataset (missing T1c).

1. CAPS and tumor-L1 trainers are configured identically except for the loss.
2. Every batch: target is a continuous image (not cast to integers), mask labels are valid, padding (-1) only where
   the data are zero, mask and target have the same shape.
3. Alignment and channel order: enhancing tumor (label 3) is bright in the T1c target, edema (label 2) is bright in the
   T2f input channel (channel 1 of t1n, t2f, t2w) relative to the rest of the brain.
4. The tumor-L1 loss on a real batch equals its explicit voxel-weight formula.

Usage (GPU): python check_mask_supervised_batches.py <dataset name or id> [n_batches]
"""
import sys

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json

from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_L1_TumorL1 import \
    nnUNetTrainerMRCT_L1_TumorL1
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore import \
    nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore as CAPSTrainer


def main():
    dataset = maybe_convert_to_dataset_name(sys.argv[1])
    n_batches = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    plans = load_json(join(nnUNet_preprocessed, dataset, 'nnResUNetPlans.json'))
    dataset_json = load_json(join(nnUNet_preprocessed, dataset, 'dataset.json'))
    dev = torch.device('cuda')
    tl1 = nnUNetTrainerMRCT_L1_TumorL1(plans, '3d_fullres', 0, dataset_json, device=dev)
    caps = CAPSTrainer(plans, '3d_fullres', 0, dataset_json, device=dev)
    tl1.initialize(); caps.initialize()

    # 1. identical configuration apart from the loss
    attrs = ['num_epochs', 'num_iterations_per_epoch', 'num_val_iterations_per_epoch', 'initial_lr', 'weight_decay',
             'batch_size', 'oversample_foreground_percent', 'enable_deep_supervision', 'save_every']
    for a in attrs:
        assert getattr(tl1, a) == getattr(caps, a), f'{a}: {getattr(tl1, a)} != {getattr(caps, a)}'
    assert list(tl1.configuration_manager.patch_size) == list(caps.configuration_manager.patch_size)
    assert type(tl1.network).__name__ == type(caps.network).__name__
    assert sum(p.numel() for p in tl1.network.parameters()) == sum(p.numel() for p in caps.network.parameters())
    assert type(tl1.optimizer) is type(caps.optimizer) and type(tl1.lr_scheduler) is type(caps.lr_scheduler)
    tr_tl1, val_tl1 = tl1.do_split(); tr_caps, val_caps = caps.do_split()
    assert sorted(tr_tl1) == sorted(tr_caps) and sorted(val_tl1) == sorted(val_caps)
    assert not set(tr_tl1) & set(val_tl1)
    tf_names = lambda t: [type(x).__name__ for x in t.get_training_transforms(
        t.configuration_manager.patch_size, *t.configure_rotation_dummyDA_mirroring_and_inital_patch_size()[:1],
        None, None, False).transforms]
    print('config identical:', {a: getattr(tl1, a) for a in attrs},
          'patch', tl1.configuration_manager.patch_size, '| network', type(tl1.network).__name__,
          f'{sum(p.numel() for p in tl1.network.parameters()) / 1e6:.1f}M params',
          '| splits', len(tr_tl1), '/', len(val_tl1))
    print('training transforms (no augmentation expected):', tf_names(tl1))

    # 2-4. real batches
    dl_tr, dl_val = tl1.get_plain_dataloaders(tl1.configuration_manager.patch_size, 3)
    val_tf = tl1.get_validation_transforms(None, False, None, None, None)
    stats = {'et_vs_brain_t1c': [], 'ed_vs_brain_t2f': [], 'ed_vs_brain_t1n': [], 'tumor_frac': [], 'nonint': []}
    loss = tl1.loss
    for i in range(n_batches):
        dl = dl_tr if i % 2 == 0 else dl_val
        batch = val_tf(**dl.generate_train_batch())
        data, target, mask = tl1._to_device(batch)
        assert data.shape[1] == 3 and target.shape[1] == 1, (data.shape, target.shape)
        labels = set(torch.unique(mask).tolist())
        assert labels <= {-1, 0, 1, 2, 3}, labels
        pad = mask == -1
        if pad.any():
            assert data[:, :1][pad].abs().max() == 0 and target[pad].abs().max() == 0, 'padding with nonzero data'
        t = target.float()
        stats['nonint'].append((t != t.round()).float().mean().item())
        brain = (data[:, :1] != data[:, :1].amin(dim=(2, 3, 4), keepdim=True)) & (mask >= 0)
        for name, ch, lab in (('et_vs_brain_t1c', None, 3), ('ed_vs_brain_t2f', 1, 2), ('ed_vs_brain_t1n', 0, 2)):
            img = t if ch is None else data[:, ch:ch + 1].float()
            sel = mask == lab
            if sel.sum() > 100:
                stats[name].append((img[sel].mean() - img[brain & ~(mask > 0)].mean()).item())
        stats['tumor_frac'].append((mask > 0).float().mean().item())
        pred = t + 0.3 * torch.randn_like(t)                       # explicit-formula check on a real batch
        total = loss(pred, t, mask)
        w = 1.0 / mask.numel() + (mask > 0).float() / max((mask > 0).sum().item(), 1)
        assert torch.allclose(total, (w * (pred - t).abs()).sum(), rtol=1e-4), 'loss differs from explicit formula'

    mean = lambda k: float(np.mean(stats[k])) if stats[k] else float('nan')
    print(f"batches: {n_batches} | target non-integer fraction {mean('nonint'):.3f} | "
          f"tumor fraction of patch {mean('tumor_frac'):.4f} (batches with tumor: "
          f"{sum(f > 0 for f in stats['tumor_frac'])}/{n_batches})")
    print(f"mean intensity difference vs non-tumor brain: ET in target T1c {mean('et_vs_brain_t1c'):+.2f} "
          f"(n={len(stats['et_vs_brain_t1c'])}), edema in input T2f {mean('ed_vs_brain_t2f'):+.2f}, "
          f"edema in input T1n {mean('ed_vs_brain_t1n'):+.2f}")
    # ~10% of target voxels are exact zeros from patch padding; an integer-cast target would give ~0
    assert mean('nonint') > 0.5, 'target looks integer-valued: was the preprocessed target copied?'
    assert mean('et_vs_brain_t1c') > 0.5, 'enhancing tumor not bright in the T1c target: mask misaligned?'
    assert mean('ed_vs_brain_t2f') > 0.5, 'edema not bright in channel 1: wrong channel order or misaligned mask?'
    print('BATCH_CHECKS_OK')


if __name__ == '__main__':
    main()
