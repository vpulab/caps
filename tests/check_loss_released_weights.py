"""Evaluate the CAPS loss with a released generator checkpoint on validation patches of a preprocessed dataset.

Two checks:
  1. The loss of the released CAPS generator should be of the same order as the validation loss logged during its
     original training (Dataset501: val_loss 1.4755 at epoch 999).
  2. Mask alignment: the S_aux Dice terms computed on the REAL target must be low; misaligned masks give high values.

Usage (GPU): python check_loss_released_weights.py <dataset name or id> <released model folder> [n_batches] [target]
"""
import sys

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json

from nnunetv2.training.loss.caps import CAPSLoss
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore import \
    nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore as Trainer
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.paths import nnUNet_preprocessed

dataset, model_folder = sys.argv[1], sys.argv[2]
n_batches = int(sys.argv[3]) if len(sys.argv) > 3 else 10
dataset = maybe_convert_to_dataset_name(dataset)
plans = load_json(join(nnUNet_preprocessed, dataset, 'nnResUNetPlans.json'))
dataset_json = load_json(join(nnUNet_preprocessed, dataset, 'dataset.json'))

trainer = Trainer(plans, '3d_fullres', 0, dataset_json, device=torch.device('cuda'))
trainer.initialize()
ckpt = torch.load(join(model_folder, 'fold_0', 'checkpoint_final.pth'), map_location='cuda', weights_only=False)
trainer.network.load_state_dict(ckpt['network_weights'])
trainer.network.eval()
_, dl_val = trainer.get_plain_dataloaders(trainer.configuration_manager.patch_size, 3)
val_tf = trainer.get_validation_transforms(None, False, None, None, None)

totals, comps, real = [], [], []
oracle = CAPSLoss('t1c', device=trainer.device)
torch.manual_seed(0); np.random.seed(0)
for _ in range(n_batches):
    batch = val_tf(**dl_val.generate_train_batch())
    out = trainer.validation_step(batch)
    totals.append(float(out['loss'])); comps.append(dict(trainer.loss.last_components))
    data, target, mask = trainer._to_device(batch)
    with torch.no_grad(), trainer._autocast():
        oracle(target, target, mask)
    real.append(dict(oracle.last_components))

mean = lambda L, k: float(np.mean([d[k] for d in L]))
print(f'released generator: total {np.mean(totals):.4f} | ' +
      ' '.join(f'{k} {mean(comps, k):.4f}' for k in comps[0]))
print(f'real target (alignment check): region Dice loss {mean(real, "dice"):.4f}, '
      f'boundary Dice loss {mean(real, "boundary_dice"):.4f}')
afp_mean = mean(comps, 'afp') / 9
print(f'total with AFP averaged over the 9 levels instead of summed: '
      f'{np.mean(totals) - mean(comps, "afp") + afp_mean:.4f}')
