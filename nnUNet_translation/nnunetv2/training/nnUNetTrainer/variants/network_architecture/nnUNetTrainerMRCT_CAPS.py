from contextlib import nullcontext
from typing import List, Tuple

import numpy as np
import torch
from torch import autocast

from nnunetv2.training.dataloading.data_loader_3d import nnUNetDataLoader3D_MRCT_mask
from nnunetv2.training.loss.caps import CAPSLoss
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_mae import nnUNetTrainerMRCT_mae
from nnunetv2.utilities.collate_outputs import collate_outputs


class nnUNetTrainerMRCT_CAPS(nnUNetTrainerMRCT_mae):
    """3-to-1 MRI synthesis trained with the CAPS loss (L1 + AFP + region Dice + boundary Dice).

    Subclasses set `target_modality` (t1n, t1c, t2w or t2f), which selects the frozen auxiliary segmenter S_aux
    under $CAPS_SAUX_DIR. Training requires a tumor label mask <case>_mask.npy next to every preprocessed case
    (see scripts/prepare_tumor_masks.py). Inference is identical to nnUNetTrainerMRCT_mae and needs neither S_aux
    nor masks.
    """
    target_modality: str = None
    loss_weights: Tuple[float, float, float, float] = (1., 1., 1., 1.)  # L1, AFP, region Dice, boundary Dice
    afp_reduction: str = 'sum'

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.save_every = 10  # checkpoint_latest every 10 epochs: little work lost when a time-limited job ends

    def _build_loss(self):
        if self.target_modality is None:
            raise RuntimeError('nnUNetTrainerMRCT_CAPS is abstract: use a subclass that sets target_modality')
        return CAPSLoss(self.target_modality, weights=self.loss_weights, afp_reduction=self.afp_reduction,
                        device=self.device)

    def get_plain_dataloaders(self, initial_patch_size: Tuple[int, ...], dim: int):
        if dim != 3:
            raise NotImplementedError('The CAPS loss is only implemented for 3D configurations')
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        patch_size = self.configuration_manager.patch_size
        kwargs = dict(oversample_foreground_percent=self.oversample_foreground_percent,
                      sampling_probabilities=None, pad_sides=None)
        dl_tr = nnUNetDataLoader3D_MRCT_mask(dataset_tr, self.batch_size, patch_size, patch_size,
                                             self.label_manager, **kwargs)
        dl_val = nnUNetDataLoader3D_MRCT_mask(dataset_val, self.batch_size, patch_size, patch_size,
                                              self.label_manager, **kwargs)
        return dl_tr, dl_val

    def _to_device(self, batch: dict):
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        target = target[0] if isinstance(target, list) else target
        target = target.to(self.device, non_blocking=True)
        mask = batch['mask']
        mask = torch.from_numpy(mask) if isinstance(mask, np.ndarray) else mask
        return data, target, mask.to(self.device, non_blocking=True)

    def _autocast(self):
        return autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else nullcontext()

    def train_step(self, batch: dict) -> dict:
        data, target, mask = self._to_device(batch)
        self.optimizer.zero_grad(set_to_none=True)
        with self._autocast():
            output = self.network(data)
            loss = self.loss(output, target, mask)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': loss.detach().cpu().numpy()}

    def validation_step(self, batch: dict) -> dict:
        data, target, mask = self._to_device(batch)
        with torch.no_grad(), self._autocast():
            output = self.network(data)
            loss = self.loss(output, target, mask)
        out = {'loss': loss.detach().cpu().numpy(), 'tp_hard': 0, 'fp_hard': 0, 'fn_hard': 0}
        out.update({f'val_{k}': v for k, v in self.loss.last_components.items()})
        return out

    def on_validation_epoch_end(self, val_outputs: List[dict]):
        outputs_collated = collate_outputs(val_outputs)
        self.logger.log('val_losses', np.mean(outputs_collated['loss']), self.current_epoch)
        components = {k[4:]: float(np.mean(v)) for k, v in outputs_collated.items() if k.startswith('val_')}
        self.print_to_log_file('val components: ' + ', '.join(f'{k} {v:.4f}' for k, v in components.items()))
