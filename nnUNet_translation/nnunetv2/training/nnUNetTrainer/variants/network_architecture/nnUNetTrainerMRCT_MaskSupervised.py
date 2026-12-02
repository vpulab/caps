import os
import signal
import sys
from contextlib import nullcontext
from typing import List, Tuple

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join
from torch import autocast

from nnunetv2.training.dataloading.data_loader_3d import nnUNetDataLoader3D_MRCT_mask
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_mae import nnUNetTrainerMRCT_mae
from nnunetv2.utilities.collate_outputs import collate_outputs


class nnUNetTrainerMRCT_MaskSupervised(nnUNetTrainerMRCT_mae):
    """Base class for 3-to-1 synthesis trainers whose loss also uses the ground-truth tumor mask (training only).

    Same network, optimiser, schedule, transforms (none) and checkpointing as nnUNetTrainerMRCT_mae; the only
    differences are the data loader, which also returns the tumor mask <case>_mask.npy written by
    scripts/build_translation_dataset.py, and a loss called as loss(prediction, target, mask) that exposes its
    terms in `last_components` (logged every epoch on the validation batches). Subclasses implement _build_loss.
    Inference is identical to nnUNetTrainerMRCT_mae and needs no mask.
    """

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.save_every = 10  # periodic checkpoint_latest, a fallback for jobs that die without warning
        self._stop_requested = False

    def _build_loss(self):
        raise NotImplementedError('nnUNetTrainerMRCT_MaskSupervised is abstract: use a subclass')

    # ---- clean stop before a job's time limit (see slurm/train.sbatch) -------------------------------------------
    # SIGUSR1 asks the trainer to stop after the current epoch: it saves checkpoint_latest, shuts the data loaders
    # down and exits with EXIT_CONTINUE, so that the next job resumes exactly there (nnUNetv2_train --c).

    EXIT_CONTINUE = 3

    def on_train_start(self):
        super().on_train_start()
        self._stop_requested = False
        signal.signal(signal.SIGUSR1, self._request_stop)

    def _request_stop(self, signum, frame):
        self._stop_requested = True

    def save_checkpoint(self, filename: str) -> None:
        # atomic: a job killed while writing never leaves a truncated checkpoint behind
        tmp = filename + '.tmp'
        super().save_checkpoint(tmp)
        if os.path.isfile(tmp):
            os.replace(tmp, filename)

    def on_epoch_end(self):
        super().on_epoch_end()  # saves the periodic/best checkpoints and increments current_epoch
        if self._stop_requested and self.current_epoch < self.num_epochs:
            # same convention as on_train_end: save_checkpoint stores current_epoch + 1 as the next epoch to run
            self.current_epoch -= 1
            self.save_checkpoint(join(self.output_folder, 'checkpoint_latest.pth'))
            self.current_epoch += 1
            self.print_to_log_file(f'Stop requested (job time limit): checkpoint_latest saved after epoch '
                                   f'{self.current_epoch - 1}; the next job resumes at epoch {self.current_epoch}')
            for dl in (self.dataloader_train, self.dataloader_val):
                if hasattr(dl, '_finish'):
                    dl._finish()
            sys.exit(self.EXIT_CONTINUE)

    def get_plain_dataloaders(self, initial_patch_size: Tuple[int, ...], dim: int):
        if dim != 3:
            raise NotImplementedError('Mask-supervised synthesis is only implemented for 3D configurations')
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
        if mask.shape != target.shape:
            raise RuntimeError(f'mask {tuple(mask.shape)} and target {tuple(target.shape)} shapes differ')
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
