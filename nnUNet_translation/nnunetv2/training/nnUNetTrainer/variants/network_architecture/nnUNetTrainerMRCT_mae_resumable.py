import os
import signal
import sys

import torch
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_mae import nnUNetTrainerMRCT_mae


class nnUNetTrainerMRCT_mae_resumable(nnUNetTrainerMRCT_mae):
    """nnUNetTrainerMRCT_mae (plain L1 generator) for clusters with a job time limit (slurm/train.sbatch).

    Training is identical to nnUNetTrainerMRCT_mae (same network, loss, data, schedule, no augmentation); only the
    job handling differs, as in nnUNetTrainerMRCT_MaskSupervised: SIGUSR1 asks the trainer to stop after the current
    epoch (checkpoint_latest saved, exit code 3, the next job resumes exactly there), checkpoints are written
    atomically and checkpoint_latest is also saved every 10 epochs as a fallback.
    """
    EXIT_CONTINUE = 3

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.save_every = 10
        self._stop_requested = False

    def on_train_start(self):
        super().on_train_start()
        self._stop_requested = False
        signal.signal(signal.SIGUSR1, self._request_stop)

    def _request_stop(self, signum, frame):
        self._stop_requested = True

    def save_checkpoint(self, filename: str) -> None:
        tmp = filename + '.tmp'
        super().save_checkpoint(tmp)
        if os.path.isfile(tmp):
            os.replace(tmp, filename)

    def on_epoch_end(self):
        super().on_epoch_end()  # saves the periodic/best checkpoints and increments current_epoch
        if self._stop_requested and self.current_epoch < self.num_epochs:
            self.current_epoch -= 1  # save_checkpoint stores current_epoch + 1 as the next epoch to run
            self.save_checkpoint(join(self.output_folder, 'checkpoint_latest.pth'))
            self.current_epoch += 1
            self.print_to_log_file(f'Stop requested (job time limit): checkpoint_latest saved after epoch '
                                   f'{self.current_epoch - 1}; the next job resumes at epoch {self.current_epoch}')
            for dl in (self.dataloader_train, self.dataloader_val):
                if hasattr(dl, '_finish'):
                    dl._finish()
            sys.exit(self.EXIT_CONTINUE)


class nnUNetTrainerMRCT_mae_resumable_3epochs(nnUNetTrainerMRCT_mae_resumable):
    """Test-only variant (3 short epochs) used to check that a chained training ends and runs its ON_FINISH step."""

    # explicit signature: nnUNetTrainer.__init__ records its init arguments by name (a *args signature fails)
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 3, 20, 5
