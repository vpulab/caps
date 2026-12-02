"""Short training run of a translation trainer (default: CAPS T1c), then a resume from checkpoint_latest.

Checks data loading with masks, the CAPS loss inside the training loop (mixed precision, gradient clipping),
checkpointing and resuming (the same mechanism as `nnUNetv2_train ... --c` used to chain 24 h jobs).
Usage (GPU): python smoke_train.py <dataset name or id> [trainer class name] [batch size]
"""
import sys

import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile

from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
import nnunetv2

dataset = maybe_convert_to_dataset_name(sys.argv[1])
trainer_name = sys.argv[2] if len(sys.argv) > 2 else 'nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore'
batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else None
cls = recursive_find_python_class(join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'), trainer_name,
                                  'nnunetv2.training.nnUNetTrainer')
plans = load_json(join(nnUNet_preprocessed, dataset, 'nnResUNetPlans.json'))
dataset_json = load_json(join(nnUNet_preprocessed, dataset, 'dataset.json'))


def make(num_epochs):
    t = cls(plans, '3d_fullres', 0, dataset_json, device=torch.device('cuda'))
    t.num_epochs, t.num_iterations_per_epoch, t.num_val_iterations_per_epoch, t.save_every = num_epochs, 4, 2, 1
    if batch_size:
        t.batch_size = batch_size
    return t


def main():
    t = make(2)
    t.run_training()                      # 2 epochs, ends with checkpoint_final + full-volume validation
    out = t.output_folder
    assert isfile(join(out, 'checkpoint_final.pth'))

    t2 = make(3)                          # resume and train one more epoch
    t2.initialize()
    t2.load_checkpoint(join(out, 'checkpoint_final.pth'))
    start = t2.current_epoch
    t2.run_training()
    assert start == 2 and t2.current_epoch == 3, (start, t2.current_epoch)
    print(f'SMOKE_TRAIN_OK: {trainer_name}, resumed at epoch {start}, output {out}, '
          f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')


if __name__ == '__main__':  # required: nnU-Net starts data-augmentation workers with spawn
    main()
