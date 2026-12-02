"""Measure training speed of synthesis trainers: GPU time per training step (synthetic batch, no data loading) and
data-loader time per batch (real preprocessed dataset), then extrapolate a 1000-epoch run (250 train + 50 val iterations
per epoch). Usage (GPU): python benchmark_training_speed.py <dataset name or id> <trainer> [<trainer> ...]
"""
import sys
import time

import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json

import nnunetv2
from nnunetv2.paths import nnUNet_preprocessed
from nnunetv2.utilities.dataset_name_id_conversion import maybe_convert_to_dataset_name
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class


def main():
    dataset = maybe_convert_to_dataset_name(sys.argv[1])
    plans = load_json(join(nnUNet_preprocessed, dataset, 'nnResUNetPlans.json'))
    dataset_json = load_json(join(nnUNet_preprocessed, dataset, 'dataset.json'))
    print('GPU:', torch.cuda.get_device_name(0))
    for name in sys.argv[2:]:
        cls = recursive_find_python_class(join(nnunetv2.__path__[0], 'training', 'nnUNetTrainer'), name,
                                          'nnunetv2.training.nnUNetTrainer')
        t = cls(plans, '3d_fullres', 0, dataset_json, device=torch.device('cuda'))
        t.initialize()
        bs, ps = t.batch_size, t.configuration_manager.patch_size
        batch = {'data': torch.randn(bs, 3, *ps), 'target': torch.randn(bs, 1, *ps),
                 'mask': torch.randint(0, 4, (bs, 1, *ps), dtype=torch.int16)}
        t.network.train()
        for _ in range(5):
            t.train_step(batch)
        torch.cuda.synchronize(); t0 = time.time(); n = 30
        for _ in range(n):
            t.train_step(batch)
        torch.cuda.synchronize(); step = (time.time() - t0) / n

        dl_tr, _ = t.get_plain_dataloaders(ps, 3)
        tf = t.get_validation_transforms(None, False, None, None, None)
        for _ in range(3):
            tf(**dl_tr.generate_train_batch())
        t0 = time.time(); m = 20
        for _ in range(m):
            tf(**dl_tr.generate_train_batch())
        load = (time.time() - t0) / m
        epoch = 250 * step + 50 * step * 0.35          # validation step: forward only (~1/3 of a training step)
        print(f'{name}: GPU {step:.3f} s/step | one loader worker {load:.3f} s/batch '
              f'(nnUNet_n_proc_DA workers in parallel) | GPU-bound epoch ~{epoch:.0f} s -> 1000 epochs ~{epoch * 1000 / 3600:.1f} h'
              f' | peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)
        del t; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


if __name__ == '__main__':
    main()
