"""Check that a dataset built by build_translation_dataset.py is complete and consistent before training on it.

Checks: every case has inputs (<case>.npz/.npy), target (<case>_seg.npy, continuous float32 with 1 channel and the
input's spatial shape) and tumor mask (<case>_mask.npy, labels in {0,1,2,3}, same shape); splits_final.json exists,
fold 0 train/val are disjoint and fully contained in the dataset; dataset_fingerprint.json and the plans exist.
With --quick only counts and 3 sampled cases are checked (seconds); otherwise every case is opened (headers only for
inputs/targets, full read for masks). Exit code 1 on any problem.

Usage: python check_translation_dataset.py <preprocessed dataset folder> [--plans nnResUNetPlans] [--expect N] [--quick]
"""
import argparse
import json
import os
import random
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--plans', default='nnResUNetPlans')
    ap.add_argument('--expect', type=int, default=None, help='expected number of cases')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    errors = []
    plans_file = os.path.join(a.folder, f'{a.plans}.json')
    for f in (plans_file, os.path.join(a.folder, 'dataset.json'), os.path.join(a.folder, 'dataset_fingerprint.json'),
              os.path.join(a.folder, 'splits_final.json')):
        if not os.path.isfile(f):
            errors.append(f'missing {f}')
    if errors:
        print('\n'.join(errors)); sys.exit(1)
    data_dir = os.path.join(a.folder, json.load(open(plans_file))['configurations']['3d_fullres']['data_identifier'])
    files = set(os.listdir(data_dir))
    cases = sorted(f[:-4] for f in files if f.endswith('.npz'))
    for suffix in ('.npy', '_seg.npy', '_mask.npy', '.pkl'):
        missing = [c for c in cases if c + suffix not in files]
        if missing:
            errors.append(f'{len(missing)} cases without {suffix} (e.g. {missing[0]})')
    if a.expect is not None and len(cases) != a.expect:
        errors.append(f'{len(cases)} cases, expected {a.expect}')
    split = json.load(open(os.path.join(a.folder, 'splits_final.json')))[0]
    tr, va = set(split['train']), set(split['val'])
    if tr & va:
        errors.append(f'{len(tr & va)} cases in both train and val')
    if not (tr | va) <= set(cases):
        errors.append(f'{len((tr | va) - set(cases))} split cases not in the dataset')

    sample = random.Random(0).sample(cases, min(3, len(cases))) if a.quick else cases
    for c in sample:
        if errors and len(errors) > 20:
            break
        try:
            x = np.load(os.path.join(data_dir, c + '.npy'), mmap_mode='r')
            y = np.load(os.path.join(data_dir, c + '_seg.npy'), mmap_mode='r')
            m = np.load(os.path.join(data_dir, c + '_mask.npy'))
        except Exception as e:  # corrupted or truncated file
            errors.append(f'{c}: cannot read ({e})'); continue
        if y.dtype != np.float32 or y.shape[0] != 1 or y.shape[1:] != x.shape[1:]:
            errors.append(f'{c}: target {y.dtype} {y.shape} vs input {x.shape} (target not copied?)')
        if m.shape != y.shape:
            errors.append(f'{c}: mask {m.shape} vs target {y.shape}')
        elif not set(np.unique(m).tolist()) <= {0, 1, 2, 3}:
            errors.append(f'{c}: mask labels {np.unique(m)}')
        if a.quick:  # continuous target: an integer-cast target would be (almost) all integers
            yy = np.asarray(y[0, ::4, ::4, ::4])
            if (yy != np.round(yy)).mean() < 0.5:
                errors.append(f'{c}: target looks integer-valued')
    print(f'{data_dir}: {len(cases)} cases, fold 0 = {len(tr)} train / {len(va)} val, '
          f'{"sampled" if a.quick else "all"} {len(sample)} cases checked')
    if errors:
        print('DATASET_CHECK_FAILED\n' + '\n'.join(errors[:20])); sys.exit(1)
    print('DATASET_CHECK_OK')


if __name__ == '__main__':
    main()
