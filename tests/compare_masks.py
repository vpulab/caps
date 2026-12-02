"""Compare two folders of label masks case by case (identical voxels and per-label Dice).
Usage: python compare_masks.py <dir_a> <dir_b>"""
import os
import sys
from glob import glob

import nibabel as nib
import numpy as np

a_dir, b_dir = sys.argv[1], sys.argv[2]
for f in sorted(glob(os.path.join(a_dir, '*.nii.gz'))):
    name = os.path.basename(f)
    a = np.asarray(nib.load(f).dataobj)
    b = np.asarray(nib.load(os.path.join(b_dir, name)).dataobj)
    dice = []
    for lab in (1, 2, 3):
        x, y = a == lab, b == lab
        dice.append(1.0 if x.sum() + y.sum() == 0 else 2 * (x & y).sum() / (x.sum() + y.sum()))
    print(f'{name}: identical {100 * (a == b).mean():.4f}% | Dice L1 {dice[0]:.4f} L2 {dice[1]:.4f} L3 {dice[2]:.4f}')
