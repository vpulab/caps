"""Dice of predicted BraTS masks against ground truth, per region (WT, TC, ET).
Usage: python region_dice.py <pred_dir> "<gt template with {case}>" """
import os
import sys
from glob import glob

import nibabel as nib
import numpy as np

REGIONS = {'WT': (1, 2, 3), 'TC': (1, 3), 'ET': (3,)}
pred_dir, gt_template = sys.argv[1], sys.argv[2]
scores = {r: [] for r in REGIONS}
for f in sorted(glob(os.path.join(pred_dir, '*.nii.gz'))):
    case = os.path.basename(f)[:-len('.nii.gz')]
    p = np.asarray(nib.load(f).dataobj)
    g = np.asarray(nib.load(gt_template.format(case=case)).dataobj)
    line = []
    for r, labels in REGIONS.items():
        a, b = np.isin(p, labels), np.isin(g, labels)
        d = 1.0 if a.sum() + b.sum() == 0 else 2 * (a & b).sum() / (a.sum() + b.sum())
        scores[r].append(d)
        line.append(f'{r} {d:.4f}')
    print(case, ' '.join(line))
print('mean', ' '.join(f'{r} {np.mean(v):.4f}' for r, v in scores.items()))
