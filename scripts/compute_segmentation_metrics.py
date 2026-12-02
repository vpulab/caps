"""Region-wise segmentation metrics of predicted BraTS masks against ground truth (for cohorts with local labels,
e.g. BraTS-MEN / PED / SSA, or the internal validation split).

Regions (BraTS 2023 label convention, also used by MEN/PED/SSA 2023): ET = 3, TC = {1, 3}, WT = {1, 2, 3}.
Per case and region: Dice and HD95 (mm, voxel spacing from the header). Empty-mask convention of the BraTS
evaluation: both empty -> Dice 1, HD95 0; exactly one empty -> Dice 0, HD95 373.13 (the image diagonal).
"Missed" counts cases whose ground-truth region is non-empty and whose prediction is empty.
Prediction and ground truth must have the same shape and affine (checked).

Usage (caps-seg environment, needs medpy):
  python compute_segmentation_metrics.py --pred_dir <masks> --gt_template "/data/{case}/{case}-seg.nii.gz" \
      --out_csv metrics.csv [--cases ids.txt] [--num_processes 8]
Writes <out_csv> (one row per case) and <out_csv stem>_summary.csv (mean, SD, median per metric + missed counts).
"""
import argparse
import os
from glob import glob
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from medpy.metric.binary import dc, hd95

REGIONS = {'ET': (3,), 'TC': (1, 3), 'WT': (1, 2, 3)}
HD95_EMPTY = 373.13


def case_metrics(args):
    case, pred_path, gt_path = args
    p_img, g_img = nib.load(pred_path), nib.load(gt_path)
    if p_img.shape != g_img.shape or not np.allclose(p_img.affine, g_img.affine, atol=1e-3):
        raise ValueError(f'{case}: prediction {p_img.shape} and ground truth {g_img.shape} differ in shape/affine')
    p = np.rint(np.asarray(p_img.dataobj)).astype(np.int16)
    g = np.rint(np.asarray(g_img.dataobj)).astype(np.int16)
    for name, arr in (('prediction', p), ('ground truth', g)):
        extra = set(np.unique(arr).tolist()) - {0, 1, 2, 3}
        if extra:
            raise ValueError(f'{case}: unexpected labels {sorted(extra)} in the {name}')
    spacing = g_img.header.get_zooms()[:3]
    row = {'case': case}
    for r, labels in REGIONS.items():
        pb, gb = np.isin(p, labels), np.isin(g, labels)
        if not pb.any() and not gb.any():
            d, h = 1.0, 0.0
        elif not pb.any() or not gb.any():
            d, h = 0.0, HD95_EMPTY
        else:
            d, h = dc(pb, gb), hd95(pb, gb, voxelspacing=spacing)
        row[f'dice_{r}'], row[f'hd95_{r}'] = d, h
        row[f'gt_voxels_{r}'], row[f'pred_voxels_{r}'] = int(gb.sum()), int(pb.sum())
        row[f'missed_{r}'] = int(gb.any() and not pb.any())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--gt_template', required=True, help='ground-truth path with a {case} placeholder')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--cases', default=None, help='text file with case IDs (default: every <case>.nii.gz in pred_dir)')
    ap.add_argument('--num_processes', type=int, default=8)
    a = ap.parse_args()

    if a.cases:
        cases = sorted(l.strip() for l in open(a.cases) if l.strip())
    else:
        cases = sorted(os.path.basename(f)[:-len('.nii.gz')] for f in glob(os.path.join(a.pred_dir, '*.nii.gz')))
    if not cases:
        raise SystemExit(f'no cases found in {a.pred_dir}')
    jobs = []
    for c in cases:
        pred, gt = os.path.join(a.pred_dir, f'{c}.nii.gz'), a.gt_template.format(case=c)
        for f in (pred, gt):
            if not os.path.isfile(f):
                raise SystemExit(f'missing file {f}')
        jobs.append((c, pred, gt))
    with Pool(a.num_processes) as pool:
        rows = pool.map(case_metrics, jobs)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summary = []
    for r in REGIONS:
        for m in ('dice', 'hd95'):
            v = df[f'{m}_{r}']
            summary.append({'metric': f'{m}_{r}', 'mean': v.mean(), 'sd': v.std(ddof=1), 'median': v.median(),
                            'n': len(v), 'missed': int(df[f'missed_{r}'].sum())})
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.splitext(a.out_csv)[0] + '_summary.csv', index=False)
    print(f'{len(df)} cases -> {a.out_csv}')
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))


if __name__ == '__main__':
    main()
