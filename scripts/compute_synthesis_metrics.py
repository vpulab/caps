"""Image-quality metrics of synthesized volumes against the real ones (per case + summary).

Intensity metrics (NMSE, PSNR, MSE, RMSE, MAE) follow the protocol used for the CAPS paper tables: prediction and
target are each normalised to [0, 1] with their own 1st/99th percentiles over the whole volume, then compared
voxel-wise (PSNR with data range 1).
SSIM (optional, --ssim) follows online_validation/calculate_ssim_validation.py: each volume is normalised with its own
0.5/99.5 percentiles (lower bound clipped at 0) and passed to torchmetrics as a (1, X, Y, Z) tensor.

Usage:
  python compute_synthesis_metrics.py --pred_dir <folder with <case>.nii.gz> \
      --real_template "/path/{case}/{case}-t1c.nii.gz" --out_csv metrics_t1c.csv [--ssim] [--device cuda]
"""
import argparse
import os
from glob import glob

import nibabel as nib
import numpy as np
import pandas as pd
import torch


def self_normalise(x, p_min, p_max, clip_negative_lower=False):
    lo, hi = np.percentile(x, [p_min, p_max])
    if clip_negative_lower:
        lo = max(lo, 0.0)
    if hi - lo < 1e-6:
        return x
    return (np.clip(x, lo, hi) - lo) / (hi - lo + (1e-12 if clip_negative_lower else 0.0))


def intensity_metrics(pred, target):
    p = self_normalise(pred, 1, 99).astype(np.float64)
    t = self_normalise(target, 1, 99).astype(np.float64)
    mse = np.mean((p - t) ** 2)
    out = {'nmse': np.sum((p - t) ** 2) / np.sum(t ** 2) if np.sum(t ** 2) > 0 else np.nan,
           'psnr': 10 * np.log10(1.0 / mse) if mse > 0 else np.inf,
           'mse': mse, 'rmse': np.sqrt(mse), 'mae': np.mean(np.abs(p - t))}
    return {k: float(v) for k, v in out.items()}


def ssim_metric(pred, target, device):
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    p = torch.tensor(self_normalise(pred, 0.5, 99.5, True), dtype=torch.float32)[None].to(device)
    t = torch.tensor(self_normalise(target, 0.5, 99.5, True), dtype=torch.float32)[None].to(device)
    ssim = StructuralSimilarityIndexMeasure(return_full_image=True).to(device)
    _, full = ssim(preds=p, target=t)
    return float(full.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--real_template', required=True, help='path of the real volume with a {case} placeholder')
    ap.add_argument('--out_csv', required=True, help='per-case metrics; a *_summary.csv is written next to it')
    ap.add_argument('--ssim', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()

    rows = []
    for f in sorted(glob(os.path.join(a.pred_dir, '*.nii.gz'))):
        case = os.path.basename(f)[:-len('.nii.gz')]
        real = a.real_template.format(case=case)
        if not os.path.isfile(real):
            print(f'skip {case}: no real volume at {real}')
            continue
        pred = nib.load(f).get_fdata(dtype=np.float32)
        target = nib.load(real).get_fdata(dtype=np.float32)
        if pred.shape != target.shape:
            raise RuntimeError(f'{case}: shape {pred.shape} != {target.shape}')
        r = {'case': case, **intensity_metrics(pred, target)}
        if a.ssim:
            r['ssim'] = ssim_metric(pred, target, a.device)
        rows.append(r)
        print(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else str(v) for k, v in r.items()), flush=True)
    if not rows:
        raise SystemExit('no cases evaluated')
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summary = df.drop(columns='case').agg(['mean', 'std']).T
    summary['n'] = len(df)
    summary.to_csv(a.out_csv.replace('.csv', '_summary.csv'))
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
