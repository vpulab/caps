"""Image-quality metrics of synthesized volumes against the real ones (per case + summary).

Intensity metrics (NMSE, PSNR, MSE, RMSE, MAE) follow the protocol used for the CAPS paper tables: prediction and
target are each normalised to [0, 1] with their own 1st/99th percentiles over the whole volume, then compared
voxel-wise (PSNR with data range 1).
SSIM (optional, --ssim) follows online_validation/calculate_ssim_validation.py: each volume is normalised with its own
0.5/99.5 percentiles (lower bound clipped at 0) and passed to torchmetrics as a (1, X, Y, Z) tensor.
Region-wise metrics (optional, --seg_template, a tumour mask per case, e.g. the ground truth): the same normalised
volumes, with MAE, PSNR (from the region MSE) and SSIM (mean of the SSIM map) restricted to the tumour (mask > 0)
and the healthy brain (real volume > 0, outside the tumour), and MAE / SSIM in the background (real volume = 0; no
PSNR there: both volumes are often exactly 0, which gives an infinite PSNR); NaN for an empty region (the summary
reports the number of valid values per metric).

Usage:
  python compute_synthesis_metrics.py --pred_dir <folder with <case>.nii.gz> \
      --real_template "/path/{case}/{case}-t1c.nii.gz" --out_csv metrics_t1c.csv [--ssim] [--device cuda] \
      [--cases ids.txt] [--seg_template "/path/{case}/{case}-seg.nii.gz"]
Every case must have its real volume, with the same shape and affine (orientation) as the synthetic one, and the
synthetic volume must be finite; otherwise the script stops (no case is skipped silently). With --cases, the folder
must contain exactly those cases.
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


def intensity_metrics(pred, target, regions=None):
    p = self_normalise(pred, 1, 99).astype(np.float64)
    t = self_normalise(target, 1, 99).astype(np.float64)
    mse = np.mean((p - t) ** 2)
    out = {'nmse': np.sum((p - t) ** 2) / np.sum(t ** 2) if np.sum(t ** 2) > 0 else np.nan,
           'psnr': 10 * np.log10(1.0 / mse) if mse > 0 else np.inf,
           'mse': mse, 'rmse': np.sqrt(mse), 'mae': np.mean(np.abs(p - t))}
    for name, m in (regions or {}).items():
        out[f'voxels_{name}'] = int(m.sum())
        out[f'mae_{name}'] = np.mean(np.abs(p[m] - t[m])) if m.any() else np.nan
        if name != 'background':
            mse_r = np.mean((p[m] - t[m]) ** 2) if m.any() else np.nan
            out[f'psnr_{name}'] = 10 * np.log10(1.0 / mse_r) if mse_r > 0 else (np.inf if mse_r == 0 else np.nan)
    return {k: (v if isinstance(v, int) else float(v)) for k, v in out.items()}


def ssim_metric(pred, target, device, regions=None):
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    p = torch.tensor(self_normalise(pred, 0.5, 99.5, True), dtype=torch.float32)[None].to(device)
    t = torch.tensor(self_normalise(target, 0.5, 99.5, True), dtype=torch.float32)[None].to(device)
    ssim = StructuralSimilarityIndexMeasure(return_full_image=True).to(device)
    _, full = ssim(preds=p, target=t)
    out = {'ssim': float(full.mean())}
    if regions:
        full = full[0].cpu().numpy()
        assert full.shape == pred.shape, (full.shape, pred.shape)
        for name, m in regions.items():
            out[f'ssim_{name}'] = float(full[m].mean()) if m.any() else np.nan
    return out


def region_masks(seg_path, target, t_img):
    s_img = nib.load(seg_path)
    if s_img.shape != t_img.shape or not np.allclose(s_img.affine, t_img.affine, atol=1e-3):
        raise SystemExit(f'{seg_path}: mask and real volume differ in shape/affine')
    tumour = np.rint(np.asarray(s_img.dataobj)) > 0
    brain = target > 0
    return {'tumor': tumour, 'healthy': brain & ~tumour, 'background': ~brain & ~tumour}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--real_template', required=True, help='path of the real volume with a {case} placeholder')
    ap.add_argument('--out_csv', required=True, help='per-case metrics; a *_summary.csv is written next to it')
    ap.add_argument('--ssim', action='store_true')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--cases', default=None, help='text file with the expected case IDs (exactly these must exist)')
    ap.add_argument('--seg_template', default=None, help='tumour mask path with {case}: adds region-wise metrics')
    a = ap.parse_args()

    found = sorted(os.path.basename(f)[:-len('.nii.gz')] for f in glob(os.path.join(a.pred_dir, '*.nii.gz')))
    if a.cases:
        expected = sorted(l.strip() for l in open(a.cases) if l.strip())
        if found != expected:
            raise SystemExit(f'{a.pred_dir}: {len(set(expected) - set(found))} expected cases missing, '
                             f'{len(set(found) - set(expected))} unexpected')
    rows = []
    for case in found:
        f = os.path.join(a.pred_dir, f'{case}.nii.gz')
        real = a.real_template.format(case=case)
        if not os.path.isfile(real):
            raise SystemExit(f'{case}: no real volume at {real}')
        p_img, t_img = nib.load(f), nib.load(real)
        if p_img.shape != t_img.shape or not np.allclose(p_img.affine, t_img.affine, atol=1e-3):
            raise SystemExit(f'{case}: synthetic {p_img.shape} and real {t_img.shape} differ in shape/affine '
                             f'(orientation {nib.aff2axcodes(p_img.affine)} vs {nib.aff2axcodes(t_img.affine)})')
        if np.issubdtype(p_img.get_data_dtype(), np.integer):   # e.g. a regression output truncated to uint8
            raise SystemExit(f'{case}: synthetic volume stored as {p_img.get_data_dtype()} (expected floating point)')
        pred = p_img.get_fdata(dtype=np.float32)
        target = t_img.get_fdata(dtype=np.float32)
        if not np.isfinite(pred).all():
            raise SystemExit(f'{case}: non-finite values in the synthetic volume')
        regions = None
        if a.seg_template:
            seg = a.seg_template.format(case=case)
            if not os.path.isfile(seg):
                raise SystemExit(f'{case}: no mask at {seg}')
            regions = region_masks(seg, target, t_img)
        r = {'case': case, **intensity_metrics(pred, target, regions)}
        if a.ssim:
            r.update(ssim_metric(pred, target, a.device, regions))
        rows.append(r)
        print(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()
                       if not k.startswith('voxels_')), flush=True)
    if not rows:
        raise SystemExit('no cases evaluated')
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    df.to_csv(a.out_csv, index=False)
    summary = df.drop(columns='case').agg(['mean', 'std', 'median']).T
    summary['n'] = len(df)
    summary['n_valid'] = df.drop(columns='case').notna().sum()   # < n only for empty regions (NaN)
    summary.to_csv(a.out_csv.replace('.csv', '_summary.csv'))
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
