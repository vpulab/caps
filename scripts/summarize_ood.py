"""Summary tables of the E6 external-cohort evaluation (outputs of slurm/evaluate_ood.sbatch).

Checks first that every expected result exists and that every method was evaluated on exactly the same cases of a
cohort (paired comparison), then writes to <root>/summary/:
  segmentation_per_case.csv  every case x cohort x scenario x method (Dice / HD95 / missed per region)
  segmentation_summary.csv   per cohort x scenario x method x region: n, Dice mean / SD / median, HD95 mean / median,
                             missed lesions, mean paired Dice change vs the 4-real reference (and Wilcoxon p), and
                             for CAPS the paired Wilcoxon p of CAPS vs L1 (two-sided, uncorrected: see C10)
  image_summary.csv          synthesis metrics (NMSE, PSNR, MAE, SSIM; region-wise PSNR / MAE / SSIM in tumour,
                             healthy brain, background) per cohort x sequence x method
Usage: python summarize_ood.py --root <ROOT> [--cohorts MEN PED SSA] [--cases_dir <dir with <cohort>.txt>] \
           [--inputs <INPUTS>]   (case lists: <cases_dir>/<cohort>.txt, else <inputs>/<cohort>/cases.txt)
           [--l1_t1c_source L1m --out_name summary_L1m]
--l1_t1c_source: result folder (under <root>) of the L1 baseline for the missing-T1c scenario; e.g. L1m = the matched
L1 T1c generator (evaluate_ood.sbatch task 9) instead of the paper's L1 (folder L1). The method keeps the label "L1"
in the tables; the source is written to <out_name>/l1_t1c_source.txt.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

SCENARIOS = ('t1c', 't1n', 't2f', 't2w')
METHODS = ('L1', 'CAPS')
REGIONS = ('ET', 'TC', 'WT')


def paired_p(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 2 or np.allclose(d, 0):
        return np.nan
    return float(wilcoxon(a, b).pvalue)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--cohorts', nargs='+', default=['MEN', 'PED', 'SSA'])
    ap.add_argument('--cases_dir', default=None)
    ap.add_argument('--inputs', default=None)
    ap.add_argument('--l1_t1c_source', default='L1', help='folder of the L1 results for the missing-T1c scenario')
    ap.add_argument('--out_name', default='summary', help='output folder under <root>')
    a = ap.parse_args()
    if a.l1_t1c_source != 'L1' and a.out_name == 'summary':
        ap.error('use a separate --out_name with --l1_t1c_source (the default summary uses the paper\'s L1)')

    seg_rows, img_rows, problems = [], [], []
    for c in a.cohorts:
        lst = os.path.join(a.cases_dir, f'{c}.txt') if a.cases_dir else os.path.join(a.inputs, c, 'cases.txt')
        cases = sorted(l.strip() for l in open(lst) if l.strip())
        runs = [('none', 'real4', os.path.join(a.root, 'real4', c))]
        runs += [(s, m, os.path.join(a.root, a.l1_t1c_source if (m, s) == ('L1', 't1c') else m, c, f'missing_{s}'))
                 for s in SCENARIOS for m in METHODS]
        for scen, meth, d in runs:
            f = os.path.join(d, 'metrics_seg.csv')
            if not os.path.isfile(f):
                problems.append(f'missing {f}')
                continue
            df = pd.read_csv(f)
            if sorted(df['case']) != cases:
                problems.append(f'{f}: cases differ from {lst} ({len(df)} rows, {len(cases)} expected)')
                continue
            seg_rows.append(df.assign(cohort=c, scenario=scen, method=meth))
            if meth != 'real4':
                fi = os.path.join(d, 'metrics_img.csv')
                if not os.path.isfile(fi):
                    problems.append(f'missing {fi}')
                    continue
                di = pd.read_csv(fi)
                if sorted(di['case']) != cases:
                    problems.append(f'{fi}: cases differ from {lst}')
                    continue
                img_rows.append(di.assign(cohort=c, sequence=scen, method=meth))
    if problems:
        raise SystemExit('OOD_SUMMARY_FAILED\n' + '\n'.join(problems))

    seg = pd.concat(seg_rows, ignore_index=True)
    out = os.path.join(a.root, a.out_name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'l1_t1c_source.txt'), 'w') as f:
        f.write(f'L1 results for the missing-T1c scenario read from: {os.path.join(a.root, a.l1_t1c_source)}\n')
    seg.to_csv(os.path.join(out, 'segmentation_per_case.csv'), index=False)

    rows = []
    for c in a.cohorts:
        ref = seg[(seg.cohort == c) & (seg.method == 'real4')].set_index('case').sort_index()
        groups = [('none', 'real4')] + [(s, m) for s in SCENARIOS for m in METHODS]
        for scen, meth in groups:
            g = seg[(seg.cohort == c) & (seg.scenario == scen) & (seg.method == meth)].set_index('case').sort_index()
            l1 = seg[(seg.cohort == c) & (seg.scenario == scen) & (seg.method == 'L1')].set_index('case').sort_index()
            for r in REGIONS:
                d, h = g[f'dice_{r}'], g[f'hd95_{r}']
                row = {'cohort': c, 'missing': scen, 'method': meth, 'region': r, 'n': len(g),
                       'dice_mean': d.mean(), 'dice_sd': d.std(ddof=1), 'dice_median': d.median(),
                       'hd95_mean': h.mean(), 'hd95_median': h.median(), 'missed': int(g[f'missed_{r}'].sum()),
                       'gt_nonempty': int((g[f'gt_voxels_{r}'] > 0).sum())}
                if meth != 'real4':
                    row['dice_change_vs_real4'] = (d - ref[f'dice_{r}']).mean()
                    row['p_vs_real4'] = paired_p(d, ref[f'dice_{r}'])
                if meth == 'CAPS':
                    row['dice_change_vs_L1'] = (d - l1[f'dice_{r}']).mean()
                    row['p_CAPS_vs_L1'] = paired_p(d, l1[f'dice_{r}'])
                rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(out, 'segmentation_summary.csv'), index=False)

    img = pd.concat(img_rows, ignore_index=True)
    metrics = [m for m in ('nmse', 'psnr', 'mae', 'ssim') if m in img.columns]
    metrics += [f'{m}_{r}' for r in ('tumor', 'healthy', 'background') for m in ('psnr', 'mae', 'ssim')
                if f'{m}_{r}' in img.columns]
    bad = [m for m in metrics if not np.isfinite(img[m].dropna()).all()]
    if bad:
        raise SystemExit(f'OOD_SUMMARY_FAILED: non-finite image metrics in {bad}')
    empty = {m: int(img[m].isna().sum()) for m in metrics if img[m].isna().any()}
    if empty:
        print(f'note: empty regions (NaN, excluded from the means): {empty}')
    isum = img.groupby(['cohort', 'sequence', 'method'])[metrics].agg(['mean', 'std', 'median'])
    isum.columns = [f'{m}_{s}' for m, s in isum.columns]
    isum = isum.reset_index()
    isum['n'] = img.groupby(['cohort', 'sequence', 'method']).size().values
    isum.to_csv(os.path.join(out, 'image_summary.csv'), index=False)

    pd.set_option('display.width', 200)
    show = summ.pivot_table(index=['cohort', 'missing', 'method'], columns='region', values='dice_mean', sort=False)
    print('Mean Dice (rows: cohort, missing sequence, method)\n' + show.round(3).to_string())
    shown = [f'{m}_mean' for m in ('psnr', 'ssim', 'psnr_tumor', 'ssim_tumor', 'psnr_healthy') if m in metrics]
    print('\nImage metrics (mean)\n' + isum[['cohort', 'sequence', 'method', 'n'] + shown].round(4).to_string(index=False))
    print(f'\nOOD_SUMMARY_OK -> {out}')


if __name__ == '__main__':
    main()
