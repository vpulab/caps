"""Check predicted BraTS masks before submission: exactly the expected cases (<case>.nii.gz, nothing else), integer
labels within {0, 1, 2, 3}, same shape and affine as the corresponding original image, and not (almost) all empty.
Usage: python check_segmentations.py <mask folder> <cases.txt> "<reference image template with {case}>" \
           [--max_empty_fraction 0.1]
(more than max_empty_fraction of empty masks is treated as a failed segmentation; cohorts with many small lesions,
e.g. BraTS-MEN, need a higher value). Exit code 1 on any problem.
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('cases_file')
    ap.add_argument('ref_template')
    ap.add_argument('--max_empty_fraction', type=float, default=None,
                    help='optional limit (preflight tests only); by default the number of empty masks is only reported')
    a = ap.parse_args()
    folder, cases_file, ref_template = a.folder, a.cases_file, a.ref_template
    cases = sorted(l.strip() for l in open(cases_file) if l.strip())
    files = sorted(os.listdir(folder))
    errors = []
    expected = [f'{c}.nii.gz' for c in cases]
    if files != expected:
        extra, missing = sorted(set(files) - set(expected)), sorted(set(expected) - set(files))
        errors.append(f'folder content differs from the case list: {len(missing)} missing {missing[:3]}, '
                      f'{len(extra)} unexpected {extra[:3]}')
    empty, label_counts = 0, {1: 0, 2: 0, 3: 0}
    for c in cases:
        f = os.path.join(folder, f'{c}.nii.gz')
        if not os.path.isfile(f):
            continue
        img, ref = nib.load(f), nib.load(ref_template.format(case=c))
        m = np.asarray(img.dataobj)
        if not np.issubdtype(m.dtype, np.integer):
            errors.append(f'{c}: non-integer dtype {m.dtype}')
        labels = set(np.unique(m).tolist())
        if not labels <= {0, 1, 2, 3}:
            errors.append(f'{c}: labels {sorted(labels)}')
        if m.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-3):
            errors.append(f'{c}: shape {m.shape} / affine differ from the original image {ref.shape}')
        if labels <= {0}:
            empty += 1
        for lab in label_counts:
            label_counts[lab] += lab in labels
    n = len(cases)
    print(f'{n} cases | masks without tumor: {empty} | cases containing label 1/2/3: '
          f'{label_counts[1]}/{label_counts[2]}/{label_counts[3]}')
    if n and empty and a.max_empty_fraction is None:
        print(f'note: {empty}/{n} masks without tumor (reported, not an error)')
    if n and a.max_empty_fraction is not None and empty > a.max_empty_fraction * n:
        errors.append(f'{empty}/{n} masks are empty (limit {a.max_empty_fraction:.0%}): the segmentation probably failed')
    if not n:
        errors.append('empty case list')
    if errors:
        print('SEGMENTATION_CHECK_FAILED\n' + '\n'.join(errors[:20])); sys.exit(1)
    print('SEGMENTATION_CHECK_OK')


if __name__ == '__main__':
    main()
