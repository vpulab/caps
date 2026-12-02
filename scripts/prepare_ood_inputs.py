"""Prepare the images and labels of an external BraTS cohort (MEN / PED / SSA) in one common orientation (LPS, the
orientation of the BraTS-GLI training data) for synthesis, segmentation and evaluation.

Why: most BraTS-SSA 2023 cases are stored in RAS (their headers are correct: the arrays are flipped in x and y with
respect to the GLI training data), while GLI, MEN and PED are LPS. The synthesis fork reorients its inputs to LPS and
writes LPS outputs, the stock nnU-Net segmenter does not reorient, and the fusion of real + synthetic volumes works on
voxel arrays. Working on LPS copies keeps every step aligned and shows the networks the orientation they were
trained on. Dice and HD95 do not depend on the orientation (1 mm isotropic voxels).

For every case and file (t1n, t1c, t2w, t2f, seg): already LPS -> symlink to the original; otherwise -> reoriented
copy (same data type, voxel values only permuted/flipped, verified). Checks: the five files of a case share shape and
affine; the outputs are LPS for both nibabel and SimpleITK (the reader used by nnU-Net).
Writes <out_dir>/<case>/<case>-<file>.nii.gz, <out_dir>/cases.txt and <out_dir>/orientation.csv.

Usage: python prepare_ood_inputs.py --src_template "/data/{case}/{case}-{file}.nii.gz" --out_dir <dir> \
           (--cases ids.txt | --src_dir <folder with one sub-folder per case>) [--num_processes 8]
"""
import argparse
import os
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

FILES = ('t1n', 't1c', 't2w', 't2f', 'seg')
TARGET = ('L', 'P', 'S')


def sitk_orientation(path):
    return sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(sitk.ReadImage(path).GetDirection())


def prepare_case(args):
    case, src_template, out_dir = args
    imgs = {f: nib.load(src_template.format(case=case, file=f)) for f in FILES}
    ref = imgs['t1n']
    for f, img in imgs.items():
        if img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-3):
            raise ValueError(f'{case}: {f} differs in shape/affine from t1n')
    codes = nib.aff2axcodes(ref.affine)
    os.makedirs(os.path.join(out_dir, case), exist_ok=True)
    for f, img in imgs.items():
        src = os.path.abspath(src_template.format(case=case, file=f))
        dst = os.path.join(out_dir, case, f'{case}-{f}.nii.gz')
        if os.path.lexists(dst):
            os.remove(dst)
        if codes == TARGET:
            os.symlink(src, dst)
        else:
            t = ornt_transform(io_orientation(img.affine), axcodes2ornt(TARGET))
            new = img.as_reoriented(t)
            new.set_data_dtype(img.get_data_dtype())
            tmp = dst[:-len('.nii.gz')] + '.tmp.nii.gz'
            nib.save(new, tmp)
            os.replace(tmp, dst)
            back = nib.load(dst)
            expected = apply_orientation(np.asanyarray(img.dataobj), t)
            if not np.array_equal(np.asanyarray(back.dataobj), expected):
                raise ValueError(f'{case}: {f}: voxel values changed by the reorientation')
            if not np.allclose(back.affine, img.affine @ nib.orientations.inv_ornt_aff(t, img.shape), atol=1e-3):
                raise ValueError(f'{case}: {f}: unexpected affine after the reorientation')
        if nib.aff2axcodes(nib.load(dst).affine) != TARGET or sitk_orientation(dst) != 'LPS':
            raise ValueError(f'{case}: {f}: output is not LPS for nibabel and SimpleITK')
    return case, ''.join(codes), 'symlink' if codes == TARGET else 'reoriented'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src_template', required=True, help='original file path with {case} and {file} placeholders')
    ap.add_argument('--out_dir', required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--cases', help='text file with case IDs')
    g.add_argument('--src_dir', help='folder with one sub-folder per case (every case is used)')
    ap.add_argument('--num_processes', type=int, default=8)
    a = ap.parse_args()

    if a.cases:
        cases = sorted(l.strip() for l in open(a.cases) if l.strip())
    else:
        cases = sorted(d for d in os.listdir(a.src_dir) if os.path.isdir(os.path.join(a.src_dir, d)))
    if not cases or len(set(cases)) != len(cases):
        raise SystemExit('empty or duplicated case list')
    os.makedirs(a.out_dir, exist_ok=True)
    with Pool(a.num_processes) as pool:
        rows = pool.map(prepare_case, [(c, a.src_template, a.out_dir) for c in cases])
    with open(os.path.join(a.out_dir, 'orientation.csv'), 'w') as fh:
        fh.write('case,original_orientation,action\n' + ''.join(f'{c},{o},{x}\n' for c, o, x in rows))
    with open(os.path.join(a.out_dir, 'cases.txt'), 'w') as fh:
        fh.write('\n'.join(cases) + '\n')
    n_re = sum(x == 'reoriented' for _, _, x in rows)
    print(f'{len(cases)} cases -> {a.out_dir} ({len(cases) - n_re} already LPS, {n_re} reoriented to LPS)')


if __name__ == '__main__':
    main()
