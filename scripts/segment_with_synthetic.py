"""Segment cases in which one modality is replaced by its synthetic counterpart.

For every case the three real modalities and the synthetic one are z-scored inside a brain mask taken from a real
reference modality (missing t1c -> mask from t1n, t1n -> t1c, t2w -> t2f, t2f -> t2w), written in nnU-Net channel
order (_0000 t1n, _0001 t1c, _0002 t2w, _0003 t2f) and segmented with a trained nnU-Net segmentation model.
This reproduces online_validation/predict_arthur.py, the procedure used for the published Synapse submissions,
with the checkpoint made explicit (that script loaded checkpoint_best.pth).

Usage:
  python segment_with_synthetic.py --real_template "/data/{case}/{case}-{mod}.nii.gz" --synth_dir <synthetic> \
      --missing t1c --model_folder <segmenter results folder> --work_dir <tmp> --output_dir <masks> \
      [--checkpoint checkpoint_final.pth] [--cases ids.txt]
"""
import argparse
import os
from glob import glob

import nibabel as nib
import numpy as np
import torch

CHANNEL_ORDER = ('t1n', 't1c', 't2w', 't2f')
MASK_SOURCE = {'t1c': 't1n', 't1n': 't1c', 't2w': 't2f', 't2f': 't2w'}


def zscore_in_mask(x, mask):
    if mask.any():
        m, s = x[mask].mean(), x[mask].std()
        x = x.copy()
        x[mask] = (x[mask] - m) / (s if s > 0 else 1e-8)
    return x


def prepare_case(case, real_template, synth_dir, missing, work_dir):
    imgs = {m: nib.load(real_template.format(case=case, mod=m)) for m in CHANNEL_ORDER if m != missing}
    arrays = {m: img.get_fdata(dtype=np.float32) for m, img in imgs.items()}
    ref = imgs[MASK_SOURCE[missing]]
    synth = nib.load(os.path.join(synth_dir, f'{case}.nii.gz'))
    # the fusion works on voxel arrays: every volume must share the grid and orientation of the reference
    for name, img in list(imgs.items()) + [(f'synthetic {missing}', synth)]:
        if img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-3):
            raise ValueError(f'{case}: {name} differs in shape/affine from {MASK_SOURCE[missing]} '
                             f'({nib.aff2axcodes(img.affine)} vs {nib.aff2axcodes(ref.affine)})')
    arrays[missing] = synth.get_fdata(dtype=np.float32)
    if not np.isfinite(arrays[missing]).all():
        raise ValueError(f'{case}: non-finite values in the synthetic volume')
    mask = arrays[MASK_SOURCE[missing]] > 0
    for i, m in enumerate(CHANNEL_ORDER):
        nib.save(nib.Nifti1Image(zscore_in_mask(arrays[m], mask), ref.affine, ref.header),
                 os.path.join(work_dir, f'{case}_{i:04d}.nii.gz'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--real_template', required=True, help='real volume path with {case} and {mod} placeholders')
    ap.add_argument('--synth_dir', required=True, help='folder with <case>.nii.gz synthetic volumes')
    ap.add_argument('--missing', required=True, choices=CHANNEL_ORDER)
    ap.add_argument('--model_folder', required=True)
    ap.add_argument('--checkpoint', default='checkpoint_final.pth')
    ap.add_argument('--work_dir', required=True, help='temporary folder for the normalised 4-channel inputs')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--cases', default=None, help='text file with case IDs (default: every synthetic volume)')
    ap.add_argument('--num_processes', type=int, default=2)
    a = ap.parse_args()

    if a.cases:
        cases = [l.strip() for l in open(a.cases) if l.strip()]
    else:
        cases = sorted(os.path.basename(f)[:-len('.nii.gz')] for f in glob(os.path.join(a.synth_dir, '*.nii.gz')))
    os.makedirs(a.work_dir, exist_ok=True)
    os.makedirs(a.output_dir, exist_ok=True)
    for c in cases:
        prepare_case(c, a.real_template, a.synth_dir, a.missing, a.work_dir)
    print(f'prepared {len(cases)} cases in {a.work_dir}', flush=True)

    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    predictor = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                perform_everything_on_device=True,
                                device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
                                verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(a.model_folder, use_folds=(0,), checkpoint_name=a.checkpoint)
    predictor.predict_from_files(a.work_dir, a.output_dir, save_probabilities=False, overwrite=True,
                                 num_processes_preprocessing=a.num_processes,
                                 num_processes_segmentation_export=a.num_processes)
    print(f'segmentations written to {a.output_dir}')


if __name__ == '__main__':
    main()
