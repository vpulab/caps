"""Build a 3-to-1 synthesis dataset for nnUNet_translation, ready to train with MRCT_mae or the CAPS trainers.

Layout produced (the "dataset pair" convention of nnUNet_translation):
  nnUNet_raw/Dataset{ID}_{NAME}            3 input channels (alphabetical order of the available modalities) and a
                                           dummy all-ones label (foreground sampling over the whole volume)
  nnUNet_raw/Dataset{ID+1}_{NAME}_target   the missing modality as a 1-channel image, so that it is normalised as
                                           an image (z-score) instead of being cast to an integer label
  nnUNet_preprocessed/Dataset{ID}_{NAME}/<data_identifier>/
      <case>.npy        inputs           <case>_seg.npy   preprocessed target (copied from Dataset{ID+1})
      <case>_mask.npy   tumor labels {0,1,2,3}, used only by the CAPS loss
  nnUNet_preprocessed/Dataset{ID}_{NAME}/{plans}.json, dataset.json, dataset_fingerprint.json, splits_final.json,
      gt_segmentations/ (target images, used by the end-of-training validation)

Images are symlinked from the BraTS folder (<case>/<case>-<mod>.nii.gz); nothing is copied. Plans are taken from a
trained model folder (e.g. the released Dataset501 generator) and are never re-planned.

Steps: raw -> preprocess -> finalize (run all by default, or select with --steps).
Example:
  python build_translation_dataset.py --target t1c --dataset_id 601 --name CAPS_T1C \
      --brats_dir $BRATS/brats_gli --template_dir <results>/Dataset501_.../nnUNetTrainerMRCT_..._T1C_...__nnResUNetPlans__3d_fullres \
      --splits splits_final_generator_1000train_251val.json -np 16
"""
import argparse
import json
import os
import shutil
import subprocess
from multiprocessing import Pool

import nibabel as nib
import numpy as np
from batchgenerators.utilities.file_and_folder_operations import join, load_json, maybe_mkdir_p, save_json, isfile

MODALITIES = ('t1c', 't1n', 't2f', 't2w')  # alphabetical order = channel order of the 3-to-1 generators


def input_modalities(target):
    return [m for m in MODALITIES if m != target]


def env(name):
    if name not in os.environ:
        raise RuntimeError(f'{name} is not set')
    return os.environ[name]


def list_cases(brats_dir, cases_file):
    if cases_file:
        with open(cases_file) as f:
            return [line.strip() for line in f if line.strip()]
    return sorted(d for d in os.listdir(brats_dir) if os.path.isdir(join(brats_dir, d)))


def symlink(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def step_raw(a, cases, in_name, tg_name):
    raw = env('nnUNet_raw')
    in_dir, tg_dir = join(raw, in_name), join(raw, tg_name)
    for d in (in_dir, tg_dir):
        maybe_mkdir_p(join(d, 'imagesTr'))
        maybe_mkdir_p(join(d, 'labelsTr'))
    ones = {}  # one all-ones label file per image grid, shared through symlinks
    for c in cases:
        ref = join(a.brats_dir, c, f'{c}-{a.target}.nii.gz')
        img = nib.load(ref)
        key = (img.shape, tuple(np.round(img.affine, 4).ravel()))
        if key not in ones:
            fn = join(in_dir, f'ones_{len(ones)}.nii.gz')
            nib.save(nib.Nifti1Image(np.ones(img.shape, dtype=np.uint8), img.affine), fn)
            ones[key] = fn
        for i, m in enumerate(input_modalities(a.target)):
            symlink(join(a.brats_dir, c, f'{c}-{m}.nii.gz'), join(in_dir, 'imagesTr', f'{c}_{i:04d}.nii.gz'))
        symlink(ref, join(tg_dir, 'imagesTr', f'{c}_0000.nii.gz'))
        symlink(ones[key], join(in_dir, 'labelsTr', f'{c}.nii.gz'))
        symlink(ones[key], join(tg_dir, 'labelsTr', f'{c}.nii.gz'))
    labels = {'background': 0, 'label_001': 1}
    save_json({'channel_names': {str(i): m.upper() for i, m in enumerate(input_modalities(a.target))},
               'labels': labels, 'numTraining': len(cases), 'file_ending': '.nii.gz'}, join(in_dir, 'dataset.json'))
    save_json({'channel_names': {'0': a.target.upper()}, 'labels': labels, 'numTraining': len(cases),
               'file_ending': '.nii.gz'}, join(tg_dir, 'dataset.json'))
    print(f'raw: {len(cases)} cases, {len(ones)} distinct image grid(s) -> {in_dir}, {tg_dir}')


def step_plans(a, in_name, tg_name):
    pre = env('nnUNet_preprocessed')
    raw = env('nnUNet_raw')
    plans = load_json(join(a.template_dir, 'plans.json'))
    plans_name = plans['plans_name']
    for name, n_ch in ((in_name, 3), (tg_name, 1)):
        p = json.loads(json.dumps(plans))
        p['dataset_name'] = name
        cfg = p['configurations']['3d_fullres']
        cfg['normalization_schemes'] = [cfg['normalization_schemes'][0]] * n_ch
        cfg['use_mask_for_norm'] = [cfg['use_mask_for_norm'][0]] * n_ch
        fg = p['foreground_intensity_properties_per_channel']
        p['foreground_intensity_properties_per_channel'] = {str(i): fg[str(min(i, len(fg) - 1))] for i in range(n_ch)}
        maybe_mkdir_p(join(pre, name))
        save_json(p, join(pre, name, f'{plans_name}.json'), sort_keys=False)
        shutil.copy(join(raw, name, 'dataset.json'), join(pre, name, 'dataset.json'))
    shutil.copy(join(a.template_dir, 'dataset_fingerprint.json'), join(pre, in_name, 'dataset_fingerprint.json'))
    return plans_name, plans['configurations']['3d_fullres']['data_identifier']


def step_preprocess(a, plans_name):
    for did in (a.dataset_id, a.dataset_id + 1):
        cmd = ['nnUNetv2_preprocess', '-d', str(did), '-plans_name', plans_name, '-c', '3d_fullres',
               '-np', str(a.num_processes)]
        print(' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def _mask_one(args):
    case, seg_file, out_dir, transpose_forward = args
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
    seg, _ = SimpleITKIO().read_seg(seg_file)
    seg = seg.transpose([0, *[i + 1 for i in transpose_forward]]).astype(np.int8)
    data_shape = np.load(join(out_dir, f'{case}.npy'), mmap_mode='r').shape
    if seg.shape[1:] != data_shape[1:]:
        raise RuntimeError(f'{case}: mask shape {seg.shape} does not match data shape {data_shape}')
    if not set(np.unique(seg)) <= {0, 1, 2, 3}:
        raise RuntimeError(f'{case}: unexpected labels {np.unique(seg)}')
    np.save(join(out_dir, f'{case}_mask.npy'), seg)


def step_finalize(a, cases, in_name, tg_name, plans_name, data_identifier):
    from nnunetv2.training.dataloading.utils import unpack_dataset
    pre = env('nnUNet_preprocessed')
    in_dir, tg_dir = join(pre, in_name, data_identifier), join(pre, tg_name, data_identifier)
    unpack_dataset(in_dir, True, False, a.num_processes)
    if os.path.isdir(tg_dir):
        unpack_dataset(tg_dir, True, False, a.num_processes)
    for c in cases:  # the preprocessed target replaces the dummy label as training target
        x = np.load(join(in_dir, f'{c}.npy'), mmap_mode='r').shape
        if os.path.isdir(tg_dir):
            src = join(tg_dir, f'{c}.npy')
        elif np.load(join(in_dir, f'{c}_seg.npy'), mmap_mode='r').dtype == np.float32:
            src = None  # target already copied by a previous run and the target dataset was removed
        else:
            raise RuntimeError(f'{c}: no preprocessed target available; rerun the preprocess step')
        y = np.load(src if src else join(in_dir, f'{c}_seg.npy'), mmap_mode='r').shape
        if x[1:] != y[1:] or y[0] != 1:
            raise RuntimeError(f'{c}: input {x} and target {y} shapes do not match')
        if src:
            shutil.copy(src, join(in_dir, f'{c}_seg.npy'))
    plans = load_json(join(pre, in_name, f'{plans_name}.json'))
    jobs = [(c, join(a.brats_dir, c, f'{c}-seg.nii.gz'), in_dir, plans['transpose_forward']) for c in cases]
    with Pool(a.num_processes) as p:
        p.map(_mask_one, jobs)
    gt = join(pre, in_name, 'gt_segmentations')
    maybe_mkdir_p(gt)
    for c in cases:
        symlink(join(a.brats_dir, c, f'{c}-{a.target}.nii.gz'), join(gt, f'{c}.nii.gz'))
    if a.splits:
        splits = load_json(a.splits)
        keep = set(cases)
        splits = [{k: [c for c in s[k] if c in keep] for k in ('train', 'val')} for s in splits]
        save_json(splits, join(pre, in_name, 'splits_final.json'))
        print(f'splits: fold 0 = {len(splits[0]["train"])} train / {len(splits[0]["val"])} val')
    if not a.keep_target_preprocessed and os.path.isdir(tg_dir):  # only needed for <case>_seg.npy (~25% of disk)
        shutil.rmtree(tg_dir)
    print(f'finalize: {len(cases)} cases with target and tumor mask in {in_dir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', required=True, choices=MODALITIES, help='missing modality to synthesize')
    ap.add_argument('--dataset_id', type=int, required=True, help='input dataset ID; the target uses ID+1')
    ap.add_argument('--name', required=True, help='dataset name, e.g. CAPS_T1C')
    ap.add_argument('--brats_dir', required=True, help='folder with <case>/<case>-{t1n,t1c,t2w,t2f,seg}.nii.gz')
    ap.add_argument('--template_dir', required=True,
                    help='trained model folder providing plans.json and dataset_fingerprint.json')
    ap.add_argument('--splits', default=None, help='splits_final.json to apply (restricted to the selected cases)')
    ap.add_argument('--cases', default=None, help='text file with one case ID per line (default: all cases)')
    ap.add_argument('--steps', nargs='+', default=['raw', 'preprocess', 'finalize'],
                    choices=['raw', 'preprocess', 'finalize'])
    ap.add_argument('--keep_target_preprocessed', action='store_true',
                    help='keep the preprocessed target dataset after its arrays were copied (deleted by default)')
    ap.add_argument('-np', '--num_processes', type=int, default=8)
    a = ap.parse_args()

    cases = list_cases(a.brats_dir, a.cases)
    in_name = f'Dataset{a.dataset_id:03d}_{a.name}'
    tg_name = f'Dataset{a.dataset_id + 1:03d}_{a.name}_target'
    if 'raw' in a.steps:
        step_raw(a, cases, in_name, tg_name)
    plans_name, data_identifier = step_plans(a, in_name, tg_name)
    if 'preprocess' in a.steps:
        step_preprocess(a, plans_name)
    if 'finalize' in a.steps:
        step_finalize(a, cases, in_name, tg_name, plans_name, data_identifier)


if __name__ == '__main__':
    main()
