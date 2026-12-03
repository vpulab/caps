"""Coherence of a synthesis dataset built by scripts/build_translation_dataset.py with a released generator trained on
the same target (run on a GPU node after the build, before any training; slurm/build_dataset.sbatch, CHECK_MODEL).

On the first N fold-0 validation cases:
 1. inputs: <case>.npy equals the preprocessing that nnU-Net applies at inference with the released model's plans to
    the raw input files (the inference path that reproduces the paper's outputs);
 2. target: <case>_seg.npy equals the 1-channel preprocessing of the real target file (same as the target dataset
    of the original notebook / run_12_preproc.py + copy_files.py; checks the pairing of the copy);
 3. the released generator, run on <case>.npy, predicts <case>_seg.npy exactly as well as in its own original
    validation: Pearson r in the brain equal (|diff| < R_TOL) to the r of its kept validation output
    (fold_0/validation/<case>.nii.gz) against the real target in image space (a fixed threshold is wrong: real cases
    range from r 0.44 to 0.91 with the original model); shuffled control reported;
 4. tumour mask: <case>_mask.npy equals the preprocessing of the BraTS segmentation (same transpose / crop), labels
    in {0,1,2,3}, inside the brain; for a T1c target the ET-vs-healthy z-score contrast is only reported;
 5. split: the fold-0 validation cases equal the cases the released generator was validated on (fold_0/validation).
Usage: python check_synthesis_dataset.py <preprocessed dataset folder> <raw dataset folder> <released model folder>
       <target sequence> <brats dir> [n_cases]
"""
import json
import os
import sys

import numpy as np
import torch

R_TOL = 0.02


def main():
    pre, raw, model, target, brats = sys.argv[1:6]
    n = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    import nibabel as nib
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    errors = []
    plans = load_json(os.path.join(pre, 'nnResUNetPlans.json'))
    pm = PlansManager(plans)
    cm = pm.get_configuration('3d_fullres')
    dj = load_json(os.path.join(pre, 'dataset.json'))
    data_dir = os.path.join(pre, cm.data_identifier)
    n_ch = len(dj['channel_names'])
    splits = load_json(os.path.join(pre, 'splits_final.json'))
    val = sorted(splits[0]['val'])

    # 5. split
    vdir = os.path.join(model, 'fold_0', 'validation')
    released_val = sorted(f[:-7] for f in os.listdir(vdir) if f.endswith('.nii.gz'))
    same = val == released_val
    print(f'5. split: {len(val)} val cases here, {len(released_val)} validated by the released model, '
          f'identical: {same}')
    if not same:
        errors.append(f'fold-0 val cases differ from the released model ({len(set(val) ^ set(released_val))} differ)')

    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, device=torch.device('cuda'),
                           allow_tqdm=False)
    pred.initialize_from_trained_model_folder(model, use_folds=(0,), checkpoint_name='checkpoint_final.pth')
    pp = cm.preprocessor_class(verbose=False)
    dj_target = dict(dj, channel_names={'0': target.upper()})

    cases = val[:n]
    preds, targets, brains = {}, {}, {}
    for c in cases:
        x = np.load(os.path.join(data_dir, f'{c}.npy'))
        y = np.load(os.path.join(data_dir, f'{c}_seg.npy'))
        m = np.load(os.path.join(data_dir, f'{c}_mask.npy'))
        # 1. inputs
        files = [os.path.join(raw, 'imagesTr', f'{c}_{i:04d}.nii.gz') for i in range(n_ch)]
        x_ref, _, _ = pp.run_case(files, None, pm, cm, dj)
        d1 = float(np.abs(x_ref - x).max()) if x_ref.shape == x.shape else np.inf
        # 2. target
        y_ref, _, _ = pp.run_case([os.path.join(brats, c, f'{c}-{target}.nii.gz')], None, pm, cm, dj_target)
        d2 = float(np.abs(y_ref - y).max()) if y_ref.shape == y.shape else np.inf
        # 3. released generator on the training inputs
        p = pred.predict_logits_from_preprocessed_data(torch.from_numpy(x).float()).numpy()
        brain = np.any(x != x.min(axis=(1, 2, 3), keepdims=True), axis=0)
        r = float(np.corrcoef(p[0][brain], y[0][brain])[0, 1])
        kept = nib.load(os.path.join(vdir, f'{c}.nii.gz')).get_fdata(dtype=np.float32)
        real = nib.load(os.path.join(brats, c, f'{c}-{target}.nii.gz')).get_fdata(dtype=np.float32)
        ref_brain = nib.load(files[0]).get_fdata(dtype=np.float32) > 0
        r_kept = float(np.corrcoef(kept[ref_brain], real[ref_brain])[0, 1])
        l1 = float(np.abs(p[0][brain] - y[0][brain]).mean())
        preds[c], targets[c], brains[c] = p[0], y[0], brain
        # 4. mask
        labels = set(np.unique(m).tolist())
        _, m_ref, _ = pp.run_case(files, os.path.join(brats, c, f'{c}-seg.nii.gz'), pm, cm, dj)
        m_ref = np.where(m_ref < 0, 0, m_ref)  # nnU-Net marks the outside of the nonzero region with -1
        mask_same = m_ref.shape == m.shape and np.array_equal(m_ref.astype(np.int16), m.astype(np.int16))
        inside = float(brain[m[0] > 0].mean()) if (m > 0).any() else 1.0
        contrast = None
        if target == 't1c' and (m[0] == 3).sum() > 50:
            healthy = brain & (m[0] == 0)
            contrast = float(np.median(y[0][m[0] == 3]) - np.median(y[0][healthy]))
        ok1, ok2, ok3 = d1 < 1e-3, d2 < 1e-3, abs(r - r_kept) < R_TOL
        ok4 = mask_same and labels <= {0, 1, 2, 3} and inside >= 0.99
        print(f'   {c}: inputs max|diff| {d1:.1e} {"OK" if ok1 else "FAIL"} | target max|diff| {d2:.1e} '
              f'{"OK" if ok2 else "FAIL"} | released model r {r:.3f} (own validation {r_kept:.3f}), L1 {l1:.3f} '
              f'{"OK" if ok3 else "FAIL"} | mask = preprocessed seg {mask_same}, labels {sorted(labels)}, in brain '
              f'{inside:.3f}, ET-healthy z {contrast if contrast is None else round(contrast, 2)} '
              f'{"OK" if ok4 else "FAIL"}')
        for ok, what in ((ok1, 'inputs differ from the inference preprocessing'),
                         (ok2, 'target differs from the preprocessed real target'),
                         (ok3, f'released generator r {r:.3f} here vs {r_kept:.3f} in its own validation'), (ok4, 'tumour mask check failed')):
            if not ok:
                errors.append(f'{c}: {what}')
    # 3b. shuffled control: prediction of case i vs target of case i+1 (same shape only)
    rs = []
    for a, b in zip(cases, cases[1:] + cases[:1]):
        if preds[a].shape == targets[b].shape:
            mk = brains[a] & brains[b]
            rs.append(float(np.corrcoef(preds[a][mk], targets[b][mk])[0, 1]))
    if rs:
        print(f'3b. shuffled control (prediction vs target of another case): mean r {np.mean(rs):.3f} '
              f'({len(rs)} pairs with equal shape)')
    if errors:
        print('SYNTH_DATASET_CHECK_FAILED\n' + '\n'.join(errors))
        sys.exit(1)
    print('SYNTH_DATASET_CHECK_OK')


if __name__ == '__main__':
    main()
