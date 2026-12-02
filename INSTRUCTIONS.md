# CAPS Setup and Usage Instructions

This document describes how to set up the environments, prepare the data, download the pretrained models, and run
training, inference and downstream evaluation with CAPS.

CAPS is built on [nnUNet_translation](https://github.com/alonguefosse/nnUNet_translation) (Longuefosse et al.) and
[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) (Isensee et al.). Please cite both together with CAPS.

## 1. Environment Setup

Two environments are needed, because both nnU-Net code bases install a package named `nnunetv2`:

| Environment | Python | PyTorch | nnU-Net | Used for |
|---|---|---|---|---|
| `caps-synth` | 3.10 | 2.7.1 + CUDA 11.8 | this fork of nnUNet_translation (editable) | synthesis (generators, CAPS loss) |
| `caps-seg` | 3.12 | 2.10.0 + CUDA 12.8 | nnunetv2 2.6.4 + `segmentation/custom_trainers` | segmentation |

```bash
bash environments/create_envs.sh all          # creates caps-synth and caps-seg (pinned versions)
cp env.example.sh env.sh                       # then edit the paths
source env.sh
```

`ENV_DIR=<folder> bash environments/create_envs.sh all` creates the environments under `<folder>` instead of the
default conda location. The synthesis environment installs two forks from GitHub; on clusters whose compute nodes have
no direct internet access, build on a login node or set the cluster's HTTP proxy (`http_proxy`/`https_proxy`).
The code was tested on NVIDIA A40 and A100 GPUs.

## 2. Data Acquisition

1. Download the BraTS 2023 datasets from the [BraTS 2023 Challenge](https://www.synapse.org/Synapse:syn51156910/wiki/627000)
   (Adult Glioma for training; Meningioma, Pediatric and Sub-Saharan Africa for zero-shot evaluation).
2. Organise each cohort as `<case>/<case>-{t1n,t1c,t2w,t2f,seg}.nii.gz` and point `BRATS_GLI` in `env.sh` to the
   adult glioma training folder.

The split used throughout (fold 0: 1000 training / 251 validation cases of BraTS 2023 GLI) is in
`splits/splits_final_brats2023_gli_1000train_251val.json`. All released models were trained on the 1000 training
cases.

## 3. Repository Cloning and Installation

```bash
git clone https://github.com/vpulab/caps.git
cd caps
bash environments/create_envs.sh all
```

| Path | Content |
|---|---|
| `nnUNet_translation/` | synthesis code (fork of nnUNet_translation). CAPS loss: `nnunetv2/training/loss/caps.py`; trainers: `nnUNetTrainerMRCT_CAPS` and `nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_{T1N,T1C,T2W,T2F}_uncropped_zscore` |
| `segmentation/` | custom trainers for stock nnU-Net v2.6.4 (modality dropout, synthetic-modality augmentation) and their installer |
| `scripts/` | dataset building, tumour masks, segmentation of synthetic inputs, image-quality metrics |
| `environments/` | pinned requirements and `create_envs.sh` |
| `slurm/` | Slurm templates (chained training for clusters with a 24 h limit) |
| `splits/` | official training/validation split |
| `tests/` | unit tests of the loss and end-to-end tests |

## 4. Pre-trained Models

Download links (Google Drive; for large files Drive first shows a "can't scan for viruses" page, click *Download anyway*):

| File | Size |
|---|---|
| [`CAPS_auxiliary_segmenters.zip`](https://drive.google.com/uc?export=download&id=1_KnZQg5eMAWGdfYYf4w6a-s95JgH3w1_) | 494 MB |
| [`CAPS_generator_T1c.zip`](https://drive.google.com/uc?export=download&id=1kFhCehp_0o_WmddPWPfCXIJKtnliaAiu) | 490 MB |
| [`CAPS_generator_T1n.zip`](https://drive.google.com/uc?export=download&id=1b1QyJDMToGJARO0y0MAJcvwpVTA4VA06) | 490 MB |
| [`CAPS_generator_T2w.zip`](https://drive.google.com/uc?export=download&id=102-JFBV-dDNAtb_a7Z9ytXf69jtTzYxg) | 490 MB |
| [`CAPS_generator_T2f.zip`](https://drive.google.com/uc?export=download&id=1437rwXTx4KXKIBAz7P82dSaTOAJVoaKq) | 490 MB |
| [`L1_generator_T1c.zip`](https://drive.google.com/uc?export=download&id=1FSJy5CzcD8FiW0lkp1NpwFhBUEqikMqx) | 249 MB |
| [`L1_generator_T1n.zip`](https://drive.google.com/uc?export=download&id=1O1sy0PL2jIjiUtxAqU5m0q_3vwlAi-Gu) | 490 MB |
| [`L1_generator_T2w.zip`](https://drive.google.com/uc?export=download&id=1RxU25szlR4SOlMbgzTEQSkl2v93gqOMV) | 490 MB |
| [`L1_generator_T2f.zip`](https://drive.google.com/uc?export=download&id=14RcrzlkzdhfVVGhwYON2s_o0qmnsGg1_) | 490 MB |
| [`reference_segmenter.zip`](https://drive.google.com/uc?export=download&id=1MPdD1HnEla7sKU6FcF-Ds5dWGWUlscer) | 410 MB |

**What each file contains and how to use it** (`nnUNetv2_predict` arguments, with `nnUNet_results` set to the unzipped folder):

- **`CAPS_auxiliary_segmenters`**: the four frozen auxiliary segmenters S_aux (T1n, T1c, T2w, T2f), needed only to *train* with the CAPS loss. Set `CAPS_SAUX_DIR` to the unzipped `CAPS_auxiliary_segmenters` folder.
- **`CAPS_generator_<seq>`**: CAPS generator for a missing `<seq>`. Inputs are the three available sequences in alphabetical order.
  - T1c: `-d 501 -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore -p nnResUNetPlans` (inputs T1n, T2f, T2w)
  - T1n: `-d 503 -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1N_uncropped_zscore -p nnResUNetPlans` (inputs T1c, T2f, T2w)
  - T2w: `-d 507 -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T2W_uncropped_zscore -p nnResUNetPlans` (inputs T1c, T1n, T2f)
  - T2f: `-d 505 -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T2F_uncropped_zscore -p nnResUNetPlans` (inputs T1c, T1n, T2w)
- **`L1_generator_<seq>`**: L1-only baselines.
  - T1c: `-d 7000 -tr nnUNetTrainerMRCT_mae -p nnResUNetPlans_trilinear_manual` (inputs T1n, T2w, T2f, in this order)
  - T1n / T2w / T2f: `-d 503 / 507 / 505 -tr nnUNetTrainerMRCT_mae -p nnResUNetPlans` (same architecture and inputs as the CAPS generator)
- **`reference_segmenter`**: reference BraTS segmenter on the four real sequences (nnU-Net ResEnc-M; `caps-seg` environment): `-d 100 -tr nnUNetTrainer -p nnUNetResEncUNetMPlans -chk checkpoint_best.pth`

Each zip contains one top-level folder named like the zip, with the nnU-Net model folder(s) inside it; keep the inner
folder names unchanged.

```bash
unzip CAPS_generator_T1c.zip
export nnUNet_results=$PWD/CAPS_generator_T1c
nnUNetv2_predict -d 501 -i <input folder> -o <output folder> -c 3d_fullres -p nnResUNetPlans \
    -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore -f 0 -chk checkpoint_final.pth
```

From the command line: `pip install gdown && gdown <file id>`. SHA-256 checksums:

```
98642fb06d1a9c4546afbecf3929ba09d07e312a7cc399b0fdfa74bcf42b91ff  CAPS_auxiliary_segmenters.zip
11d6dc4428720e1757c73f6f2f2251a1c86a41523a4d08b64332303775e2f947  CAPS_generator_T1c.zip
5b85b45d666a062ec09bf2dd29e021b3fad667b6100e8ee5db0db2b2a96dee84  CAPS_generator_T1n.zip
13474b3d1fd3f76eee971eee82bb9712b3261d7eb5cdbdf1743fb2b71e9ebb59  CAPS_generator_T2w.zip
e2210393b5b342eea5f178fc1a1d98b070073e5040f00b7270b6985907df137b  CAPS_generator_T2f.zip
e168a8d8121d7054fdb32c5c72ce6a9d6127a178bf700ca6f812f4a627973cd0  L1_generator_T1c.zip
42c82d55c982d4e517097acc3b7f705f5a767429229d76f4f606d82fc080adaa  L1_generator_T1n.zip
a5c0d3b682cdff52f0e9bcee3d6d82883932526d7f875d44cec22c4c7eb284a1  L1_generator_T2w.zip
03d9aea0ec383507d7c86078e7f5c9d550401c91fb621a5f2a712f7bf24e502e  L1_generator_T2f.zip
55e327c196f53094315d05285c828c11362f68c18e31d6d56273cb5f7101a0bf  reference_segmenter.zip
```

## 5. Training Pipeline

### Step 1: Auxiliary segmenters (S_aux)

One single-channel nnU-Net (`nnUNetPlans`, 3d_fullres) per sequence, trained on the same 1000 training cases as the
generators, in the segmentation environment (or download `CAPS_auxiliary_segmenters.zip`, Section 4).
`CAPS_SAUX_DIR` must point to the folder holding `Dataset147_BraTS2021_t1n`, `Dataset157_BraTS2021_t1c`,
`Dataset167_BraTS2021_t2w` and `Dataset177_BraTS2021_t2f` (each with
`nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_final.pth`).

### Step 2: Synthesis dataset

```bash
conda activate caps-synth
python scripts/build_translation_dataset.py --target t1c --dataset_id 601 --name CAPS_T1C \
    --brats_dir $BRATS_GLI --template_dir <folder with plans.json and dataset_fingerprint.json> \
    --splits splits/splits_final_brats2023_gli_1000train_251val.json -np 16
```

This creates the input dataset (3 channels in alphabetical order of the available sequences) and the target dataset
with symlinks, preprocesses both with the given plans (no re-planning; cropping is disabled in this fork), copies the
preprocessed target into the input dataset and writes the tumour masks (`<case>_mask.npy`) needed by the CAPS loss.
The unzipped generator folders of Section 4 can be used as `--template_dir` (they contain the plans of the released
models). A preprocessed 1251-case dataset takes ~200 GB; preprocess only what you are about to train and delete it
afterwards (it can be regenerated in minutes).

### Step 3: Generator training

```bash
nnUNetv2_train 601 3d_fullres 0 -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore -p nnResUNetPlans
```

1000 epochs × 250 iterations, batch 2, patch 96×160×160 (~19 GB GPU memory; ~75–80 h on an A40/A5000).
The L1-only baseline uses `-tr nnUNetTrainerMRCT_mae` on the same dataset. The tumor-weighted L1 baseline
(`-tr nnUNetTrainerMRCT_L1_TumorL1`: L1 over the patch + L1 over the ground-truth whole-tumor voxels) uses the same
supervision as CAPS (images + tumor masks) but no auxiliary segmenter, and works for any target sequence. On a
Slurm cluster with a job time limit, start a self-continuing training: each job stops cleanly 15 min before its
limit (saving `checkpoint_latest`) and queues the next one, until the training and its final validation are done:

```bash
ENV=caps-synth DATASET=601 TRAINER=nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore \
PLANS=nnResUNetPlans bash slurm/submit_chain.sh
```

## 6. Inference and Downstream Evaluation

### Synthesis

```bash
nnUNetv2_predict -d 601 -i <input folder> -o <output folder> -c 3d_fullres -p nnResUNetPlans \
    -tr nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore -f 0 -chk checkpoint_final.pth
```

Input files: `<case>_0000/_0001/_0002.nii.gz` = the three available sequences in alphabetical order
(e.g. missing T1c: t1n, t2f, t2w). Neither S_aux nor masks are needed at inference.

### Segmentation of the completed protocol and image-quality metrics

```bash
conda activate caps-seg
python scripts/segment_with_synthetic.py --real_template "$BRATS_GLI/{case}/{case}-{mod}.nii.gz" \
    --synth_dir <synthetic t1c> --missing t1c --model_folder <segmenter results folder> \
    --checkpoint checkpoint_best.pth --work_dir <tmp> --output_dir <masks>
python scripts/compute_synthesis_metrics.py --pred_dir <synthetic t1c> \
    --real_template "$BRATS_GLI/{case}/{case}-t1c.nii.gz" --out_csv metrics.csv --ssim
```

### Blinded reader study

The web tool used for the blinded radiological evaluation is available at
[NIfTI-to-HTML-Evaluator](https://github.com/alonguefosse/NIfTI-to-HTML-Evaluator).

## 7. Tests

```bash
conda activate caps-synth
CAPS_SAUX_DIR=... python -m pytest tests/ -q        # loss unit tests (CPU)
```

`tests/e2e_test.sbatch` runs the whole pipeline on a 16-case subset of the official split (dataset building,
CAPS training with resume, synthesis, image metrics, segmentation and Dice against the ground truth, and a
comparison of released checkpoints with their published outputs). Adapt the paths at the top of the script.

## 8. Implementation Notes

Differences from upstream [nnUNet_translation](https://github.com/alonguefosse/nnUNet_translation):

- added `nnunetv2/training/loss/caps.py` (CAPS loss) and the trainers `nnUNetTrainerMRCT_CAPS`,
  `nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_{T1N,T1C,T2W,T2F}_uncropped_zscore`;
- `imageio/simpleitk_reader_writer.py`: images are reoriented to LPS when read;
- `training/dataloading/data_loader_3d.py`: documentation of the mask-aware loader used by CAPS.

The AFP term is the sum of the L1 distances over the 9 S_aux feature levels (4 encoder skips + 5 decoder stages);
S_aux receives the generator's intensity space (volume-wise z-score) as is; the Dice terms are batch soft Dice over
WT/TC/ET, ignoring patch padding; the generators are trained without data augmentation.
