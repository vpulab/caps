# Copy to env.sh and adapt. Sourced by the Slurm templates and meant to be sourced in interactive shells:
#   source env.sh && conda activate caps-synth   (or caps-seg)

# conda installation that holds the caps-synth and caps-seg environments
source /path/to/miniconda3/etc/profile.d/conda.sh

# BraTS data: <case>/<case>-{t1n,t1c,t2w,t2f,seg}.nii.gz
export BRATS_GLI=/path/to/BRATS/brats_gli

# Separate nnU-Net trees for synthesis and segmentation; select one with caps_tree <synthesis|segmentation>
export CAPS_DATA=/path/to/CAPS_data
caps_tree() {
  export nnUNet_raw=$CAPS_DATA/$1/raw
  export nnUNet_preprocessed=$CAPS_DATA/$1/preprocessed
  export nnUNet_results=$CAPS_DATA/$1/results
}
caps_tree synthesis

# Frozen auxiliary segmenters (S_aux) used by the CAPS loss: folder containing Dataset147/157/167/177
export CAPS_SAUX_DIR=$CAPS_DATA/segmentation/results/singlemod

# number of data-augmentation workers per GPU job
export nnUNet_n_proc_DA=8
