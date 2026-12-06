"""E9 / G3: SwinUNETR (MONAI) as the 3-to-1 synthesis network, L1 vs CAPS, inside the same nnU-Net framework.

Only the network changes with respect to the ResU-Net generators: same Dataset601 (nnResUNetPlans, patch 96 x 160 x
160, batch 2), data loader and sampler, no augmentation, z-score preprocessing, SGD lr 1e-2 poly schedule,
1000 epochs x 250 iterations, gradient clipping 12, sliding-window inference with Gaussian averaging, and the same
losses (L1 = nnUNetTrainerMRCT_mae_resumable, CAPS = the CAPS T1C trainer, S_aux T1c).

Network: monai.networks.nets.SwinUNETR (MONAI 1.5.1, the version of the ISBI 2027 code), 3 input channels (T1N,
T2F, T2W), 1 output channel (intensity, no final activation), feature_size 24, spatial_dims 3, gradient
checkpointing on (memory only, the maths are unchanged), as in ISBI2027 synthesis/architectures/swinunetr.py
(in_channels there = 1). The patch 96 x 160 x 160 is divisible by 32 as SwinUNETR requires.
Precision as in the ISBI 2027 SwinUNETR recipe: the network runs under bfloat16 autocast (its output is returned in
float32); the losses (L1, S_aux) keep the trainer's float16 autocast. bfloat16 has the float32 exponent range: no
overflow of the transformer activations (the float16 overflow seen in the ResU-Net + PatchGAN run).
Environment: CAPS_ext/envs/swin (venv over caps-synth + monai 1.5.1).
"""
import torch

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore import \
    nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_mae_resumable import \
    nnUNetTrainerMRCT_mae_resumable
from nnunetv2.utilities.bf16_network import BF16Network

SWIN_FEATURE_SIZE = 24


class _SwinUNETRGenerator:
    """Mixin: SwinUNETR network, no deep supervision, peak GPU memory in the log."""

    @staticmethod
    def build_network_architecture(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                   num_input_channels, num_output_channels, enable_deep_supervision=True):
        from monai.networks.nets import SwinUNETR
        # one output channel (the synthetic intensity), as nnUNetTrainer.build_network_architecture of this fork:
        # num_output_channels is the number of segmentation heads of the dataset (2 for Dataset601) and must not
        # be used here (with it the L1 loss silently broadcasts over two channels and S_aux receives two channels)
        net = SwinUNETR(in_channels=num_input_channels, out_channels=1,
                        feature_size=SWIN_FEATURE_SIZE, spatial_dims=3, use_checkpoint=True)
        return BF16Network(net)

    def set_deep_supervision_enabled(self, enabled: bool):
        pass  # SwinUNETR has a single output; deep supervision is disabled in these trainers anyway

    def on_train_start(self):
        super().on_train_start()
        n = sum(p.numel() for p in self.network.parameters())
        self.print_to_log_file(f'SwinUNETR generator: {n / 1e6:.2f} M parameters, feature_size {SWIN_FEATURE_SIZE}, '
                               f'gradient checkpointing, bfloat16 network / float16 loss')

    def on_train_epoch_start(self):
        torch.cuda.reset_peak_memory_stats()
        super().on_train_epoch_start()

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        self.print_to_log_file(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB')


class nnUNetTrainerMRCT_SwinUNETR_L1(_SwinUNETRGenerator, nnUNetTrainerMRCT_mae_resumable):
    """G3 'L1': SwinUNETR trained with L1, resumable across Slurm jobs."""


class nnUNetTrainerMRCT_SwinUNETR_CAPS_T1C(_SwinUNETRGenerator,
                                           nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore):
    """G3 'CAPS': SwinUNETR trained with the CAPS loss (L1 + AFP + region Dice + boundary Dice, S_aux T1c)."""
