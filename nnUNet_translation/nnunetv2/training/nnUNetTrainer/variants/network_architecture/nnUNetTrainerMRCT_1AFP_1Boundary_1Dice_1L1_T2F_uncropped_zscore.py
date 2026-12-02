from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_CAPS import nnUNetTrainerMRCT_CAPS


class nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T2F_uncropped_zscore(nnUNetTrainerMRCT_CAPS):
    """CAPS generator for a missing T2F (weights L1 = AFP = region Dice = boundary Dice = 1).
    The class name matches the released T2F generator, so its checkpoint loads for inference unchanged."""
    target_modality = 't2f'
