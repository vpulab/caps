import torch

from nnunetv2.training.loss.tumor_l1 import TumorWeightedL1
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_MaskSupervised import \
    nnUNetTrainerMRCT_MaskSupervised


class nnUNetTrainerMRCT_L1_TumorL1(nnUNetTrainerMRCT_MaskSupervised):
    """Tumor-weighted L1 baseline: L1 over the patch + L1 over the ground-truth whole-tumor voxels (weights 1, 1).

    Uses the same supervision as CAPS (images + tumor mask at training time) but no auxiliary segmenter; network,
    data, schedule and everything else are identical to the CAPS trainers. Works for any target sequence.
    """
    tumor_weight: float = 1.0

    def _build_loss(self):
        return TumorWeightedL1(tumor_weight=self.tumor_weight)


class nnUNetTrainerMRCT_L1_TumorL1_3epochs(nnUNetTrainerMRCT_L1_TumorL1):
    """Test-only variant (3 short epochs) used to check that a chained training ends and runs its ON_FINISH step."""

    # explicit signature: nnUNetTrainer.__init__ records its init arguments by name (a *args signature fails)
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs, self.num_iterations_per_epoch, self.num_val_iterations_per_epoch = 3, 20, 5
