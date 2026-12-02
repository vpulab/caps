from typing import Tuple

from nnunetv2.training.loss.caps import CAPSLoss
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_MaskSupervised import \
    nnUNetTrainerMRCT_MaskSupervised


class nnUNetTrainerMRCT_CAPS(nnUNetTrainerMRCT_MaskSupervised):
    """3-to-1 MRI synthesis trained with the CAPS loss (L1 + AFP + region Dice + boundary Dice).

    Subclasses set `target_modality` (t1n, t1c, t2w or t2f), which selects the frozen auxiliary segmenter S_aux
    under $CAPS_SAUX_DIR. Training requires the tumor masks written by scripts/build_translation_dataset.py.
    Inference is identical to nnUNetTrainerMRCT_mae and needs neither S_aux nor masks.
    """
    target_modality: str = None
    loss_weights: Tuple[float, float, float, float] = (1., 1., 1., 1.)  # L1, AFP, region Dice, boundary Dice
    afp_reduction: str = 'sum'

    def _build_loss(self):
        if self.target_modality is None:
            raise RuntimeError('nnUNetTrainerMRCT_CAPS is abstract: use a subclass that sets target_modality')
        return CAPSLoss(self.target_modality, weights=self.loss_weights, afp_reduction=self.afp_reduction,
                        device=self.device)
