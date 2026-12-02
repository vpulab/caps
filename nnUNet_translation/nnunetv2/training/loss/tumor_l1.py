"""Tumor-weighted L1 loss: the mask-supervised baseline without segmentation network (ablation of the CAPS loss).

    L = L1(Y_hat, Y) + w_tumor * L1_tumor(Y_hat, Y)

* L1: mean absolute error over the whole patch (identical to the L1 term of the CAPS loss).
* L1_tumor: mean absolute error over the tumor voxels of the batch (ground-truth labels {1, 2, 3}, i.e. the whole
  tumor region), so that the tumor contributes as much as the rest of the volume despite its small size.
  Equivalently, each tumor voxel is weighted by 1/N + w_tumor/N_tumor instead of 1/N.

It uses exactly the same supervision as the CAPS loss (images + ground-truth tumor mask at training time) but no
auxiliary segmenter, which isolates the contribution of the segmenter-based terms. Patch padding (mask = -1) never
counts as tumor. If a batch contains no tumor voxel, L1_tumor is 0 for that batch.
"""
from typing import Dict, Sequence

import torch
from torch import nn

WHOLE_TUMOR_LABELS = (1, 2, 3)


class TumorWeightedL1(nn.Module):
    def __init__(self, tumor_weight: float = 1.0, tumor_labels: Sequence[int] = WHOLE_TUMOR_LABELS):
        super().__init__()
        self.tumor_weight = tumor_weight
        self.tumor_labels = tuple(tumor_labels)
        self.last_components: Dict[str, float] = {}

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """pred, target: (B, 1, X, Y, Z) intensities; mask: (B, 1, X, Y, Z) labels in {0,1,2,3}, -1 = padding."""
        abs_err = (pred.float() - target.float()).abs()
        l1 = abs_err.mean()
        tumor = torch.isin(mask.to(pred.device), torch.tensor(self.tumor_labels, device=pred.device))
        n_tumor = tumor.sum()
        l1_tumor = (abs_err * tumor).sum() / n_tumor if n_tumor > 0 else abs_err.new_zeros(())
        total = l1 + self.tumor_weight * l1_tumor
        self.last_components = {'l1': l1.item(), 'l1_tumor': l1_tumor.item(),
                                'tumor_fraction': (n_tumor / tumor.numel()).item()}
        return total
