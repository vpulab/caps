"""CAPS loss: L1 + Anatomical Feature-Prioritized (AFP) loss + Dual Dice loss.

    L_total = w_l1 * L1(Y_hat, Y) + w_afp * L_AFP(Y_hat, Y) + w_dice * L_Dice + w_boundary * L_BoundaryDice

All terms that depend on a segmentation network use a frozen auxiliary segmenter S_aux that was trained on the
real target modality only (one S_aux per target sequence).

* L1: mean absolute error between the synthesized and the real target volume.
* L_AFP (Longuefosse et al., 2025): L1 distance between S_aux feature maps of Y_hat and Y, taken at every encoder
  skip and every decoder stage. The target branch is not back-propagated.
* L_Dice: soft Dice between the BraTS regions predicted by S_aux on Y_hat and the ground-truth regions
  (WT = labels {1,2,3}, TC = {1,3}, ET = {3}).
* L_BoundaryDice: the same soft Dice computed on region boundaries, extracted with a differentiable morphological
  gradient (3D max-pool dilation minus 3D max-pool erosion, kernel k).

The ground-truth mask Z is used only during training.
"""
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile
from torch import nn

from nnunetv2.training.loss.unet import PlainConvUNet

# S_aux model folders, relative to $CAPS_SAUX_DIR (= nnUNet_results of the segmentation tree, "singlemod" models)
SAUX_FOLDERS = {
    't1n': 'Dataset147_BraTS2021_t1n/nnUNetTrainer__nnUNetPlans__3d_fullres',
    't1c': 'Dataset157_BraTS2021_t1c/nnUNetTrainer__nnUNetPlans__3d_fullres',
    't2w': 'Dataset167_BraTS2021_t2w/nnUNetTrainer__nnUNetPlans__3d_fullres',
    't2f': 'Dataset177_BraTS2021_t2f/nnUNetTrainer__nnUNetPlans__3d_fullres',
}

# BraTS labels: 1 = necrotic core, 2 = edema, 3 = enhancing tumor
BRATS_REGIONS = (('WT', (1, 2, 3)), ('TC', (1, 3)), ('ET', (3,)))


def get_saux_folder(target_modality: str, saux_dir: Optional[str] = None) -> str:
    saux_dir = saux_dir or os.environ.get('CAPS_SAUX_DIR')
    if saux_dir is None:
        raise RuntimeError('CAPS_SAUX_DIR is not set. It must point to the folder that contains the auxiliary '
                           'segmenters (e.g. <segmentation nnUNet_results>/singlemod).')
    folder = join(saux_dir, SAUX_FOLDERS[target_modality.lower()])
    if not isfile(join(folder, 'plans.json')):
        raise FileNotFoundError(f'No S_aux model found at {folder}')
    return folder


def build_frozen_saux(model_folder: str, checkpoint_name: str = 'checkpoint_final.pth',
                      device: torch.device = torch.device('cuda')) -> Tuple[nn.Module, list]:
    """Build the S_aux network from its own plans.json (3d_fullres), load its weights and freeze it.
    The returned network outputs a list: encoder skips (all but the two deepest), every decoder stage, and as last
    element the segmentation logits of the highest-resolution stage. Also returns the per-stage strides."""
    plans = load_json(join(model_folder, 'plans.json'))
    dataset_json = load_json(join(model_folder, 'dataset.json'))
    cfg = plans['configurations']['3d_fullres']
    arch = cfg['architecture']
    if not arch['network_class_name'].endswith('PlainConvUNet'):
        raise NotImplementedError(f"S_aux architecture {arch['network_class_name']} is not supported")
    kw = arch['arch_kwargs']
    num_classes = len(dataset_json['labels'])
    num_input_channels = len(dataset_json.get('channel_names', dataset_json.get('modality')))
    net = PlainConvUNet(
        input_channels=num_input_channels, n_stages=kw['n_stages'], features_per_stage=kw['features_per_stage'],
        conv_op=nn.Conv3d, kernel_sizes=kw['kernel_sizes'], strides=kw['strides'], num_classes=num_classes,
        deep_supervision=False, n_conv_per_stage=kw['n_conv_per_stage'],
        n_conv_per_stage_decoder=kw['n_conv_per_stage_decoder'], conv_bias=kw.get('conv_bias', True),
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={'eps': 1e-5, 'affine': True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True})
    ckpt = torch.load(join(model_folder, 'fold_0', checkpoint_name), map_location='cpu', weights_only=False)
    missing, unexpected = net.load_state_dict(ckpt['network_weights'], strict=False)
    if missing or unexpected:
        raise RuntimeError(f'S_aux weights do not match the architecture. missing={missing} unexpected={unexpected}')
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net.to(device), kw['strides']


def regions_from_probabilities(probs: torch.Tensor) -> torch.Tensor:
    """(B, C, ...) class probabilities -> (B, 3, ...) WT/TC/ET region probabilities."""
    return torch.stack([probs[:, list(labels)].sum(1) for _, labels in BRATS_REGIONS], 1)


def regions_from_labels(mask: torch.Tensor) -> torch.Tensor:
    """(B, 1, ...) integer label map -> (B, 3, ...) binary WT/TC/ET region maps (float)."""
    return torch.cat([torch.isin(mask, torch.tensor(labels, device=mask.device)).float()
                      for _, labels in BRATS_REGIONS], 1)


def morphological_boundary(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Differentiable morphological gradient: dilation(x) - erosion(x), both by 3D max-pooling."""
    pad = kernel_size // 2
    dilation = F.max_pool3d(x, kernel_size, stride=1, padding=pad)
    erosion = -F.max_pool3d(-x, kernel_size, stride=1, padding=pad)
    return dilation - erosion


def soft_dice_loss(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
    """1 - soft Dice, computed over the whole batch for each channel (batch Dice), then averaged over channels.
    Voxels where valid == 0 (patch padding) are ignored."""
    axes = [0] + list(range(2, pred.ndim))
    pred = pred * valid
    gt = gt * valid
    intersect = (pred * gt).sum(axes)
    denom = pred.sum(axes) + gt.sum(axes)
    dice = (2 * intersect + smooth) / torch.clamp(denom + smooth, min=1e-8)
    return 1 - dice.mean()


class CAPSLoss(nn.Module):
    def __init__(self, target_modality: str, saux_dir: Optional[str] = None,
                 weights: Sequence[float] = (1., 1., 1., 1.), afp_reduction: str = 'sum',
                 boundary_kernel: int = 3, dice_smooth: float = 1e-5,
                 device: torch.device = torch.device('cuda')):
        """weights = (w_l1, w_afp, w_region_dice, w_boundary_dice).
        afp_reduction: 'sum' over feature levels (as in the published AFP implementation) or 'mean' (1/N)."""
        super().__init__()
        assert afp_reduction in ('sum', 'mean')
        self.saux_folder = get_saux_folder(target_modality, saux_dir)
        self.saux, strides = build_frozen_saux(self.saux_folder, device=device)
        self.pad_factor = np.prod(np.array(strides), axis=0).astype(int)  # per spatial axis
        self.w_l1, self.w_afp, self.w_dice, self.w_boundary = weights
        self.afp_reduction = afp_reduction
        self.boundary_kernel = boundary_kernel
        self.dice_smooth = dice_smooth
        self.last_components: Dict[str, float] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self.saux.eval()  # S_aux always stays in eval mode
        return self

    def _pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[slice, ...]]:
        """Center-pad the spatial dims to a multiple of the S_aux downsampling factor; return the crop back."""
        pad, crop = [], []
        for s, f in zip(x.shape[2:], self.pad_factor):
            total = int(np.ceil(s / f) * f - s)
            pad.append((total // 2, total - total // 2))
            crop.append(slice(total // 2, total // 2 + s))
        flat = [p for pair in reversed(pad) for p in pair]
        return F.pad(x, flat, mode='constant', value=0), (slice(None), slice(None), *crop)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """pred, target: (B, 1, X, Y, Z) intensities; mask: (B, 1, X, Y, Z) labels in {0,1,2,3}, -1 = padding."""
        l1 = F.l1_loss(pred, target)

        pred_p, crop = self._pad(pred)
        target_p, _ = self._pad(target)
        feats_pred = self.saux(pred_p)
        with torch.no_grad():
            feats_target = self.saux(target_p)
        n_levels = len(feats_pred) - 1  # the last element is the segmentation output, not a feature level
        afp_terms = [F.l1_loss(feats_pred[i], feats_target[i]) for i in range(n_levels)]
        afp = torch.stack(afp_terms).sum() if self.afp_reduction == 'sum' else torch.stack(afp_terms).mean()

        logits = feats_pred[-1][crop].float()
        pred_regions = regions_from_probabilities(torch.softmax(logits, 1))
        mask = mask.to(pred.device)
        valid = (mask >= 0).float()
        gt_regions = regions_from_labels(torch.clamp(mask, min=0).long())
        dice = soft_dice_loss(pred_regions, gt_regions, valid, self.dice_smooth)
        boundary = soft_dice_loss(morphological_boundary(pred_regions, self.boundary_kernel),
                                  morphological_boundary(gt_regions, self.boundary_kernel),
                                  valid, self.dice_smooth)

        total = self.w_l1 * l1 + self.w_afp * afp + self.w_dice * dice + self.w_boundary * boundary
        self.last_components = {'l1': l1.item(), 'afp': afp.item(), 'dice': dice.item(),
                                'boundary_dice': boundary.item()}
        return total
