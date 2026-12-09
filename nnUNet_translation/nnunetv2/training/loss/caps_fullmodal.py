"""E8 (reviewer question C23): CAPS loss with a full-modal auxiliary segmenter.

Same loss as nnunetv2.training.loss.caps.CAPSLoss (L1 + AFP + region Dice + boundary Dice, same weights, same
padding, same AFP levels), except that S_aux is the 4-channel BraTS segmenter (T1n, T1c, T2w, T2f; Dataset137)
instead of the segmenter trained on the target modality only.

S_aux input: the synthesized (or real, for the AFP target branch) target modality goes into the S_aux channel of
the target modality; the other S_aux channels receive the generator's own input channels (the available real
modalities, already z-scored by the synthesis preprocessing), matched by channel name. Both AFP branches therefore
differ only in the target channel, and gradients flow only through it.

The trainer must call set_inputs(data) with the generator input batch before every loss call
(see nnUNetTrainerMRCT_CAPS_FullModalSaux).
"""
from typing import Dict, Optional, Sequence

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile
from torch import nn

from nnunetv2.training.loss.caps import CAPSLoss, build_frozen_saux

FULLMODAL_SAUX_FOLDER = 'Dataset137_BraTS2021/nnUNetTrainer__nnUNetPlans__3d_fullres'  # relative to $CAPS_SAUX_DIR


class _AssembledInputSaux(nn.Module):
    """Wraps a multi-channel S_aux: forward(x) inserts x (B, 1, ...) at the target channel and fills the other
    channels from `context` (B, C_in, ...), which must already have x's (padded) spatial shape."""

    def __init__(self, saux: nn.Module, n_channels: int, target_index: int, context_map: Sequence[tuple]):
        super().__init__()
        self.net = saux
        self.n_channels = n_channels
        self.target_index = target_index
        self.context_map = list(context_map)  # (S_aux channel, generator input channel)
        self.context: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor):
        if self.context is None:
            raise RuntimeError('full-modal S_aux called without context (set_inputs was not called)')
        if self.context.shape[2:] != x.shape[2:] or self.context.shape[0] != x.shape[0]:
            raise RuntimeError(f'context {tuple(self.context.shape)} does not match input {tuple(x.shape)}')
        chans = [None] * self.n_channels
        chans[self.target_index] = x
        for s, i in self.context_map:
            chans[s] = self.context[:, i:i + 1].to(x.dtype)
        return self.net(torch.cat(chans, 1))


class CAPSLossFullModal(CAPSLoss):
    def __init__(self, target_modality: str, input_channel_names: Dict[str, str], saux_dir: Optional[str] = None,
                 saux_folder: Optional[str] = None, weights: Sequence[float] = (1., 1., 1., 1.),
                 afp_reduction: str = 'sum', boundary_kernel: int = 3, dice_smooth: float = 1e-5,
                 device: torch.device = torch.device('cuda')):
        """input_channel_names: channel_names of the synthesis dataset (generator inputs), e.g. Dataset601
        {'0': 'T1N', '1': 'T2F', '2': 'T2W'}. Matching with the S_aux channel names is case-insensitive."""
        nn.Module.__init__(self)
        assert afp_reduction in ('sum', 'mean')
        if saux_folder is None:
            import os
            saux_dir = saux_dir or os.environ.get('CAPS_SAUX_DIR')
            if saux_dir is None:
                raise RuntimeError('CAPS_SAUX_DIR is not set')
            saux_folder = join(saux_dir, FULLMODAL_SAUX_FOLDER)
        if not isfile(join(saux_folder, 'plans.json')):
            raise FileNotFoundError(f'No S_aux model found at {saux_folder}')
        self.saux_folder = saux_folder

        saux_names = {int(k): v.lower() for k, v in load_json(join(saux_folder, 'dataset.json'))['channel_names'].items()}
        in_names = {v.lower(): int(k) for k, v in input_channel_names.items()}
        target = target_modality.lower()
        n = len(saux_names)
        if sorted(saux_names) != list(range(n)):
            raise RuntimeError(f'unexpected S_aux channel indices {saux_names}')
        target_idx = [c for c, name in saux_names.items() if name == target]
        if len(target_idx) != 1:
            raise RuntimeError(f'target modality {target} not found exactly once in S_aux channels {saux_names}')
        context_map = []
        for c, name in sorted(saux_names.items()):
            if c == target_idx[0]:
                continue
            if name not in in_names:
                raise RuntimeError(f'S_aux channel {name} is not among the generator inputs {input_channel_names}')
            context_map.append((c, in_names[name]))
        self.channel_mapping = {saux_names[s]: f'input {i} ({input_channel_names[str(i)]})' for s, i in context_map}
        self.channel_mapping[target] = 'prediction / target'

        saux, strides = build_frozen_saux(saux_folder, device=device)
        self.saux = _AssembledInputSaux(saux, n, target_idx[0], context_map)
        self.pad_factor = np.prod(np.array(strides), axis=0).astype(int)
        self.w_l1, self.w_afp, self.w_dice, self.w_boundary = weights
        self.afp_reduction = afp_reduction
        self.boundary_kernel = boundary_kernel
        self.dice_smooth = dice_smooth
        self.last_components: Dict[str, float] = {}
        self._inputs: Optional[torch.Tensor] = None

    def set_inputs(self, data: torch.Tensor):
        """Generator input batch (B, C_in, X, Y, Z) for the next forward call."""
        self._inputs = data

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self._inputs is None:
            raise RuntimeError('CAPSLossFullModal: set_inputs(data) must be called before every loss call')
        if self._inputs.shape[0] != pred.shape[0] or self._inputs.shape[2:] != pred.shape[2:]:
            raise RuntimeError(f'inputs {tuple(self._inputs.shape)} and prediction {tuple(pred.shape)} differ')
        context, _ = self._pad(self._inputs.to(pred.device))  # same zero padding as pred / target in CAPSLoss
        self.saux.context = context
        try:
            return super().forward(pred, target, mask)
        finally:
            self.saux.context = None
            self._inputs = None  # never reused for another batch
