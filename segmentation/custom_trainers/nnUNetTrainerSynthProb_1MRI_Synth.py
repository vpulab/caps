"""Synthetic-modality augmentation for the 8-channel dataset (4 real + 4 synthetic, Dataset092).
NOTE: Dataset701/901 (5 channels, synthetic T1c in channel 4) were trained with an earlier version of
nnUNetTrainerSynth{25,50,75}_T1c that replaced channel 1 by channel 4; this file indexes channel 1 + 4 = 5 and
cannot retrain them (inference with the released checkpoints is unaffected)."""
import torch
from torch import nn
from typing import Union, Tuple, List
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

class nnUNetTrainerSynthBase(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(architecture_class_name: str, arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # Build the network with 4 input channels (the plans list 8; the synthetic channels are dropped)
        return get_network_from_plans(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      4, num_output_channels, allow_init=True, deep_supervision=enable_deep_supervision)

    def train_step(self, batch: dict) -> dict:
        # Modify the batch in the main process, right before the forward pass
        data = batch['data']
        for b in range(data.shape[0]):
            if torch.rand(1).item() < self.synth_prob:
                # Replace the channel of the target modality by its synthetic version.
                # With the 8-channel layout, the synthetic version is always 4 channels after the real one.
                data[b, self.target_mod_idx] = data[b, self.target_mod_idx + 4] 
        
        # Keep the first 4 channels (drop channels 4-7) to match the network input
        batch['data'] = data[:, :4]
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        # Per-epoch validation: no replacement, only the 4 real channels are kept
        batch['data'] = batch['data'][:, :4]
        return super().validation_step(batch)

    def predict_logits_from_preprocessed_data(self, data: torch.Tensor) -> torch.Tensor:
        # Keep the 4 real channels in the final full-volume validation (avoids a channel mismatch)
        if data.shape[1] > 4:
            data = data[:, :4]
        return super().predict_logits_from_preprocessed_data(data)

def create_trainer_class(class_name, prob, mod_idx):
    class CustomTrainer(nnUNetTrainerSynthBase):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = 1000
            self.synth_prob = prob 
            self.target_mod_idx = mod_idx # index (0-3) of the modality to replace

    CustomTrainer.__name__ = class_name
    return CustomTrainer

# ====================================================================
# Dynamically generated trainers (4 modalities x 3 probabilities)
# ====================================================================

# T1n: real channel 0, synthetic channel 4
nnUNetTrainerSynth25_T1n = create_trainer_class("nnUNetTrainerSynth25_T1n", 0.25, 0)
nnUNetTrainerSynth50_T1n = create_trainer_class("nnUNetTrainerSynth50_T1n", 0.50, 0)
nnUNetTrainerSynth75_T1n = create_trainer_class("nnUNetTrainerSynth75_T1n", 0.75, 0)

# T1c: real channel 1, synthetic channel 5
nnUNetTrainerSynth25_T1c = create_trainer_class("nnUNetTrainerSynth25_T1c", 0.25, 1)
nnUNetTrainerSynth50_T1c = create_trainer_class("nnUNetTrainerSynth50_T1c", 0.50, 1)
nnUNetTrainerSynth75_T1c = create_trainer_class("nnUNetTrainerSynth75_T1c", 0.75, 1)

# T2w: real channel 2, synthetic channel 6
nnUNetTrainerSynth25_T2w = create_trainer_class("nnUNetTrainerSynth25_T2w", 0.25, 2)
nnUNetTrainerSynth50_T2w = create_trainer_class("nnUNetTrainerSynth50_T2w", 0.50, 2)
nnUNetTrainerSynth75_T2w = create_trainer_class("nnUNetTrainerSynth75_T2w", 0.75, 2)

# T2f: real channel 3, synthetic channel 7
nnUNetTrainerSynth25_T2f = create_trainer_class("nnUNetTrainerSynth25_T2f", 0.25, 3)
nnUNetTrainerSynth50_T2f = create_trainer_class("nnUNetTrainerSynth50_T2f", 0.50, 3)
nnUNetTrainerSynth75_T2f = create_trainer_class("nnUNetTrainerSynth75_T2f", 0.75, 3)


