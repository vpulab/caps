

import torch
from torch import nn
from typing import Union, Tuple, List
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

class nnUNetTrainerSynthBase_FT(nnUNetTrainer):
    @staticmethod
    def build_network_architecture(architecture_class_name: str, arch_init_kwargs: dict,
                                   arch_init_kwargs_req_import: Union[List[str], Tuple[str, ...]],
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # Build the network with 4 input channels (the extra synthetic channel is dropped)
        return get_network_from_plans(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      4, num_output_channels, allow_init=True, deep_supervision=enable_deep_supervision)

    def train_step(self, batch: dict) -> dict:
        # Modify the batch in the main process, right before the forward pass
        data = batch['data']
        for b in range(data.shape[0]):
            if torch.rand(1).item() < self.synth_prob:
                data[b, 1] = data[b, 4]  # replace real T1c by synthetic T1c
        
        # Keep the first 4 channels to match the network input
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

def create_trainer_class(class_name, prob):
    class CustomTrainer(nnUNetTrainerSynthBase_FT):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = 200
            self.synth_prob = prob 

    CustomTrainer.__name__ = class_name
    return CustomTrainer

# Dynamically generated trainers
nnUNetTrainerSynth25_FT = create_trainer_class("nnUNetTrainerSynth25_FT", 0.25)
nnUNetTrainerSynth50_FT = create_trainer_class("nnUNetTrainerSynth50_FT", 0.50)
nnUNetTrainerSynth75_FT = create_trainer_class("nnUNetTrainerSynth75_FT", 0.75)


