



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
        # Build the network with 4 input channels (the extra synthetic channel is dropped)
        return get_network_from_plans(architecture_class_name, arch_init_kwargs, arch_init_kwargs_req_import,
                                      4, num_output_channels, allow_init=True, deep_supervision=enable_deep_supervision)

    def train_step(self, batch: dict) -> dict:
        # Modify the batch in the main process, right before the forward pass
        data = batch['data']
        for b in range(data.shape[0]):
            # Replace with probability synth_prob
            if torch.rand(1).item() < self.synth_prob:
                # Pick at random which modality is replaced (0: t1n, 1: t1c, 2: t2w, 3: t2f)
                mod_idx = torch.randint(0, 4, (1,)).item()
                
                # Replace it by its synthetic version, stored exactly 4 channels later
                # 0 -> 4, 1 -> 5, 2 -> 6, 3 -> 7
                data[b, mod_idx] = data[b, mod_idx + 4]
        
        # Keep the first 4 channels (drop channels 4-7) to match the network input
        batch['data'] = data[:, :4]
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        # Per-epoch validation uses the 4 real modalities only
        batch['data'] = batch['data'][:, :4]
        return super().validation_step(batch)

    def predict_logits_from_preprocessed_data(self, data: torch.Tensor) -> torch.Tensor:
        # Keep the 4 real channels in the final full-volume validation (avoids a channel mismatch)
        if data.shape[1] > 4:
            data = data[:, :4]
        return super().predict_logits_from_preprocessed_data(data)

def create_trainer_class(class_name, prob):
    class CustomTrainer(nnUNetTrainerSynthBase):
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, device: torch.device = torch.device('cuda')):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = 1000
            self.synth_prob = prob 

    CustomTrainer.__name__ = class_name
    return CustomTrainer

# Dynamically generated trainers for random-modality replacement
nnUNetTrainerSynth25_Random = create_trainer_class("nnUNetTrainerSynth25_Random", 0.25)
nnUNetTrainerSynth50_Random = create_trainer_class("nnUNetTrainerSynth50_Random", 0.50)
nnUNetTrainerSynth75_Random = create_trainer_class("nnUNetTrainerSynth75_Random", 0.75)




