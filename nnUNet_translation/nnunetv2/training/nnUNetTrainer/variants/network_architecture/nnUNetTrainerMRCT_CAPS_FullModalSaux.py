"""E8 (reviewer question C23): CAPS T1C generator trained with a full-modal S_aux (Dataset137, 4 channels
T1n/T1c/T2w/T2f) instead of the T1c-only S_aux (Dataset157). Everything else is the released CAPS T1C recipe
(network, Dataset601, nnResUNetPlans, weights 1/1/1/1, AFP sum, schedule, checkpointing); see
nnunetv2.training.loss.caps_fullmodal for how the S_aux input is assembled. Inference is unchanged.
"""
from nnunetv2.training.loss.caps_fullmodal import CAPSLossFullModal
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore import \
    nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore


class nnUNetTrainerMRCT_CAPS_FullModalSaux_T1C(nnUNetTrainerMRCT_1AFP_1Boundary_1Dice_1L1_T1C_uncropped_zscore):

    def _build_loss(self):
        loss = CAPSLossFullModal(self.target_modality, self.dataset_json['channel_names'],
                                 weights=self.loss_weights, afp_reduction=self.afp_reduction, device=self.device)
        self.print_to_log_file(f'full-modal S_aux {loss.saux_folder}; S_aux channels: {loss.channel_mapping}')
        return loss

    def _to_device(self, batch: dict):
        data, target, mask = super()._to_device(batch)
        self.loss.set_inputs(data)  # the S_aux context channels for the loss call that follows
        return data, target, mask

