

import numpy as np
from typing import Union, Tuple, List

from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class RandomT1cDropoutTransform(BasicTransform):
    """
    Modality Dropout Implementation for T1c:
    Stochastically drops the T1c MRI modality (channel) by setting all its voxels to zero during training.
    This acts as a regularization technique to make the segmentation network robust against missing T1c sequences.
    """
    def __init__(self, p_per_sample: float = 0.5, t1c_channel_index: int = 1):
        super().__init__()
        self.p_per_sample = p_per_sample
        # Index of the T1c channel (BraTS channel order: 0 T1n, 1 T1c, 2 T2w, 3 T2f)
        self.t1c_channel_index = t1c_channel_index

    def get_parameters(self, **data_dict) -> dict:
        return {}

    def _apply_to_image(self, img: np.ndarray, **params) -> np.ndarray:
        # img shape: [num_channels, X, Y, Z]
        if np.random.uniform() < self.p_per_sample:
            # Zero out the T1c channel only
            img[self.t1c_channel_index] = 0.0
            
        return img

    def _apply_to_segmentation(self, segmentation: np.ndarray, **params) -> np.ndarray:
        return segmentation

    def _apply_to_regr_target(self, regression_target, **params):
        return regression_target

    def _apply_to_key(self, data, key, **params):
        if key == 'data':
            return self._apply_to_image(data, **params)
        elif key == 'target':
            return self._apply_to_segmentation(data, **params)
        return data


class nnUNetTrainerT1cDropout50(nnUNetTrainer):
    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
    ) -> BasicTransform:
        
        # 1. Retrieve the original data augmentation pipeline
        tr_transforms_pipeline = nnUNetTrainer.get_training_transforms(
            patch_size=patch_size,
            rotation_for_DA=rotation_for_DA,
            deep_supervision_scales=deep_supervision_scales,
            mirror_axes=mirror_axes,
            do_dummy_2d_data_aug=do_dummy_2d_data_aug,
            use_mask_for_norm=use_mask_for_norm,
            is_cascaded=is_cascaded,
            foreground_labels=foreground_labels,
            regions=regions,
            ignore_label=ignore_label
        )

        transforms_list = tr_transforms_pipeline.transforms

        # 2. Append the custom T1c modality dropout transform to the pipeline
        # NOTE: p = 0.5 in all three T1cDropout25/50/75 trainers (as migrated); T1c is channel 1
        dropout_transform = RandomT1cDropoutTransform(p_per_sample=0.5, t1c_channel_index=1)
        transforms_list.append(dropout_transform)

        return ComposeTransforms(transforms_list)
