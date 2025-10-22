import numpy as np
from copy import deepcopy
from typing import Union, List, Tuple

from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import (
    ExperimentPlanner
)
from nnunetv2.experiment_planning.plan_and_preprocess_api import (
    verify_dataset_integrity, 
    preprocess
)


class ExperimentPlannerTwoStage(ExperimentPlanner):
    """
    Experiment planner for two-stage detection approach.
    Creates configurations for both coarse and fine networks.
    """
    
    def __init__(self, dataset_name_or_id: Union[str, int],
                 gpu_memory_target_in_gb: float = 24,
                 preprocessor_name: str = 'DefaultPreprocessor', 
                 plans_name: str = 'nnUNetPlansTwoStage',
                 overwrite_target_spacing: Union[List[float], Tuple[float, ...]] = None,
                 suppress_transpose: bool = False):
        
        super().__init__(dataset_name_or_id, gpu_memory_target_in_gb, 
                        preprocessor_name, plans_name, 
                        overwrite_target_spacing, suppress_transpose)
    
    def plan_experiment(self):
        """Plan experiment with two-stage configuration"""
        super().plan_experiment()
        
        # Add two-stage specific configurations
        self.plans['two_stage_config'] = {
            'roi_threshold': 0.1,
            'coarse_reduction_factor': 0.5,  # Reduce features for coarse network
            'fusion_type': 'attention',
            'fusion_channels': 64
        }
        
        # Modify configurations for two-stage approach
        for config_name in self.plans['configurations'].keys():
            self._adapt_configuration_for_two_stage(config_name)
    
    def _adapt_configuration_for_two_stage(self, configuration_name: str):
        """Adapt configuration for two-stage training"""
        config = self.plans['configurations'][configuration_name]
        
        # Store original configuration
        config['original_unet_config'] = deepcopy(config)
        
        # Create coarse network configuration
        coarse_config = deepcopy(config)
        
        # Reduce number of stages for coarse network
        if 'n_conv_per_stage_encoder' in coarse_config['UNet_class_name']:
            n_stages = len(coarse_config['n_conv_per_stage_encoder'])
            coarse_config['n_stages'] = max(3, n_stages - 1)
            coarse_config['n_conv_per_stage_encoder'] = coarse_config['n_conv_per_stage_encoder'][:coarse_config['n_stages']]
            coarse_config['n_conv_per_stage_decoder'] = coarse_config['n_conv_per_stage_decoder'][:coarse_config['n_stages']-1]
        
        # Reduce features for coarse network
        reduction_factor = self.plans['two_stage_config']['coarse_reduction_factor']
        if 'UNet_base_num_features' in coarse_config:
            coarse_config['UNet_base_num_features'] = int(
                coarse_config['UNet_base_num_features'] * reduction_factor
            )
        
        # Increase batch size for coarse network (uses less memory)
        coarse_config['batch_size'] = min(coarse_config['batch_size'] * 2, 8)
        
        # Store coarse configuration
        config['coarse_unet_config'] = coarse_config
        
        # Add trainer class specification
        config['trainer_class_name'] = 'nnUNetTrainerModularFusion'
        
    def determine_reader_writer(self):
        """Use appropriate reader/writer for medical images"""
        # Check if we need special reader for reorientation
        example_image = self.dataset_fingerprint['foreground_intensity_properties_per_channel'][0]
        
        if 'spacing' in example_image and len(example_image['spacing']) == 3:
            # 3D medical images - use nibabel with reorientation
            self.plans['image_reader_writer'] = 'NibabelIOWithReorient'
        else:
            # Default
            super().determine_reader_writer()
            
    def determine_normalization_scheme_and_parameters(self):
        """Determine normalization for each modality"""
        schemes = []
        parameters = []
        
        modalities = self.dataset_json.get('channel_names', {})
        
        for idx, modality_name in modalities.items():
            # Use z-score normalization for MRI modalities
            if modality_name.upper() in ['T2', 'STIR', 'PSIR', 'MP2RAGE']:
                schemes.append('zscore')
                # Get intensity statistics for this channel
                stats = self.dataset_fingerprint['foreground_intensity_properties_per_channel'][int(idx)]
                parameters.append({
                    'mean': stats.get('mean', 0),
                    'std': stats.get('std', 1),
                    'percentile_00_5': stats.get('percentile_00_5', stats.get('min', -1000)),
                    'percentile_99_5': stats.get('percentile_99_5', stats.get('max', 1000))
                })
            else:
                # Default normalization
                schemes.append('minmax')
                parameters.append({'min': -1, 'max': 1})
        
        self.plans['normalization_schemes'] = schemes
        self.plans['normalization_parameters'] = parameters


class ExperimentPlannerTwoStageWithMissingModalities(ExperimentPlannerTwoStage):
    """
    Two-stage planner that also handles missing modalities.
    Combines with MissingModalitiesPreprocessor.
    """
    
    def __init__(self, dataset_name_or_id: Union[str, int],
                 gpu_memory_target_in_gb: float = 24,
                 preprocessor_name: str = 'MissingModalitiesPreprocessor', 
                 plans_name: str = 'nnUNetPlansTwoStageMM',
                 overwrite_target_spacing: Union[List[float], Tuple[float, ...]] = None,
                 suppress_transpose: bool = False):
        
        super().__init__(dataset_name_or_id, gpu_memory_target_in_gb, 
                        preprocessor_name, plans_name, 
                        overwrite_target_spacing, suppress_transpose)
    
    def plan_experiment(self):
        """Plan experiment with missing modality handling"""
        super().plan_experiment()
        
        # Add missing modality configuration
        self.plans['missing_modality_config'] = {
            'primary_modality': 'T2',  # Always required
            'primary_modality_idx': 0,
            'allow_missing': ['STIR', 'PSIR', 'MP2RAGE'],
            'imputation_strategy': 'zero',  # or 'mean', 'nn'
        }
        
        # Ensure trainer supports missing modalities
        for config_name in self.plans['configurations'].keys():
            config = self.plans['configurations'][config_name]
            config['handle_missing_modalities'] = True