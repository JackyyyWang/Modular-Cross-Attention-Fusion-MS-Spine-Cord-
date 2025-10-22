#!/usr/bin/env python
"""
Prediction script for nnUNet Modular Fusion models
Handles multi-modal inputs with missing modalities
"""

import argparse
import os
from pathlib import Path
from typing import List, Dict, Union, Optional
import numpy as np
import torch
from collections import defaultdict

from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile
from nnunetv2.paths import nnUNet_results, nnUNet_raw
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO


class ModularFusionPredictor:
    """
    Predictor for modular fusion models that handles multiple modalities
    with potential missing modalities.
    """
    
    def __init__(self, 
                 dataset_id: int,
                 fold: Union[int, str],
                 trainer_name: str = "nnUNetTrainerModularFusion",
                 plans_name: str = "nnUNetPlans",
                 configuration: str = "3d_fullres",
                 checkpoint_name: str = "checkpoint_best.pth"):
        
        self.dataset_id = dataset_id
        self.dataset_name = f"Dataset{dataset_id:03d}_MSSpine"
        self.fold = fold
        self.trainer_name = trainer_name
        self.plans_name = plans_name
        self.configuration = configuration
        self.checkpoint_name = checkpoint_name
        
        # Construct paths
        self.model_folder = join(nnUNet_results, self.dataset_name, 
                                f"{trainer_name}__{plans_name}__{configuration}")
        self.fold_folder = join(self.model_folder, f"fold_{fold}")
        
        # Load plans and dataset.json
        self.plans = load_json(join(self.model_folder, "plans.json"))
        self.dataset_json = load_json(join(self.model_folder, "dataset.json"))
        
        # Get modality information
        self.modality_names = self.dataset_json.get('channel_names', {})
        self.num_modalities = len(self.modality_names)
        
        print(f"Model folder: {self.model_folder}")
        print(f"Using checkpoint: {checkpoint_name}")
        print(f"Modalities: {self.modality_names}")
        
    def group_files_by_case(self, input_folder: str) -> Dict[str, List[str]]:
        """
        Group input files by case ID, handling multiple modalities.
        Expected format: casename_XXXX.nii.gz where XXXX is modality index
        """
        files = [f for f in os.listdir(input_folder) if f.endswith('.nii.gz')]
        
        cases = defaultdict(dict)
        for f in files:
            # Extract case name and modality index
            parts = f.replace('.nii.gz', '').split('_')
            if len(parts) >= 2 and parts[-1].isdigit() and len(parts[-1]) == 4:
                case_name = '_'.join(parts[:-1])
                modality_idx = int(parts[-1])
                cases[case_name][modality_idx] = join(input_folder, f)
            else:
                print(f"Warning: Skipping file with unexpected format: {f}")
                
        return dict(cases)
    
    def prepare_input_files(self, case_files: Dict[int, str]) -> List[str]:
        """
        Prepare input files list, handling missing modalities.
        Returns list of file paths with None for missing modalities.
        """
        input_files = []
        
        for i in range(self.num_modalities):
            if i in case_files:
                input_files.append(case_files[i])
            else:
                # Create a dummy zero file for missing modality
                input_files.append(None)
                
        return input_files
    
    def predict_cases(self, 
                     input_folder: str, 
                     output_folder: str,
                     save_probabilities: bool = False,
                     overwrite: bool = True,
                     num_processes: int = 8):
        """
        Predict all cases in the input folder
        """
        os.makedirs(output_folder, exist_ok=True)
        
        # Group files by case
        cases = self.group_files_by_case(input_folder)
        print(f"Found {len(cases)} cases to process")
        
        # Initialize predictor
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device('cuda', 0),
            verbose=False,
            allow_tqdm=True,
            verbose_preprocessing=False
        )
        
        # Initialize the predictor with model
        predictor.initialize_from_trained_model_folder(
            self.fold_folder,
            use_folds=(self.fold,) if isinstance(self.fold, int) else self.fold,
            checkpoint_name=self.checkpoint_name
        )
        
        # Process each case
        for case_name, case_files in cases.items():
            print(f"\nProcessing case: {case_name}")
            
            # Check if T2 (modality 0) exists - it's mandatory
            if 0 not in case_files:
                print(f"  WARNING: Skipping case {case_name} - missing mandatory T2 modality")
                continue
                
            # Prepare input files
            input_files = self.prepare_input_files(case_files)
            
            # Print which modalities are available
            available_mods = [self.modality_names.get(str(i), f"mod_{i}") 
                            for i, f in enumerate(input_files) if f is not None]
            print(f"  Available modalities: {available_mods}")
            
            # Create output filename
            output_file = join(output_folder, f"{case_name}.nii.gz")
            
            if not overwrite and isfile(output_file):
                print(f"  Skipping - output already exists: {output_file}")
                continue
            
            # Run prediction
            try:
                # For missing modalities, we need to handle them specially
                # Create a list of actual files (filtering out None)
                valid_files = [f for f in input_files if f is not None]
                
                if len(valid_files) < len(input_files):
                    # We have missing modalities - need special handling
                    # Load the first valid file to get shape information
                    reader = SimpleITKIO()
                    ref_image, ref_props = reader.read_images([valid_files[0]])
                    
                    # Create zero arrays for missing modalities
                    images = []
                    for i, f in enumerate(input_files):
                        if f is not None:
                            img, _ = reader.read_images([f])
                            images.append(img[0])
                        else:
                            # Create zero array with same shape as reference
                            zero_img = np.zeros_like(ref_image[0])
                            images.append(zero_img)
                    
                    # Stack into multi-channel array
                    stacked_image = np.stack(images, axis=0)
                    
                    # Run prediction with manual preprocessing
                    predictor.predict_from_data_iterator(
                        data_iterator=[(stacked_image, ref_props, output_file)],
                        save_probabilities=save_probabilities,
                        num_processes_segmentation_export=num_processes
                    )
                else:
                    # All modalities present - use standard prediction
                    predictor.predict_from_files(
                        [[f] if f is not None else None for f in input_files],
                        output_file,
                        save_probabilities=save_probabilities,
                        overwrite=overwrite,
                        num_processes_segmentation_export=num_processes
                    )
                    
                print(f"  ✓ Saved prediction to: {output_file}")
                
            except Exception as e:
                print(f"  ✗ ERROR processing case {case_name}: {str(e)}")
                continue
                
        print(f"\nPrediction complete! Results saved to: {output_folder}")


def main():
    parser = argparse.ArgumentParser(
        description="Predict using nnUNet Modular Fusion models with missing modality support"
    )
    
    parser.add_argument('dataset_id', type=int,
                        help='Dataset ID (e.g., 88 for Dataset088_MSSpine)')
    parser.add_argument('fold', type=int,
                        help='Fold to use for prediction (0-4)')
    parser.add_argument('-i', '--input_folder', type=str, required=True,
                        help='Input folder containing .nii.gz files')
    parser.add_argument('-o', '--output_folder', type=str, required=True,
                        help='Output folder for predictions')
    parser.add_argument('-tr', '--trainer', type=str, default='nnUNetTrainerModularFusion',
                        help='Trainer class name')
    parser.add_argument('-p', '--plans', type=str, default='nnUNetPlans',
                        help='Plans identifier')
    parser.add_argument('-c', '--configuration', type=str, default='3d_fullres',
                        help='Configuration name')
    parser.add_argument('-chk', '--checkpoint', type=str, default='checkpoint_best.pth',
                        help='Checkpoint name to use')
    parser.add_argument('--save_probabilities', action='store_true',
                        help='Save softmax probabilities')
    parser.add_argument('--overwrite', action='store_true', default=True,
                        help='Overwrite existing predictions')
    parser.add_argument('--num_processes', type=int, default=8,
                        help='Number of processes for segmentation export')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = ModularFusionPredictor(
        dataset_id=args.dataset_id,
        fold=args.fold,
        trainer_name=args.trainer,
        plans_name=args.plans,
        configuration=args.configuration,
        checkpoint_name=args.checkpoint
    )
    
    # Run prediction
    predictor.predict_cases(
        input_folder=args.input_folder,
        output_folder=args.output_folder,
        save_probabilities=args.save_probabilities,
        overwrite=args.overwrite,
        num_processes=args.num_processes
    )


if __name__ == "__main__":
    main()