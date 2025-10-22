#!/usr/bin/env python
"""
Test script to verify the model can be loaded properly
"""

import argparse
import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.paths import nnUNet_results
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile
import torch


def test_model_loading(dataset_id: int, fold: int, trainer_name: str = "nnUNetTrainerModularFusion"):
    """Test if the model can be loaded"""
    
    dataset_name = f"Dataset{dataset_id:03d}_MSSpine"
    plans_name = "nnUNetPlans"
    configuration = "3d_fullres"
    checkpoint_name = "checkpoint_best.pth"
    
    # Construct paths
    model_folder = join(nnUNet_results, dataset_name, 
                       f"{trainer_name}__{plans_name}__{configuration}")
    fold_folder = join(model_folder, f"fold_{fold}")
    
    print(f"Testing model loading...")
    print(f"Dataset: {dataset_name}")
    print(f"Trainer: {trainer_name}")
    print(f"Model folder: {model_folder}")
    print(f"Fold folder: {fold_folder}")
    
    # Check if paths exist
    if not os.path.exists(model_folder):
        print(f"✗ Model folder does not exist: {model_folder}")
        return False
        
    if not os.path.exists(fold_folder):
        print(f"✗ Fold folder does not exist: {fold_folder}")
        return False
    
    # Check for required files
    plans_file = join(model_folder, "plans.json")
    dataset_json_file = join(model_folder, "dataset.json")
    checkpoint_file = join(fold_folder, checkpoint_name)
    
    if not isfile(plans_file):
        print(f"✗ Plans file missing: {plans_file}")
        return False
        
    if not isfile(dataset_json_file):
        print(f"✗ Dataset JSON missing: {dataset_json_file}")
        return False
        
    if not isfile(checkpoint_file):
        print(f"✗ Checkpoint missing: {checkpoint_file}")
        print(f"Available checkpoints in {fold_folder}:")
        for f in os.listdir(fold_folder):
            if f.endswith('.pth'):
                print(f"  {f}")
        return False
    
    print("✓ All required files found")
    
    try:
        # Load plans and dataset.json
        plans = load_json(plans_file)
        dataset_json = load_json(dataset_json_file)
        
        print(f"✓ Plans and dataset.json loaded successfully")
        print(f"  Number of modalities: {len(dataset_json.get('channel_names', {}))}")
        print(f"  Modalities: {dataset_json.get('channel_names', {})}")
        
        # Try to initialize predictor
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu'),
            verbose=False,
            allow_tqdm=True,
            verbose_preprocessing=False
        )
        
        print("✓ Predictor created successfully")
        
        # Try to load the model
        predictor.initialize_from_trained_model_folder(
            fold_folder,
            use_folds=(fold,),
            checkpoint_name=checkpoint_name
        )
        
        print("✓ Model loaded successfully!")
        print(f"  Device: {predictor.device}")
        print(f"  Network type: {type(predictor.network)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error loading model: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Test model loading")
    parser.add_argument('-d', '--dataset', type=int, default=88, help='Dataset ID')
    parser.add_argument('-f', '--fold', type=int, default=1, help='Fold')
    parser.add_argument('-tr', '--trainer', type=str, default='nnUNetTrainerModularFusion', help='Trainer')
    
    args = parser.parse_args()
    
    success = test_model_loading(args.dataset, args.fold, args.trainer)
    
    if success:
        print("\n✓ Model loading test passed!")
    else:
        print("\n✗ Model loading test failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()