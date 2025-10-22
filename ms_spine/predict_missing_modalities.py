#!/usr/bin/env python
"""
Simplified prediction script that handles missing modalities by creating
a proper input folder structure for nnUNet's standard prediction
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path
import numpy as np
import nibabel as nib
from collections import defaultdict


def prepare_multimodal_input(input_folder: str, temp_folder: str, num_modalities: int = 4):
    """
    Prepare input folder with proper structure for nnUNet prediction.
    Handles missing modalities by creating zero-filled placeholders.
    """
    # Group files by case
    files = [f for f in os.listdir(input_folder) if f.endswith('.nii.gz')]
    cases = defaultdict(dict)
    
    for f in files:
        # Extract case name and modality index
        parts = f.replace('.nii.gz', '').split('_')
        if len(parts) >= 2 and parts[-1].isdigit() and len(parts[-1]) == 4:
            case_name = '_'.join(parts[:-1])
            modality_idx = int(parts[-1])
            cases[case_name][modality_idx] = os.path.join(input_folder, f)
    
    # Process each case
    processed_cases = []
    for case_name, case_files in cases.items():
        # Check if T2 (modality 0000) exists
        if 0 not in case_files:
            print(f"Warning: Skipping case {case_name} - missing mandatory T2 modality")
            continue
            
        # Load T2 as reference
        t2_nii = nib.load(case_files[0])
        t2_shape = t2_nii.shape
        t2_affine = t2_nii.affine
        t2_header = t2_nii.header
        
        # Create case folder
        case_folder = os.path.join(temp_folder, case_name)
        os.makedirs(case_folder, exist_ok=True)
        
        # Process each modality
        for mod_idx in range(num_modalities):
            output_file = os.path.join(case_folder, f"{case_name}_{mod_idx:04d}.nii.gz")
            
            if mod_idx in case_files:
                # Copy existing modality
                shutil.copy2(case_files[mod_idx], output_file)
            else:
                # Create zero-filled placeholder with same geometry as T2
                zero_data = np.zeros(t2_shape, dtype=np.float32)
                zero_nii = nib.Nifti1Image(zero_data, t2_affine, t2_header)
                nib.save(zero_nii, output_file)
                
        processed_cases.append(case_name)
        
    return processed_cases


def main():
    parser = argparse.ArgumentParser(
        description="Predict MS lesions using nnUNet with missing modality support"
    )
    
    parser.add_argument('-i', '--input', type=str, required=True,
                        help='Input folder containing multi-modal .nii.gz files')
    parser.add_argument('-o', '--output', type=str, required=True,
                        help='Output folder for predictions')
    parser.add_argument('-d', '--dataset', type=int, required=True,
                        help='Dataset ID (e.g., 88)')
    parser.add_argument('-f', '--fold', type=int, default=0,
                        help='Fold to use (default: 0)')
    parser.add_argument('-tr', '--trainer', type=str, default='nnUNetTrainerModularFusion',
                        help='Trainer name (default: nnUNetTrainerModularFusion)')
    parser.add_argument('-c', '--config', type=str, default='3d_fullres',
                        help='Configuration (default: 3d_fullres)')
    parser.add_argument('-chk', '--checkpoint', type=str, default='checkpoint_best.pth',
                        help='Checkpoint to use (default: checkpoint_best.pth)')
    parser.add_argument('--disable_tta', action='store_true',
                        help='Disable test time augmentation')
    parser.add_argument('--save_npz', action='store_true',
                        help='Save softmax probabilities')
    
    args = parser.parse_args()
    
    # Create temporary directory for processed input
    with tempfile.TemporaryDirectory() as temp_dir:
        print(f"Preparing input data with missing modality handling...")
        processed_cases = prepare_multimodal_input(args.input, temp_dir, num_modalities=4)
        print(f"Prepared {len(processed_cases)} cases")
        
        # Build nnUNet command
        cmd_parts = [
            "nnUNetv2_predict",
            "-i", temp_dir,
            "-o", args.output,
            "-d", str(args.dataset),
            "-c", args.config,
            "-f", str(args.fold),
            "-tr", args.trainer,
            "-chk", args.checkpoint
        ]
        
        if args.disable_tta:
            cmd_parts.append("--disable_tta")
            
        if args.save_npz:
            cmd_parts.append("--save_npz")
            
        # Run prediction
        cmd = " ".join(cmd_parts)
        print(f"\nRunning command:\n{cmd}\n")
        os.system(cmd)
        
    print("\nPrediction complete!")


if __name__ == "__main__":
    main()