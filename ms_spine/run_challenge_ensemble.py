"""
MS Multi-Spine Challenge Ensemble Inference Process
Main inference script for the MS Multi-Spine Challenge using ensemble nnUNet.
Combines ModalityPrompt (5 folds) + ModularFusion (1 fold) for best performance.
"""

import os
import sys
import argparse
import tempfile
import shutil
import numpy as np
import nibabel as nib
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import re
import glob
from scipy.ndimage import label
import warnings
warnings.filterwarnings("ignore")

# Import the local listing function
from .listing_inputs import listing_input_files, EXPECTED_PATHS_PATTERNS

# Import our ensemble inference pipeline
from .inference_ensemble import MSSpineEnsembleInference


class ChallengeEnsembleInferenceWrapper:
    """Wrapper for our ensemble inference pipeline to match challenge requirements."""
    
    def __init__(self, model_root: Optional[str] = None, device: str = "cuda"):
        # Initialize with ensemble approach (best performing)
        self.pipeline = MSSpineEnsembleInference(
            dataset_id=88,
            device=device  # Will fallback to CPU if needed
        )
        
        # Model path resolution
        resolved_root = model_root or os.environ.get("nnUNet_results")
        if resolved_root is None:
            raise ValueError(
                "Model root is not provided. Set --model-root or export the nnUNet_results environment variable."
            )
        self.model_folder = resolved_root
        print(f"Using model root: {resolved_root}")
        
        print(f"Ensemble models:")
        for i, config in enumerate(self.pipeline.ensemble_configs):
            print(f"  {i+1}. {config['trainer']} - folds {config['folds']} (weight: {config['weight']})")
    
    def parse_challenge_input(self, input_folder: str) -> Dict[str, str]:
        """Parse challenge input folder structure to extract case information."""
        
        # Use the provided listing function to get file paths
        parsed_list = listing_input_files(input_folder)
        
        print("Challenge input files found:")
        for i, pattern_name in enumerate(EXPECTED_PATHS_PATTERNS):
            print(f"  {pattern_name}: {parsed_list[i]}")
        
        # Find the subject ID from any available file
        subject_id = None
        case_prefix = None
        
        for file_path in parsed_list:
            if file_path is not None:
                # Extract subject ID and case prefix from filename
                filename = os.path.basename(file_path)
                # Pattern: XX-XXX_MODALITY.nii.gz
                match = re.match(r'(\d{2}-\d{3})_(\w+)\.nii\.gz', filename)
                if match:
                    case_prefix = match.group(1)
                    # Extract subject from path: .../sub-XXX/...
                    path_parts = file_path.split(os.sep)
                    for part in path_parts:
                        if part.startswith('sub-'):
                            subject_id = part
                            break
                    break
        
        if subject_id is None or case_prefix is None:
            raise ValueError(f"Could not extract subject ID and case prefix from input folder: {input_folder}")
        
        print(f"Detected subject: {subject_id}, case prefix: {case_prefix}")
        
        return {
            'subject_id': subject_id,
            'case_prefix': case_prefix,
            'parsed_files': parsed_list
        }
    
    def create_temp_dataset_structure(self, input_folder: str, temp_dir: str, case_info: Dict) -> str:
        """Create temporary dataset structure compatible with our pipeline."""
        
        # Create directory structure: data_root/derivatives/preprocessedAndRegistered/subject_id/
        data_root = os.path.join(temp_dir, "ms_dataset")
        target_dir = os.path.join(data_root, "derivatives", "preprocessedAndRegistered", case_info['subject_id'])
        os.makedirs(target_dir, exist_ok=True)
        
        # Also create rawdata and preprocessed directories for completeness
        os.makedirs(os.path.join(data_root, "rawdata", case_info['subject_id']), exist_ok=True)
        os.makedirs(os.path.join(data_root, "derivatives", "preprocessed", case_info['subject_id']), exist_ok=True)
        
        # Copy files to the appropriate locations
        parsed_files = case_info['parsed_files']
        
        # Map pattern indices to our modalities
        modality_map = {
            'T2': [0, 4, 8],      # rawdata/T2, preprocessed/T2, preprocessedAndRegistered/T2
            'STIR': [1, 5, 9],    # rawdata/STIR, preprocessed/STIR, preprocessedAndRegistered/STIR  
            'PSIR': [2, 6, 10],   # rawdata/PSIR, preprocessed/PSIR, preprocessedAndRegistered/PSIR
            'MP2RAGE': [3, 7, 11] # rawdata/MP2RAGE, preprocessed/MP2RAGE, preprocessedAndRegistered/MP2RAGE
        }
        
        # Copy available files, prioritizing preprocessedAndRegistered
        for modality, indices in modality_map.items():
            file_copied = False
            
            # Try preprocessedAndRegistered first (index 2 in each group)
            for idx in reversed(indices):  # Try in reverse order (preprocessedAndRegistered first)
                if idx < len(parsed_files) and parsed_files[idx] is not None:
                    src_file = parsed_files[idx]
                    dst_file = os.path.join(target_dir, f"{case_info['case_prefix']}_{modality}.nii.gz")
                    shutil.copy2(src_file, dst_file)
                    print(f"  Copied {modality}: {os.path.basename(src_file)} -> {dst_file}")
                    file_copied = True
                    break
            
            if not file_copied and modality != 'T2':
                print(f"  Missing {modality} (will be zero-padded)")
            elif not file_copied and modality == 'T2':
                raise ValueError("T2 modality is required but not found")
        
        return data_root
    
    def run_inference(self, input_folder: str, output_folder: str):
        """Run the complete ensemble inference pipeline."""
        
        print(f"MS Multi-Spine Challenge Ensemble Inference")
        print(f"Input folder: {input_folder}")
        print(f"Output folder: {output_folder}")
        
        # Parse challenge input
        case_info = self.parse_challenge_input(input_folder)
        
        # Create output directory
        os.makedirs(output_folder, exist_ok=True)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create temporary dataset structure
            data_root = self.create_temp_dataset_structure(input_folder, temp_dir, case_info)
            
            # Create temporary output for our pipeline
            temp_output = os.path.join(temp_dir, "temp_output")
            os.makedirs(temp_output, exist_ok=True)
            
            # Run our ensemble inference pipeline
            print(f"\nRunning ensemble nnUNet inference...")
            print(f"Models: ModalityPrompt (5 folds) + ModularFusion (1 fold)")
            
            try:
                result = self.pipeline.predict_single_case(
                    data_root=data_root,
                    subject_id=case_info['subject_id'],
                    model_folder=self.model_folder,
                    output_dir=temp_output
                )
                
                print(f"Ensemble inference completed: {result['num_lesions']} lesions detected")
                
                # Convert to challenge format
                self.convert_to_challenge_format(temp_output, output_folder, case_info, input_folder)
                
            except Exception as e:
                print(f"Ensemble inference failed: {str(e)}")
                # Create empty outputs for challenge compliance
                self.create_empty_outputs(output_folder, input_folder)
                raise
    
    def convert_to_challenge_format(self, temp_output: str, output_folder: str, 
                                  case_info: Dict, input_folder: str):
        """Convert our output format to challenge requirements."""
        
        # Find our output files (should be named with numeric ID)
        mask_files = glob.glob(os.path.join(temp_output, "*.nii.gz"))
        csv_files = glob.glob(os.path.join(temp_output, "*.csv"))
        
        if not mask_files or not csv_files:
            print("Warning: No output files found, creating empty outputs")
            self.create_empty_outputs(output_folder, input_folder)
            return
        
        # Use the first files found
        src_mask = mask_files[0]
        src_csv = csv_files[0]
        
        # Challenge requires specific names
        dst_mask = os.path.join(output_folder, "prediction_map.nii.gz")
        dst_csv = os.path.join(output_folder, "prediction_proba.csv")
        
        # Copy mask file
        shutil.copy2(src_mask, dst_mask)
        print(f"Saved prediction mask: {dst_mask}")
        
        # Convert CSV format (our format: 'label,p' -> challenge format: 'id,p')
        df = pd.read_csv(src_csv)
        if 'label' in df.columns:
            df = df.rename(columns={'label': 'id'})
        df.to_csv(dst_csv, index=False)
        print(f"Saved prediction CSV: {dst_csv}")
        
        # Show ensemble statistics
        mask_nii = nib.load(dst_mask)
        mask_data = mask_nii.get_fdata()
        unique_labels = np.unique(mask_data[mask_data > 0])
        
        print(f"Ensemble results:")
        print(f"  Total lesions: {len(unique_labels)}")
        print(f"  Lesion IDs: {list(unique_labels)}")
        if len(df) > 0:
            print(f"  Probability range: {df['p'].min():.3f} - {df['p'].max():.3f}")
            print(f"  Mean probability: {df['p'].mean():.3f}")
        
        # Verify outputs match rawdata T2 space
        self.verify_challenge_compliance(input_folder, output_folder)
    
    def create_empty_outputs(self, output_folder: str, input_folder: str):
        """Create empty outputs that match challenge format."""
        
        print("Creating empty challenge-compliant outputs...")
        
        # Find rawdata T2 file for reference
        parsed_files = listing_input_files(input_folder)
        rawdata_t2 = None
        
        for i, pattern in enumerate(EXPECTED_PATHS_PATTERNS):
            if 'rawdata' in pattern and 'T2' in pattern and parsed_files[i] is not None:
                rawdata_t2 = parsed_files[i]
                break
        
        if rawdata_t2 is None:
            raise ValueError("Could not find rawdata T2 for reference")
        
        # Create empty mask matching rawdata T2
        t2_nii = nib.load(rawdata_t2)
        empty_mask = np.zeros(t2_nii.shape, dtype=np.uint8)
        mask_nii = nib.Nifti1Image(empty_mask, t2_nii.affine, t2_nii.header)
        
        mask_path = os.path.join(output_folder, "prediction_map.nii.gz")
        nib.save(mask_nii, mask_path)
        
        # Create empty CSV
        empty_df = pd.DataFrame(columns=['id', 'p'])
        csv_path = os.path.join(output_folder, "prediction_proba.csv")
        empty_df.to_csv(csv_path, index=False)
        
        print(f"Created empty outputs: {mask_path}, {csv_path}")
    
    def verify_challenge_compliance(self, input_folder: str, output_folder: str):
        """Verify outputs match challenge requirements."""
        
        try:
            # Find rawdata T2
            parsed_files = listing_input_files(input_folder)
            rawdata_t2 = None
            
            for i, pattern in enumerate(EXPECTED_PATHS_PATTERNS):
                if 'rawdata' in pattern and 'T2' in pattern and parsed_files[i] is not None:
                    rawdata_t2 = parsed_files[i]
                    break
            
            if rawdata_t2 is None:
                print("Warning: Could not find rawdata T2 for verification")
                return
            
            # Load reference and prediction
            ref_nii = nib.load(rawdata_t2)
            pred_path = os.path.join(output_folder, "prediction_map.nii.gz")
            
            if not os.path.exists(pred_path):
                print("Warning: Prediction file not found")
                return
                
            pred_nii = nib.load(pred_path)
            
            # Check compliance
            print("\nChallenge Compliance Check:")
            print(f"  Reference shape: {ref_nii.shape}")
            print(f"  Prediction shape: {pred_nii.shape}")
            print(f"  Shapes match: {ref_nii.shape == pred_nii.shape}")
            print(f"  Affines match: {np.allclose(ref_nii.affine, pred_nii.affine)}")
            
            # Check data types and values
            pred_data = pred_nii.get_fdata()
            print(f"  Data range: {pred_data.min()} - {pred_data.max()}")
            print(f"  Integer values: {np.all(pred_data == pred_data.astype(int))}")
            print(f"  Background voxels (0): {(pred_data == 0).sum()}")
            print(f"  Lesion voxels (>0): {(pred_data > 0).sum()}")
            
        except Exception as e:
            print(f"Compliance check failed: {e}")


def main(args):
    """Main entry point for challenge ensemble inference."""
    
    # Initialize challenge wrapper
    try:
        wrapper = ChallengeEnsembleInferenceWrapper(
            model_root=args.model_root,
            device=args.device
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)
    
    # Run inference
    wrapper.run_inference(args.input_folder, args.output_folder)
    
    print(f"\nEnsemble inference completed!")
    print(f"Outputs saved to: {args.output_folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MS Multi-Spine Challenge Ensemble Inference Process"
    )
    parser.add_argument('-i', '--input_folder', required=True, 
                      help="Path to the input folder containing pipeline inputs.")
    parser.add_argument('-o', '--output_folder', required=True, 
                      help="Path to the output folder for pipeline outputs.")
    parser.add_argument('--model-root', default=None,
                        help="Root directory containing nnUNet_results (defaults to $nnUNet_results).")
    parser.add_argument('--device', default="cuda",
                        help="Torch device string (e.g. 'cuda', 'cuda:0', or 'cpu').")
    
    args = parser.parse_args()
    
    main(args)
