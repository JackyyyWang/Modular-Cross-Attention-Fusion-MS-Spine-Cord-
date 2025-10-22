#!/usr/bin/env python
"""
Clean MS Multi-Spine Challenge Inference Pipeline
Simplified and robust pipeline for MS spine lesion segmentation with missing modalities.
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
import torch
import SimpleITK as sitk
from scipy.ndimage import zoom

# Import nnUNet components
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


class MSSpineInference:
    """Simplified MS Multi-Spine Challenge inference pipeline."""
    
    def __init__(self, 
                 dataset_id: int = 88,
                 fold: int = 1,
                 trainer_name: str = "nnUNetTrainerModularFusion",
                 configuration: str = "3d_fullres",
                 checkpoint_name: str = "checkpoint_best.pth",
                 device: str = "cuda"):
        
        self.dataset_id = dataset_id
        self.dataset_name = f"Dataset{dataset_id:03d}_MSSpine"
        self.fold = fold
        self.trainer_name = trainer_name
        self.configuration = configuration
        self.checkpoint_name = checkpoint_name
        self.device = torch.device(device)
        
        # Expected modality order for nnUNet (T2, STIR, PSIR, MP2RAGE)
        self.modality_mapping = {
            "T2": "0000",
            "STIR": "0001", 
            "PSIR": "0002",
            "MP2RAGE": "0003"
        }
        
        print(f"Initialized MS Spine Inference Pipeline")
        print(f"  Dataset: {self.dataset_name}")
        print(f"  Trainer: {self.trainer_name}")
        print(f"  Configuration: {self.configuration}")
        print(f"  Device: {self.device}")
    
    def find_case_files(self, data_root: str, subject_id: str) -> Dict[str, Optional[str]]:
        """Find available modality files for a subject, prioritizing preprocessedAndRegistered."""
        files = {}
        
        # Define search locations in order of preference
        search_locations = [
            "derivatives/preprocessedAndRegistered",
            "derivatives/preprocessed", 
            "rawdata"
        ]
        
        # Extract case prefix from subject files
        case_prefix = None
        subject_dir = os.path.join(data_root, "derivatives/preprocessedAndRegistered", subject_id)
        if os.path.exists(subject_dir):
            for f in os.listdir(subject_dir):
                if f.endswith("_T2.nii.gz"):
                    case_prefix = f.replace("_T2.nii.gz", "")
                    break
        
        if case_prefix is None:
            raise ValueError(f"Could not determine case prefix for {subject_id}")
        
        print(f"  Case prefix: {case_prefix}")
        
        # Find files for each modality
        for modality in self.modality_mapping.keys():
            files[modality] = None
            filename = f"{case_prefix}_{modality}.nii.gz"
            
            # Search in order of preference
            for location in search_locations:
                filepath = os.path.join(data_root, location, subject_id, filename)
                if os.path.exists(filepath):
                    files[modality] = filepath
                    print(f"  Found {modality}: {location}")
                    break
            
            if files[modality] is None:
                print(f"  Missing {modality}")
        
        # T2 is mandatory
        if files["T2"] is None:
            raise ValueError(f"T2 modality not found for {subject_id}")
        
        return files, case_prefix
    
    def prepare_nnunet_input(self, files: Dict[str, Optional[str]], 
                           case_prefix: str, temp_dir: str) -> List[str]:
        """Convert to nnUNet format with zero-padding for missing modalities."""
        
        # Use the existing processed T2 as reference (model was trained on this space)
        t2_nii = nib.load(files["T2"])
        t2_shape = t2_nii.shape
        t2_affine = t2_nii.affine
        t2_header = t2_nii.header
        
        print(f"  Using processed T2 as input reference: {t2_shape}")
        
        input_files = []
        
        for modality, suffix in self.modality_mapping.items():
            output_file = os.path.join(temp_dir, f"{case_prefix}_{suffix}.nii.gz")
            
            if files[modality] is not None:
                # Copy existing modality (should all be in same preprocessed space)
                shutil.copy2(files[modality], output_file)
                print(f"  Copied {modality} -> nnUNet format")
            else:
                # Create zero-filled placeholder
                zero_data = np.zeros(t2_shape, dtype=np.float32)
                zero_nii = nib.Nifti1Image(zero_data, t2_affine, t2_header)
                nib.save(zero_nii, output_file)
                print(f"  Created zero placeholder for {modality}")
            
            input_files.append(output_file)
        
        return input_files
    
    def run_nnunet_prediction(self, input_files: List[str], 
                            model_folder: str, temp_dir: str) -> Tuple[str, Optional[str]]:
        """Run nnUNet prediction and return paths to results."""
        
        # Initialize predictor with conservative memory settings
        use_device = self.device.type == 'cuda'
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=use_device,  # Allow fallback to CPU if needed
            device=self.device,
            verbose=False,
            allow_tqdm=True,
            verbose_preprocessing=False
        )
        
        # Load model - pass the base model folder, not the fold subfolder
        # The predictor will automatically look for fold_X subdirectories
        if not os.path.exists(model_folder):
            raise ValueError(f"Model folder not found: {model_folder}")
        
        predictor.initialize_from_trained_model_folder(
            model_folder,
            use_folds=(self.fold,),
            checkpoint_name=self.checkpoint_name
        )
        
        print(f"  Loaded model from: {model_folder} (fold {self.fold})")
        
        # Run prediction
        # nnUNet saves predictions in the format {output_folder}/{case_name}.nii.gz
        case_name = os.path.basename(input_files[0]).replace("_0000.nii.gz", "")
        output_folder = os.path.join(temp_dir, "predictions")
        os.makedirs(output_folder, exist_ok=True)
        
        predictor.predict_from_files(
            [input_files],
            output_folder,
            save_probabilities=True,
            overwrite=True,
            num_processes_segmentation_export=1
        )
        
        # Check for the actual output files
        output_file = os.path.join(output_folder, f"{case_name}.nii.gz")
        prob_file = os.path.join(output_folder, f"{case_name}.npz")
        
        if not os.path.exists(output_file):
            raise FileNotFoundError(f"Prediction file not created: {output_file}")
        
        prob_file_exists = os.path.exists(prob_file)
        return output_file, prob_file if prob_file_exists else None
    
    def create_instance_mask_and_csv(self, prediction_path: str, 
                                   prob_path: Optional[str] = None) -> Tuple[np.ndarray, pd.DataFrame]:
        """Create instance-labeled mask and probability CSV."""
        
        # Load prediction
        pred_nii = nib.load(prediction_path)
        pred_data = pred_nii.get_fdata()
        
        # Convert to binary mask
        if pred_data.max() <= 1.0:
            binary_mask = (pred_data > 0.5).astype(np.uint8)
        else:
            binary_mask = (pred_data > 0).astype(np.uint8)
        
        # Find connected components (individual lesions)
        labeled_mask, num_labels = label(binary_mask)
        
        print(f"  Found {num_labels} lesions")
        
        if num_labels == 0:
            # No lesions found
            return labeled_mask.astype(np.uint8), pd.DataFrame(columns=['id', 'p'])
        
        # Load probability map if available
        prob_data = None
        if prob_path and os.path.exists(prob_path):
            prob_arrays = np.load(prob_path)['probabilities']
            if prob_arrays.shape[0] > 1:
                prob_data = prob_arrays[1]  # Foreground probability
                
                # Check if probability map shape matches prediction mask
                if prob_data.shape != pred_data.shape:
                    print(f"  Warning: Probability shape {prob_data.shape} != prediction shape {pred_data.shape}")
                    print(f"  Using prediction confidence instead of probability map")
                    prob_data = None
        
        # Create lesion probability CSV
        lesion_info = []
        for lesion_id in range(1, num_labels + 1):
            lesion_mask = (labeled_mask == lesion_id)
            
            if prob_data is not None:
                # Use probability map
                lesion_probs = prob_data[lesion_mask]
                avg_prob = float(np.mean(lesion_probs)) if len(lesion_probs) > 0 else 0.5
            else:
                # Use binary prediction as probability
                avg_prob = 0.9  # High confidence for detected lesions
            
            # Ensure probability is in [0, 1]
            avg_prob = np.clip(avg_prob, 0.0, 1.0)
            
            lesion_info.append({
                'label': lesion_id,  # Use 'label' to match evaluation format
                'p': avg_prob
            })
        
        lesion_df = pd.DataFrame(lesion_info)
        print(f"  Average lesion probability: {lesion_df['p'].mean():.3f}")
        
        return labeled_mask.astype(np.uint8), lesion_df
    
    def extract_numeric_id(self, case_prefix: str) -> int:
        """Extract numeric ID from case prefix for evaluation naming."""
        # Case prefix format: "11-001" -> extract "001" -> convert to int
        parts = case_prefix.split('-')
        if len(parts) >= 2:
            numeric_part = parts[-1]  # Get the last part (e.g., "001")
            return int(numeric_part)  # Convert to int (e.g., 1)
        else:
            # Fallback: try to extract numbers from the entire string
            import re
            numbers = re.findall(r'\d+', case_prefix)
            if numbers:
                return int(numbers[-1])
            else:
                raise ValueError(f"Could not extract numeric ID from case prefix: {case_prefix}")
    
    def get_reference_t2_path(self, data_root: str, subject_id: str) -> str:
        """Get the preprocessedAndRegistered T2 path for reference."""
        # Use preprocessedAndRegistered as reference (this is what we're processing)
        reg_t2_pattern = os.path.join(data_root, "derivatives/preprocessedAndRegistered", subject_id, "*_T2.nii.gz")
        reg_files = glob.glob(reg_t2_pattern)
        if reg_files:
            return reg_files[0]
        
        # Fall back to preprocessed
        prep_t2_pattern = os.path.join(data_root, "derivatives/preprocessed", subject_id, "*_T2.nii.gz") 
        prep_files = glob.glob(prep_t2_pattern)
        if prep_files:
            return prep_files[0]
        
        # Fall back to rawdata
        raw_t2_pattern = os.path.join(data_root, "rawdata", subject_id, "*_T2.nii.gz")
        raw_files = glob.glob(raw_t2_pattern)
        if raw_files:
            return raw_files[0]
        
        raise ValueError(f"Could not find T2 reference file for {subject_id}")
    
    def resample_to_reference_simple(self, source_nii: nib.Nifti1Image, ref_nii: nib.Nifti1Image) -> np.ndarray:
        """Simple resampling using scipy zoom (for preprocessing input files)."""
        source_data = source_nii.get_fdata()
        source_shape = source_data.shape
        target_shape = ref_nii.shape
        
        if source_shape == target_shape:
            return source_data
        
        # Calculate zoom factors for each dimension
        zoom_factors = [target_shape[i] / source_shape[i] for i in range(3)]
        
        # Resample using scipy zoom with nearest neighbor
        resampled_data = zoom(source_data, zoom_factors, order=0)  # order=0 for nearest neighbor
        
        return resampled_data
    
    def resample_to_reference(self, pred_nii: nib.Nifti1Image, ref_nii: nib.Nifti1Image) -> np.ndarray:
        """Resample prediction to reference image space using simple scipy zoom."""
        
        pred_data = pred_nii.get_fdata()
        pred_shape = pred_data.shape
        target_shape = ref_nii.shape
        
        if pred_shape == target_shape:
            return pred_data
        
        print(f"    Resampling from {pred_shape} to {target_shape}")
        
        # Calculate zoom factors for each dimension
        zoom_factors = [target_shape[i] / pred_shape[i] for i in range(3)]
        
        # Resample using scipy zoom with nearest neighbor for segmentation
        resampled_data = zoom(pred_data, zoom_factors, order=0)  # order=0 for nearest neighbor
        
        # Ensure exact target shape (zoom might be slightly off due to rounding)
        if resampled_data.shape != target_shape:
            print(f"    Adjusting shape from {resampled_data.shape} to {target_shape}")
            # Pad or crop to exact target shape
            result = np.zeros(target_shape, dtype=resampled_data.dtype)
            
            # Calculate slice indices for copying
            slices = []
            for i in range(3):
                end_idx = min(resampled_data.shape[i], target_shape[i])
                slices.append(slice(0, end_idx))
            
            result[tuple(slices)] = resampled_data[tuple(slices)]
            resampled_data = result
        
        return resampled_data
    
    def create_instance_mask_from_data(self, pred_data: np.ndarray, 
                                     prob_path: Optional[str] = None) -> Tuple[np.ndarray, pd.DataFrame]:
        """Create instance-labeled mask and probability CSV from prediction data."""
        
        # Convert to binary mask
        if pred_data.max() <= 1.0:
            binary_mask = (pred_data > 0.5).astype(np.uint8)
        else:
            binary_mask = (pred_data > 0).astype(np.uint8)
        
        # Find connected components (individual lesions)
        labeled_mask, num_labels = label(binary_mask)
        
        print(f"  Found {num_labels} lesions")
        
        if num_labels == 0:
            # No lesions found
            return labeled_mask.astype(np.uint8), pd.DataFrame(columns=['label', 'p'])
        
        # For resampled data, we can't use the original probability map due to shape mismatch
        # Use prediction confidence instead
        lesion_info = []
        for lesion_id in range(1, num_labels + 1):
            lesion_mask = (labeled_mask == lesion_id)
            
            # Calculate average prediction value for this lesion
            lesion_values = pred_data[lesion_mask]
            if len(lesion_values) > 0:
                avg_prob = float(np.mean(lesion_values))
                # If prediction was binary, use high confidence
                if pred_data.max() <= 1.0:
                    avg_prob = max(avg_prob, 0.8)  # Minimum confidence for detected lesions
                else:
                    avg_prob = 0.9  # High confidence for thresholded detections
            else:
                avg_prob = 0.8  # Default confidence
            
            # Ensure probability is in [0, 1]
            avg_prob = np.clip(avg_prob, 0.0, 1.0)
            
            lesion_info.append({
                'label': lesion_id,
                'p': avg_prob
            })
        
        lesion_df = pd.DataFrame(lesion_info)
        print(f"  Average lesion probability: {lesion_df['p'].mean():.3f}")
        
        return labeled_mask.astype(np.uint8), lesion_df
    
    def predict_single_case(self, data_root: str, subject_id: str, 
                          model_folder: str, output_dir: str) -> Dict:
        """Run prediction on a single case."""
        
        print(f"\nProcessing {subject_id}...")
        
        # Find input files
        files, case_prefix = self.find_case_files(data_root, subject_id)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Prepare nnUNet input (using preprocessedAndRegistered space)
            input_files = self.prepare_nnunet_input(files, case_prefix, temp_dir)
            
            # Run prediction
            print("  Running nnUNet prediction...")
            pred_path, prob_path = self.run_nnunet_prediction(input_files, model_folder, temp_dir)
            
            # Load prediction (nnUNet should output in same space as input)
            print("  Loading prediction results...")
            pred_nii = nib.load(pred_path)
            print(f"  Prediction shape: {pred_nii.shape}, spacing: {pred_nii.header.get_zooms()}")
            
            # Get reference T2 (should match the input we used)
            reference_t2_path = self.get_reference_t2_path(data_root, subject_id)
            reference_t2_nii = nib.load(reference_t2_path)
            print(f"  Reference T2 shape: {reference_t2_nii.shape}, spacing: {reference_t2_nii.header.get_zooms()}")
            
            # Verify nnUNet output is in correct space
            if (pred_nii.shape == reference_t2_nii.shape and 
                np.allclose(pred_nii.affine, reference_t2_nii.affine)):
                print("  ✓ Prediction matches reference T2 space")
                final_reference = reference_t2_nii
                pred_data_final = pred_nii.get_fdata()
            else:
                print(f"  Warning: nnUNet output shape/affine mismatch")
                print(f"    Prediction: {pred_nii.shape}, Reference: {reference_t2_nii.shape}")
                # Use prediction as-is and reference its properties
                final_reference = pred_nii
                pred_data_final = pred_nii.get_fdata()
            
            # Create instance mask and CSV
            print("  Creating instance mask and CSV...")
            instance_mask, lesion_df = self.create_instance_mask_from_data(pred_data_final, prob_path)
            
            # Extract numeric ID for evaluation naming
            numeric_id = self.extract_numeric_id(case_prefix)
            
            # Save results
            os.makedirs(output_dir, exist_ok=True)
            
            # Save instance mask with same properties as final reference
            mask_nii = nib.Nifti1Image(instance_mask, final_reference.affine, final_reference.header)
            mask_path = os.path.join(output_dir, f"{numeric_id}.nii.gz")
            nib.save(mask_nii, mask_path)
            
            # Save CSV with evaluation format
            csv_path = os.path.join(output_dir, f"{numeric_id}.csv")
            lesion_df.to_csv(csv_path, index=False)
            
            print(f"  Saved results: {numeric_id}.nii.gz, {numeric_id}.csv")
            
            return {
                'subject_id': subject_id,
                'case_prefix': case_prefix,
                'numeric_id': numeric_id,
                'num_lesions': len(lesion_df),
                'mask_path': mask_path,
                'csv_path': csv_path,
                'available_modalities': [m for m, f in files.items() if f is not None]
            }
    
    def predict_all_cases(self, data_root: str, model_folder: str, 
                         output_root: str) -> List[Dict]:
        """Run prediction on all cases in the dataset."""
        
        print(f"Starting batch inference...")
        print(f"Data root: {data_root}")
        print(f"Model folder: {model_folder}")
        print(f"Output root: {output_root}")
        
        # Find all subjects
        preprocessed_dir = os.path.join(data_root, "derivatives/preprocessedAndRegistered")
        if not os.path.exists(preprocessed_dir):
            raise ValueError(f"Preprocessed directory not found: {preprocessed_dir}")
        
        subjects = [d for d in os.listdir(preprocessed_dir) 
                   if d.startswith("sub-") and os.path.isdir(os.path.join(preprocessed_dir, d))]
        subjects = sorted(subjects)
        
        print(f"Found {len(subjects)} subjects: {subjects[:5]}{'...' if len(subjects) > 5 else ''}")
        
        os.makedirs(output_root, exist_ok=True)
        
        results = []
        failed_cases = []
        
        for i, subject_id in enumerate(subjects):
            try:
                case_output_dir = os.path.join(output_root, subject_id)
                result = self.predict_single_case(data_root, subject_id, model_folder, case_output_dir)
                results.append(result)
                
                print(f"✓ [{i+1}/{len(subjects)}] {subject_id}: {result['num_lesions']} lesions")
                
            except Exception as e:
                print(f"✗ [{i+1}/{len(subjects)}] {subject_id}: Failed - {str(e)}")
                failed_cases.append(subject_id)
                continue
        
        # Save summary
        summary = {
            'total_cases': len(subjects),
            'successful': len(results),
            'failed': len(failed_cases),
            'failed_cases': failed_cases,
            'results': results
        }
        
        import json
        summary_path = os.path.join(output_root, "inference_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\nBatch inference completed!")
        print(f"Successful: {len(results)}/{len(subjects)}")
        print(f"Summary saved to: {summary_path}")
        
        # Create evaluation-ready structure
        if results:
            self.create_evaluation_structure(output_root, results)
        
        return results
    
    def create_evaluation_structure(self, output_root: str, results: List[Dict]):
        """Create evaluation structure compatible with the evaluation script."""
        eval_dir = os.path.join(output_root, "evaluation")
        pred_dir = os.path.join(eval_dir, "pred")
        os.makedirs(pred_dir, exist_ok=True)
        
        print(f"\nCreating evaluation structure...")
        
        for result in results:
            numeric_id = result['numeric_id']
            
            # Copy prediction files to evaluation structure
            src_mask = result['mask_path']
            src_csv = result['csv_path']
            
            dst_mask = os.path.join(pred_dir, f"{numeric_id}.nii.gz")
            dst_csv = os.path.join(pred_dir, f"{numeric_id}.csv")
            
            if os.path.exists(src_mask):
                shutil.copy2(src_mask, dst_mask)
            if os.path.exists(src_csv):
                shutil.copy2(src_csv, dst_csv)
            
            print(f"  {result['subject_id']} -> {numeric_id}.nii.gz, {numeric_id}.csv")
        
        print(f"Evaluation structure created in: {eval_dir}")
        print(f"Use this path as input to the evaluation script:")
        print(f"  python msmultispineevaluation/main.py -p {pred_dir} -c {pred_dir} -o {eval_dir}/results")


def main():
    parser = argparse.ArgumentParser(description="MS Multi-Spine Challenge Inference Pipeline")
    
    parser.add_argument('-d', '--data_root', required=True,
                      help='Path to MS MultiSpine dataset root')
    parser.add_argument('-m', '--model_folder', required=True,
                      help='Path to trained nnUNet model folder')
    parser.add_argument('-o', '--output_dir', required=True,
                      help='Path to output directory')
    
    parser.add_argument('--subject', type=str,
                      help='Process single subject (e.g., sub-001)')
    parser.add_argument('--fold', type=int, default=1,
                      help='Model fold to use (default: 1)')
    parser.add_argument('--trainer', default='nnUNetTrainerModularFusion',
                      help='Trainer name (default: nnUNetTrainerModularFusion)')
    parser.add_argument('--checkpoint', default='checkpoint_best.pth',
                      help='Checkpoint name (default: checkpoint_best.pth)')
    parser.add_argument('--device', default='cuda',
                      help='Device to use (default: cuda)')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = MSSpineInference(
        fold=args.fold,
        trainer_name=args.trainer,
        checkpoint_name=args.checkpoint,
        device=args.device
    )
    
    if args.subject:
        # Single case inference
        result = pipeline.predict_single_case(
            args.data_root, args.subject, args.model_folder, 
            os.path.join(args.output_dir, args.subject)
        )
        print(f"\nResults for {args.subject}:")
        print(f"  Lesions detected: {result['num_lesions']}")
        print(f"  Available modalities: {result['available_modalities']}")
        print(f"  Outputs: {result['mask_path']}, {result['csv_path']}")
    else:
        # Batch inference
        results = pipeline.predict_all_cases(
            args.data_root, args.model_folder, args.output_dir
        )


if __name__ == "__main__":
    main()