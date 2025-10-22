#!/usr/bin/env python3
"""
MS Multi-Spine Challenge Ensemble Inference
Combines ModalityPrompt (5 folds) + ModularFusion (1 fold) predictions
"""

import os
import sys
import tempfile
import shutil
import argparse
import numpy as np
import nibabel as nib
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import glob
from scipy.ndimage import label
import warnings
warnings.filterwarnings("ignore")
import torch

# Import nnUNet components
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

class MSSpineEnsembleInference:
    """Ensemble inference combining multiple nnUNet models."""
    
    def __init__(self, dataset_id: int = 88, device: str = "cuda"):
        self.dataset_id = dataset_id
        self.dataset_name = f"Dataset{dataset_id:03d}_MSSpine"
        self.device = torch.device(device)
        
        # Model configurations for ensemble
        self.ensemble_configs = [
            {
                'trainer': 'nnUNetTrainerModalityPrompt',
                'folds': [0, 1, 2, 3, 4],  # All 5 folds
                'weight': 1.0,  # Equal weight initially
                'configuration': '3d_fullres',
                'checkpoint_name': 'checkpoint_best.pth'
            },
            {
                'trainer': 'nnUNetTrainerModularFusion', 
                'folds': [1],  # Only fold 1 available
                'weight': 1.0,  # Equal weight initially
                'configuration': '3d_fullres',
                'checkpoint_name': 'checkpoint_best.pth'
            }
        ]
        
        print(f"Ensemble configuration:")
        for i, config in enumerate(self.ensemble_configs):
            print(f"  Model {i+1}: {config['trainer']} - folds {config['folds']}")
    
    def predict_single_case(self, data_root: str, subject_id: str, 
                          model_folder: str, output_dir: str) -> Dict:
        """Run ensemble prediction on a single case using nnUNetPredictor directly."""
        
        print(f"\nRunning ensemble inference for {subject_id}")
        
        # Create output directory 
        os.makedirs(output_dir, exist_ok=True)
        
        # Find case files in preprocessedAndRegistered
        case_dir = os.path.join(data_root, "derivatives", "preprocessedAndRegistered", subject_id)
        if not os.path.exists(case_dir):
            raise FileNotFoundError(f"Case directory not found: {case_dir}")
        
        # Find case prefix from available files
        files = glob.glob(os.path.join(case_dir, "*.nii.gz"))
        if not files:
            raise FileNotFoundError(f"No .nii.gz files found in {case_dir}")
        
        # Extract case prefix (e.g., "01-001" from "01-001_T2.nii.gz")
        case_prefix = None
        for file in files:
            basename = os.path.basename(file)
            if "_T2.nii.gz" in basename:
                case_prefix = basename.replace("_T2.nii.gz", "")
                break
        
        if case_prefix is None:
            raise ValueError(f"Could not find T2 file to extract case prefix in {case_dir}")
        
        # Extract subject_id from case_prefix (part after dash: "01-001" -> "001")
        if "-" in case_prefix:
            subject_suffix = case_prefix.split("-")[1]  # "01-001" -> "001"
        else:
            subject_suffix = case_prefix  # Fallback if no dash
        
        print(f"  Case prefix: {case_prefix}")
        print(f"  Subject suffix: {subject_suffix} (for output naming)")
        
        # Prepare nnUNet input format
        temp_input_dir = os.path.join(output_dir, "temp_nnunet_input")
        os.makedirs(temp_input_dir, exist_ok=True)
        
        files_dict = self._prepare_nnunet_input(case_dir, case_prefix, temp_input_dir)
        
        # Get list of input files for nnUNet
        input_files = []
        for modality, nnunet_id in [("T2", "0000"), ("STIR", "0001"), ("PSIR", "0002"), ("MP2RAGE", "0003")]:
            input_file = os.path.join(temp_input_dir, f"{case_prefix}_{nnunet_id}.nii.gz")
            input_files.append(input_file)
        
        # Store probability arrays for ensemble
        probability_arrays = []
        weights = []
        
        try:
            # Run prediction for each model configuration
            for i, config in enumerate(self.ensemble_configs):
                print(f"\n  Running {config['trainer']} folds {config['folds']}...")
                
                # Create model folder path
                trainer_folder = os.path.join(
                    model_folder, 
                    self.dataset_name,
                    f"{config['trainer']}__nnUNetPlans__{config['configuration']}"
                )
                
                if not os.path.exists(trainer_folder):
                    print(f"    ✗ Model folder not found: {trainer_folder}")
                    continue
                
                try:
                    # Run prediction for each fold in this configuration
                    config_probabilities = []
                    
                    for fold in config['folds']:
                        print(f"    Processing fold {fold}...")
                        
                        # Clear GPU cache before each fold
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                        predictor = None
                        try:
                            # Create predictor with conservative memory settings
                            use_device = (self.device.type == 'cuda' and torch.cuda.is_available())
                            
                            predictor = nnUNetPredictor(
                                tile_step_size=0.5,
                                use_gaussian=True,
                                use_mirroring=True,
                                perform_everything_on_device=use_device,
                                device=self.device,
                                verbose=False,
                                allow_tqdm=False,
                                verbose_preprocessing=False
                            )
                            
                            # Initialize predictor with specific fold
                            predictor.initialize_from_trained_model_folder(
                                trainer_folder,
                                use_folds=(fold,),
                                checkpoint_name=config['checkpoint_name']
                            )
                            
                            # Create temporary output for this fold
                            fold_output_dir = os.path.join(output_dir, f"temp_fold_{i}_{fold}")
                            os.makedirs(fold_output_dir, exist_ok=True)
                            
                            # Run prediction
                            predictor.predict_from_files(
                                [input_files],
                                fold_output_dir,
                                save_probabilities=True,
                                overwrite=True,
                                num_processes_segmentation_export=1
                            )
                            
                            # Load probabilities
                            prob_file = os.path.join(fold_output_dir, f"{case_prefix}.npz")
                            if os.path.exists(prob_file):
                                prob_data = np.load(prob_file)['probabilities'].astype(np.float32)
                                config_probabilities.append(prob_data)
                                print(f"    ✓ Fold {fold}: shape {prob_data.shape}")
                            else:
                                print(f"    ✗ Fold {fold}: NPZ file not found")
                            
                            # Clean up fold output
                            if os.path.exists(fold_output_dir):
                                shutil.rmtree(fold_output_dir)
                            
                        except torch.cuda.OutOfMemoryError:
                            print(f"    ⚠ Fold {fold}: CUDA OOM, trying CPU...")
                            
                            # Clear GPU memory
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            
                            # Retry with CPU
                            try:
                                cpu_device = torch.device('cpu')
                                predictor = nnUNetPredictor(
                                    tile_step_size=0.5,
                                    use_gaussian=True,
                                    use_mirroring=True,
                                    perform_everything_on_device=False,
                                    device=cpu_device,
                                    verbose=False,
                                    allow_tqdm=False,
                                    verbose_preprocessing=False
                                )
                                
                                predictor.initialize_from_trained_model_folder(
                                    trainer_folder,
                                    use_folds=(fold,),
                                    checkpoint_name=config['checkpoint_name']
                                )
                                
                                fold_output_dir = os.path.join(output_dir, f"temp_fold_{i}_{fold}")
                                os.makedirs(fold_output_dir, exist_ok=True)
                                
                                predictor.predict_from_files(
                                    [input_files],
                                    fold_output_dir,
                                    save_probabilities=True,
                                    overwrite=True,
                                    num_processes_segmentation_export=1
                                )
                                
                                prob_file = os.path.join(fold_output_dir, f"{case_prefix}.npz")
                                if os.path.exists(prob_file):
                                    prob_data = np.load(prob_file)['probabilities'].astype(np.float32)
                                    config_probabilities.append(prob_data)
                                    print(f"    ✓ Fold {fold}: shape {prob_data.shape} (CPU)")
                                else:
                                    print(f"    ✗ Fold {fold}: NPZ file not found (CPU)")
                                
                                if os.path.exists(fold_output_dir):
                                    shutil.rmtree(fold_output_dir)
                                    
                            except Exception as cpu_e:
                                print(f"    ✗ Fold {fold}: CPU fallback failed: {str(cpu_e)}")
                        
                        except Exception as e:
                            print(f"    ✗ Fold {fold}: Failed: {str(e)}")
                        
                        finally:
                            # Ensure predictor is cleaned up
                            if predictor is not None:
                                try:
                                    del predictor
                                except:
                                    pass
                            
                            # Clear GPU cache after each fold
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    
                    if config_probabilities:
                        # Average probabilities across folds for this configuration
                        config_avg = np.mean(config_probabilities, axis=0)
                        probability_arrays.append(config_avg)
                        weights.append(config['weight'])
                        print(f"    ✓ {config['trainer']}: {len(config_probabilities)} folds averaged")
                    else:
                        print(f"    ✗ {config['trainer']}: No successful predictions")
                
                except Exception as e:
                    print(f"    ✗ {config['trainer']} failed: {str(e)}")
                    continue
            
            if not probability_arrays:
                raise RuntimeError("No successful predictions obtained from any model")
            
            print(f"\n  Ensembling {len(probability_arrays)} model configurations...")
            
            # Ensemble the probability arrays
            ensemble_probabilities = self._ensemble_probability_arrays(probability_arrays, weights)
            
            # Convert ensemble probabilities to final prediction
            result = self._probabilities_to_prediction(
                ensemble_probabilities, subject_suffix, case_prefix, output_dir, temp_input_dir
            )
            
            print(f"  ✓ Ensemble complete: {result['num_lesions']} lesions detected")
            
            return result
            
        finally:
            # Clean up ALL temporary directories
            cleanup_dirs = [temp_input_dir]
            
            # Add any remaining temp fold directories
            for temp_dir in glob.glob(os.path.join(output_dir, "temp_*")):
                if os.path.isdir(temp_dir):
                    cleanup_dirs.append(temp_dir)
            
            for cleanup_dir in cleanup_dirs:
                if os.path.exists(cleanup_dir):
                    try:
                        shutil.rmtree(cleanup_dir)
                        print(f"  Cleaned up: {os.path.basename(cleanup_dir)}")
                    except Exception as e:
                        print(f"  Warning: Could not clean up {cleanup_dir}: {e}")
    
    def _prepare_nnunet_input(self, case_dir: str, case_prefix: str, temp_input_dir: str) -> Dict[str, str]:
        """Prepare nnUNet input format with zero-padding for missing modalities."""
        
        # Define modality mapping (same as in main inference)
        modality_mapping = {
            'T2': '0000',        # Mandatory
            'STIR': '0001',      # Optional  
            'PSIR': '0002',      # Optional
            'MP2RAGE': '0003'    # Optional
        }
        
        files_dict = {}
        
        # Load T2 as reference (mandatory)
        t2_file = os.path.join(case_dir, f"{case_prefix}_T2.nii.gz")
        if not os.path.exists(t2_file):
            raise FileNotFoundError(f"T2 file not found: {t2_file}")
        
        t2_nii = nib.load(t2_file)
        t2_shape = t2_nii.shape
        t2_affine = t2_nii.affine
        t2_header = t2_nii.header
        
        print(f"    T2 reference shape: {t2_shape}")
        
        # Process each modality
        for modality, nnunet_id in modality_mapping.items():
            output_file = os.path.join(temp_input_dir, f"{case_prefix}_{nnunet_id}.nii.gz")
            
            # Check if modality file exists
            modality_file = os.path.join(case_dir, f"{case_prefix}_{modality}.nii.gz")
            
            if os.path.exists(modality_file):
                # Copy existing modality
                shutil.copy2(modality_file, output_file)
                print(f"    ✓ {modality}: copied")
                files_dict[modality] = output_file
            else:
                # Create zero-padded placeholder
                if modality == 'T2':
                    raise ValueError("T2 modality is mandatory but not found")
                
                zero_data = np.zeros(t2_shape, dtype=t2_nii.get_fdata().dtype)
                zero_nii = nib.Nifti1Image(zero_data, t2_affine, t2_header)
                nib.save(zero_nii, output_file)
                print(f"    ○ {modality}: zero-padded")
                files_dict[modality] = None
        
        return files_dict
    
    def _ensemble_probability_arrays(self, probability_arrays: List[np.ndarray], weights: List[float]) -> np.ndarray:
        """Ensemble multiple probability arrays with weights."""
        
        ensemble_probs = None
        total_weight = 0.0
        
        for i, (probs, weight) in enumerate(zip(probability_arrays, weights)):
            print(f"    Ensembling model {i+1}: weight {weight}, shape {probs.shape}")
            
            if ensemble_probs is None:
                ensemble_probs = probs * weight
            else:
                # Ensure shapes match
                if ensemble_probs.shape != probs.shape:
                    raise ValueError(f"Probability shape mismatch: {ensemble_probs.shape} vs {probs.shape}")
                ensemble_probs += probs * weight
            
            total_weight += weight
        
        # Normalize by total weight
        ensemble_probs /= total_weight
        
        print(f"    Final ensemble shape: {ensemble_probs.shape}")
        print(f"    Final range: [{ensemble_probs.min():.3f}, {ensemble_probs.max():.3f}]")
        
        return ensemble_probs
    
    def _ensemble_probabilities(self, npz_files: List[Tuple[str, float]]) -> np.ndarray:
        """Legacy method for NPZ-based ensembling (kept for compatibility)."""
        
        ensemble_probs = None
        total_weight = 0.0
        
        for npz_file, weight in npz_files:
            print(f"    Loading {os.path.basename(npz_file)} (weight: {weight})")
            
            # Load probabilities
            data = np.load(npz_file)
            probs = data['probabilities'].astype(np.float32)
            
            print(f"      Shape: {probs.shape}, Range: [{probs.min():.3f}, {probs.max():.3f}]")
            
            if ensemble_probs is None:
                ensemble_probs = probs * weight
            else:
                # Ensure shapes match
                if ensemble_probs.shape != probs.shape:
                    raise ValueError(f"Probability shape mismatch: {ensemble_probs.shape} vs {probs.shape}")
                ensemble_probs += probs * weight
            
            total_weight += weight
        
        # Normalize by total weight
        ensemble_probs /= total_weight
        
        print(f"    Final ensemble shape: {ensemble_probs.shape}")
        print(f"    Final range: [{ensemble_probs.min():.3f}, {ensemble_probs.max():.3f}]")
        
        return ensemble_probs
    
    def _probabilities_to_prediction(self, probabilities: np.ndarray, subject_suffix: str, 
                                   case_prefix: str, output_dir: str, temp_input_dir: str) -> Dict:
        """Convert ensemble probabilities to final prediction mask and CSV."""
        
        # Load reference image for proper spacing/affine and expected shape
        ref_files = glob.glob(os.path.join(temp_input_dir, "*_0000.nii.gz"))
        if not ref_files:
            raise FileNotFoundError("Could not find reference T2 file for spacing")
        
        ref_nii = nib.load(ref_files[0])
        ref_shape = ref_nii.shape  # Expected: (H, W, D) e.g., (698, 698, 82)
        
        print(f"    Probabilities shape: {probabilities.shape}")  # nnUNet: (classes, D, H, W)
        print(f"    Reference shape: {ref_shape}")  # Expected: (H, W, D)
        
        # Get class with highest probability (argmax)
        prediction_mask = np.argmax(probabilities, axis=0).astype(np.uint8)  # Shape: (D, H, W)
        
        print(f"    Prediction mask shape (before transpose): {prediction_mask.shape}")
        
        # Transpose prediction from nnUNet format (D, H, W) to NIfTI format (H, W, D)
        prediction_mask = prediction_mask.transpose(2, 1, 0)  # (D, H, W) -> (H, W, D)
        
        print(f"    Prediction mask shape (after transpose): {prediction_mask.shape}")
        print(f"    Classes present: {np.unique(prediction_mask)}")
        
        # Verify shape matches reference
        if prediction_mask.shape != ref_shape:
            print(f"    Warning: Shape mismatch after transpose!")
            print(f"    Expected: {ref_shape}, Got: {prediction_mask.shape}")
        else:
            print(f"    ✓ Shape matches reference: {ref_shape}")
        
        # Connected components labeling for lesion instances
        lesion_mask = (prediction_mask > 0).astype(np.uint8)
        labeled_mask, num_lesions = label(lesion_mask)
        
        print(f"    Connected components: {num_lesions} lesions")
        
        # Save instance-labeled mask using subject_suffix (e.g., "001.nii.gz" instead of "11-001.nii.gz")
        mask_file = os.path.join(output_dir, f"{subject_suffix}.nii.gz")
        mask_nii = nib.Nifti1Image(labeled_mask.astype(np.uint8), ref_nii.affine, ref_nii.header)
        nib.save(mask_nii, mask_file)
        
        # Create probability CSV for each lesion instance
        csv_data = []
        
        if num_lesions > 0:
            # Get lesion probabilities (class 1 probabilities) and transpose to match mask
            lesion_probs = probabilities[1]  # Shape: (D, H, W)
            lesion_probs = lesion_probs.transpose(2, 1, 0)  # -> (H, W, D)
            
            for lesion_id in range(1, num_lesions + 1):
                lesion_voxels = (labeled_mask == lesion_id)
                if lesion_voxels.sum() > 0:
                    # Average probability across lesion voxels
                    avg_prob = float(lesion_probs[lesion_voxels].mean())
                    csv_data.append({'label': lesion_id, 'p': avg_prob})
        
        # Save CSV using subject_suffix (e.g., "001.csv" instead of "11-001.csv")
        csv_file = os.path.join(output_dir, f"{subject_suffix}.csv")
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_file, index=False)
        
        print(f"    Saved: {mask_file} (using subject suffix)")
        print(f"    Saved: {csv_file} (using subject suffix)")
        
        return {
            'mask_file': mask_file,
            'csv_file': csv_file,
            'num_lesions': num_lesions,
            'case_prefix': case_prefix,
            'subject_suffix': subject_suffix
        }

def main():
    """Main function for ensemble inference."""
    
    parser = argparse.ArgumentParser(description="MS Multi-Spine Ensemble Inference")
    parser.add_argument('-i', '--input_folder', required=True,
                      help="Input folder containing MS spine data")
    parser.add_argument('-o', '--output_folder', required=True,
                      help="Output folder for predictions")
    parser.add_argument('-d', '--dataset_id', type=int, default=88,
                      help="Dataset ID (default: 88)")
    parser.add_argument('--device', default="cuda",
                      help="Device for inference (default: cuda)")
    parser.add_argument('--model_folder', 
                      default=None,
                      help="Base folder containing trained models (defaults to $nnUNet_results)")
    parser.add_argument('--single_subject', 
                      help="Process only a specific subject (e.g., sub-001) for testing")
    
    args = parser.parse_args()
    
    # Resolve model folder
    model_root = args.model_folder or os.environ.get("nnUNet_results")
    if model_root is None:
        print("Error: model folder not provided. Set --model_folder or export nnUNet_results.")
        sys.exit(1)

    # Initialize ensemble inference
    ensemble = MSSpineEnsembleInference(
        dataset_id=args.dataset_id,
        device=args.device
    )
    
    # Find subjects in input folder
    preprocessed_dir = os.path.join(args.input_folder, "derivatives", "preprocessedAndRegistered")
    if not os.path.exists(preprocessed_dir):
        print(f"Error: preprocessedAndRegistered directory not found: {preprocessed_dir}")
        sys.exit(1)
    
    # Find subjects
    all_subjects = [d for d in os.listdir(preprocessed_dir) 
                    if os.path.isdir(os.path.join(preprocessed_dir, d)) and d.startswith('sub-')]
    
    if not all_subjects:
        print(f"Error: No subjects found in {preprocessed_dir}")
        sys.exit(1)
    
    # Filter to single subject if specified
    if args.single_subject:
        if args.single_subject in all_subjects:
            subjects = [args.single_subject]
            print(f"Processing single subject: {args.single_subject}")
        else:
            print(f"Error: Subject {args.single_subject} not found in {preprocessed_dir}")
            print(f"Available subjects: {all_subjects[:10]}...")  # Show first 10
            sys.exit(1)
    else:
        subjects = all_subjects
        print(f"Found {len(subjects)} subjects: {subjects[:10]}...")  # Show first 10
    
    # Process each subject
    os.makedirs(args.output_folder, exist_ok=True)
    
    for subject_id in subjects:
        print(f"\n{'='*60}")
        print(f"Processing {subject_id}")
        print(f"{'='*60}")
        
        try:
            result = ensemble.predict_single_case(
                data_root=args.input_folder,
                subject_id=subject_id,
                model_folder=model_root,
                output_dir=args.output_folder
            )
            
            print(f"✓ {subject_id}: {result['num_lesions']} lesions detected")
            
        except Exception as e:
            print(f"✗ {subject_id}: Failed - {str(e)}")
            import traceback
            traceback.print_exc()
    
    print(f"\nEnsemble inference completed!")
    print(f"Results saved to: {args.output_folder}")

if __name__ == "__main__":
    main()
