# Modified nnU-Net Components

This repository vendors a customized nnU-Net v2 build tailored to the MS Multi-Spine Challenge. The modifications enable robust inference and training with missing MRI modalities and implement our modular fusion architecture.

## Added Trainers
- `nnUNetTrainerModalityPrompt`: wraps the base network with lightweight modality prompts that handle absent contrasts at training and inference time.
- `nnUNetTrainerModularFusion`: adds the cross-attention fusion wrapper with optional two-stage refinement.

## Preprocessing
- `MissingModalitiesPreprocessor`: extends the default preprocessor to replace absent sequences with zero tensors while preserving header metadata.

## Network Wrappers
- `ModalityPromptWrapper` and `ModularFusionWrapper`: plug-and-play wrappers that augment the encoder with modality-specific branches and fusion blocks.

## Prediction Utilities
- `predict_missing_modalities.py`: reference script for single-model inference with modality-aware padding.
- `predict_modular_fusion.py`: utilities for the modular fusion trainer including probabilistic outputs.

Install the project in editable mode so that these modules shadow the upstream `nnunetv2` package:

```bash
pip install -e .
```

> **Warning**: Do not install `nnunetv2` from PyPI in the same environment; the vanilla package does not include the custom code paths listed above.
