# Modular Cross-Attention Fusion for MS Spine Lesion Segmentation 🥇
 [![paper](https://img.shields.io/badge/arXiv-2311.12437-blue)](https://inserm.hal.science/inserm-05317094) [![video](https://img.shields.io/badge/video-Workshop-red)](xx) [![cite](https://img.shields.io/badge/cite-BibTex-yellow)](https://scholar.googleusercontent.com/scholar.bib?q=info:9zj1AnVBBtUJ:scholar.google.com/&output=citation&scisdr=ClExUpxMEI-AnDJEduU:AFWwaeYAAAAAZZ5CbuUPMgRPxcRpotbJifS-0XI&scisig=AFWwaeYAAAAAZZ5Cbonby7wKO8QbhZvpIS096kY&scisf=4&ct=citation&cd=-1&hl=en) [![website](https://img.shields.io/badge/Challenge%20website-50d13d)](https://portal.fli-iam.irisa.fr/MS-Multi-Spine/)

This repository contains the code release that accompanied our winning submission to the **MICCAI 2025 MS Multi-Spine Challenge**.  
Among the officially ranked methods, *“Modular Cross-Attention Fusion for Multi-Modal MS Spine Lesion Segmentation with Missing Modalities”* achieved 1st place FROC score (**0.451**).

The code builds upon nnU-Net v2 and introduces modality-aware preprocessing, custom trainers, and ensemble inference for robust lesion detection when MRI contrasts are missing.

If you find our code/paper helpful for your research, please kindly consider citing our work:

```
@inproceedings{Wang2025MoCAF,
  title     = {Modular Cross-Attention Fusion for Multi-Modal MS Spine Lesion Segmentation with Missing Modalities},
  author    = {Wang, Jiacheng and Liu, Han and Li, Hao and Bagnato, Francesca and Oguz, Ipek},
  booktitle = {Proceedings of the MS-Multi-Spine Challenge on Spinal Cord Lesion Detection from MultiSequence MRIs (MICCAI-MS-Multi-Spine)},
  editor    = {Combès, Benoit and Kerbrat, Anne and Casey, Peter and Cotton, Florence and Kain, Martin and Pop, Sergiu and Dojat, Michel},
  pages     = {29--36},
  year      = {2025},
  note      = {1st Place among official-ranking-eligible methods},
  organization = {MICCAI},
  address   = {Munich, Germany}
}
```

## Repository Layout

- `nnunetv2/` – vendored nnU-Net v2 with custom trainers, network wrappers, and preprocessors.
- `ms_spine/` – challenge-specific entry points for training and inference (single model and ensemble).
- `evaluation/functions/` – helper scripts used to reproduce the official FROC metric.
- `docs/` – method PDF and a summary of the nnU-Net modifications.
- `weights/` – placeholder instructions for hosting the pretrained checkpoints externally.
- `requirements.txt`, `pyproject.toml`, `setup.py` – packaging metadata for editable installs.

## 🚀 TL;DR (3 quick steps)

1) **Install & set env paths** → `pip install -r requirements.txt && pip install -e .`  
2) **Prep data** as `Dataset088_MSSpine` → run nnU-Net plan/preprocess  
3) **Train** (folds or fusion) → **Infer** (single or ensemble)


## 1. Environment Setup

1. **Python & CUDA**  
   Python ≥ 3.10 and PyTorch ≥ 2.1.2 are required. GPU inference is recommended but CPU fallback is supported.

2. **Create a virtual environment** (example with `venv`):
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies & register the custom nnU-Net build**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

4. **Set nnU-Net paths** (adjust to your storage layout):
   ```bash
   export nnUNet_raw=/path/to/nnUNet_raw
   export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
   export nnUNet_results=/path/to/nnUNet_results
   ```

## 2. Dataset Preparation

1. Convert the MS Multi-Spine training data into nnU-Net format under `Dataset088_MSSpine`. Each case should follow the expected modality suffixes:
   - `_0000` – T2 (mandatory reference modality)  
   - `_0001` – STIR  
   - `_0002` – PSIR  
   - `_0003` – MP2RAGE  

2. Run planning and preprocessing (3D full resolution only):
   ```bash
   nnUNetv2_plan_and_preprocess -d 88 -c 3d_fullres --verify_dataset_integrity
   ```

   The provided `MissingModalitiesPreprocessor` automatically fills absent contrasts with zeros while keeping affine metadata consistent.

## 3. Training

### 3.1 Modality Prompt Baseline (5 folds)
```bash
for fold in 0 1 2 3 4; do
  nnUNetv2_train Dataset088_MSSpine 3d_fullres nnUNetTrainerModalityPrompt $fold
done
```

### 3.2 Modular Fusion Model (5 fold)
```bash
nnUNetv2_train Dataset088_MSSpine 3d_fullres nnUNetTrainerModularFusion $fold \
  --fusion_type attention --fusion_channels 64
```

- `--fusion_type` ∈ `{attention, concatenation, addition}`  
- `--t2_only` toggles a fallback that trains on T2 alone.  
- `--two_stage` enables the optional refinement head (disabled in our best model).

Training logs and checkpoints are written under `${nnUNet_results}/Dataset088_MSSpine/`.

## 4. Inference Pipelines

Ensure the pretrained weights are unpacked beneath `$nnUNet_results` (see `weights/README.md`).

### 4.1 Challenge-Compatible Single Model
```bash
python -m ms_spine.run_challenge_inference \
  -i /path/to/case_root \
  -o /path/to/output_dir \
  --model-root $nnUNet_results \
  --device cuda
```

The wrapper reconstructs the challenge directory structure, handles missing modalities, and emits:
- `prediction_map.nii.gz` – instance-segmented lesion mask aligned to the input T2.
- `prediction_proba.csv` – lesion-level confidence scores.

### 4.2 Ensemble Inference (recommended)
```bash
python -m ms_spine.run_challenge_ensemble \
  -i /path/to/case_root \
  -o /path/to/output_dir \
  --model-root $nnUNet_results \
  --device cuda
```

This command averages the five ModalityPrompt folds with the ModularFusion model, mirroring the winning submission.

### 4.3 Direct nnUNet Utilities

The lower-level scripts remain available:
```bash
# Predict a single subject with the modular fusion trainer
python -m ms_spine.predict_modular_fusion \
  -i /path/to/input \
  -o /path/to/output \
  --model_folder $nnUNet_results/Dataset088_MSSpine
```

Refer to the script-level help (`-h`) for additional switches.

## 5. Evaluation

The FROC computation emitted by the organisers can be reproduced with:
```bash
python -m evaluation.functions.froc_calculation \
  --gt_tsv_path /path/to/table_gt.tsv \
  --pred_tsv_path /path/to/table_pred.tsv \
  --output_path /path/to/metrics_dir \
  --target_metric_list 0.25 0.5 1 2 3
```

See `evaluation/functions/` for supporting utilities (`binary_search.py`, `lesion_level.py`).  
The scripts expect TSV tables matching the challenge specification.

## 6. Pretrained Weights

Weights are not bundled in this repository due to size constraints. Follow the notes in `weights/README.md` to host the contents of `Dataset088_MSSpine` (five ModalityPrompt folds + one ModularFusion fold) on Google Drive or another file service.

## 7. Citation

The full technical report is archived in `docs/MICCAI25_MSSPINE_challenge.pdf`.  
In addition, the MS Multi-Spine challenge proceedings are publicly available at <https://inserm.hal.science/inserm-05317094>.  
Each paper can be cited using the organisers’ recommended format:

```
<Authors>, <Paper Title>, In: Proceedings of the ms-multi-spine challenge on Spinal Cord Lesion Detection from MultiSequence MRIs | MICCAI-ms-multi-spine, Combès, Kerbrat, Casey, Cotton, Kain, Pop, Dojat. (Eds), pp. <Page Numbers>, 2025.
```

Our contribution should therefore be referenced as:

```
Jiacheng Wang, Han Liu, Hao Li, Francesca Bagnato, and Ipek Oguz,
"Modular Cross-Attention Fusion for Multi-Modal MS Spine Lesion Segmentation with Missing Modalities",
In: Proceedings of the ms-multi-spine challenge on Spinal Cord Lesion Detection from MultiSequence MRIs | MICCAI-ms-multi-spine,
Combès, Kerbrat, Casey, Cotton, Kain, Pop, Dojat. (Eds), pp. 29-36, 2025.
```


## 8. Acknowledgements

- Built on top of [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) (Apache 2.0).  
- Challenge host: [MS Multi-Spine (FLI & IRISA)](https://portal.fli-iam.irisa.fr/MS-Multi-Spine/).

If you use this code, please cite both nnU-Net and our MICCAI 2025 submission.
