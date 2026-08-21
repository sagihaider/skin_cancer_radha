# Trimodal Skin Cancer Classification

MSc dissertation implementation for skin-lesion classification using **dermoscopic images, structured clinical metadata, and corrected synthetic clinical notes**.

This repository contains a reproduction-oriented implementation of the experimental framework used in the Skin Cancer CVPR Workshop 2025 work, together with documented implementation and protocol adaptations. It should **not** be interpreted as a bit-for-bit reproduction of the authors' original implementation.

## Project status

The experimental work is complete.

| Stage   | Purpose                                              | Final scope                                                            | Status                           |
| ------- | ---------------------------------------------------- | ---------------------------------------------------------------------- | -------------------------------- |
| Stage 1 | Reproduction-oriented image and metadata baselines   | 9 backbones × 2 modalities × 2 training strategies = 36 configurations | Complete                         |
| Stage 2 | Leakage-safe synthetic clinical-note generation      | Age + sex + harmonised anatomical site only                            | Complete and audited             |
| Stage 3 | Trimodal Image + Metadata + Synthetic Note extension | ResNet-50 FT + EfficientNet-B3 FT                                      | Complete and supervisor-approved |

No additional model training is required for the submitted dissertation unless explicitly requested by the supervisor.

---

## Stage 1 — Image and metadata baselines

Stage 1 evaluates nine backbone families:

* EfficientNet-B0
* EfficientNet-B1
* EfficientNet-B2
* EfficientNet-B3
* EfficientNet-B4
* ResNet-50
* MetaFormer-0
* MetaFormer-1
* MetaFormer-2

Each architecture is evaluated using:

* Image Only
* Image + Metadata

with:

* Feature Extraction
* Fine-Tuning

This gives:

```text
9 backbones × 2 modalities × 2 training strategies = 36 configurations
```

### TensorFlow/Keras Stage 1 runner

The supervisor-facing Keras runner is:

```text
src/run_backbone_experiment.py
```

It supports:

```text
Backbones:
  efficientnet_b0
  efficientnet_b1
  efficientnet_b2
  efficientnet_b3
  efficientnet_b4
  resnet50

Modalities:
  image
  image_metadata

Training modes:
  feature_extraction
  fine_tuning
```

Example command structure:

```bash
python src/run_backbone_experiment.py \
  --data-dir /path/to/isic-dicm-17k \
  --output-dir outputs/backbone_benchmark/example_run \
  --backbone resnet50 \
  --modality image_metadata \
  --training-mode fine_tuning \
  --seed 42
```

The final dissertation results should be reproduced using the recorded experiment settings rather than assuming that every command-line default represents a reported experimental setting.

### MetaFormer Stage 1 runner

The MetaFormer experiments use the separate PyTorch runner:

```text
src/run_metaformer_experiment.py
```

Supported backbones:

```text
metaformer_0
metaformer_1
metaformer_2
```

MetaFormer uses a separate Python environment. See the environment section below.

The runner expects the third-party MetaFormer implementation under:

```text
external/MetaFormer/
```

The third-party repository and pretrained `.pth` weights are intentionally not committed to this repository.

---

## Stage 2 — Corrected synthetic clinical notes

The original leakage-prone synthetic-note pipeline was discarded.

The corrected Stage 2 pipeline generates clinical notes using only:

* age
* sex
* harmonised anatomical site

`record_id` is used only for alignment.

The note generator is not provided with:

* diagnosis
* target labels
* pathology results
* patient identifiers
* image identifiers as semantic content
* image-derived lesion descriptions

Primary scripts:

```text
src/stage2_generate_notes.py
src/stage2_build_audit_file.py
```

Final processed counts:

| Split      |   Rows |
| ---------- | -----: |
| Training   | 15,098 |
| Validation |  1,962 |
| SIIM       | 10,982 |
| Total      | 28,042 |

The corrected pipeline produced **215 unique clinical profiles/notes**.

Stage 2 is **not a classifier**. It is evaluated through semantic, leakage, and alignment audits rather than ROC curves or confusion matrices.

### Safe Stage 2 dry run

The corrected Stage 2 pipeline supports a dry-run mode that performs data preparation and integrity checks without making Groq API calls:

```bash
python src/stage2_generate_notes.py \
  --mode dry-run \
  --data-dir /path/to/isic-dicm-17k \
  --siim-dir /path/to/siim-isic-2020 \
  --out-dir outputs/stage2_corrected
```

A `.env` file containing `GROQ_API_KEY` is required only for modes that actually generate notes.

Real `.env` files must never be committed.

---

## Stage 3 — Corrected trimodal extension

Stage 3 combines:

```text
Image + Metadata + Corrected Synthetic Clinical Note
```

The final supervisor-approved Stage 3 scope is:

* ResNet-50 Fine-Tuning
* EfficientNet-B3 Fine-Tuning

Primary script:

```text
src/stage3_train_trimodal.py
```

Verified Stage 3 characteristics include:

* image size: 224 × 224
* metadata dimension: 9
* batch size: 32
* seed: 42
* TF-IDF requested maximum features: 1,000
* fitted TF-IDF dimension: 39
* TF-IDF fitted on training notes only
* validation and SIIM notes transformed without refitting
* text branch: Dense(64, ReLU) → BatchNormalization → Dropout(0.3)

### Safe Stage 3 dry run

After corrected Stage 2 note files are available:

```bash
python src/stage3_train_trimodal.py \
  --mode dry-run \
  --backbone resnet50 \
  --training-mode fine_tuning \
  --data-dir /path/to/isic-dicm-17k \
  --stage2-notes-dir outputs/stage2_corrected \
  --siim-dir /path/to/siim-isic-2020 \
  --out-root outputs/stage3_corrected
```

Dry-run mode validates the Stage 3 pipeline **without calling `model.fit()`**.

The final dissertation Stage 3 training scope is frozen. Additional Stage 3 models should not be trained unless explicitly requested by the supervisor.

---

## Official local dataset split

The final experiments use the predefined ISIC-DICM-17K training and validation files.

| Split      | Images | NON-MEL |   MEL |
| ---------- | -----: | ------: | ----: |
| Training   | 15,098 |   7,549 | 7,549 |
| Validation |  1,962 |     981 |   981 |

The final workflow does **not** use the earlier legacy 60% / 20% / 20% split.

The split audit established:

* train/validation image-ID overlap: **0**
* shared valid patient IDs: **433**
* shared valid lesion IDs: **488**
* Stage 1 ↔ corrected Stage 2 training IDs: exact match
* Stage 1 ↔ corrected Stage 2 validation IDs: exact match
* Stage 1 ↔ SIIM image-ID overlap: **0**

The split is therefore **image-disjoint, but not patient-independent or lesion-independent**.

---

## External evaluation — SIIM-ISIC 2020

External generalisation is evaluated using the SIIM-ISIC 2020 hidden test set:

```text
10,982 images
```

The SIIM test labels are not available locally.

External evidence is therefore reported using:

* Kaggle Public AUC
* Kaggle Private AUC

Confusion matrices are **not** generated for the hidden SIIM test set because the required ground-truth labels are unavailable.

---

## Matched Stage 1 vs Stage 3 evaluation

The repository includes a dedicated inference-only evaluator:

```text
src/evaluate_matched_stage1_stage3.py
```

It compares:

1. Stage 1 ResNet-50 Image + Metadata Fine-Tuning
2. Stage 3 ResNet-50 Trimodal Fine-Tuning
3. Stage 1 EfficientNet-B3 Image + Metadata Fine-Tuning
4. Stage 3 EfficientNet-B3 Trimodal Fine-Tuning

The evaluator uses the exact official **1,962-image validation set**.

It produces:

* validation probabilities
* sklearn ROC AUC
* ROC curves
* confusion matrices at threshold 0.5
* accuracy
* sensitivity / recall
* specificity
* precision
* F1-score
* TN
* FP
* FN
* TP
* per-model JSON summaries
* prediction CSV files
* combined CSV and JSON summaries
* matched Stage 1 vs Stage 3 ROC figures

The evaluator loads existing checkpoints and performs **inference only**.

It does not call:

```text
model.fit()
```

Example:

```bash
python src/evaluate_matched_stage1_stage3.py \
  --data-dir /path/to/isic-dicm-17k \
  --stage2-notes-dir outputs/stage2_corrected \
  --output-dir outputs/matched_stage1_stage3_evaluation
```

The evaluator expects the verified saved checkpoints and Stage 3 TF-IDF vectorisers to be available locally in their expected output locations.

Model checkpoints, vectoriser artefacts, prediction CSV files, and generated figures are deliberately excluded from GitHub and must be supplied separately where required for reproduction.

---

## Repository structure

```text
skin_cancer_radha/
|
|-- src/
|   |-- run_backbone_experiment.py
|   |-- run_metaformer_experiment.py
|   |-- stage2_generate_notes.py
|   |-- stage2_build_audit_file.py
|   |-- stage3_train_trimodal.py
|   |-- evaluate_matched_stage1_stage3.py
|   |-- evaluate_backbone_and_generate_submission.py
|   |-- evaluate_backbone_metadata_and_generate_submission.py
|   |-- evaluate_stage1_siim2020.py
|   |-- evaluate_metaformer_train_auc.py
|   |-- generate_metaformer_kaggle_submission.py
|   |-- generate_metaformer_kaggle_submission_metadata.py
|   |-- train_stage1.py
|   |-- train_stage1_paper_reproduction.py
|   `-- original_colab_STAGE1_CODE.py
|
|-- docs/
|   |-- VM_SETUP.md
|   |-- EXPERIMENT_LOG.md
|   |-- GITHUB_SETUP.md
|   `-- COPILOT_GUIDE.md
|
|-- data/
|   `-- README.md
|
|-- .github/
|   |-- workflows/test.yml
|   `-- copilot-instructions/project.md
|
|-- .vscode/
|-- configs/
|-- experiments/
|-- outputs/
|-- checkpoints/
|-- notebooks/
|-- environment.yml
|-- requirements.txt
|-- requirements-macos-apple-silicon.txt
|-- requirements-metaformer.txt
|-- CONTRIBUTING.md
`-- README.md
```

`train_stage1.py`, `train_stage1_paper_reproduction.py`, and `original_colab_STAGE1_CODE.py` are retained as historical/reference material.

The current supervisor-facing Stage 1 Keras workflow uses:

```text
src/run_backbone_experiment.py
```

---

## Dataset layout

Datasets must remain outside Git version control.

### ISIC-DICM-17K

Expected layout:

```text
/path/to/isic-dicm-17k/
|-- images/
|   |-- <image_id>.jpg
|   `-- ...
|-- train-set-metadata.csv
`-- valid-set-metadata.csv
```

The final Stage 1 and Stage 3 workflows use the predefined training and validation metadata files.

### SIIM-ISIC 2020

Expected external-evaluation layout:

```text
/path/to/siim-isic-2020/
|-- test.csv
|-- sample_submission.csv
`-- jpeg/
    `-- test/
        |-- <image_name>.jpg
        `-- ...
```

---

## Environment setup

Python **3.11** is the verified project version.

### TensorFlow/Keras environment

Used for:

* Stage 1 EfficientNet-B0 to EfficientNet-B4
* Stage 1 ResNet-50
* corrected Stage 2
* corrected Stage 3
* matched Stage 1 vs Stage 3 evaluation

Standard setup:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Apple Silicon macOS

For an Apple Silicon Mac:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-macos-apple-silicon.txt
```

The macOS requirements file records the verified TensorFlow-side dependency versions.

TensorFlow installation and accelerator support can vary between macOS versions and Apple Silicon generations. If the pinned TensorFlow package cannot be installed on the target machine, use the current official TensorFlow Apple Silicon installation guidance while retaining the verified project package versions where compatible.

### Conda alternative

```bash
conda env create -f environment.yml
conda activate skin-cancer-radha
```

### MetaFormer environment

MetaFormer uses a separate PyTorch environment and should not be mixed with the TensorFlow environment:

```bash
python3.11 -m venv .venv_metaformer
source .venv_metaformer/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-metaformer.txt
```

The appropriate CPU, CUDA, or macOS PyTorch build must be selected for the target machine.

---

## Supervisor quick verification

A supervisor does not need to retrain every model to inspect the repository.

After creating the required environment:

### 1. Check all tracked Python source files

```bash
python -m compileall -q src
```

Successful completion produces no syntax-error output.

### 2. Inspect Stage 2 safely

Run:

```bash
python src/stage2_generate_notes.py \
  --mode dry-run \
  --data-dir /path/to/isic-dicm-17k \
  --siim-dir /path/to/siim-isic-2020 \
  --out-dir outputs/stage2_corrected
```

This performs no Groq API calls.

### 3. Inspect Stage 3 safely

After corrected Stage 2 notes are available:

```bash
python src/stage3_train_trimodal.py \
  --mode dry-run \
  --backbone resnet50 \
  --training-mode fine_tuning \
  --data-dir /path/to/isic-dicm-17k \
  --stage2-notes-dir outputs/stage2_corrected \
  --siim-dir /path/to/siim-isic-2020 \
  --out-root outputs/stage3_corrected
```

This validates the pipeline without training.

### 4. Reproduce matched validation evaluation where checkpoints are available

```bash
python src/evaluate_matched_stage1_stage3.py \
  --data-dir /path/to/isic-dicm-17k \
  --stage2-notes-dir outputs/stage2_corrected \
  --output-dir outputs/matched_stage1_stage3_evaluation
```

This performs inference only and does not retrain the models.

---

## GitHub safety rules

Safe to commit:

* source code
* configuration files
* documentation
* small non-sensitive result summaries
* experiment logs

Do **not** commit:

* dataset images
* patient data
* SIIM data
* trained model weights
* pretrained MetaFormer `.pth` files
* generated prediction CSV files
* generated bulk outputs
* `.env` files
* API keys
* Kaggle credentials
* local virtual environments

These artefacts are protected by `.gitignore`.

---

## Reproducibility summary

* Python: 3.11
* seed: 42
* Keras/Stage 3 image size: 224 × 224
* official training split: 15,098 images
* official validation split: 1,962 images
* validation balance: 981 NON-MEL / 981 MEL
* metadata dimension: 9
* corrected Stage 2 input fields: age, sex, harmonised anatomical site
* corrected Stage 2 profiles/notes: 215
* Stage 3 TF-IDF fitted on training notes only
* Stage 3 fitted TF-IDF dimension: 39
* external SIIM hidden test set: 10,982 images
* external evidence: Kaggle Public / Private AUC
* Stage 2 has no ROC curve or confusion matrix because it is not a classifier
* SIIM confusion matrices are not generated because hidden ground-truth labels are unavailable

---

## Additional documentation

See:

```text
docs/VM_SETUP.md
docs/EXPERIMENT_LOG.md
docs/GITHUB_SETUP.md
docs/COPILOT_GUIDE.md
data/README.md
CONTRIBUTING.md
```

The repository is intended to allow the completed dissertation workflow to be inspected, verified, and — where the required external datasets, checkpoints, third-party code, and pretrained weights are available — rerun without committing private or large experimental artefacts.
