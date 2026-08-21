# Reproducibility Setup Guide

This guide explains how to inspect and, where the required external datasets and saved artefacts are available, rerun the completed MSc dissertation workflow.

The project contains three completed stages:

* **Stage 1:** Image Only and Image + Metadata baseline experiments
* **Stage 2:** corrected leakage-safe synthetic clinical-note generation
* **Stage 3:** corrected trimodal Image + Metadata + Synthetic Note models

The final Stage 3 scope is frozen to:

* ResNet-50 Fine-Tuning
* EfficientNet-B3 Fine-Tuning

No additional training is required unless explicitly requested by the supervisor.

---

## 1. Supported environments

Python **3.11** is the verified project version.

Two separate environments are used.

### TensorFlow/Keras environment

Used for:

* Stage 1 EfficientNet-B0 to EfficientNet-B4
* Stage 1 ResNet-50
* corrected Stage 2
* corrected Stage 3
* matched Stage 1 vs Stage 3 evaluation

Dependency files:

```text
requirements.txt
requirements-macos-apple-silicon.txt
environment.yml
```

### MetaFormer environment

Stage 1 MetaFormer-0/1/2 uses a separate PyTorch environment:

```text
requirements-metaformer.txt
```

Do not mix the MetaFormer dependency set with the TensorFlow environment.

---

## 2. Apple Silicon macOS setup

Clone the repository and enter the project directory.

Create the TensorFlow-side virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-macos-apple-silicon.txt
```

The macOS requirements file records the verified project package versions.

TensorFlow installation and accelerator support can vary across macOS and Apple Silicon versions. If the pinned TensorFlow package cannot be installed on the target Mac, follow the current official TensorFlow Apple Silicon installation guidance while retaining the verified project package versions where compatible.

To leave the environment:

```bash
deactivate
```

---

## 3. Ubuntu / GPU VM setup

A typical Ubuntu 22.04 or 24.04 GPU VM may use:

* NVIDIA GPU
* 8 or more vCPUs
* 32 GB or more RAM
* sufficient local storage for the external datasets
* an installed NVIDIA driver where GPU execution is required

Check GPU visibility:

```bash
nvidia-smi
```

Install basic system packages if required:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git unzip tmux htop libgl1 libglib2.0-0
```

Before creating the environment, confirm that Python 3.11 is available with `python3.11 --version`. If it is unavailable, install Python 3.11 using an appropriate system package, Conda, or another trusted Python-version manager.

Create the TensorFlow-side environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Alternatively:

```bash
conda env create -f environment.yml
conda activate skin-cancer-radha
```

---

## 4. MetaFormer setup

Create a separate environment:

```bash
python3.11 -m venv .venv_metaformer
source .venv_metaformer/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-metaformer.txt
```

Install the appropriate CPU, CUDA, or macOS PyTorch build for the target machine.

The MetaFormer runner expects the third-party implementation under:

```text
external/MetaFormer/
```

The required pretrained MetaFormer weights must also be supplied locally.

The third-party repository and pretrained `.pth` files are intentionally excluded from Git.

---

## 5. External dataset layout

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

The final predefined split is:

| Split      | Images | NON-MEL |   MEL |
| ---------- | -----: | ------: | ----: |
| Training   | 15,098 |   7,549 | 7,549 |
| Validation |  1,962 |     981 |   981 |

The final workflow does **not** use the earlier legacy 60% / 20% / 20% split.

### SIIM-ISIC 2020

Expected layout:

```text
/path/to/siim-isic-2020/
|-- test.csv
|-- sample_submission.csv
`-- jpeg/
    `-- test/
        |-- <image_name>.jpg
        `-- ...
```

The hidden SIIM test set contains **10,982 images**.

Its ground-truth labels are not available locally, so external evaluation is reported using Kaggle Public and Private AUC.

---

## 6. First verification after setup

Before running any experimental workflow, syntax-check the tracked Python source:

```bash
python -m compileall -q src
```

Successful completion produces no syntax-error output.

The GitHub Actions workflow performs the same source-tree syntax check.

---

## 7. Safe Stage 1 Keras smoke test

The supervisor-facing Keras runner is:

```text
src/run_backbone_experiment.py
```

A short verification run can be performed with:

```bash
python src/run_backbone_experiment.py \
  --data-dir /path/to/isic-dicm-17k \
  --output-dir outputs/smoke_test_stage1 \
  --backbone resnet50 \
  --modality image_metadata \
  --training-mode feature_extraction \
  --batch-size 8 \
  --total-epochs 1 \
  --seed 42
```

This is a **smoke test only**.

It is not the command that should be used to reconstruct the reported dissertation results. Final reported experiments should use the settings recorded in the experiment evidence/log rather than assuming that every command-line default is a reported setting.

---

## 8. Corrected Stage 2 verification

Primary script:

```text
src/stage2_generate_notes.py
```

The safest first check is dry-run mode:

```bash
python src/stage2_generate_notes.py \
  --mode dry-run \
  --data-dir /path/to/isic-dicm-17k \
  --siim-dir /path/to/siim-isic-2020 \
  --out-dir outputs/stage2_corrected
```

Dry-run mode performs data preparation and integrity assertions only.

It makes **no Groq API calls** and does not require a `.env` file.

Modes that actually generate notes require a local `.env` containing:

```text
GROQ_API_KEY
```

Real `.env` files and API keys must never be committed.

The corrected Stage 2 pipeline uses only:

* age
* sex
* harmonised anatomical site

`record_id` is used only for alignment.

Stage 2 is not a classifier and therefore does not have an ROC curve or confusion matrix.

---

## 9. Stage 2 semantic audit

The semantic-audit utility is:

```text
src/stage2_build_audit_file.py
```

It supports configurable paths for:

* the Stage 2 generation checkpoint
* the semantic-audit CSV output

Use the locally generated corrected Stage 2 artefacts when running this audit.

Generated audit data remains under ignored output locations unless a small non-sensitive summary is deliberately selected for version control.

---

## 10. Corrected Stage 3 verification

Primary script:

```text
src/stage3_train_trimodal.py
```

The final supervisor-approved Stage 3 scope is:

```text
ResNet-50 Fine-Tuning
EfficientNet-B3 Fine-Tuning
```

The safest first check is dry-run mode.

### ResNet-50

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

### EfficientNet-B3

```bash
python src/stage3_train_trimodal.py \
  --mode dry-run \
  --backbone efficientnet_b3 \
  --training-mode fine_tuning \
  --data-dir /path/to/isic-dicm-17k \
  --stage2-notes-dir outputs/stage2_corrected \
  --siim-dir /path/to/siim-isic-2020 \
  --out-root outputs/stage3_corrected
```

Dry-run mode validates the pipeline without calling:

```text
model.fit()
```

Verified Stage 3 characteristics include:

* image size: 224 × 224
* metadata dimension: 9
* seed: 42
* batch size: 32
* TF-IDF requested maximum features: 1,000
* fitted TF-IDF dimension: 39
* TF-IDF fitted on training notes only
* validation and SIIM notes transformed without refitting
* text branch: Dense(64, ReLU) → BatchNormalization → Dropout(0.3)

---

## 11. Matched Stage 1 vs Stage 3 evaluation

The final repository includes:

```text
src/evaluate_matched_stage1_stage3.py
```

This utility compares:

* Stage 1 ResNet-50 Image + Metadata Fine-Tuning
* Stage 3 ResNet-50 Trimodal Fine-Tuning
* Stage 1 EfficientNet-B3 Image + Metadata Fine-Tuning
* Stage 3 EfficientNet-B3 Trimodal Fine-Tuning

It uses the official **1,962-image validation set**.

Where the verified checkpoints, Stage 2 note files, and Stage 3 TF-IDF vectorisers are available locally:

```bash
python src/evaluate_matched_stage1_stage3.py \
  --data-dir /path/to/isic-dicm-17k \
  --stage2-notes-dir outputs/stage2_corrected \
  --output-dir outputs/matched_stage1_stage3_evaluation
```

The evaluator performs **inference only**.

It does not retrain the models.

Outputs include:

* ROC AUC
* validation ROC curves
* confusion matrices at threshold 0.5
* accuracy
* sensitivity / recall
* specificity
* precision
* F1-score
* TN, FP, FN, TP
* JSON summaries
* prediction CSV files
* matched Stage 1 vs Stage 3 ROC figures

Generated outputs are intentionally ignored by Git.

---

## 12. VS Code

The repository contains:

```text
.vscode/launch.json
```

The supervisor-facing launch configurations are designed for safe verification.

They include:

* Stage 1 Keras 1-epoch smoke test
* Stage 2 dry run with no API calls
* Stage 3 ResNet-50 dry run with no training
* Stage 3 EfficientNet-B3 dry run with no training
* matched Stage 1 vs Stage 3 inference-only evaluation

Dataset locations are entered through VS Code prompts rather than hard-coded Windows or Linux paths.

Select the project `.venv` interpreter before using the TensorFlow-side launch configurations.

---

## 13. Long-running jobs

If a genuine long-running experiment is explicitly required on a remote Linux VM, `tmux` can be used so execution survives SSH disconnection.

Create a session:

```bash
tmux new -s skin-dissertation
```

Activate the required environment and run the verified command.

Detach with:

```text
Ctrl+B
D
```

Resume with:

```bash
tmux attach -t skin-dissertation
```

Do not start additional dissertation training merely as a reproducibility check when dry-run or inference-only verification is sufficient.

---

## 14. Git safety

Do not commit:

* dataset images
* patient data
* SIIM data
* trained `.keras` models
* `.pth` pretrained weights
* checkpoints
* prediction CSV files
* generated bulk outputs
* `.env`
* API keys
* Kaggle credentials
* local virtual environments

These artefacts are intentionally excluded through `.gitignore`.

Only source code, configuration, documentation, small non-sensitive summaries, and deliberate experiment logs should be committed.

---

## 15. Recommended supervisor verification sequence

A supervisor who wants to inspect the completed implementation without retraining everything can use this sequence:

1. Clone the repository.
2. Create the appropriate Python 3.11 environment.
3. Install the corresponding requirements file.
4. Supply the external datasets locally.
5. Run `python -m compileall -q src`.
6. Run the corrected Stage 2 dry run.
7. Run the Stage 3 dry run for ResNet-50 and/or EfficientNet-B3.
8. Where saved checkpoints and vectorisers are supplied locally, run the matched Stage 1 vs Stage 3 inference-only evaluator.
9. Inspect the generated local evidence under `outputs/`.
10. Consult `docs/EXPERIMENT_LOG.md` for the verified dissertation experiment record.

This verification sequence avoids unnecessary retraining while still allowing the completed dissertation implementation and evidence pipeline to be inspected.
