# Contributing Guidelines

This repository contains the implementation and reproducibility material for the MSc dissertation **“Trimodal Skin Cancer Classification using Dermoscopic Images, Clinical Metadata, and Synthetic Clinical Notes.”**

The project contains Stage 1 baseline experiments, Stage 2 synthetic clinical-note generation and Stage 3 trimodal classification.

Changes should preserve the documented experimental methodology unless an experimental modification is being made deliberately.

## Working with Branches

Where practical, changes should be made on a separate branch before they are incorporated into the main project history.

Example branch names include:

- `bugfix/<short-description>`
- `reproducibility/<short-description>`
- `documentation/<short-description>`
- `analysis/<short-description>`

The current repository state can be checked using:

```bash
git status -sb
git branch -vv
```

## Reviewing Changes

Before committing a change, review the modified files using:

```bash
git status
git diff
git diff --check
```

Python source files can also be syntax checked using:

```bash
python -m compileall -q src
```

Any change that affects experimental behaviour should be checked carefully before it is included in the final repository.

## Reproducibility Rules

The following should not be changed unintentionally:

- predefined training and validation split;
- label mapping;
- random seed behaviour;
- image and metadata preprocessing;
- model architecture;
- training strategy and schedule;
- optimiser and loss function;
- evaluation metrics;
- Stage 2 leakage-prevention rules;
- Stage 3 TF-IDF fitting procedure;
- Stage 3 modality-fusion logic.

The final local dataset split contains:

- **15,098 training images**
- **1,962 validation images**

The earlier exploratory 60/20/20 split was not used for the final dissertation experiments.

The SIIM-ISIC 2020 hidden test set is used separately for external Kaggle evaluation.

## Stage 2 Requirements

The corrected Stage 2 note-generation pipeline uses only:

- age;
- sex;
- harmonised anatomical site.

`record_id` is used only for record alignment.

Diagnosis labels, target labels, pathology outcomes, identifiers as clinical content and image-derived lesion descriptions must not be introduced into the synthetic notes.

## Stage 3 Requirements

For the corrected Stage 3 pipeline:

- TF-IDF is fitted on the training notes only;
- validation notes are transformed without refitting;
- SIIM notes are transformed without refitting;
- the text branch is `Dense(64, ReLU) → BatchNormalization → Dropout(0.3)`.

The final Stage 3 experiments use:

- ResNet-50 Fine-Tuning;
- EfficientNet-B3 Fine-Tuning.

## Experiment Records

Completed experimental settings and results are recorded in:

`docs/EXPERIMENT_LOG.md`

New experimental work should record enough information to identify:

- the model and modality;
- the training strategy;
- the dataset split used;
- the random seed;
- relevant training settings;
- evaluation metrics;
- the output location.

ROC curves and confusion matrices are recorded only where suitable ground-truth labels are available.

## Dataset and Model Files

Datasets and large experimental artefacts should remain outside Git version control.

Do not commit:

- ISIC-DICM-17K dataset files;
- SIIM-ISIC 2020 dataset files;
- patient data;
- dermoscopic images;
- trained model checkpoints;
- `.keras`, `.pth` or other model-weight files;
- generated bulk outputs;
- prediction files containing large experimental outputs;
- `.env` files;
- API keys;
- Kaggle credentials;
- local virtual environments.

The project `.gitignore` contains rules for these local artefacts.

## Commit Messages

Commit messages should briefly describe the completed change.

Examples:

```bash
git commit -m "Improve Stage 2 path portability"
git commit -m "Add matched Stage 1 and Stage 3 evaluation"
git commit -m "Update dissertation reproducibility documentation"
```

Before pushing changes, check the repository status and ensure that only the intended files are included.
