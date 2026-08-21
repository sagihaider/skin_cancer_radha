# Copilot Instructions

This repository contains the implementation for the MSc dissertation **“Trimodal Skin Cancer Classification using Dermoscopic Images, Clinical Metadata, and Synthetic Clinical Notes.”**

The project includes three experimental stages:

1. **Stage 1** — Image Only and Image + Metadata classification using EfficientNet, ResNet-50 and MetaFormer backbones.
2. **Stage 2** — leakage-controlled synthetic clinical-note generation from age, sex and harmonised anatomical site.
3. **Stage 3** — trimodal Image + Metadata + Synthetic Clinical Note classification using ResNet-50 and EfficientNet-B3 Fine-Tuning.

Stage 1 is a reproduction-oriented implementation of the published experimental framework with documented implementation and protocol adaptations. It is not intended to be a bit-for-bit reproduction of the original authors' code.

Prioritise reproducibility and preservation of the documented experimental methodology over optimisation or code simplification.

Do not change the following without explicit human approval:

- dataset split logic;
- label mapping;
- random-seed behaviour;
- image preprocessing;
- metadata preprocessing;
- model architecture;
- training strategy or schedule;
- optimiser or loss function;
- data augmentation;
- evaluation metrics;
- classification threshold;
- Stage 2 leakage-prevention rules;
- Stage 3 TF-IDF fitting procedure;
- Stage 3 modality-fusion logic.

For Stage 2, synthetic-note content must remain limited to:

- age;
- sex;
- harmonised anatomical site.

`record_id` may be used only for record alignment. Diagnosis labels, target labels, pathology outcomes, identifiers as clinical content, and image-derived lesion descriptions must not be introduced into the generated notes.

For Stage 3:

- TF-IDF must be fitted on training notes only;
- validation and SIIM notes must be transformed without refitting;
- the corrected text branch is `Dense(64, ReLU) → BatchNormalization → Dropout(0.3)`;
- the final experimental scope contains ResNet-50 Fine-Tuning and EfficientNet-B3 Fine-Tuning.

When suggesting or making a change, identify it as one of:

1. refactoring only;
2. bug fix;
3. reproducibility or portability improvement;
4. experimental change;
5. new analysis.

Experimental changes must not be presented as reproducing the reported dissertation results unless they have been explicitly approved and evaluated.

Never commit or recommend committing:

- datasets;
- patient data;
- dermoscopic images;
- trained model checkpoints;
- `.keras`, `.pth` or other model-weight files;
- generated bulk outputs;
- `.env` files;
- API keys;
- Kaggle credentials;
- local virtual environments.

Prefer configurable paths over machine-specific absolute paths.

Where a dry-run, syntax check or inference-only evaluation is sufficient, prefer it over unnecessary retraining.
