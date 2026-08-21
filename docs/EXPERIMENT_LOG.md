# Experiment Log

## 1. Overview

This document summarises the experiments completed as part of the MSc dissertation **“Trimodal Skin Cancer Classification using Dermoscopic Images, Clinical Metadata, and Synthetic Clinical Notes.”**

The experimental work was organised into three stages:

1. **Stage 1** evaluated image-only and image-plus-metadata classification using CNN and MetaFormer backbones.
2. **Stage 2** generated synthetic clinical notes from structured clinical metadata using a leakage-controlled pipeline.
3. **Stage 3** extended selected Stage 1 models by combining dermoscopic images, structured metadata and the synthetic clinical notes.

This log records the main experimental settings, completed evaluations, results and reproducibility checks used during the project.

---

## 2. Dataset Split

The final experiments used the predefined ISIC-DICM-17K training and validation sets.

| Split      | Images | NON-MEL |   MEL |
| ---------- | -----: | ------: | ----: |
| Training   | 15,098 |   7,549 | 7,549 |
| Validation |  1,962 |     981 |   981 |

An earlier exploratory 60/20/20 split was not used for the final experiments.

As part of the final data checks, no image IDs were shared between the training and validation sets. However, 433 valid patient IDs and 488 valid lesion IDs were present in both sets.

The split is therefore image-disjoint, although it is not fully patient-independent or lesion-independent.

The Stage 1 and corrected Stage 2 training ID sets were also checked and found to match exactly. The same was confirmed for the validation ID sets.

No Stage 1 image IDs were found in the SIIM-ISIC 2020 external test set.

---

## 3. External Evaluation

External generalisation was evaluated using the SIIM-ISIC 2020 hidden test set.

The test set contained **10,982 images**, and each Kaggle submission contained one prediction for every test image.

The ground-truth labels for this test set were not available locally. Therefore, external performance was evaluated using the:

* Kaggle Public ROC AUC
* Kaggle Private ROC AUC

Confusion matrices and other threshold-based classification metrics were calculated only for the labelled local validation set.

---

# Stage 1 — Baseline Experiments

## 4. Stage 1 Experiments

Stage 1 compared nine image backbones:

* EfficientNet-B0
* EfficientNet-B1
* EfficientNet-B2
* EfficientNet-B3
* EfficientNet-B4
* ResNet-50
* MetaFormer-0
* MetaFormer-1
* MetaFormer-2

Each backbone was evaluated using two input settings:

* Image Only
* Image + Metadata

Two training strategies were also evaluated:

* Feature Extraction
* Fine-Tuning

This produced a total of:

**9 backbones × 2 modalities × 2 training strategies = 36 configurations**

All 36 Stage 1 configurations were completed.

### Keras models

The Keras experiments were run using:

`src/run_backbone_experiment.py`

This script supports:

* EfficientNet-B0 to EfficientNet-B4
* ResNet-50
* Image Only
* Image + Metadata
* Feature Extraction
* Fine-Tuning

The main settings used for these experiments were:

| Setting         | Value          |
| --------------- | -------------- |
| Image size      | 224 × 224      |
| Batch size      | 32             |
| Random seed     | 42             |
| Optimiser       | Adam           |
| Model selection | Validation AUC |

For Fine-Tuning, the model first used a frozen warm-up stage before the backbone was unfrozen. A cosine learning-rate schedule was then used during fine-tuning.

### MetaFormer models

The MetaFormer experiments were run using:

`src/run_metaformer_experiment.py`

The implemented models were:

* MetaFormer-0
* MetaFormer-1
* MetaFormer-2

These experiments used a separate PyTorch environment.

The main settings were:

| Setting    | Value     |
| ---------- | --------- |
| Image size | 224 × 224 |
| Batch size | 16        |
| Optimiser  | AdamW     |
| Patience   | 5         |

The MetaFormer experiments did not use the Keras warm-up or cosine learning-rate procedure.

The third-party MetaFormer implementation and pretrained model weights are kept separately from the Git repository.

---

# Stage 2 — Synthetic Clinical Notes

## 5. Synthetic Note Generation

Stage 2 generated synthetic clinical notes from the structured metadata available for each record.

The main generation script was:

`src/stage2_generate_notes.py`

The audit script was:

`src/stage2_build_audit_file.py`

During development, the note-generation method was revised to prevent information from the classification target entering the generated text.

The final Stage 2 pipeline used only:

* age
* sex
* harmonised anatomical site

The `record_id` field was used only to maintain alignment between records.

The final note-generation inputs did not include:

* diagnosis labels
* target labels
* pathology outcomes
* patient or lesion identifiers as clinical content
* image-derived lesion descriptions

### Stage 2 record counts

| Dataset            |    Records |
| ------------------ | ---------: |
| Training           |     15,098 |
| Validation         |      1,962 |
| SIIM external test |     10,982 |
| **Total**          | **28,042** |

The final processed data contained **215 unique clinical profiles/note formulations**.

### Stage 2 checks

The generated notes were checked for:

* age ranges and units
* sex terminology
* anatomical-site harmonisation
* diagnostic information
* target leakage
* identifier leakage
* image-derived lesion information
* note consistency
* record alignment
* agreement between Stage 1 and Stage 2 record IDs

Stage 2 was used to generate and prepare text data rather than perform classification. Therefore, ROC curves and confusion matrices are not applicable to this stage.

---

# Stage 3 — Trimodal Classification

## 6. Stage 3 Experiments

Stage 3 combined three forms of information:

1. dermoscopic image features
2. structured metadata features
3. synthetic clinical-note features

The final Stage 3 experiments were carried out using two Fine-Tuning models:

* ResNet-50
* EfficientNet-B3

The main implementation was:

`src/stage3_train_trimodal.py`

### Stage 3 settings

| Setting                           | Value       |
| --------------------------------- | ----------- |
| Image size                        | 224 × 224   |
| Metadata dimension                | 9           |
| Batch size                        | 32          |
| Random seed                       | 42          |
| Training strategy                 | Fine-Tuning |
| Text representation               | TF-IDF      |
| Requested maximum TF-IDF features | 1,000       |
| Fitted TF-IDF dimension           | 39          |

The TF-IDF vectoriser was fitted using the training notes only. The validation and SIIM notes were transformed using the fitted training vectoriser without refitting.

The text branch used:

**Dense(64, ReLU) → BatchNormalization → Dropout(0.3)**

The image, metadata and text representations were then concatenated before the final classification layers.

### Stage 3 local results

| Model           | Train AUC | Validation AUC |
| --------------- | --------: | -------------: |
| ResNet-50       |    0.9411 |         0.9095 |
| EfficientNet-B3 |    0.8603 |         0.8661 |

Both models were also evaluated externally using Kaggle and the SIIM-ISIC 2020 hidden test set.

The full Public and Private Kaggle AUC results are reported in the dissertation Results chapter and retained experimental evidence.

---

# Matched Stage 1 and Stage 3 Evaluation

## 7. Matched Evaluation

A matched evaluation was carried out to compare the Stage 1 Image + Metadata Fine-Tuning models with the corresponding Stage 3 trimodal models.

The evaluation used the same official **1,962-image validation set** for all four models.

The evaluation script was:

`src/evaluate_matched_stage1_stage3.py`

The following models were compared:

* Stage 1 ResNet-50 Image + Metadata Fine-Tuning
* Stage 3 ResNet-50 Trimodal Fine-Tuning
* Stage 1 EfficientNet-B3 Image + Metadata Fine-Tuning
* Stage 3 EfficientNet-B3 Trimodal Fine-Tuning

Existing trained checkpoints were used for inference, so no additional model training was carried out during this evaluation.

The following measures were calculated:

* ROC AUC
* accuracy
* sensitivity/recall
* specificity
* precision
* F1-score
* confusion matrix

A classification threshold of **0.5** was used.

The saved Stage 3 TF-IDF vectoriser was also loaded and used to transform the validation notes without fitting it again.

---

## 8. ResNet-50 Matched Results

| Metric               | Stage 1 Image + Metadata | Stage 3 Trimodal |
| -------------------- | -----------------------: | ---------------: |
| ROC AUC              |                 0.901197 |         0.909512 |
| Accuracy             |                 0.810398 |         0.828746 |
| Sensitivity / Recall |                 0.827727 |         0.826707 |
| Specificity          |                 0.793068 |         0.830785 |
| Precision            |                 0.800000 |         0.830092 |
| F1-score             |                 0.813627 |         0.828396 |
| TN                   |                      778 |              815 |
| FP                   |                      203 |              166 |
| FN                   |                      169 |              170 |
| TP                   |                      812 |              811 |

The original Keras validation AUC recorded for the Stage 1 model was **0.901200**, while the post-hoc scikit-learn calculation gave **0.901197**. This very small difference results from using different AUC implementations.

The matched comparison shows a small improvement in ROC AUC for the Stage 3 ResNet-50 model. Accuracy and specificity also increased, while sensitivity remained similar.

---

## 9. EfficientNet-B3 Matched Results

| Metric               | Stage 1 Image + Metadata | Stage 3 Trimodal |
| -------------------- | -----------------------: | ---------------: |
| ROC AUC              |                 0.874873 |         0.866126 |
| Accuracy             |                 0.793068 |         0.787971 |
| Sensitivity / Recall |                 0.849134 |         0.808359 |
| Specificity          |                 0.737003 |         0.767584 |
| Precision            |                 0.763520 |         0.776690 |
| F1-score             |                 0.804054 |         0.792208 |
| TN                   |                      723 |              753 |
| FP                   |                      258 |              228 |
| FN                   |                      148 |              188 |
| TP                   |                      833 |              793 |

The original Keras validation AUC recorded for the Stage 1 model was **0.874861**, while the post-hoc scikit-learn calculation gave **0.874873**.

For EfficientNet-B3, the Stage 3 trimodal model produced a lower validation ROC AUC and accuracy than the corresponding Stage 1 model. Specificity increased, although sensitivity decreased.

---

## 10. ROC Curves and Confusion Matrices

The matched evaluation produced validation ROC curves for:

* ResNet-50 Stage 1 vs Stage 3
* EfficientNet-B3 Stage 1 vs Stage 3

A confusion matrix was also generated for each of the four evaluated models.

For the final figures:

* light blue represents correct classifications
* white represents misclassifications
* black text is used for the cell counts

These figures were generated from the validation predictions and stored with the local experiment outputs.

---

## 11. Main Observation

The matched results show that adding the synthetic clinical-note modality did not have the same effect for both architectures.

For ResNet-50, validation ROC AUC increased from approximately **0.9012 to 0.9095** after adding the synthetic-note branch. Accuracy and specificity also increased.

For EfficientNet-B3, validation ROC AUC decreased from approximately **0.8749 to 0.8661**. Accuracy and sensitivity also decreased, although specificity increased.

These results suggest that the contribution of the synthetic clinical notes is dependent on the underlying image architecture rather than providing a consistent improvement across both models.

---

# Reproducibility

## 12. Python Environments

Two separate Python environments were used because the Keras and MetaFormer experiments required different dependency sets.

### TensorFlow/Keras environment

The TensorFlow-side environment was verified using Python **3.11.0**.

| Package       | Version   |
| ------------- | --------- |
| TensorFlow    | 2.16.1    |
| NumPy         | 1.26.4    |
| pandas        | 2.2.2     |
| OpenCV        | 4.10.0.84 |
| scikit-learn  | 1.5.1     |
| matplotlib    | 3.9.2     |
| joblib        | 1.5.3     |
| groq          | 1.5.0     |
| python-dotenv | 1.2.2     |

The corresponding environment files are:

* `requirements.txt`
* `requirements-macos-apple-silicon.txt`
* `environment.yml`

### MetaFormer environment

The MetaFormer environment was verified separately using Python **3.11.0**.

| Package      | Version      |
| ------------ | ------------ |
| PyTorch      | 2.11.0+cu128 |
| torchvision  | 0.26.0+cu128 |
| timm         | 1.0.28       |
| Pillow       | 12.2.0       |
| NumPy        | 2.4.4        |
| pandas       | 3.0.3        |
| scikit-learn | 1.9.0        |

The dependency file for this environment is:

`requirements-metaformer.txt`

The CUDA version shown above corresponds to the environment used during verification. The appropriate supported PyTorch build can be used on other systems.

---

## 13. Reproducibility Checks

Several checks were completed before the final repository preparation:

* Python source files were syntax checked.
* Stage 2 was tested using its dry-run mode.
* Stage 3 was tested using its dry-run mode.
* Dataset and output paths were made configurable.
* TensorFlow and MetaFormer dependencies were recorded separately.
* Apple Silicon dependency resolution was checked.
* The matched Stage 1 and Stage 3 evaluation was completed using existing model checkpoints.
* Large datasets, trained models, credentials and generated outputs were kept outside version control.

These checks were carried out to make it easier to inspect and rerun the project on another system without changing the experimental methodology.

---

## 14. Experiment Status

| Experiment / Check                    | Status   |
| ------------------------------------- | -------- |
| Stage 1 — 36 model configurations     | Complete |
| Stage 1 local evaluation              | Complete |
| Stage 1 SIIM/Kaggle evaluation        | Complete |
| Stage 2 synthetic-note generation     | Complete |
| Stage 2 leakage and semantic checks   | Complete |
| Stage 3 ResNet-50                     | Complete |
| Stage 3 EfficientNet-B3               | Complete |
| Stage 3 SIIM/Kaggle evaluation        | Complete |
| Train/validation overlap checks       | Complete |
| Stage 2 portability check             | Complete |
| Stage 3 portability check             | Complete |
| Matched Stage 1 vs Stage 3 evaluation | Complete |
| ROC curve generation                  | Complete |
| Confusion-matrix generation           | Complete |
| Environment verification              | Complete |

---

## 15. Main Project Files

The main files used for the experiments are:

* `src/run_backbone_experiment.py` — Keras Stage 1 experiments
* `src/run_metaformer_experiment.py` — MetaFormer Stage 1 experiments
* `src/stage2_generate_notes.py` — Stage 2 note generation
* `src/stage2_build_audit_file.py` — Stage 2 audit
* `src/stage3_train_trimodal.py` — Stage 3 trimodal experiments
* `src/evaluate_matched_stage1_stage3.py` — matched Stage 1 and Stage 3 evaluation
* `README.md` — project overview
* `docs/VM_SETUP.md` — environment setup and reproducibility instructions

This experiment log provides a summary of the main experimental work completed during the dissertation. Detailed analysis and discussion of the results are presented in the dissertation itself.
