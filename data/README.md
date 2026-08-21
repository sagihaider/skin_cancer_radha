# Dataset Information

The datasets used for this MSc dissertation are not stored in the GitHub repository because they contain a large number of image files and associated metadata.

The experiment scripts use external dataset locations supplied through command-line arguments.

## 1. ISIC-DICM-17K

The final experiments use the predefined training and validation metadata files.

Expected layout:

```text
/path/to/isic-dicm-17k/
|-- images/
|   |-- <image_id>.jpg
|   `-- ...
|-- train-set-metadata.csv
`-- valid-set-metadata.csv
```

The final split contains:

| Split | Images | NON-MEL | MEL |
|---|---:|---:|---:|
| Training | 15,098 | 7,549 | 7,549 |
| Validation | 1,962 | 981 | 981 |

The earlier exploratory 60/20/20 split was not used for the final dissertation experiments.

The Keras Stage 1 runner can be given the external dataset location using:

```bash
python src/run_backbone_experiment.py \
  --data-dir /path/to/isic-dicm-17k \
  --output-dir outputs/stage1 \
  --backbone resnet50 \
  --modality image_metadata \
  --training-mode feature_extraction
```

The MetaFormer Stage 1 workflow also uses the predefined training and validation metadata files.

## 2. SIIM-ISIC 2020

The SIIM-ISIC 2020 hidden test set was used for external evaluation.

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

The hidden test set contains **10,982 images**.

Ground-truth labels for this test set are not available locally. External performance was therefore evaluated using Kaggle Public and Private ROC AUC.

## 3. Stage 2 and Stage 3

Stage 2 and Stage 3 use the same external ISIC-DICM-17K and SIIM-ISIC 2020 dataset locations.

For Stage 2:

```bash
python src/stage2_generate_notes.py \
  --mode dry-run \
  --data-dir /path/to/isic-dicm-17k \
  --siim-dir /path/to/siim-isic-2020 \
  --out-dir outputs/stage2_corrected
```

For Stage 3:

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

The dry-run options are useful for checking data loading and pipeline integrity without performing full model training.

## 4. Version-Control Rules

Dataset files must remain outside Git version control.

Do not commit:

- dermoscopic images;
- ISIC-DICM-17K dataset copies;
- SIIM-ISIC 2020 dataset copies;
- patient-level data;
- generated prediction files;
- trained model checkpoints;
- local credentials.

The project `.gitignore` is configured to exclude local dataset and generated-output directories.
