# Skin Cancer Radha: CVPR Workshop 2025 Re-run

This repository is organised to re-run and verify the Skin Cancer CVPR Workshop 2025 experiments locally in VS Code or on a dedicated VM.

The project has been converted from the original Colab-style script into a local, GitHub-friendly structure.

## Repository contents

```text
skin_cancer_radha/
├── src/
│   ├── train_stage1.py
│   └── original_colab_STAGE1_CODE.py
├── configs/
├── data/
│   └── README.md
├── docs/
│   ├── COPILOT_GUIDE.md
│   ├── EXPERIMENT_LOG.md
│   ├── GITHUB_SETUP.md
│   └── VM_SETUP.md
├── experiments/
├── outputs/
├── notebooks/
├── checkpoints/
├── .github/
│   ├── workflows/test.yml
│   └── copilot-instructions/project.md
├── .vscode/
├── .env.example
├── .gitignore
├── CONTRIBUTING.md
├── environment.yml
├── requirements.txt
├── requirements-macos-apple-silicon.txt
└── README.md
```

## Important GitHub rules

Do commit:

- Source code
- Configuration files
- Documentation
- Small result summaries
- Experiment logs

Do **not** commit:

- Dataset images
- Patient data
- OneDrive data
- Trained model weights
- `.env` files
- Large output folders

These are already protected by `.gitignore`.

## Dataset

Keep the dataset outside the repository, for example in OneDrive, an external SSD, or a secure VM folder.

Expected layout:

```text
/path/to/isic-dicm-17k/
├── images/
│   ├── ISIC_xxxxx.jpg
│   └── ...
└── isic-dicm-17k.csv
```

The CSV should include:

```text
diagnosis_1, isic_id, age_approx, sex, anatom_site_general
```

## Mac setup: Apple Silicon M5, 32 GB RAM

Your Mac should be suitable for re-running Stage 1 and related classification experiments, although training may be slower than on an NVIDIA GPU VM.

Use Python 3.11 where possible.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-macos-apple-silicon.txt
```

If `python3.11` is not available, install it through Homebrew or use Conda/Mambaforge.

Alternative Conda setup:

```bash
conda env create -f environment.yml
conda activate skin-cancer-radha
```

## Run Stage 1 experiment

Replace the dataset path with your OneDrive/external dataset path.

```bash
python src/train_stage1.py \
  --data-dir /path/to/isic-dicm-17k \
  --output-dir outputs/stage1
```

## Smoke test first

Before running the full experiment, run a short smoke test:

```bash
python src/train_stage1.py \
  --data-dir /path/to/isic-dicm-17k \
  --output-dir outputs/smoke_test \
  --warmup-epochs 1 \
  --total-epochs 2 \
  --batch-size 8
```

## VS Code

Open this folder in VS Code. Then:

1. Select the `.venv` Python interpreter.
2. Update `.vscode/launch.json` with your dataset path.
3. Press **F5** and select **Run Stage 1 experiment**.

## GitHub + Copilot

See:

- `docs/GITHUB_SETUP.md`
- `docs/COPILOT_GUIDE.md`
- `.github/copilot-instructions/project.md`

Recommended first branch:

```bash
git checkout -b reproduction/stage1-rerun
```

## Outputs

The experiment saves results under the selected output directory, for example:

```text
outputs/stage1/
├── best_model_stage1.keras
├── train_set.csv
├── val_set.csv
├── test_set.csv
├── results_stage1.json
└── test_roc_curve.png
```

## Reproducibility notes

- Original seed preserved: `42`.
- Split: 60% train, 20% validation, 20% test.
- Positive class: `malignant` and `indeterminate/malignant`.
- Model: EfficientNetB3 with image + metadata fusion.
- Warm-up uses frozen backbone.
- Fine-tuning unfreezes the backbone.

Record each official run in `docs/EXPERIMENT_LOG.md`.
