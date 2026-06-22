# Contributing Guidelines

This repository is for re-running and verifying the Skin Cancer CVPR Workshop 2025 experiments.

## Working with branches

Use separate branches for each task:

- `reproduction/stage1-rerun`
- `bugfix/<short-description>`
- `experiment/<short-description>`
- `analysis/<short-description>`

Please do not work directly on `main`.

## Pull requests

All changes should be submitted using a Pull Request. A Pull Request should include:

1. What changed.
2. Why the change was required.
3. Whether it changes the original experimental logic.
4. The command used to test the change.
5. The output location for any new results.

## Reproducibility rules

- Do not change model logic while reproducing the published baseline unless agreed with the supervisor.
- Keep original random seeds unless explicitly running a seed-sensitivity experiment.
- Record every run in `docs/EXPERIMENT_LOG.md`.
- Save train/validation/test split CSV files for each official run.
- Do not commit datasets, patient data, images, or trained model weights.

## Dataset policy

The dataset should stay in OneDrive, an external drive, or a secured VM location. Only small documentation files explaining the expected structure should be committed.

## Commit message examples

```bash
git commit -m "Add Stage 1 reproduction run instructions"
git commit -m "Fix dataset path handling for local VM"
git commit -m "Add ROC curve export for Stage 1"
```
