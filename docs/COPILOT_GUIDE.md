# GitHub Copilot Guide for This Project

GitHub Copilot can help with refactoring and debugging, but it should not silently change the experimental method.

## Safe uses of Copilot

- Improve comments and docstrings.
- Refactor repeated code into functions.
- Add command-line arguments.
- Add logging.
- Create small helper scripts.
- Write tests for data loading and path handling.
- Generate documentation.

## Use caution with Copilot for

- Model architecture changes.
- Loss function changes.
- Dataset splitting logic.
- Data augmentation changes.
- Label mapping changes.
- Metric calculation changes.

These may change the reproduced results.

## Recommended Copilot prompt

```text
Refactor this code for readability without changing the experimental logic, model architecture, random seeds, data split, label mapping, or evaluation metrics. Add comments where helpful and explain any proposed changes before applying them.
```

## First Copilot task

Ask Copilot to check:

```text
Review this repository and identify any hard-coded paths, missing dependencies, or reproducibility risks. Do not modify the model logic.
```
