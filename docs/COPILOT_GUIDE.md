# GitHub Copilot Guide for This Project

GitHub Copilot can be used to support code maintenance, debugging and documentation during this MSc dissertation project. Any suggested changes should be reviewed carefully to ensure that the experimental methodology remains unchanged.

## Safe Uses of Copilot

Copilot can be useful for:

- improving comments and docstrings;
- refactoring repeated code into functions;
- adding command-line arguments;
- improving logging;
- creating small helper scripts;
- writing tests for data loading and path handling;
- improving documentation.

## Areas Requiring Care

Copilot suggestions should be reviewed particularly carefully when they affect:

- model architecture;
- loss functions;
- dataset splitting;
- data augmentation;
- label mapping;
- random seeds;
- preprocessing;
- training schedules;
- metric calculations;
- leakage-prevention logic.

Changes in these areas may alter the reported dissertation results or make an experiment inconsistent with the documented methodology.

## Recommended Copilot Prompt

```text
Refactor this code for readability without changing the experimental logic, model architecture, random seeds, data split, label mapping, preprocessing, training procedure, or evaluation metrics. Add comments where helpful and explain any proposed changes before applying them.
```

## Suggested Repository Review Prompt

```text
Review this repository and identify any hard-coded paths, missing dependencies, portability issues, or reproducibility risks. Do not modify the model logic, dataset split, label mapping, random seeds, training procedure, or evaluation metrics.
```

All Copilot-generated changes should be reviewed before they are committed to the repository.
