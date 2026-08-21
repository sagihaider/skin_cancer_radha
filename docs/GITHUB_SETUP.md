# GitHub Repository Setup

## 1. Repository Setup

The GitHub repository for this MSc dissertation project was created by my supervisor. I was added to the repository as a collaborator so that the implementation, experiment scripts and supporting documentation could be maintained using version control.

The local project repository is connected to the shared GitHub repository through the `origin` remote.

The remote configuration can be checked using:

```bash
git remote -v
```

---

## 2. Working with the Repository

Before making changes, I used Git to check the current branch and working-tree status:

```bash
git status -sb
```

Available local and remote branches can be inspected using:

```bash
git branch -a
```

Recent commit history can be viewed using:

```bash
git log --oneline --decorate --graph
```

When required, the latest remote branch information can be retrieved without changing the local working files using:

```bash
git fetch origin --prune
```

---

## 3. Development Branches

Reproducibility work and final repository preparation were carried out on a separate development branch before the final changes were prepared for the shared repository.

Using a separate branch allowed the source-code and documentation changes to be reviewed before updating the main project history.

A new branch can be created using:

```bash
git switch -c <branch-name>
```

The current branches and their upstream status can be checked using:

```bash
git branch -vv
```

---

## 4. Reviewing Changes

Before committing changes, I reviewed the repository using:

```bash
git status
git diff
```

A whitespace and formatting check was also used:

```bash
git diff --check
```

The Python source files can be syntax checked using:

```bash
python -m compileall -q src
```

These checks help identify accidental changes before a commit is created.

---

## 5. Committing Changes

After reviewing the modified files, changes can be added and committed using:

```bash
git add <files>
git status
git commit -m "Description of completed work"
```

The repository status can then be checked again using:

```bash
git status -sb
```

Commit messages were used throughout the project to record the main implementation, reproducibility and documentation changes.

---

## 6. Pushing Changes

Once the local changes have been reviewed and committed, a branch can be pushed to the shared GitHub repository using:

```bash
git push -u origin <branch-name>
```

For a branch that is already tracking a remote branch:

```bash
git push
```

Before the final project handover, the local and remote repository states can be checked to confirm that the intended commits have been uploaded successfully.

---

## 7. Files Excluded from GitHub

Large datasets, trained models and private credentials are not stored in the GitHub repository.

The following files and folders are kept outside version control:

- ISIC-DICM-17K dataset files
- SIIM-ISIC 2020 dataset files
- trained model checkpoints
- `.keras`, `.pth` and other model-weight files
- generated prediction files
- large experiment-output folders
- local Python virtual environments
- `.env` files
- API keys
- Kaggle credentials

These exclusions are managed through the project `.gitignore` file.

---

## 8. Repository Documentation

The main documentation included in the repository is:

- `README.md` — overview of the dissertation project and experimental workflow
- `docs/VM_SETUP.md` — environment setup and reproducibility guidance
- `docs/EXPERIMENT_LOG.md` — record of the completed experiments and evaluations
- `.vscode/launch.json` — VS Code configurations for selected project checks

Together, these files provide the information required to understand the project structure and reproduce the supported workflows when the required external datasets and model artefacts are available.
