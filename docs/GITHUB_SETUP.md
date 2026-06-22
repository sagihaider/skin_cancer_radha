# GitHub Setup Guide

## 1. Create a private repository

Recommended repository name:

```text
skin_cancer_radha
```

Set visibility to **Private**.

## 2. Initialise Git locally

From inside this folder:

```bash
git init
git add .
git commit -m "Initial GitHub-ready project structure"
```

## 3. Connect to GitHub

Replace `<YOUR_GITHUB_USERNAME_OR_ORG>` with your GitHub account or organisation.

```bash
git branch -M main
git remote add origin git@github.com:<YOUR_GITHUB_USERNAME_OR_ORG>/skin_cancer_radha.git
git push -u origin main
```

If using HTTPS instead of SSH:

```bash
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME_OR_ORG>/skin_cancer_radha.git
git push -u origin main
```

## 4. Add your student

In GitHub:

```text
Repository → Settings → Collaborators → Add people
```

Recommended permission: **Write**.

## 5. Suggested first branch

```bash
git checkout -b reproduction/stage1-rerun
git push -u origin reproduction/stage1-rerun
```

The student should work on this branch and open Pull Requests for review.
