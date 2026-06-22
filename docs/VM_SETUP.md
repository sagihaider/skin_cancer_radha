# VM Setup Guide for Re-running the Skin Cancer Experiments

## Recommended VM

Use an Ubuntu 22.04 or 24.04 VM with:

- GPU: NVIDIA T4, A10, A100, L4, or equivalent
- CPU: 8+ vCPUs
- RAM: 32 GB minimum; 64 GB preferred
- Disk: 200 GB minimum, depending on dataset size
- CUDA-compatible NVIDIA driver

For a first re-run, a T4 or L4 GPU should be sufficient. For repeated ablations or many seeds, use A10/A100 if budget allows.

## Step 1: Create VM

On Azure, AWS, GCP, Paperspace, Lambda Labs, or university HPC, choose an Ubuntu GPU image. Prefer a prebuilt image with NVIDIA drivers and CUDA already installed.

## Step 2: Check GPU

```bash
nvidia-smi
```

If this fails, the GPU driver is not correctly installed.

## Step 3: Install system packages

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git unzip tmux htop libgl1 libglib2.0-0
```

## Step 4: Copy dataset from OneDrive

Option A: Use OneDrive sync/rclone.

```bash
sudo apt install -y rclone
rclone config
mkdir -p /mnt/datasets/isic-dicm-17k
rclone copy onedrive:/PATH_TO_DATASET /mnt/datasets/isic-dicm-17k --progress
```

Option B: Download the dataset zip manually from OneDrive, upload it to the VM, then unzip:

```bash
mkdir -p /mnt/datasets/isic-dicm-17k
unzip dataset.zip -d /mnt/datasets/isic-dicm-17k
```

Confirm:

```bash
ls /mnt/datasets/isic-dicm-17k
ls /mnt/datasets/isic-dicm-17k/images | head
```

## Step 5: Clone or upload this project

```bash
cd ~
# If using git:
# git clone <your-repo-url> skin_cancer_cvprw2025_rerun
cd skin_cancer_cvprw2025_rerun
```

## Step 6: Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Step 7: Confirm TensorFlow GPU access

```bash
python - <<'PY'
import tensorflow as tf
print(tf.__version__)
print(tf.config.list_physical_devices('GPU'))
PY
```

## Step 8: Run a smoke test

```bash
python src/train_stage1.py \
  --data-dir /mnt/datasets/isic-dicm-17k \
  --output-dir outputs/smoke_test \
  --warmup-epochs 1 \
  --total-epochs 2 \
  --batch-size 8
```

## Step 9: Run the full experiment

Use `tmux` so the job continues if your SSH connection drops.

```bash
tmux new -s skin-stage1
source .venv/bin/activate
python src/train_stage1.py \
  --data-dir /mnt/datasets/isic-dicm-17k \
  --output-dir outputs/stage1 \
  --batch-size 32 \
  --warmup-epochs 5 \
  --total-epochs 100
```

Detach from tmux with `Ctrl+B`, then `D`.

Resume later:

```bash
tmux attach -t skin-stage1
```

## Step 10: Collect results

After training, download:

```text
outputs/stage1/results_stage1.json
outputs/stage1/test_roc_curve.png
outputs/stage1/best_model_stage1.keras
outputs/stage1/train_set.csv
outputs/stage1/val_set.csv
outputs/stage1/test_set.csv
```

## Suggested experiment log

Record each run using:

```text
Date:
VM provider/type:
GPU:
TensorFlow version:
Dataset path/version:
Seed:
Batch size:
Warm-up epochs:
Total epochs:
Best validation AUC:
Test AUC:
Notes:
```
