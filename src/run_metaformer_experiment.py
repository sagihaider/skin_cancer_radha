"""
MetaFormer Benchmark Experiment
Official PyTorch implementation for reproducing the CVPRW 2025 paper.

Supports:
- MetaFormer-0
- MetaFormer-1
- MetaFormer-2

Modalities:
- image
- image_metadata

Training Modes:
- feature_extraction
- fine_tuning
"""

from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from typing import Tuple

from PIL import Image
from torchvision import transforms

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset


import sys

METAFORMER_DIR = (
    Path(__file__).resolve().parent.parent
    / "external"
    / "MetaFormer"
)

sys.path.insert(0, str(METAFORMER_DIR))

from models.MetaFG import (
    MetaFG_0,
    MetaFG_1,
    MetaFG_2,
)
from models.MetaFG_meta import (
    MetaFG_meta_0,
    MetaFG_meta_1,
    MetaFG_meta_2,
)

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="MetaFormer Benchmark Experiment"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Dataset directory",
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Directory containing dermoscopic images",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/metaformer"),
        help="Output directory",
    )

    parser.add_argument(
        "--img-size",
        type=int,
        default=224,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--backbone",
        type=str,
        default="metaformer_0",
        choices=[
            "metaformer_0",
            "metaformer_1",
            "metaformer_2",
        ],
    )

    parser.add_argument(
        "--modality",
        type=str,
        default="image_metadata",
        choices=[
            "image",
            "image_metadata",
        ],
    )

    parser.add_argument(
        "--training-mode",
        type=str,
        default="fine_tuning",
        choices=[
            "feature_extraction",
            "fine_tuning",
        ],
    )

    parser.add_argument(
        "--early-stopping",
        type=int,
        default=5,
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:

    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def normalise_site(site: str) -> str:

    if site in [
        "anterior torso",
        "posterior torso",
        "lateral torso",
    ]:
        return "torso"

    return site


def build_transforms(img_size: int):

    train_transform = transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size)
            ),
            transforms.RandomHorizontalFlip(
                p=0.5
            ),
            transforms.RandomVerticalFlip(
                p=0.5
            ),
            transforms.RandomRotation(
                degrees=20
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize(
                (img_size, img_size)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406,
                ],
                std=[
                    0.229,
                    0.224,
                    0.225,
                ],
            ),
        ]
    )

    return train_transform, val_transform

class SkinLesionDataset(Dataset):

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: Path,
        transform=None,
        modality: str = "image_metadata",
    ):

        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
        self.modality = modality

    def __len__(self) -> int:

        return len(self.dataframe)

    def __getitem__(self, index: int):

        row = self.dataframe.iloc[index]

        image_id = str(row["image_id"])
        image_path = self.image_dir / f"{image_id}.jpg"

        if not image_path.exists():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            if self.transform is not None:
                image = self.transform(image)

        label = torch.tensor(
            row["label"],
            dtype=torch.float32,
        )

        if self.modality == "image":

            return {
                "image": image,
                "label": label,
            }

        if self.modality == "image_metadata":

            metadata = torch.tensor(
                row["metadata_vector"],
                dtype=torch.float32,
            )

            return {
                "image": image,
                "metadata": metadata,
                "label": label,
            }

        raise ValueError(
            f"Unsupported modality: {self.modality}"
        )


def prepare_dataframe(
    data_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, int]:

    print("\n" + "=" * 70)
    print("Loading official train/validation split")
    print("=" * 70)

    train_csv = data_dir / "train-set-metadata.csv"
    val_csv = data_dir / "valid-set-metadata.csv"

    # Backward compatibility with the historical local aliases used
    # during the verified MetaFormer experiments.
    if not train_csv.exists():
        train_csv = data_dir / "authors_train_set_metadata.csv"

    if not val_csv.exists():
        val_csv = data_dir / "authors_valid_set_metadata.csv"

    if not train_csv.exists():
        raise FileNotFoundError(
            f"Training CSV not found: {train_csv}"
        )

    if not val_csv.exists():
        raise FileNotFoundError(
            f"Validation CSV not found: {val_csv}"
        )

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)

    print(f"Train samples : {len(train_df)}")
    print(f"Validation    : {len(val_df)}")

    required_columns = {
        "isic_id",
        "class",
        "age_approx",
        "sex",
        "anatom_site_general",
    }

    missing_train = required_columns.difference(
        train_df.columns
    )

    missing_val = required_columns.difference(
        val_df.columns
    )

    if missing_train:
        raise ValueError(
            "Training CSV is missing columns: "
            f"{sorted(missing_train)}"
        )

    if missing_val:
        raise ValueError(
            "Validation CSV is missing columns: "
            f"{sorted(missing_val)}"
        )

    train_df = train_df.copy()
    val_df = val_df.copy()

    train_df["image_id"] = (
        train_df["isic_id"]
        .astype(str)
        .str.replace(".jpg", "", regex=False)
    )

    val_df["image_id"] = (
        val_df["isic_id"]
        .astype(str)
        .str.replace(".jpg", "", regex=False)
    )

    train_df["label"] = pd.to_numeric(
        train_df["class"],
        errors="coerce",
    ).fillna(0).astype(int)

    val_df["label"] = pd.to_numeric(
        val_df["class"],
        errors="coerce",
    ).fillna(0).astype(int)

    train_df["age_approx"] = pd.to_numeric(
        train_df["age_approx"],
        errors="coerce",
    )

    val_df["age_approx"] = pd.to_numeric(
        val_df["age_approx"],
        errors="coerce",
    )

    age_median = train_df["age_approx"].median()

    if pd.isna(age_median):
        raise ValueError(
            "Training age column contains no valid values."
        )

    train_df["age_approx"] = (
        train_df["age_approx"]
        .fillna(age_median)
        .astype(float)
    )

    val_df["age_approx"] = (
        val_df["age_approx"]
        .fillna(age_median)
        .astype(float)
    )

    train_df["sex"] = train_df["sex"].replace(
        ["nan", "NaN", ""],
        np.nan,
    )

    sex_mode_values = train_df["sex"].dropna().mode()

    if sex_mode_values.empty:
        sex_mode = "unknown"
    else:
        sex_mode = str(sex_mode_values.iloc[0])

    train_df["sex"] = (
        train_df["sex"]
        .fillna(sex_mode)
        .astype(str)
        .str.lower()
        .str.strip()
    )

    val_df["sex"] = (
        val_df["sex"]
        .replace(
            ["nan", "NaN", ""],
            np.nan,
        )
        .fillna(sex_mode)
        .astype(str)
        .str.lower()
        .str.strip()
    )

    train_df["anatom_site_general"] = (
        train_df["anatom_site_general"]
        .replace(
            ["nan", "NaN", ""],
            np.nan,
        )
        .fillna("unknown")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    val_df["anatom_site_general"] = (
        val_df["anatom_site_general"]
        .replace(
            ["nan", "NaN", ""],
            np.nan,
        )
        .fillna("unknown")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    age_min = train_df["age_approx"].min()
    age_max = train_df["age_approx"].max()

    for df in [train_df, val_df]:

        if age_max == age_min:
            df["age_norm"] = 0.0
        else:
            df["age_norm"] = (
                df["age_approx"] - age_min
            ) / (age_max - age_min)

        df["sex_enc"] = (
            df["sex"] == "female"
        ).astype(np.float32)

        df["site_norm"] = (
            df["anatom_site_general"]
            .apply(normalise_site)
        )

    site_mapping = {
        "head/neck": 0,
        "torso": 1,
        "upper extremity": 2,
        "lower extremity": 3,
        "palms/soles": 4,
        "oral/genital": 5,
        "unknown": 6,
    }

    num_sites = 7
    meta_dim = 2 + num_sites

    for df in [train_df, val_df]:

        df["site_idx"] = (
            df["site_norm"]
            .map(site_mapping)
            .fillna(site_mapping["unknown"])
            .astype(int)
        )

        metadata_vectors = []

        for _, row in df.iterrows():

            site_onehot = np.zeros(
                num_sites,
                dtype=np.float32,
            )

            site_index = int(row["site_idx"])
            site_onehot[site_index] = 1.0

            metadata_vector = np.concatenate(
                [
                    np.array(
                        [
                            row["age_norm"],
                            row["sex_enc"],
                        ],
                        dtype=np.float32,
                    ),
                    site_onehot,
                ]
            ).astype(np.float32)

            metadata_vectors.append(
                metadata_vector
            )

        df["metadata_vector"] = metadata_vectors

    print("\nLabel distribution")
    print(
        "Train benign       : "
        f"{int((train_df['label'] == 0).sum())}"
    )
    print(
        "Train malignant    : "
        f"{int((train_df['label'] == 1).sum())}"
    )
    print(
        "Validation benign  : "
        f"{int((val_df['label'] == 0).sum())}"
    )
    print(
        "Validation malignant: "
        f"{int((val_df['label'] == 1).sum())}"
    )

    print(f"\nMetadata dimension : {meta_dim}")

    first_metadata_vector = (
        train_df["metadata_vector"].iloc[0]
    )

    print(
        "Example metadata shape: "
        f"{first_metadata_vector.shape}"
    )

    if len(first_metadata_vector) != meta_dim:
        raise ValueError(
            "Metadata vector dimension does not match "
            f"the expected dimension of {meta_dim}."
        )

    return train_df, val_df, meta_dim


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    image_dir: Path,
    img_size: int,
    batch_size: int,
    modality: str,
):

    train_transform, val_transform = build_transforms(
        img_size
    )

    train_dataset = SkinLesionDataset(
        dataframe=train_df,
        image_dir=image_dir,
        transform=train_transform,
        modality=modality,
    )

    val_dataset = SkinLesionDataset(
        dataframe=val_df,
        image_dir=image_dir,
        transform=val_transform,
        modality=modality,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    )


def build_metaformer_model(
    backbone: str,
    modality: str,
    meta_dim: int,
) -> nn.Module:

    image_model_builders = {
        "metaformer_0": MetaFG_0,
        "metaformer_1": MetaFG_1,
        "metaformer_2": MetaFG_2,
    }

    metadata_model_builders = {
        "metaformer_0": MetaFG_meta_0,
        "metaformer_1": MetaFG_meta_1,
        "metaformer_2": MetaFG_meta_2,
    }

    if backbone not in image_model_builders:
        raise ValueError(
            f"Unsupported backbone: {backbone}"
        )

    if modality == "image":
        model = image_model_builders[backbone](
            pretrained=False,
            num_classes=1,
        )

    elif modality == "image_metadata":

        if meta_dim != 9:
            raise ValueError(
                "The image_metadata model expects 9 metadata features: "
                "age (1), sex (1), and anatomical site (7). "
                f"Received {meta_dim} features."
            )

        model = metadata_model_builders[backbone](
            pretrained=False,
            num_classes=1,
            meta_dims=[2, 7],
        )

    else:
        raise ValueError(
            f"Unsupported modality: {modality}"
        )

    return model


def load_pretrained_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
) -> None:

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {checkpoint_path}"
        )

    print("\n" + "=" * 70)
    print("Loading pretrained checkpoint")
    print("=" * 70)
    print(f"Checkpoint: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Expected the checkpoint to contain a state dictionary."
        )

    model_state = model.state_dict()

    compatible_state = {}
    skipped_keys = []

    for key, value in checkpoint.items():

        if (
            key in model_state
            and model_state[key].shape == value.shape
        ):
            compatible_state[key] = value
        else:
            skipped_keys.append(key)

    load_result = model.load_state_dict(
        compatible_state,
        strict=False,
    )

    print(
        f"Checkpoint parameters : {len(checkpoint)}"
    )
    print(
        f"Compatible parameters : {len(compatible_state)}"
    )
    print(
        f"Skipped parameters    : {len(skipped_keys)}"
    )
    print(
        f"Missing model keys    : "
        f"{len(load_result.missing_keys)}"
    )
    print(
        f"Unexpected keys       : "
        f"{len(load_result.unexpected_keys)}"
    )

    print("\nExamples of skipped checkpoint keys:")

    for key in skipped_keys[:10]:
        print(f"  - {key}")

    print("\nPretrained weights loaded successfully.")

def configure_training_mode(
    model: nn.Module,
    training_mode: str,
) -> None:

    if training_mode == "fine_tuning":

        for parameter in model.parameters():
            parameter.requires_grad = True

        print("\nTraining configuration: fine tuning")
        print("All model parameters are trainable.")

    elif training_mode == "feature_extraction":

        for parameter in model.parameters():
            parameter.requires_grad = False

        trainable_keywords = [
            "head",
            "meta",
            "aggregate",
            "cl_1_fc",
        ]

        for name, parameter in model.named_parameters():

            if any(
                keyword in name
                for keyword in trainable_keywords
            ):
                parameter.requires_grad = True

        print("\nTraining configuration: feature extraction")
        print("Backbone frozen; classifier and metadata layers trainable.")

    else:
        raise ValueError(
            f"Unsupported training mode: {training_mode}"
        )

def run_single_training_step(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    modality: str,
    learning_rate: float,
) -> None:

    print("\n" + "=" * 70)
    print("Single training-step test")
    print("=" * 70)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters(),
        ),
        lr=learning_rate,
    )

    model.train()

    batch = next(iter(train_loader))

    images = batch["image"].to(device)
    labels = batch["label"].to(device).float()

    optimizer.zero_grad()

    if modality == "image":
        outputs = model(images)
    else:
        metadata = batch["metadata"].to(device)
        outputs = model(images, metadata)

    outputs = outputs.squeeze(1)

    loss = criterion(
        outputs,
        labels,
    )

    loss.backward()
    optimizer.step()

    probabilities = torch.sigmoid(outputs)

    print(f"Output shape       : {outputs.shape}")
    print(f"Label shape        : {labels.shape}")
    print(f"Training loss      : {loss.item():.6f}")
    print(
        f"Predicted probability: "
        f"{probabilities.detach().cpu().numpy()}"
    )

    print("Single training step completed successfully.")

def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    modality: str,
) -> float:

    model.train()

    running_loss = 0.
    total_samples = 0

    for batch_index, batch in enumerate(train_loader, start=1):

    

        images = batch["image"].to(device)
        labels = batch["label"].to(device).float()

        optimizer.zero_grad()

        if modality == "image":
            outputs = model(images)
        else:
            metadata = batch["metadata"].to(device)
            outputs = model(images, metadata)

        outputs = outputs.squeeze(1)

        loss = criterion(
            outputs,
            labels,
        )

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size
        total_samples += batch_size

        if batch_index % 100 == 0:
            print(
                f"Batch {batch_index}/{len(train_loader)} "
                f"- Loss: {loss.item():.6f}"
            )

    epoch_loss = running_loss / total_samples

    return epoch_loss

def validate_one_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    modality: str,
    max_batches: int | None = None,
) -> tuple[float, float]:

    model.eval()

    running_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch_index, batch in enumerate(
            val_loader,
            start=1,
        ):

            if (
                max_batches is not None
                and batch_index > max_batches
            ):
                break

            images = batch["image"].to(device)
            labels = batch["label"].to(device).float()

            if modality == "image":
                outputs = model(images)
            else:
                metadata = batch["metadata"].to(device)
                outputs = model(images, metadata)

            outputs = outputs.squeeze(1)

            loss = criterion(
                outputs,
                labels,
            )

            probabilities = torch.sigmoid(outputs)

            batch_size = labels.size(0)

            running_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.extend(
                labels.detach().cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.detach().cpu().numpy().tolist()
            )

    if total_samples == 0:
        raise RuntimeError(
            "Validation loader produced no samples."
        )

    validation_loss = running_loss / total_samples

    unique_labels = set(all_labels)

    if len(unique_labels) < 2:
        validation_auc = float("nan")
        print(
            "Validation AUC unavailable because the "
            "test subset contains only one class."
        )
    else:
        validation_auc = roc_auc_score(
            all_labels,
            all_probabilities,
        )

    return validation_loss, validation_auc

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation_auc: float,
    checkpoint_path: Path,
) -> None:

    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_auc": validation_auc,
        },
        checkpoint_path,
    )

    print(f"Checkpoint saved: {checkpoint_path}")

def main() -> None:

    args = parse_args()

    set_seed(args.seed)

    print("=" * 70)
    print("MetaFormer Benchmark")
    print("=" * 70)

    print(f"Backbone      : {args.backbone}")
    print(f"Modality      : {args.modality}")
    print(f"Training Mode : {args.training_mode}")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device        : {device}")

    data_dir = (
        args.data_dir
        .expanduser()
        .resolve()
    )

    image_dir = (
        args.image_dir
        .expanduser()
        .resolve()
    )

    output_dir = (
        args.output_dir
        .expanduser()
        .resolve()
    )

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}"
        )

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"Data directory  : {data_dir}")
    print(f"Image directory : {image_dir}")
    print(f"Output directory: {output_dir}")

    train_df, val_df, meta_dim = prepare_dataframe(
        data_dir
    )

    model = build_metaformer_model(
        backbone=args.backbone,
        modality=args.modality,
        meta_dim=meta_dim,
    )

    checkpoint_filenames = {
        "metaformer_0": "metafg_0_1k_224.pth",
        "metaformer_1": "metafg_1_1k_224.pth",
        "metaformer_2": "metafg_2_1k_224.pth",
    }

    project_root = Path(__file__).resolve().parent.parent

    checkpoint_path = (
        project_root
        / "pretrained_models"
        / checkpoint_filenames[args.backbone]
    )

    load_pretrained_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
    )

    configure_training_mode(
        model=model,
        training_mode=args.training_mode,
    )

    model = model.to(device)

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\n" + "=" * 70)
    print("MetaFormer model")
    print("=" * 70)
    print(f"Backbone             : {args.backbone}")
    print(f"Total parameters     : {total_parameters:,}")
    print(f"Trainable parameters : {trainable_parameters:,}")

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    ) = build_dataloaders(
        train_df=train_df,
        val_df=val_df,
        image_dir=image_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        modality=args.modality,
    )

    print("\n" + "=" * 70)
    print("Part 3 summary")
    print("=" * 70)

    print(f"Training samples   : {len(train_dataset)}")
    print(f"Validation samples : {len(val_dataset)}")
    print(f"Metadata dimension : {meta_dim}")
    print(f"Training batches   : {len(train_loader)}")
    print(f"Validation batches : {len(val_loader)}")

    first_batch = next(iter(train_loader))

    print(
        f"Image batch shape  : "
        f"{first_batch['image'].shape}"
    )

    print(
        f"Label batch shape  : "
        f"{first_batch['label'].shape}"
    )

    if args.modality == "image_metadata":
        print(
            "Metadata batch shape: "
            f"{first_batch['metadata'].shape}"
        )

    model.eval()

    images = first_batch["image"].to(device)

    with torch.no_grad():

        if args.modality == "image":
            outputs = model(images)

        else:
            metadata = first_batch["metadata"].to(device)
            outputs = model(images, metadata)

    print("\n" + "=" * 70)
    print("Forward-pass test")
    print("=" * 70)
    print(f"Model output shape : {outputs.shape}")
    print(f"Model output dtype : {outputs.dtype}")

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        filter(
            lambda parameter: parameter.requires_grad,
            model.parameters(),
        ),
        lr=args.learning_rate,
    )

    best_validation_auc = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    experiment_name = (
        f"{args.backbone}_"
        f"{args.modality}_"
        f"{args.training_mode}"
    )

    checkpoint_path = (
        output_dir
        / experiment_name
        / "best_model.pth"
    )

    for epoch in range(args.epochs):

        print("\n" + "=" * 70)
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print("=" * 70)

        training_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            modality=args.modality,
        )

        validation_loss, validation_auc = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
            modality=args.modality,
            max_batches=None,
        )

        print(f"Training loss   : {training_loss:.6f}")
        print(f"Validation loss : {validation_loss:.6f}")
        print(f"Validation AUC  : {validation_auc:.6f}")
        

        if validation_auc > best_validation_auc:

            best_validation_auc = validation_auc
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=best_epoch,
                validation_auc=validation_auc,
                checkpoint_path=checkpoint_path,
            )

            print("Best model updated.")

        else:
            epochs_without_improvement += 1

            print(
                "Epochs without improvement: "
                f"{epochs_without_improvement}/"
                f"{args.early_stopping}"
            )

            if (
                epochs_without_improvement
                >= args.early_stopping
            ):
                print("Early stopping triggered.")
                break
            print(f"Best validation AUC so far : {best_validation_auc:.6f}")

    print("\n" + "=" * 70)
    print("Training complete")
    print("=" * 70)

    print(f"Best epoch          : {best_epoch}")
    print(
        f"Best validation AUC : "
        f"{best_validation_auc:.6f}"
    )


if __name__ == "__main__":
    main()