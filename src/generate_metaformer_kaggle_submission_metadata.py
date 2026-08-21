from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METAFORMER_DIR = PROJECT_ROOT / "external" / "MetaFormer"
sys.path.insert(0, str(METAFORMER_DIR))

from models.MetaFG_meta import MetaFG_meta_0, MetaFG_meta_1, MetaFG_meta_2  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SIIM-ISIC 2020 predictions for MetaFormer image + metadata."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="ISIC-DICM-17K folder containing train-set-metadata.csv (authors_train_set_metadata.csv is also accepted).",
    )
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--test-image-dir", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument(
        "--backbone",
        default="metaformer_0",
        choices=["metaformer_0", "metaformer_1", "metaformer_2"],
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def normalise_site(site: str) -> str:
    if site in {"anterior torso", "posterior torso", "lateral torso"}:
        return "torso"
    return site


def resolve_site_column(df: pd.DataFrame) -> str:
    for column in ["anatom_site_general_challenge", "anatom_site_general"]:
        if column in df.columns:
            return column
    raise ValueError(
        "test.csv needs anatom_site_general_challenge or anatom_site_general."
    )


def get_training_parameters(data_dir: Path) -> dict:
    train_csv = data_dir / "train-set-metadata.csv"

    # Backward compatibility with the historical local alias used
    # during the verified MetaFormer experiments.
    if not train_csv.exists():
        train_csv = data_dir / "authors_train_set_metadata.csv"

    if not train_csv.exists():
        raise FileNotFoundError(f"Training metadata CSV not found: {train_csv}")

    train_df = pd.read_csv(train_csv)
    required = {"age_approx", "sex"}
    missing = required.difference(train_df.columns)
    if missing:
        raise ValueError(f"Training CSV missing columns: {sorted(missing)}")

    ages = pd.to_numeric(train_df["age_approx"], errors="coerce")
    age_median = ages.median()
    if pd.isna(age_median):
        raise ValueError("Training age column contains no valid values.")
    ages = ages.fillna(age_median).astype(float)

    sex_values = train_df["sex"].replace(["nan", "NaN", ""], np.nan).dropna()
    modes = sex_values.mode()
    sex_mode = "unknown" if modes.empty else str(modes.iloc[0]).lower().strip()

    return {
        "age_median": float(age_median),
        "age_min": float(ages.min()),
        "age_max": float(ages.max()),
        "sex_mode": sex_mode,
    }


def prepare_test_metadata(test_df: pd.DataFrame, params: dict) -> pd.DataFrame:
    required = {"image_name", "age_approx", "sex"}
    missing = required.difference(test_df.columns)
    if missing:
        raise ValueError(f"test.csv missing columns: {sorted(missing)}")

    site_column = resolve_site_column(test_df)
    df = test_df.copy()

    df["age_approx"] = pd.to_numeric(df["age_approx"], errors="coerce")
    df["age_approx"] = df["age_approx"].fillna(params["age_median"]).astype(float)

    df["sex"] = (
        df["sex"]
        .replace(["nan", "NaN", ""], np.nan)
        .fillna(params["sex_mode"])
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df["site_norm"] = (
        df[site_column]
        .replace(["nan", "NaN", ""], np.nan)
        .fillna("unknown")
        .astype(str)
        .str.lower()
        .str.strip()
        .apply(normalise_site)
    )

    age_min = params["age_min"]
    age_max = params["age_max"]
    if age_max == age_min:
        df["age_norm"] = 0.0
    else:
        df["age_norm"] = (df["age_approx"] - age_min) / (age_max - age_min)

    df["sex_enc"] = (df["sex"] == "female").astype(np.float32)

    site_mapping = {
        "head/neck": 0,
        "torso": 1,
        "upper extremity": 2,
        "lower extremity": 3,
        "palms/soles": 4,
        "oral/genital": 5,
        "unknown": 6,
    }
    df["site_idx"] = (
        df["site_norm"].map(site_mapping).fillna(site_mapping["unknown"]).astype(int)
    )

    vectors = []
    for _, row in df.iterrows():
        onehot = np.zeros(7, dtype=np.float32)
        onehot[int(row["site_idx"])] = 1.0
        vector = np.concatenate(
            [
                np.array([row["age_norm"], row["sex_enc"]], dtype=np.float32),
                onehot,
            ]
        ).astype(np.float32)
        vectors.append(vector)

    df["metadata_vector"] = vectors
    if df["metadata_vector"].iloc[0].shape != (9,):
        raise RuntimeError("Metadata vector must have 9 values.")
    return df


class SIIMMetadataDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, image_dir: Path, transform) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int):
        row = self.dataframe.iloc[index]
        image_name = str(row["image_name"])
        image_path = self.image_dir / f"{image_name}.jpg"
        if not image_path.exists():
            raise FileNotFoundError(f"Test image not found: {image_path}")

        with Image.open(image_path) as image:
            image = self.transform(image.convert("RGB"))

        metadata = torch.tensor(row["metadata_vector"], dtype=torch.float32)
        return {"image": image, "metadata": metadata, "image_name": image_name}


def build_transform(img_size: int):
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def build_model(backbone: str) -> nn.Module:
    builders = {
        "metaformer_0": MetaFG_meta_0,
        "metaformer_1": MetaFG_meta_1,
        "metaformer_2": MetaFG_meta_2,
    }
    return builders[backbone](pretrained=False, num_classes=1, meta_dims=[2, 7])


def load_checkpoint(model: nn.Module, path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Invalid checkpoint: model_state_dict is missing.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return checkpoint


def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    names, probabilities = [], []

    with torch.no_grad():
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            metadata = batch["metadata"].to(device, non_blocking=True)
            logits = model(images, metadata).squeeze(1)
            probs = torch.sigmoid(logits)

            names.extend(batch["image_name"])
            probabilities.extend(probs.detach().cpu().numpy().tolist())

            if batch_index % 50 == 0:
                print(f"Processed batch {batch_index}/{len(loader)}")

    return names, probabilities


def main() -> None:
    args = parse_args()

    checkpoint_path = args.checkpoint.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    test_csv_path = args.test_csv.expanduser().resolve()
    test_image_dir = args.test_image_dir.expanduser().resolve()
    sample_path = args.sample_submission.expanduser().resolve()
    output_file = args.output_file.expanduser().resolve()

    for path in [checkpoint_path, data_dir, test_csv_path, test_image_dir, sample_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("MetaFormer Image + Metadata Kaggle Submission Generator")
    print("=" * 70)
    print(f"Backbone       : {args.backbone}")
    print(f"Checkpoint     : {checkpoint_path}")
    print(f"Device         : {device}")

    test_df = pd.read_csv(test_csv_path)
    sample_submission = pd.read_csv(sample_path)
    if len(test_df) != len(sample_submission):
        raise ValueError("test.csv and sample_submission.csv row counts differ.")

    params = get_training_parameters(data_dir)
    prepared_df = prepare_test_metadata(test_df, params)

    print(f"Test samples       : {len(prepared_df)}")
    print("Metadata dimension : 9")
    print(f"Training age median: {params['age_median']}")
    print(f"Training age range : {params['age_min']} to {params['age_max']}")
    print(f"Training sex mode  : {params['sex_mode']}")

    dataset = SIIMMetadataDataset(
        prepared_df,
        test_image_dir,
        build_transform(args.img_size),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.backbone)
    checkpoint = load_checkpoint(model, checkpoint_path)
    print(f"Checkpoint epoch         : {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint validation AUC: {checkpoint.get('validation_auc', 'unknown')}")

    model = model.to(device)
    image_names, probabilities = predict(model, loader, device)

    prediction_df = pd.DataFrame({"image_name": image_names, "target": probabilities})
    submission = sample_submission[["image_name"]].merge(
        prediction_df,
        on="image_name",
        how="left",
        validate="one_to_one",
    )

    if submission["target"].isna().any():
        raise RuntimeError(f"{int(submission['target'].isna().sum())} rows lack predictions.")
    if len(submission) != 10982:
        raise RuntimeError(f"Unexpected row count: {len(submission)}")
    if not submission["target"].between(0.0, 1.0).all():
        raise RuntimeError("Predictions are outside 0 to 1.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_file, index=False)

    print("\n" + "=" * 70)
    print("Submission generated successfully")
    print("=" * 70)
    print(f"Rows           : {len(submission)}")
    print(f"Minimum target : {submission['target'].min():.8f}")
    print(f"Maximum target : {submission['target'].max():.8f}")
    print(f"Mean target    : {submission['target'].mean():.8f}")
    print(f"Saved to       : {output_file}")
    print("\nFirst five rows:")
    print(submission.head())


if __name__ == "__main__":
    main()