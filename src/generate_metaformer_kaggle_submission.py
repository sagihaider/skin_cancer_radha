from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# ---------------------------------------------------------------------
# Import the official MetaFormer implementation
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METAFORMER_DIR = (
    PROJECT_ROOT
    / "external"
    / "MetaFormer"
)

sys.path.insert(0, str(METAFORMER_DIR))

from models.MetaFG import (  # noqa: E402
    MetaFG_0,
    MetaFG_1,
    MetaFG_2,
)


# ---------------------------------------------------------------------
# Command-line arguments
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Generate SIIM-ISIC 2020 Kaggle predictions."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the trained best_model.pth checkpoint.",
    )

    parser.add_argument(
        "--test-csv",
        type=Path,
        required=True,
        help="Path to SIIM-ISIC 2020 test.csv.",
    )

    parser.add_argument(
        "--test-image-dir",
        type=Path,
        required=True,
        help="Directory containing SIIM-ISIC 2020 JPEG test images.",
    )

    parser.add_argument(
        "--sample-submission",
        type=Path,
        required=True,
        help="Path to sample_submission.csv.",
    )

    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
        help="Output submission CSV path.",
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
        "--num-workers",
        type=int,
        default=0,
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

class SIIMTestDataset(Dataset):

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: Path,
        transform,
    ) -> None:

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
            raise FileNotFoundError(
                f"Test image not found: {image_path}"
            )

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return {
            "image": image,
            "image_name": image_name,
        }


# ---------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------

def build_test_transform(img_size: int):

    return transforms.Compose(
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


# ---------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------

def build_model(backbone: str) -> nn.Module:

    model_builders = {
        "metaformer_0": MetaFG_0,
        "metaformer_1": MetaFG_1,
        "metaformer_2": MetaFG_2,
    }

    model = model_builders[backbone](
        pretrained=False,
        num_classes=1,
    )

    return model


# ---------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------

def load_trained_checkpoint(
    model: nn.Module,
    checkpoint_path: Path,
) -> dict:

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Checkpoint must be a dictionary."
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    return checkpoint


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------

def generate_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
):

    model.eval()

    image_names = []
    probabilities = []

    with torch.no_grad():

        for batch_index, batch in enumerate(
            loader,
            start=1,
        ):

            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            outputs = model(images)
            outputs = outputs.squeeze(1)

            batch_probabilities = torch.sigmoid(
                outputs
            )

            image_names.extend(
                batch["image_name"]
            )

            probabilities.extend(
                batch_probabilities
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            if batch_index % 50 == 0:
                print(
                    f"Processed batch "
                    f"{batch_index}/{len(loader)}"
                )

    return image_names, probabilities


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    args = parse_args()

    checkpoint_path = (
        args.checkpoint
        .expanduser()
        .resolve()
    )

    test_csv_path = (
        args.test_csv
        .expanduser()
        .resolve()
    )

    test_image_dir = (
        args.test_image_dir
        .expanduser()
        .resolve()
    )

    sample_submission_path = (
        args.sample_submission
        .expanduser()
        .resolve()
    )

    output_file = (
        args.output_file
        .expanduser()
        .resolve()
    )

    for required_path in [
        checkpoint_path,
        test_csv_path,
        test_image_dir,
        sample_submission_path,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(
                f"Required path not found: {required_path}"
            )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print("MetaFormer Kaggle Submission Generator")
    print("=" * 70)

    print(f"Backbone       : {args.backbone}")
    print(f"Checkpoint     : {checkpoint_path}")
    print(f"Test CSV       : {test_csv_path}")
    print(f"Test images    : {test_image_dir}")
    print(f"Output file    : {output_file}")
    print(f"Device         : {device}")

    test_df = pd.read_csv(test_csv_path)
    sample_submission = pd.read_csv(
        sample_submission_path
    )

    required_test_columns = {
        "image_name",
    }

    missing_columns = (
        required_test_columns
        .difference(test_df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Test CSV is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if len(test_df) != len(sample_submission):
        raise ValueError(
            "test.csv and sample_submission.csv "
            "contain different numbers of rows."
        )

    print(f"Test samples   : {len(test_df)}")

    test_transform = build_test_transform(
        args.img_size
    )

    test_dataset = SIIMTestDataset(
        dataframe=test_df,
        image_dir=test_image_dir,
        transform=test_transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(args.backbone)

    checkpoint = load_trained_checkpoint(
        model=model,
        checkpoint_path=checkpoint_path,
    )

    print(
        "Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        "Checkpoint validation AUC: "
        f"{checkpoint.get('validation_auc', 'unknown')}"
    )

    model = model.to(device)

    image_names, probabilities = generate_predictions(
        model=model,
        loader=test_loader,
        device=device,
    )

    prediction_df = pd.DataFrame(
        {
            "image_name": image_names,
            "target": probabilities,
        }
    )

    submission = sample_submission[
        ["image_name"]
    ].merge(
        prediction_df,
        on="image_name",
        how="left",
        validate="one_to_one",
    )

    if submission["target"].isna().any():
        missing_count = int(
            submission["target"].isna().sum()
        )

        raise RuntimeError(
            f"{missing_count} submission rows "
            "do not have predictions."
        )

    if len(submission) != 10982:
        raise RuntimeError(
            "Unexpected submission row count: "
            f"{len(submission)}"
        )

    if not submission["target"].between(
        0.0,
        1.0,
    ).all():
        raise RuntimeError(
            "Predictions are outside the range 0–1."
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    submission.to_csv(
        output_file,
        index=False,
    )

    print("\n" + "=" * 70)
    print("Submission generated successfully")
    print("=" * 70)

    print(f"Rows             : {len(submission)}")
    print(
        f"Minimum target   : "
        f"{submission['target'].min():.8f}"
    )
    print(
        f"Maximum target   : "
        f"{submission['target'].max():.8f}"
    )
    print(
        f"Mean target      : "
        f"{submission['target'].mean():.8f}"
    )
    print(f"Saved to         : {output_file}")

    print("\nFirst five rows:")
    print(submission.head())


if __name__ == "__main__":
    main()