from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import roc_auc_score
from tensorflow.keras.applications.efficientnet import (
    preprocess_input as efficientnet_preprocess,
)
from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet_preprocess,
)

from run_backbone_experiment import (
    make_dataset,
    prepare_dataframe,
    set_reproducibility,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate Train AUC and generate an SIIM-ISIC 2020 "
            "Kaggle submission for a saved EfficientNet or ResNet model."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--test-csv",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--test-image-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--sample-submission",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output-file",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--backbone",
        choices=[
            "efficientnet_b0",
            "efficientnet_b1",
            "efficientnet_b2",
            "efficientnet_b3",
            "efficientnet_b4",
            "resnet50",
        ],
        required=True,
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
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def load_image_exactly_like_training(
    image_path: Path,
    img_size: int,
    backbone: str,
) -> np.ndarray:
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Unable to read image: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    height, width = image.shape[:2]

    scale = max(
        img_size / height,
        img_size / width,
    )

    resized_width = max(
        img_size,
        int(width * scale),
    )

    resized_height = max(
        img_size,
        int(height * scale),
    )

    image = cv2.resize(
        image,
        (resized_width, resized_height),
    )

    height2, width2 = image.shape[:2]

    top = (height2 - img_size) // 2
    left = (width2 - img_size) // 2

    image = image[
        top : top + img_size,
        left : left + img_size,
    ]

    if image.shape[:2] != (
        img_size,
        img_size,
    ):
        image = cv2.resize(
            image,
            (img_size, img_size),
        )

    image = image.astype(np.float32)

    if backbone.startswith("efficientnet_"):
        image = efficientnet_preprocess(image)

    elif backbone == "resnet50":
        image = resnet_preprocess(image)

    else:
        raise ValueError(
            f"Unsupported backbone: {backbone}"
        )

    return image


def build_siim_test_dataset(
    test_df: pd.DataFrame,
    test_image_dir: Path,
    img_size: int,
    batch_size: int,
    backbone: str,
) -> tf.data.Dataset:
    image_names = (
        test_df["image_name"]
        .astype(str)
        .values
    )

    def load_test_image(image_name):
        image_name_string = (
            image_name
            .numpy()
            .decode("utf-8")
        )

        image_path = (
            test_image_dir
            / f"{image_name_string}.jpg"
        )

        image = load_image_exactly_like_training(
            image_path=image_path,
            img_size=img_size,
            backbone=backbone,
        )

        return image

    def map_test_image(image_name):
        image = tf.py_function(
            load_test_image,
            [image_name],
            tf.float32,
        )

        image.set_shape(
            [img_size, img_size, 3]
        )

        return image

    dataset = tf.data.Dataset.from_tensor_slices(
        image_names
    )

    dataset = dataset.map(
        map_test_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


def calculate_train_auc(
    model: tf.keras.Model,
    train_dataset: tf.data.Dataset,
) -> float:
    all_labels = []
    all_predictions = []

    total_batches = int(
        tf.data.experimental.cardinality(
            train_dataset
        ).numpy()
    )

    for batch_index, (
        batch_images,
        batch_labels,
    ) in enumerate(
        train_dataset,
        start=1,
    ):
        predictions = model.predict(
            batch_images,
            verbose=0,
        ).reshape(-1)

        all_predictions.extend(
            predictions.tolist()
        )

        all_labels.extend(
            batch_labels.numpy().tolist()
        )

        if batch_index % 100 == 0:
            print(
                f"Train AUC evaluation: "
                f"batch {batch_index}/{total_batches}"
            )

    train_auc = roc_auc_score(
        all_labels,
        all_predictions,
    )

    return float(train_auc)


def main() -> None:
    args = parse_args()

    set_reproducibility(args.seed)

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

    model_path = (
        args.model_path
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

    required_paths = [
        data_dir,
        image_dir,
        model_path,
        test_csv_path,
        test_image_dir,
        sample_submission_path,
    ]

    for required_path in required_paths:
        if not required_path.exists():
            raise FileNotFoundError(
                f"Required path not found: "
                f"{required_path}"
            )

    print("=" * 80)
    print("BACKBONE TRAIN AUC AND KAGGLE SUBMISSION")
    print("=" * 80)

    print(f"Backbone       : {args.backbone}")
    print(f"Model          : {model_path}")
    print(f"Training images: {image_dir}")
    print(f"Test images    : {test_image_dir}")
    print(f"Output         : {output_file}")

    temporary_output_dir = (
        output_file.parent
        / "evaluation_files"
    )

    train_df, _, _, meta_dim = prepare_dataframe(
        csv_path=data_dir,
        output_dir=temporary_output_dir,
        seed=args.seed,
    )

    # is_train=False is intentional:
    # deterministic preprocessing, no augmentation and no shuffle.
    train_dataset = make_dataset(
        dataframe=train_df,
        image_dir=image_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        meta_dim=meta_dim,
        seed=args.seed,
        is_train=False,
        modality="image",
        backbone_name=args.backbone,
    )

    print("\nLoading saved Keras model...")

    model = tf.keras.models.load_model(
        str(model_path)
    )

    print("Model loaded successfully.")

    print("\nCalculating Train AUC...")

    train_auc = calculate_train_auc(
        model=model,
        train_dataset=train_dataset,
    )

    print("\n" + "=" * 80)
    print("TRAIN AUC COMPLETE")
    print("=" * 80)

    print(f"Train AUC: {train_auc:.6f}")

    test_df = pd.read_csv(
        test_csv_path
    )

    sample_submission = pd.read_csv(
        sample_submission_path
    )

    if "image_name" not in test_df.columns:
        raise ValueError(
            "test.csv does not contain "
            "the image_name column."
        )

    if len(test_df) != 10982:
        raise ValueError(
            f"Unexpected test row count: "
            f"{len(test_df)}"
        )

    if len(sample_submission) != len(test_df):
        raise ValueError(
            "sample_submission.csv and test.csv "
            "have different row counts."
        )

    test_dataset = build_siim_test_dataset(
        test_df=test_df,
        test_image_dir=test_image_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        backbone=args.backbone,
    )

    print("\nGenerating Kaggle predictions...")

    predictions = model.predict(
        test_dataset,
        verbose=1,
    ).reshape(-1)

    if len(predictions) != len(test_df):
        raise RuntimeError(
            "Prediction count does not match "
            "test.csv row count."
        )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Predictions contain NaN or infinity."
        )

    if not (
        (predictions >= 0.0)
        & (predictions <= 1.0)
    ).all():
        raise RuntimeError(
            "Predictions are outside 0–1."
        )

    prediction_df = pd.DataFrame(
        {
            "image_name": (
                test_df["image_name"]
                .astype(str)
            ),
            "target": predictions,
        }
    )

    submission = (
        sample_submission[
            ["image_name"]
        ]
        .merge(
            prediction_df,
            on="image_name",
            how="left",
            validate="one_to_one",
        )
    )

    if submission["target"].isna().any():
        raise RuntimeError(
            "Submission contains missing predictions."
        )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    submission.to_csv(
        output_file,
        index=False,
    )

    print("\n" + "=" * 80)
    print("SUBMISSION GENERATED SUCCESSFULLY")
    print("=" * 80)

    print(f"Train AUC       : {train_auc:.6f}")
    print(f"Submission rows : {len(submission)}")
    print(
        f"Minimum target  : "
        f"{submission['target'].min():.8f}"
    )
    print(
        f"Maximum target  : "
        f"{submission['target'].max():.8f}"
    )
    print(
        f"Mean target     : "
        f"{submission['target'].mean():.8f}"
    )
    print(f"Saved to        : {output_file}")

    print("\nFirst five rows:")
    print(submission.head())


if __name__ == "__main__":
    main()