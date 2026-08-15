from __future__ import annotations

import argparse
import json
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
    normalise_site,
    prepare_dataframe,
    set_reproducibility,
)


SITE_MAPPING = {
    "head/neck": 0,
    "torso": 1,
    "upper extremity": 2,
    "lower extremity": 3,
    "palms/soles": 4,
    "oral/genital": 5,
    "unknown": 6,
}

NUM_SITES = 7
META_DIM = 9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate deterministic Train AUC and generate an "
            "SIIM-ISIC 2020 Kaggle submission for a saved "
            "EfficientNet/ResNet image + metadata model."
        )
    )

    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--test-image-dir", type=Path, required=True)
    parser.add_argument("--sample-submission", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)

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

    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    paths = {
        "data_dir": args.data_dir.expanduser().resolve(),
        "image_dir": args.image_dir.expanduser().resolve(),
        "model_path": args.model_path.expanduser().resolve(),
        "test_csv": args.test_csv.expanduser().resolve(),
        "test_image_dir": args.test_image_dir.expanduser().resolve(),
        "sample_submission": args.sample_submission.expanduser().resolve(),
        "output_file": args.output_file.expanduser().resolve(),
    }

    for name, path in paths.items():
        if name == "output_file":
            continue
        if not path.exists():
            raise FileNotFoundError(
                f"Required path not found ({name}): {path}"
            )

    return paths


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

    if image.shape[:2] != (img_size, img_size):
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


def get_training_metadata_parameters(
    data_dir: Path,
) -> dict[str, float | str]:
    train_csv = data_dir / "train-set-metadata.csv"

    if not train_csv.exists():
        raise FileNotFoundError(
            f"Missing official training split: {train_csv}"
        )

    train_raw = pd.read_csv(train_csv)

    required_columns = {
        "age_approx",
        "sex",
        "anatom_site_general",
    }

    missing = required_columns.difference(
        train_raw.columns
    )

    if missing:
        raise ValueError(
            "Training metadata is missing columns: "
            f"{sorted(missing)}"
        )

    age = pd.to_numeric(
        train_raw["age_approx"],
        errors="coerce",
    )

    age_median = float(age.median())

    if not np.isfinite(age_median):
        raise ValueError(
            "No valid age values were found in the "
            "official training split."
        )

    age = age.fillna(age_median).astype(float)

    sex = (
        train_raw["sex"]
        .replace("nan", np.nan)
    )

    sex_mode_series = sex.mode()

    if sex_mode_series.empty:
        raise ValueError(
            "No valid sex values were found in the "
            "official training split."
        )

    sex_mode = (
        str(sex_mode_series.iloc[0])
        .lower()
        .strip()
    )

    return {
        "age_median": age_median,
        "age_min": float(age.min()),
        "age_max": float(age.max()),
        "sex_mode": sex_mode,
    }


def prepare_siim_metadata(
    test_df: pd.DataFrame,
    parameters: dict[str, float | str],
) -> np.ndarray:
    required_columns = {
        "image_name",
        "age_approx",
        "sex",
        "anatom_site_general_challenge",
    }

    missing = required_columns.difference(
        test_df.columns
    )

    if missing:
        raise ValueError(
            "SIIM test.csv is missing columns: "
            f"{sorted(missing)}"
        )

    dataframe = test_df.copy()

    dataframe["age"] = pd.to_numeric(
        dataframe["age_approx"],
        errors="coerce",
    ).fillna(
        float(parameters["age_median"])
    ).astype(float)

    dataframe["sex"] = (
        dataframe["sex"]
        .replace("nan", np.nan)
        .fillna(str(parameters["sex_mode"]))
        .astype(str)
        .str.lower()
        .str.strip()
    )

    dataframe["site_norm"] = (
        dataframe["anatom_site_general_challenge"]
        .replace("nan", "unknown")
        .fillna("unknown")
        .astype(str)
        .str.lower()
        .str.strip()
        .apply(normalise_site)
    )

    age_min = float(parameters["age_min"])
    age_max = float(parameters["age_max"])

    if age_max == age_min:
        dataframe["age_norm"] = 0.0
    else:
        dataframe["age_norm"] = (
            dataframe["age"] - age_min
        ) / (age_max - age_min)

    dataframe["sex_enc"] = (
        dataframe["sex"] == "female"
    ).astype(np.float32)

    dataframe["site_idx"] = (
        dataframe["site_norm"]
        .map(SITE_MAPPING)
        .fillna(SITE_MAPPING["unknown"])
        .astype(int)
    )

    site_onehot = np.zeros(
        (len(dataframe), NUM_SITES),
        dtype=np.float32,
    )

    row_indices = np.arange(
        len(dataframe)
    )

    site_onehot[
        row_indices,
        dataframe["site_idx"].to_numpy(),
    ] = 1.0

    metadata = np.concatenate(
        [
            dataframe["age_norm"]
            .to_numpy(dtype=np.float32)
            .reshape(-1, 1),
            dataframe["sex_enc"]
            .to_numpy(dtype=np.float32)
            .reshape(-1, 1),
            site_onehot,
        ],
        axis=1,
    ).astype(np.float32)

    if metadata.shape != (
        len(dataframe),
        META_DIM,
    ):
        raise RuntimeError(
            "Unexpected metadata shape: "
            f"{metadata.shape}; expected "
            f"({len(dataframe)}, {META_DIM})."
        )

    return metadata


def build_siim_test_dataset(
    test_df: pd.DataFrame,
    metadata: np.ndarray,
    test_image_dir: Path,
    img_size: int,
    batch_size: int,
    backbone: str,
) -> tf.data.Dataset:
    image_names = (
        test_df["image_name"]
        .astype(str)
        .to_numpy()
    )

    if len(image_names) != len(metadata):
        raise ValueError(
            "Image-name and metadata counts differ."
        )

    def load_test_example(
        image_name,
        metadata_vector,
    ):
        image_name_string = (
            image_name.numpy().decode("utf-8")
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

        return (
            image,
            metadata_vector.numpy().astype(
                np.float32
            ),
        )

    def map_test_example(
        image_name,
        metadata_vector,
    ):
        image, metadata_output = tf.py_function(
            load_test_example,
            [image_name, metadata_vector],
            [tf.float32, tf.float32],
        )

        image.set_shape(
            [img_size, img_size, 3]
        )

        metadata_output.set_shape(
            [META_DIM]
        )

        return {
            "image_input": image,
            "meta_input": metadata_output,
        }

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_names, metadata)
    )

    dataset = dataset.map(
        map_test_example,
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
    all_labels: list[float] = []
    all_predictions: list[float] = []

    total_batches = int(
        tf.data.experimental.cardinality(
            train_dataset
        ).numpy()
    )

    for batch_index, (
        batch_inputs,
        batch_labels,
    ) in enumerate(
        train_dataset,
        start=1,
    ):
        predictions = model.predict(
            batch_inputs,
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
                "Train AUC evaluation: "
                f"batch {batch_index}/"
                f"{total_batches}"
            )

    train_auc = roc_auc_score(
        all_labels,
        all_predictions,
    )

    return float(train_auc)


def verify_loaded_model(
    model: tf.keras.Model,
    meta_dim: int,
) -> None:
    input_names = [
        tensor.name.split(":")[0]
        for tensor in model.inputs
    ]

    print(f"Model inputs    : {input_names}")

    if len(model.inputs) != 2:
        raise ValueError(
            "The loaded model is not a two-input "
            "image + metadata model."
        )

    if set(input_names) != {
        "image_input",
        "meta_input",
    }:
        raise ValueError(
            "Unexpected model input names: "
            f"{input_names}"
        )

    metadata_tensor = next(
        tensor
        for tensor in model.inputs
        if tensor.name.split(":")[0] == "meta_input"
    )

    model_meta_dim = int(
        metadata_tensor.shape[-1]
    )

    if model_meta_dim != meta_dim:
        raise ValueError(
            "Model metadata dimension does not match "
            f"the prepared data: model={model_meta_dim}, "
            f"data={meta_dim}."
        )


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)

    paths = resolve_paths(args)

    print("=" * 80)
    print(
        "IMAGE + METADATA TRAIN AUC "
        "AND KAGGLE SUBMISSION"
    )
    print("=" * 80)
    print(f"Backbone       : {args.backbone}")
    print(f"Model          : {paths['model_path']}")
    print(f"Training images: {paths['image_dir']}")
    print(f"Test images    : {paths['test_image_dir']}")
    print(f"Output         : {paths['output_file']}")

    temporary_output_dir = (
        paths["output_file"].parent
        / "evaluation_files"
    )

    train_df, _, _, meta_dim = (
        prepare_dataframe(
            csv_path=paths["data_dir"],
            output_dir=temporary_output_dir,
            seed=args.seed,
        )
    )

    if meta_dim != META_DIM:
        raise ValueError(
            f"Unexpected training metadata dimension: "
            f"{meta_dim}; expected {META_DIM}."
        )

    train_dataset = make_dataset(
        dataframe=train_df,
        image_dir=paths["image_dir"],
        img_size=args.img_size,
        batch_size=args.batch_size,
        meta_dim=meta_dim,
        seed=args.seed,
        is_train=False,
        modality="image_metadata",
        backbone_name=args.backbone,
    )

    print("\nLoading saved Keras model...")

    model = tf.keras.models.load_model(
        str(paths["model_path"]),
        compile=False,
    )

    verify_loaded_model(
        model=model,
        meta_dim=meta_dim,
    )

    print("Model loaded successfully.")

    print("\nCalculating deterministic Train AUC...")

    train_auc = calculate_train_auc(
        model=model,
        train_dataset=train_dataset,
    )

    print("\n" + "=" * 80)
    print("TRAIN AUC COMPLETE")
    print("=" * 80)
    print(f"Train AUC: {train_auc:.6f}")

    test_df = pd.read_csv(
        paths["test_csv"]
    )

    sample_submission = pd.read_csv(
        paths["sample_submission"]
    )

    if len(test_df) != 10982:
        raise ValueError(
            "Unexpected SIIM test row count: "
            f"{len(test_df)}"
        )

    if len(sample_submission) != len(test_df):
        raise ValueError(
            "sample_submission.csv and test.csv "
            "have different row counts."
        )

    parameters = get_training_metadata_parameters(
        paths["data_dir"]
    )

    print("\nMetadata preprocessing parameters")
    print(
        "Training age median: "
        f"{parameters['age_median']}"
    )
    print(
        "Training age range : "
        f"{parameters['age_min']} to "
        f"{parameters['age_max']}"
    )
    print(
        "Training sex mode  : "
        f"{parameters['sex_mode']}"
    )

    test_metadata = prepare_siim_metadata(
        test_df=test_df,
        parameters=parameters,
    )

    print(
        "SIIM metadata shape: "
        f"{test_metadata.shape}"
    )

    test_dataset = build_siim_test_dataset(
        test_df=test_df,
        metadata=test_metadata,
        test_image_dir=paths["test_image_dir"],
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

    paths["output_file"].parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    submission.to_csv(
        paths["output_file"],
        index=False,
    )

    results = {
        "backbone": args.backbone,
        "modality": "image_metadata",
        "train_auc": train_auc,
        "submission_rows": int(len(submission)),
        "minimum_target": float(
            submission["target"].min()
        ),
        "maximum_target": float(
            submission["target"].max()
        ),
        "mean_target": float(
            submission["target"].mean()
        ),
        "model_path": str(
            paths["model_path"]
        ),
        "submission_path": str(
            paths["output_file"]
        ),
        "seed": args.seed,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
    }

    results_path = (
        paths["output_file"].parent
        / "evaluation_results.json"
    )

    with results_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("SUBMISSION GENERATED SUCCESSFULLY")
    print("=" * 80)
    print(f"Train AUC       : {train_auc:.6f}")
    print(f"Submission rows : {len(submission)}")
    print(
        "Minimum target  : "
        f"{submission['target'].min():.8f}"
    )
    print(
        "Maximum target  : "
        f"{submission['target'].max():.8f}"
    )
    print(
        "Mean target     : "
        f"{submission['target'].mean():.8f}"
    )
    print(
        f"Saved to        : "
        f"{paths['output_file']}"
    )
    print(
        f"Results JSON    : "
        f"{results_path}"
    )

    print("\nFirst five rows:")
    print(submission.head())


if __name__ == "__main__":
    main()