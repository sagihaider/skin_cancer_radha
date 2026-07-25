from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate SIIM-ISIC 2020 hidden-test predictions using the "
            "trained Stage 1 image-and-metadata model."
        )
    )

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to best_model_stage1.keras.",
    )
    parser.add_argument(
        "--siim-dir",
        type=Path,
        required=True,
        help="SIIM-ISIC 2020 folder containing test.csv, sample_submission.csv and jpeg/test.",
    )
    parser.add_argument(
        "--stage1-output-dir",
        type=Path,
        required=True,
        help="Stage 1 output folder containing train_set_official.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Folder where submission.csv and evaluation metadata will be saved.",
    )
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)

    return parser.parse_args()


def normalise_site(site: object) -> str:
    site = str(site).lower().strip()

    if site in {"anterior torso", "posterior torso", "lateral torso"}:
        return "torso"

    return site


def load_image(image_path: Path, img_size: int) -> np.ndarray:
    img = cv2.imread(str(image_path))

    if img is None:
        raise FileNotFoundError(f"Could not read test image: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    height, width = img.shape[:2]
    scale = max(img_size / height, img_size / width)

    resized_width = max(img_size, int(width * scale))
    resized_height = max(img_size, int(height * scale))

    img = cv2.resize(img, (resized_width, resized_height))

    height2, width2 = img.shape[:2]
    top = (height2 - img_size) // 2
    left = (width2 - img_size) // 2

    img = img[top : top + img_size, left : left + img_size]

    if img.shape[:2] != (img_size, img_size):
        img = cv2.resize(img, (img_size, img_size))

    img = preprocess_input(img.astype(np.float32))
    return img


def prepare_test_metadata(
    test_df: pd.DataFrame,
    train_reference: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    required_test_columns = {
        "image_name",
        "sex",
        "age_approx",
        "anatom_site_general_challenge",
    }

    missing_test = required_test_columns.difference(test_df.columns)
    if missing_test:
        raise ValueError(
            f"Missing columns in SIIM test.csv: {sorted(missing_test)}"
        )

    required_train_columns = {
        "age",
        "sex",
        "anatom_site_general",
    }

    missing_train = required_train_columns.difference(train_reference.columns)
    if missing_train:
        raise ValueError(
            "Missing columns in train_set_official.csv: "
            f"{sorted(missing_train)}"
        )

    test_df = test_df.copy()
    train_reference = train_reference.copy()

    train_reference["age"] = pd.to_numeric(
        train_reference["age"],
        errors="coerce",
    )

    age_median = train_reference["age"].median()
    age_min = train_reference["age"].min()
    age_max = train_reference["age"].max()

    train_reference["sex"] = (
        train_reference["sex"]
        .replace("nan", np.nan)
        .astype(object)
    )
    sex_mode = train_reference["sex"].mode()[0]

    test_df["age"] = pd.to_numeric(
        test_df["age_approx"],
        errors="coerce",
    )
    test_df["age"] = test_df["age"].fillna(age_median).astype(float)

    test_df["sex"] = (
        test_df["sex"]
        .replace("nan", np.nan)
        .fillna(sex_mode)
        .astype(str)
        .str.lower()
        .str.strip()
    )

    test_df["anatom_site_general"] = (
        test_df["anatom_site_general_challenge"]
        .replace("nan", "unknown")
        .fillna("unknown")
        .astype(str)
        .str.lower()
        .str.strip()
    )

    if age_max == age_min:
        test_df["age_norm"] = 0.0
    else:
        test_df["age_norm"] = (
            test_df["age"] - age_min
        ) / (age_max - age_min)

    test_df["sex_enc"] = (test_df["sex"] == "female").astype(int)

    test_df["site_norm"] = test_df[
        "anatom_site_general"
    ].apply(normalise_site)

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

    test_df["site_idx"] = (
        test_df["site_norm"]
        .map(site_mapping)
        .fillna(6)
        .astype(int)
    )

    site_onehot = np.zeros(
        (len(test_df), num_sites),
        dtype=np.float32,
    )

    for row_index, site_index in enumerate(test_df["site_idx"]):
        site_onehot[row_index, int(site_index)] = 1.0

    metadata = np.array(
        [
            np.concatenate([[age], [sex], site_vector]).astype(
                np.float32
            )
            for age, sex, site_vector in zip(
                test_df["age_norm"],
                test_df["sex_enc"],
                site_onehot,
            )
        ],
        dtype=np.float32,
    )

    if metadata.shape[1] != 9:
        raise ValueError(
            f"Expected 9 metadata features, got {metadata.shape[1]}"
        )

    return test_df, metadata


def main() -> None:
    args = parse_args()

    model_path = args.model.expanduser().resolve()
    siim_dir = args.siim_dir.expanduser().resolve()
    stage1_output_dir = args.stage1_output_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    test_csv_path = siim_dir / "test.csv"
    sample_submission_path = siim_dir / "sample_submission.csv"
    image_dir = siim_dir / "jpeg" / "test"
    train_reference_path = (
        stage1_output_dir / "train_set_official.csv"
    )

    required_paths = [
        model_path,
        test_csv_path,
        sample_submission_path,
        image_dir,
        train_reference_path,
    ]

    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("SIIM-ISIC 2020 HIDDEN TEST PREDICTION")
    print("=" * 80)
    print(f"Model:             {model_path}")
    print(f"Test CSV:          {test_csv_path}")
    print(f"Test image folder: {image_dir}")
    print(f"Training metadata: {train_reference_path}")
    print(f"Output folder:     {output_dir}")

    test_raw = pd.read_csv(test_csv_path)
    sample_submission = pd.read_csv(sample_submission_path)
    train_reference = pd.read_csv(train_reference_path)

    print(f"Test rows:          {len(test_raw)}")
    print(f"Submission rows:    {len(sample_submission)}")
    print(f"Test image count:   {len(list(image_dir.glob('*.jpg')))}")

    if len(test_raw) != 10982:
        raise ValueError(
            f"Expected 10,982 test rows, found {len(test_raw)}"
        )

    if len(sample_submission) != len(test_raw):
        raise ValueError(
            "test.csv and sample_submission.csv have different row counts."
        )

    if sample_submission.columns.tolist() != ["image_name", "target"]:
        raise ValueError(
            "Unexpected sample_submission.csv columns: "
            f"{sample_submission.columns.tolist()}"
        )

    # Preserve Kaggle submission ordering exactly.
    test_df = sample_submission[["image_name"]].merge(
        test_raw,
        on="image_name",
        how="left",
        validate="one_to_one",
    )

    if test_df["patient_id"].isna().all():
        raise ValueError(
            "Failed to match sample_submission image names to test.csv."
        )

    test_df, metadata = prepare_test_metadata(
        test_df,
        train_reference,
    )

    print(f"Metadata shape: {metadata.shape}")
    print("Loading trained model...")

    model = tf.keras.models.load_model(str(model_path))

    predictions: list[float] = []
    image_names = test_df["image_name"].astype(str).to_numpy()
    total_images = len(test_df)

    print("Generating test predictions in batches...")

    for start in range(0, total_images, args.batch_size):
        end = min(start + args.batch_size, total_images)

        batch_names = image_names[start:end]
        batch_metadata = metadata[start:end]

        batch_images = np.stack(
            [
                load_image(
                    image_dir / f"{image_name}.jpg",
                    args.img_size,
                )
                for image_name in batch_names
            ]
        ).astype(np.float32)

        batch_predictions = model.predict(
            {
                "image_input": batch_images,
                "meta_input": batch_metadata,
            },
            verbose=0,
        ).reshape(-1)

        predictions.extend(batch_predictions.tolist())

        if end % 320 == 0 or end == total_images:
            print(f"Processed {end}/{total_images} images")

    predictions_array = np.asarray(
        predictions,
        dtype=np.float32,
    )

    if len(predictions_array) != total_images:
        raise ValueError(
            "Prediction count does not match the test image count."
        )

    if not np.isfinite(predictions_array).all():
        raise ValueError("Predictions contain NaN or infinite values.")

    if (
        predictions_array.min() < 0.0
        or predictions_array.max() > 1.0
    ):
        raise ValueError(
            "Predictions are outside the probability range [0, 1]."
        )

    submission = sample_submission.copy()
    submission["target"] = predictions_array

    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    results = {
        "dataset": "SIIM-ISIC 2020 official hidden test set",
        "number_of_images": int(total_images),
        "model_path": str(model_path),
        "best_training_epoch": 15,
        "submission_path": str(submission_path),
        "prediction_min": float(predictions_array.min()),
        "prediction_max": float(predictions_array.max()),
        "prediction_mean": float(predictions_array.mean()),
        "local_auc": None,
        "note": (
            "Ground-truth test labels are hidden. "
            "Upload submission.csv to Kaggle Late Submission "
            "to obtain the external ROC-AUC."
        ),
    }

    results_path = output_dir / "submission_generation_results.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\n" + "=" * 80)
    print("SUBMISSION FILE CREATED")
    print("=" * 80)
    print(json.dumps(results, indent=2))
    print("\nUpload this file to Kaggle:")
    print(submission_path)


if __name__ == "__main__":
    main()