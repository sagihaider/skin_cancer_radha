"""
Stage 1 baseline model recreation for Ahammed et al. CVPRW 2025 / ISIC-DICM-17K.
Local/VM-ready version adapted from the original Colab script.

Example:
    python src/train_stage1.py --data-dir /mnt/datasets/isic-dicm-17k --output-dir outputs/stage1
"""

from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import (
    EfficientNetB0,
    EfficientNetB1,
    EfficientNetB2,
    EfficientNetB3,
    EfficientNetB4,
    ResNet50,
)
from tensorflow.keras.applications.efficientnet import (
    preprocess_input as efficientnet_preprocess,
)

from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet_preprocess,
)
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ModelCheckpoint
from tensorflow.keras.layers import (BatchNormalization, Concatenate, Dense, Dropout,
                                     GlobalAveragePooling2D, Input)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-run Stage 1 EfficientNetB3 baseline experiment.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Dataset folder containing CSV and images/.")
    parser.add_argument("--image-dir", type=Path, default=None, help="Optional explicit image folder. Defaults to DATA_DIR/images.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage1"), help="Where to save models, splits and logs.")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--total-epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv-name", type=str, default=None, help="Optional CSV filename if auto-detection fails.")

    parser.add_argument(
        "--modality",
        type=str,
        default="image_metadata",
        choices=[
            "image",
            "image_metadata",
        ],
        help="Input modality to use.",
    )

    parser.add_argument(
        "--backbone",
        type=str,
        default="efficientnet_b3",
        choices=[
            "efficientnet_b0",
            "efficientnet_b1",
            "efficientnet_b2",
            "efficientnet_b3",
            "efficientnet_b4",
            "resnet50",
        ],
        help="Image backbone to use.",
    )

    parser.add_argument(
        "--training-mode",
        type=str,
        default="fine_tuning",
        choices=[
            "feature_extraction",
            "fine_tuning",
        ],
        help=(
            "feature_extraction keeps the pretrained backbone frozen; "
            "fine_tuning performs a frozen warm-up followed by backbone fine-tuning."
        ),
    )

    return parser.parse_args()


def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def find_csv(data_dir: Path, csv_name: str | None = None) -> Path:
    if csv_name:
        csv_path = data_dir / csv_name
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {csv_path}")
        return csv_path

    csv_options = [
        data_dir / "isic-dicm-17k.csv",
        data_dir / "isic-dicm-17k__1_.csv",
        data_dir / "metadata.csv",
    ]
    for path in csv_options:
        if path.exists():
            return path
    raise FileNotFoundError(f"No expected CSV found in {data_dir}. Use --csv-name if needed.")


def print_gpu_info() -> None:
    print("\n" + "=" * 80)
    print("GPU VERIFICATION")
    print("=" * 80)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs available: {len(gpus)}")
    if not gpus:
        print("WARNING: No GPU detected. Training will be very slow on CPU.")
    else:
        for gpu in gpus:
            print(f"GPU available: {gpu}")


def map_label(val: object) -> int:
    val = str(val).lower().strip()
    if val in ["malignant", "indeterminate/malignant"]:
        return 1
    return 0


def normalise_site(site: str) -> str:
    if site in ["anterior torso", "posterior torso", "lateral torso"]:
        return "torso"
    return site


def prepare_dataframe(csv_path: Path, output_dir: Path, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    print("\n" + "=" * 80)
    print("LOAD OFFICIAL ISIC-DICM-17K TRAIN/VALIDATION SPLIT")
    print("=" * 80)

    data_dir = csv_path
    if csv_path.is_file():
        data_dir = csv_path.parent

    train_csv = data_dir / "train-set-metadata.csv"
    val_csv = data_dir / "valid-set-metadata.csv"

    if not train_csv.exists():
        raise FileNotFoundError(f"Missing official train split: {train_csv}")
    if not val_csv.exists():
        raise FileNotFoundError(f"Missing official validation split: {val_csv}")

    train_raw = pd.read_csv(train_csv)
    val_raw = pd.read_csv(val_csv)

    print(f"Loaded train split: {train_csv.name} | rows={len(train_raw)}")
    print(f"Loaded valid split: {val_csv.name} | rows={len(val_raw)}")

    def preprocess_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        df = df.copy()

        required_columns = {"image", "isic_id", "class", "age_approx", "sex", "anatom_site_general"}
        missing = required_columns.difference(df.columns)
        if missing:
            raise ValueError(f"{split_name}: missing required columns: {sorted(missing)}")

        df["image_id"] = df["isic_id"].astype(str)
        df["label"] = pd.to_numeric(df["class"], errors="coerce").fillna(0).astype(int)

        df = df.rename(columns={"age_approx": "age"})
        df = df[["image_id", "age", "sex", "anatom_site_general", "label"]].copy()

        return df

    train_df = preprocess_split(train_raw, "train")
    val_df = preprocess_split(val_raw, "validation")

    print("Label distribution:")
    print(f"  Train benign (0): {(train_df['label'] == 0).sum()}")
    print(f"  Train malignant (1): {(train_df['label'] == 1).sum()}")
    print(f"  Val benign (0): {(val_df['label'] == 0).sum()}")
    print(f"  Val malignant (1): {(val_df['label'] == 1).sum()}")

    # Imputation values are learned from the training split only.
    train_df["age"] = pd.to_numeric(train_df["age"], errors="coerce")
    val_df["age"] = pd.to_numeric(val_df["age"], errors="coerce")

    age_median = train_df["age"].median()
    train_df["age"] = train_df["age"].fillna(age_median).astype(float)
    val_df["age"] = val_df["age"].fillna(age_median).astype(float)

    train_df["sex"] = train_df["sex"].replace("nan", np.nan).fillna(train_df["sex"].mode()[0]).astype(str).str.lower().str.strip()
    sex_mode = train_df["sex"].mode()[0]
    val_df["sex"] = val_df["sex"].replace("nan", np.nan).fillna(sex_mode).astype(str).str.lower().str.strip()

    train_df["anatom_site_general"] = train_df["anatom_site_general"].replace("nan", "unknown").fillna("unknown").astype(str).str.lower().str.strip()
    val_df["anatom_site_general"] = val_df["anatom_site_general"].replace("nan", "unknown").fillna("unknown").astype(str).str.lower().str.strip()

    # Age normalization is fitted on training split only.
    age_min, age_max = train_df["age"].min(), train_df["age"].max()

    for df in [train_df, val_df]:
        if age_max == age_min:
            df["age_norm"] = 0.0
        else:
            df["age_norm"] = (df["age"] - age_min) / (age_max - age_min)

        df["sex_enc"] = (df["sex"] == "female").astype(int)
        df["site_norm"] = df["anatom_site_general"].apply(normalise_site)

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
        df["site_idx"] = df["site_norm"].map(site_mapping).fillna(6).astype(int)

        site_onehot = np.zeros((len(df), num_sites), dtype=np.float32)
        for i, idx in enumerate(df["site_idx"]):
            site_onehot[i, int(idx)] = 1.0

        df["metadata_vector"] = [
            np.concatenate([[a], [s], oh]).astype(np.float32)
            for a, s, oh in zip(df["age_norm"], df["sex_enc"], site_onehot)
        ]

    test_df = pd.DataFrame(columns=train_df.columns)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train_set_official.csv", index=False)
    val_df.to_csv(output_dir / "val_set_official.csv", index=False)

    print(f"Metadata vector dimension: {meta_dim}")
    print(f"Train: {len(train_df)} ({train_df['label'].mean() * 100:.1f}% malignant)")
    print(f"Val:   {len(val_df)} ({val_df['label'].mean() * 100:.1f}% malignant)")
    print("Test:  Not used here. Paper uses external SIIM-ISIC 2020 evaluation.")

    return train_df, val_df, test_df, meta_dim


def make_dataset(
    dataframe: pd.DataFrame,
    image_dir: Path,
    img_size: int,
    batch_size: int,
    meta_dim: int,
    seed: int,
    is_train: bool,
    modality: str,
    backbone_name,
) -> tf.data.Dataset:
    autotune = tf.data.AUTOTUNE

    def load_and_preprocess(image_id, meta, label):
        image_id_str = image_id.numpy().decode("utf-8").replace(".jpg", "")
        path = image_dir / f"{image_id_str}.jpg"

        img = cv2.imread(str(path))

        if img is None:
            img = np.zeros(
                (img_size, img_size, 3),
                dtype=np.uint8,
            )
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            height, width = img.shape[:2]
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

            img = cv2.resize(
                img,
                (resized_width, resized_height),
            )

            height2, width2 = img.shape[:2]
            top = (height2 - img_size) // 2
            left = (width2 - img_size) // 2

            img = img[
                top : top + img_size,
                left : left + img_size,
            ]

        if img.shape[:2] != (img_size, img_size):
            img = cv2.resize(
                img,
                (img_size, img_size),
            )

        img = img.astype(np.float32)

        if backbone_name.startswith("efficientnet_"):
            img = efficientnet_preprocess(img)

        elif backbone_name == "resnet50":
            img = resnet_preprocess(img)

        else:
            raise ValueError(
        f"No preprocessing configured for {backbone_name}"
        )

        return img, meta, label

    def train_map(image_id, meta, label):
        img, meta, label = tf.py_function(
            load_and_preprocess,
            [image_id, meta, label],
            [tf.float32, tf.float32, tf.float32],
        )

        img.set_shape([img_size, img_size, 3])
        meta.set_shape([meta_dim])
        label.set_shape([])

        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.1)
        img = tf.image.random_contrast(
            img,
            0.9,
            1.1,
        )

        if modality == "image":
            return img, label

        return {
            "image_input": img,
            "meta_input": meta,
        }, label

    def val_map(image_id, meta, label):
        img, meta, label = tf.py_function(
            load_and_preprocess,
            [image_id, meta, label],
            [tf.float32, tf.float32, tf.float32],
        )

        img.set_shape([img_size, img_size, 3])
        meta.set_shape([meta_dim])
        label.set_shape([])

        if modality == "image":
            return img, label

        return {
            "image_input": img,
            "meta_input": meta,
        }, label

    ids = dataframe["image_id"].astype(str).values

    metas = np.stack(
        dataframe["metadata_vector"].values
    ).astype(np.float32)

    labels = dataframe["label"].values.astype(
        np.float32
    )

    ds = tf.data.Dataset.from_tensor_slices(
        (ids, metas, labels)
    )

    if is_train:
        ds = ds.shuffle(
            buffer_size=len(dataframe),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(
        train_map if is_train else val_map,
        num_parallel_calls=autotune,
    )

    ds = ds.batch(batch_size)
    ds = ds.prefetch(autotune)

    return ds


def build_model(
    img_size: int,
    meta_dim: int,
    backbone_name: str,
    modality: str,
) -> tuple[Model, Model]:
    image_input = Input(
        shape=(img_size, img_size, 3),
        name="image_input",
    )

    backbone_factories = {
        "efficientnet_b0": EfficientNetB0,
        "efficientnet_b1": EfficientNetB1,
        "efficientnet_b2": EfficientNetB2,
        "efficientnet_b3": EfficientNetB3,
        "efficientnet_b4": EfficientNetB4,
        "resnet50": ResNet50,
    }

    if backbone_name not in backbone_factories:
        raise ValueError(
            f"Unsupported backbone: {backbone_name}. "
            f"Available: {sorted(backbone_factories)}"
        )

    backbone_factory = backbone_factories[backbone_name]

    base = backbone_factory(
        include_top=False,
        weights="imagenet",
        input_tensor=image_input,
    )
    base.trainable = False

    x = GlobalAveragePooling2D(name="image_global_pool")(base.output)
    x = Dense(256, activation="relu", name="image_dense")(x)
    x = BatchNormalization(name="image_batch_norm")(x)
    image_feat = Dropout(0.3, name="image_dropout")(x)

    if modality == "image":
        z = Dense(128, activation="relu", name="image_classifier_dense_1")(
            image_feat
        )
        z = BatchNormalization(name="image_classifier_batch_norm_1")(z)
        z = Dropout(0.3, name="image_classifier_dropout_1")(z)

        z = Dense(64, activation="relu", name="image_classifier_dense_2")(z)
        z = BatchNormalization(name="image_classifier_batch_norm_2")(z)
        z = Dropout(0.3, name="image_classifier_dropout_2")(z)

        output = Dense(
            1,
            activation="sigmoid",
            name="prediction",
        )(z)

        model = Model(
            inputs=image_input,
            outputs=output,
            name=f"{backbone_name}_image_model",
        )

    elif modality == "image_metadata":
        meta_input = Input(
            shape=(meta_dim,),
            name="meta_input",
        )

        m = Dense(64, activation="relu", name="metadata_dense")(meta_input)
        m = BatchNormalization(name="metadata_batch_norm")(m)
        meta_feat = Dropout(0.3, name="metadata_dropout")(m)

        combined = Concatenate(name="image_metadata_fusion")(
            [image_feat, meta_feat]
        )

        z = Dense(128, activation="relu", name="fusion_dense_1")(combined)
        z = BatchNormalization(name="fusion_batch_norm_1")(z)
        z = Dropout(0.3, name="fusion_dropout_1")(z)

        z = Dense(64, activation="relu", name="fusion_dense_2")(z)
        z = BatchNormalization(name="fusion_batch_norm_2")(z)
        z = Dropout(0.3, name="fusion_dropout_2")(z)

        output = Dense(
            1,
            activation="sigmoid",
            name="prediction",
        )(z)

        model = Model(
            inputs=[image_input, meta_input],
            outputs=output,
            name=f"{backbone_name}_image_metadata_model",
        )

    else:
        raise ValueError(f"Unsupported modality: {modality}")

    return model, base


def plot_roc(model: Model, test_ds: tf.data.Dataset, output_dir: Path) -> None:
    y_true, y_pred = [], []
    for batch_x, batch_y in test_ds:
        preds = model.predict(batch_x, verbose=0).ravel()
        y_pred.extend(preds.tolist())
        y_true.extend(batch_y.numpy().tolist())
    auc = roc_auc_score(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Test ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "test_roc_curve.png", dpi=200)
    plt.close()


def main() -> None:
    args = parse_args()
    set_reproducibility(args.seed)

    data_dir = args.data_dir.expanduser().resolve()
    image_dir = (args.image_dir or data_dir / "images").expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("BACKBONE BENCHMARK EXPERIMENT")
    print("=" * 80)
    print(f"Data directory:  {data_dir}")
    print(f"Image directory: {image_dir}")
    print(f"Output directory:{output_dir}")

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Image folder not found: {image_dir}")

    print_gpu_info()
    csv_path = data_dir
    train_df, val_df, test_df, meta_dim = prepare_dataframe(csv_path, output_dir, args.seed)

    train_ds = make_dataset(
        train_df,
        image_dir,
        args.img_size,
        args.batch_size,
        meta_dim,
        args.seed,
        is_train=True,
        modality=args.modality,
        backbone_name=args.backbone,
    )

    val_ds = make_dataset(
        val_df,
        image_dir,
        args.img_size,
        args.batch_size,
        meta_dim,
        args.seed,
        is_train=False,
        modality=args.modality,
        backbone_name=args.backbone,
    )
    test_ds = None


    for batch_x, batch_y in train_ds.take(1):
        if args.modality == "image":
            print(f"Image batch shape: {batch_x.shape}")
        else:
            print(f"Image batch shape: {batch_x['image_input'].shape}")
            print(f"Meta batch shape:  {batch_x['meta_input'].shape}")

        print(f"Label batch shape: {batch_y.shape}")

    model, base = build_model(
    args.img_size,
    meta_dim,
    args.backbone,
    args.modality,
)
    print(f"Selected modality: {args.modality}")
    print(f"Selected backbone: {args.backbone}")
    print(f"Model built: {model.count_params():,} parameters")

    model_path = output_dir / "best_model.keras"

    callbacks = [
        EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            str(model_path),
            monitor="val_auc",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
    ]

    if args.training_mode == "feature_extraction":
        print("Training mode: FEATURE EXTRACTION")
        print("Backbone remains frozen for the complete experiment.")

        base.trainable = False

        model.compile(
            optimizer=Adam(learning_rate=args.learning_rate),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.total_epochs,
            callbacks=callbacks,
            verbose=1,
        )

        all_val_auc = history.history["val_auc"]

    elif args.training_mode == "fine_tuning":
        print("Training mode: FINE-TUNING")

        base.trainable = False

        model.compile(
            optimizer=Adam(
                learning_rate=args.learning_rate * 0.1
            ),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        print(
            f"Training warm-up: {args.warmup_epochs} "
            "epoch(s) with frozen backbone"
        )

        warmup_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.warmup_epochs,
            verbose=1,
        )

        base.trainable = True

        def cosine_lr(epoch, lr):
            phase2_epoch = epoch - args.warmup_epochs

            if phase2_epoch < 0:
                return args.learning_rate * 0.1

            progress = phase2_epoch / max(
                1,
                args.total_epochs - args.warmup_epochs,
            )

            return float(
                args.learning_rate
                * 0.5
                * (1 + np.cos(np.pi * progress))
            )

        fine_tuning_callbacks = callbacks + [
            LearningRateScheduler(cosine_lr, verbose=0)
        ]

        model.compile(
            optimizer=Adam(learning_rate=args.learning_rate),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        print(
            f"Training fine-tuning: epochs "
            f"{args.warmup_epochs + 1} to "
            f"{args.total_epochs}"
        )

        finetune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.total_epochs,
            initial_epoch=args.warmup_epochs,
            callbacks=fine_tuning_callbacks,
            verbose=1,
        )

        all_val_auc = (
            warmup_history.history["val_auc"]
            + finetune_history.history["val_auc"]
        )

    else:
        raise ValueError(
            f"Unsupported training mode: {args.training_mode}"
        )

    best_auc = float(max(all_val_auc))
    best_epoch = int(np.argmax(all_val_auc) + 1)

    best_model = tf.keras.models.load_model(str(model_path))
    val_loss, val_acc, val_auc = best_model.evaluate(
        val_ds,
        verbose=0,
    )

    results = {
        "backbone": args.backbone,
        "modality": args.modality,
        "training_mode": args.training_mode,
        "best_validation_auc": best_auc,
        "best_epoch": best_epoch,
        "final_validation_loss": float(val_loss),
        "final_validation_accuracy": float(val_acc),
        "final_validation_auc": float(val_auc),
        "evaluation_status": "validation_complete_external_evaluation_pending",
        "note": (
        "Validation result for the selected backbone, modality, and training mode. "
        "External SIIM-ISIC 2020 evaluation must be run separately."
        ),
        
        "model_path": str(model_path),
        "seed": args.seed,
        "img_size": args.img_size,
        "batch_size": args.batch_size,
    }

    with open(output_dir / "results_stage1.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("STAGE 1 COMPLETE")
    print("=" * 80)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()