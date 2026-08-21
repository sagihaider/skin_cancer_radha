"""
Corrected Stage 3 — Trimodal Skin Cancer Classification
(Image + Metadata + Corrected Synthetic Clinical Notes)

This script is a leakage-controlled extension of the verified Stage 1 Keras
image+metadata pipeline.

What is reused from the verified Stage 1 code:
- Official/predefined train and validation splits via prepare_dataframe().
- Official labels from the Stage 1 `class` column through prepare_dataframe().
- Stage 1 9-dimensional metadata vectors for train/validation.
- Training-derived SIIM metadata preprocessing through
  get_training_metadata_parameters() + prepare_siim_metadata().
- Exact Stage 1 image resize/crop/backbone preprocessing through
  load_image_exactly_like_training().
- Stage 1 Keras FE/FT protocol, including one FT warm-up epoch and the
  epoch-based cosine LearningRateScheduler.

What is new in Stage 3:
- Exact-ID join of corrected Stage 2 notes.
- TF-IDF fitted on TRAINING notes only.
- A text branch: Dense(64) -> BatchNorm -> Dropout(0.3).
- Text-aware tf.data pipelines for train/validation/SIIM.
- Trimodal fusion: image + metadata + text.

Dry-run first:
    python src/stage3_train_trimodal.py --mode dry-run --backbone resnet50 --training-mode fine_tuning

First intended real proof run:
    python src/stage3_train_trimodal.py --mode train --backbone resnet50 --training-mode fine_tuning
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

from tensorflow.keras.applications import (
    EfficientNetB0,
    EfficientNetB1,
    EfficientNetB2,
    EfficientNetB3,
    EfficientNetB4,
    ResNet50,
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    LearningRateScheduler,
    ModelCheckpoint,
)
from tensorflow.keras.layers import (
    BatchNormalization,
    Concatenate,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from run_backbone_experiment import (
    prepare_dataframe,
    set_reproducibility,
)
from evaluate_backbone_metadata_and_generate_submission import (
    META_DIM,
    SITE_MAPPING,
    NUM_SITES,
    calculate_train_auc,
    get_training_metadata_parameters,
    load_image_exactly_like_training,
    prepare_siim_metadata,
)


# =============================================================================
# FROZEN / VERIFIED EXPERIMENT CONFIGURATION
# =============================================================================

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32

# Keras Stage 1 feature-extraction protocol.
FE_TOTAL_EPOCHS = 100
FE_LEARNING_RATE = 1e-4

# Keras Stage 1 fine-tuning protocol.
# IMPORTANT: 20 TOTAL epochs, INCLUDING the one warm-up epoch.
FT_WARMUP_EPOCHS = 1
FT_TOTAL_EPOCHS = 20
FT_LEARNING_RATE = 1e-5

EARLY_STOPPING_PATIENCE = 10

# "max_features" is a ceiling. The real fitted text dimension is taken from
# X_train_text.shape[1] after fitting.
TFIDF_MAX_FEATURES = 1000

EXPECTED_TRAIN_ROWS = 15098
EXPECTED_VAL_ROWS = 1962
EXPECTED_SIIM_ROWS = 10982

EXPECTED_SITE_MAPPING = {
    "head/neck": 0,
    "torso": 1,
    "upper extremity": 2,
    "lower extremity": 3,
    "palms/soles": 4,
    "oral/genital": 5,
    "unknown": 6,
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "isic-dicm-17k"
DEFAULT_STAGE2_NOTES_DIR = PROJECT_ROOT / "outputs" / "stage2_corrected"
DEFAULT_SIIM_DIR = PROJECT_ROOT / "data" / "siim-isic-melanoma-classification"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "outputs" / "stage3_corrected"

DATA_DIR = DEFAULT_DATA_DIR
IMAGE_DIR = DATA_DIR / "images"

STAGE2_TRAIN_NOTES = DEFAULT_STAGE2_NOTES_DIR / "stage2_corrected_train_notes.csv"
STAGE2_VAL_NOTES = DEFAULT_STAGE2_NOTES_DIR / "stage2_corrected_val_notes.csv"
STAGE2_SIIM_NOTES = DEFAULT_STAGE2_NOTES_DIR / "stage2_corrected_siim_notes.csv"

SIIM_TEST_CSV = DEFAULT_SIIM_DIR / "test.csv"
SIIM_SAMPLE_SUBMISSION = DEFAULT_SIIM_DIR / "sample_submission.csv"
SIIM_IMAGE_DIR = DEFAULT_SIIM_DIR / "jpeg" / "test"

OUT_ROOT = DEFAULT_OUT_ROOT

BACKBONE_FACTORIES = {
    "efficientnet_b0": EfficientNetB0,
    "efficientnet_b1": EfficientNetB1,
    "efficientnet_b2": EfficientNetB2,
    "efficientnet_b3": EfficientNetB3,
    "efficientnet_b4": EfficientNetB4,
    "resnet50": ResNet50,
}


# =============================================================================
# BASIC VALIDATION
# =============================================================================

def require_path(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")


def normalise_ids(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.jpg$", "", regex=True)
    )


def assert_expected_stage1_constants() -> None:
    if SITE_MAPPING != EXPECTED_SITE_MAPPING:
        raise RuntimeError(
            "Evaluator SITE_MAPPING no longer matches the verified Stage 1 mapping.\n"
            f"Expected: {EXPECTED_SITE_MAPPING}\n"
            f"Actual:   {SITE_MAPPING}"
        )
    if NUM_SITES != 7:
        raise RuntimeError(f"Expected NUM_SITES=7, got {NUM_SITES}")
    if META_DIM != 9:
        raise RuntimeError(f"Expected META_DIM=9, got {META_DIM}")


def assert_binary_labels(df: pd.DataFrame, split_name: str) -> None:
    if "label" not in df.columns:
        raise ValueError(f"{split_name}: no label column returned by prepare_dataframe()")

    labels = pd.to_numeric(df["label"], errors="raise").astype(int)
    unique = set(labels.unique().tolist())

    if unique != {0, 1}:
        raise ValueError(
            f"{split_name}: expected binary official labels {{0,1}}, got {sorted(unique)}"
        )


def assert_image_files_exist(
    ids: np.ndarray,
    image_dir: Path,
    split_name: str,
) -> None:
    require_path(image_dir, f"{split_name} image directory")

    missing: list[str] = []
    for raw_id in ids:
        image_id = str(raw_id).replace(".jpg", "")
        path = image_dir / f"{image_id}.jpg"
        if not path.exists():
            missing.append(str(path))
            if len(missing) >= 10:
                break

    if missing:
        raise FileNotFoundError(
            f"{split_name}: missing image files. Examples: {missing}"
        )


# =============================================================================
# CORRECTED STAGE 2 NOTE ALIGNMENT
# =============================================================================

def load_corrected_notes(
    path: Path,
    expected_rows: int,
    split_name: str,
) -> pd.DataFrame:
    require_path(path, f"{split_name} corrected Stage 2 notes")

    df = pd.read_csv(path)

    required = {"record_id", "clinical_note"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"{split_name} corrected notes missing required columns: {sorted(missing)}"
        )

    if len(df) != expected_rows:
        raise ValueError(
            f"{split_name} corrected notes: expected {expected_rows} rows, got {len(df)}"
        )

    out = df[["record_id", "clinical_note"]].copy()

    if out["record_id"].isna().any():
        raise ValueError(f"{split_name} corrected notes contain missing record_id values")

    out["record_id"] = normalise_ids(out["record_id"])

    invalid_ids = out["record_id"].str.lower().isin(
        {"", "nan", "none", "null"}
    )
    if invalid_ids.any():
        raise ValueError(f"{split_name} corrected notes contain invalid record IDs")

    if out["record_id"].duplicated().any():
        duplicates = int(out["record_id"].duplicated().sum())
        raise ValueError(
            f"{split_name} corrected notes contain {duplicates} duplicate record IDs"
        )

    if out["clinical_note"].isna().any():
        raise ValueError(f"{split_name} corrected notes contain null clinical_note values")

    out["clinical_note"] = out["clinical_note"].astype(str).str.strip()
    if (out["clinical_note"].str.len() == 0).any():
        raise ValueError(f"{split_name} corrected notes contain empty clinical_note values")

    return out


def attach_notes_to_stage1_split(
    split_df: pd.DataFrame,
    notes_df: pd.DataFrame,
    expected_rows: int,
    split_name: str,
) -> pd.DataFrame:
    if len(split_df) != expected_rows:
        raise ValueError(
            f"{split_name}: expected {expected_rows} Stage 1 rows, got {len(split_df)}"
        )

    if "image_id" not in split_df.columns:
        raise ValueError(
            f"{split_name}: prepare_dataframe() output is missing image_id"
        )

    out = split_df.copy()
    out["record_id"] = normalise_ids(out["image_id"])

    if out["record_id"].duplicated().any():
        duplicates = int(out["record_id"].duplicated().sum())
        raise ValueError(
            f"{split_name}: Stage 1 split contains {duplicates} duplicate image IDs"
        )

    stage1_ids = set(out["record_id"])
    note_ids = set(notes_df["record_id"])

    if stage1_ids != note_ids:
        only_stage1 = sorted(stage1_ids - note_ids)[:10]
        only_notes = sorted(note_ids - stage1_ids)[:10]
        raise ValueError(
            f"{split_name}: Stage 1 ↔ corrected Stage 2 ID-set mismatch. "
            f"Only Stage 1 examples={only_stage1}; "
            f"only Stage 2 examples={only_notes}"
        )

    note_map = notes_df.set_index("record_id")["clinical_note"]
    out["clinical_note"] = out["record_id"].map(note_map)

    if out["clinical_note"].isna().any():
        raise RuntimeError(
            f"{split_name}: note mapping unexpectedly produced missing notes"
        )

    if len(out) != expected_rows:
        raise RuntimeError(
            f"{split_name}: row count changed after attaching corrected notes"
        )

    return out


def attach_notes_to_siim(
    test_df: pd.DataFrame,
    notes_df: pd.DataFrame,
) -> pd.DataFrame:
    if len(test_df) != EXPECTED_SIIM_ROWS:
        raise ValueError(
            f"SIIM test.csv: expected {EXPECTED_SIIM_ROWS} rows, got {len(test_df)}"
        )

    if "image_name" not in test_df.columns:
        raise ValueError("SIIM test.csv is missing image_name")

    out = test_df.copy()
    out["record_id"] = normalise_ids(out["image_name"])

    if out["record_id"].duplicated().any():
        raise ValueError("SIIM test.csv contains duplicate image_name values")

    test_ids = set(out["record_id"])
    note_ids = set(notes_df["record_id"])

    if test_ids != note_ids:
        only_test = sorted(test_ids - note_ids)[:10]
        only_notes = sorted(note_ids - test_ids)[:10]
        raise ValueError(
            "SIIM test.csv ↔ corrected Stage 2 SIIM notes ID-set mismatch. "
            f"Only test examples={only_test}; only Stage 2 examples={only_notes}"
        )

    note_map = notes_df.set_index("record_id")["clinical_note"]
    out["clinical_note"] = out["record_id"].map(note_map)

    if out["clinical_note"].isna().any():
        raise RuntimeError("SIIM note mapping unexpectedly produced missing notes")

    return out


# =============================================================================
# VERIFY TRAIN/VAL METADATA VS SIIM TRAIN-DERIVED PARAMETERS
# =============================================================================

def verify_stage1_metadata_consistency(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    parameters: dict[str, float | str],
) -> None:
    """
    Verify that the metadata vectors returned by prepare_dataframe() are
    consistent with the train-derived statistics independently returned by
    get_training_metadata_parameters().
    """
    for split_name, df in [("Train", train_df), ("Validation", val_df)]:
        if "metadata_vector" not in df.columns:
            raise ValueError(f"{split_name}: metadata_vector missing")

        matrix = np.stack(df["metadata_vector"].values).astype(np.float32)

        if matrix.shape != (len(df), META_DIM):
            raise RuntimeError(
                f"{split_name}: metadata shape {matrix.shape}; "
                f"expected ({len(df)}, {META_DIM})"
            )

        age_min = float(parameters["age_min"])
        age_max = float(parameters["age_max"])

        age = pd.to_numeric(df["age"], errors="raise").astype(float)

        if age_max == age_min:
            expected_age = np.zeros(len(df), dtype=np.float32)
        else:
            expected_age = (
                (age.to_numpy(dtype=np.float32) - age_min)
                / (age_max - age_min)
            ).astype(np.float32)

        expected_sex = (
            df["sex"].astype(str).str.lower().str.strip() == "female"
        ).astype(np.float32).to_numpy()

        if not np.allclose(matrix[:, 0], expected_age, atol=1e-6):
            raise RuntimeError(
                f"{split_name}: age component of metadata_vector is inconsistent "
                "with training-derived age_min/age_max"
            )

        if not np.array_equal(matrix[:, 1], expected_sex):
            raise RuntimeError(
                f"{split_name}: sex component of metadata_vector is inconsistent "
                "with female=1 encoding"
            )

        site_part = matrix[:, 2:]
        if not np.allclose(site_part.sum(axis=1), 1.0, atol=1e-6):
            raise RuntimeError(
                f"{split_name}: site one-hot vectors do not sum to 1"
            )

        valid_site_values = np.isin(site_part, [0.0, 1.0])
        if not valid_site_values.all():
            raise RuntimeError(
                f"{split_name}: site metadata contains non-binary one-hot values"
            )


# =============================================================================
# TF-IDF — TRAINING NOTES ONLY
# =============================================================================

def fit_tfidf_train_only(
    train_notes: list[str],
) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        stop_words="english",
    )

    # CRITICAL LEAKAGE CONTROL: fit on TRAINING notes only.
    vectorizer.fit(train_notes)

    if len(vectorizer.vocabulary_) == 0:
        raise RuntimeError("TF-IDF fitted an empty vocabulary")

    return vectorizer


# =============================================================================
# TEXT-AWARE DATASETS
# =============================================================================

def make_trimodal_dataset(
    dataframe: pd.DataFrame,
    text_matrix: np.ndarray,
    image_dir: Path,
    img_size: int,
    batch_size: int,
    meta_dim: int,
    seed: int,
    is_train: bool,
    backbone_name: str,
) -> tf.data.Dataset:
    """
    Stage-3-specific extension of the verified Stage 1 dataset logic.

    Image loading/preprocessing is delegated to the verified external-evaluation
    loader, which matches Stage 1 preprocessing but hard-fails on missing images.
    Training augmentation matches run_backbone_experiment.make_dataset().
    """
    ids = normalise_ids(dataframe["image_id"]).to_numpy()
    metadata = np.stack(
        dataframe["metadata_vector"].values
    ).astype(np.float32)
    labels = dataframe["label"].to_numpy(dtype=np.float32)
    text_matrix = np.asarray(text_matrix, dtype=np.float32)

    if len(ids) != len(text_matrix):
        raise ValueError("Image/text row counts differ")
    if metadata.shape != (len(dataframe), meta_dim):
        raise ValueError(
            f"Unexpected metadata shape {metadata.shape}; "
            f"expected ({len(dataframe)}, {meta_dim})"
        )
    if text_matrix.ndim != 2 or text_matrix.shape[0] != len(dataframe):
        raise ValueError(
            f"Unexpected text matrix shape {text_matrix.shape}"
        )

    text_dim = int(text_matrix.shape[1])

    def load_example(image_id, meta, text_vector, label):
        image_id_string = (
            image_id.numpy().decode("utf-8").replace(".jpg", "")
        )
        image_path = image_dir / f"{image_id_string}.jpg"

        image = load_image_exactly_like_training(
            image_path=image_path,
            img_size=img_size,
            backbone=backbone_name,
        )

        return (
            image,
            meta.numpy().astype(np.float32),
            text_vector.numpy().astype(np.float32),
            np.float32(label.numpy()),
        )

    def map_train(image_id, meta, text_vector, label):
        image, meta_out, text_out, label_out = tf.py_function(
            load_example,
            [image_id, meta, text_vector, label],
            [tf.float32, tf.float32, tf.float32, tf.float32],
        )

        image.set_shape([img_size, img_size, 3])
        meta_out.set_shape([meta_dim])
        text_out.set_shape([text_dim])
        label_out.set_shape([])

        # Exact Stage 1 training augmentation sequence.
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        image = tf.image.random_brightness(image, 0.1)
        image = tf.image.random_contrast(image, 0.9, 1.1)

        return {
            "image_input": image,
            "meta_input": meta_out,
            "text_input": text_out,
        }, label_out

    def map_eval(image_id, meta, text_vector, label):
        image, meta_out, text_out, label_out = tf.py_function(
            load_example,
            [image_id, meta, text_vector, label],
            [tf.float32, tf.float32, tf.float32, tf.float32],
        )

        image.set_shape([img_size, img_size, 3])
        meta_out.set_shape([meta_dim])
        text_out.set_shape([text_dim])
        label_out.set_shape([])

        return {
            "image_input": image,
            "meta_input": meta_out,
            "text_input": text_out,
        }, label_out

    dataset = tf.data.Dataset.from_tensor_slices(
        (ids.astype(str), metadata, text_matrix, labels)
    )

    if is_train:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        map_train if is_train else map_eval,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def make_trimodal_siim_dataset(
    test_df: pd.DataFrame,
    metadata: np.ndarray,
    text_matrix: np.ndarray,
    test_image_dir: Path,
    img_size: int,
    batch_size: int,
    backbone: str,
) -> tf.data.Dataset:
    """
    Text-aware extension of build_siim_test_dataset().

    No shuffle is used, preserving test_df row order exactly.
    """
    image_names = normalise_ids(test_df["image_name"]).to_numpy()
    metadata = np.asarray(metadata, dtype=np.float32)
    text_matrix = np.asarray(text_matrix, dtype=np.float32)

    if len(image_names) != len(metadata):
        raise ValueError("SIIM image-name and metadata counts differ")
    if len(image_names) != len(text_matrix):
        raise ValueError("SIIM image-name and text counts differ")
    if metadata.shape != (len(test_df), META_DIM):
        raise ValueError(
            f"SIIM metadata shape {metadata.shape}; "
            f"expected ({len(test_df)}, {META_DIM})"
        )
    if text_matrix.ndim != 2 or text_matrix.shape[0] != len(test_df):
        raise ValueError(
            f"Unexpected SIIM text matrix shape {text_matrix.shape}"
        )

    text_dim = int(text_matrix.shape[1])

    def load_test_example(image_name, metadata_vector, text_vector):
        image_name_string = image_name.numpy().decode("utf-8")
        image_path = test_image_dir / f"{image_name_string}.jpg"

        image = load_image_exactly_like_training(
            image_path=image_path,
            img_size=img_size,
            backbone=backbone,
        )

        return (
            image,
            metadata_vector.numpy().astype(np.float32),
            text_vector.numpy().astype(np.float32),
        )

    def map_test_example(image_name, metadata_vector, text_vector):
        image, metadata_out, text_out = tf.py_function(
            load_test_example,
            [image_name, metadata_vector, text_vector],
            [tf.float32, tf.float32, tf.float32],
        )

        image.set_shape([img_size, img_size, 3])
        metadata_out.set_shape([META_DIM])
        text_out.set_shape([text_dim])

        return {
            "image_input": image,
            "meta_input": metadata_out,
            "text_input": text_out,
        }

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_names.astype(str), metadata, text_matrix)
    )

    dataset = dataset.map(
        map_test_example,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


# =============================================================================
# TRIMODAL MODEL
# =============================================================================

def build_trimodal_model(
    img_size: int,
    meta_dim: int,
    text_dim: int,
    backbone_name: str,
) -> tuple[Model, Model]:
    """
    Extends the verified Stage 1 image+metadata build_model() architecture.

    Image branch: unchanged.
    Metadata branch: unchanged.
    Fusion head: same Dense/BN/Dropout pattern.
    New text branch: mirrors the metadata branch.
    """
    if backbone_name not in BACKBONE_FACTORIES:
        raise ValueError(
            f"Unsupported backbone: {backbone_name}. "
            f"Available: {sorted(BACKBONE_FACTORIES)}"
        )

    image_input = Input(
        shape=(img_size, img_size, 3),
        name="image_input",
    )

    backbone_factory = BACKBONE_FACTORIES[backbone_name]

    base = backbone_factory(
        include_top=False,
        weights="imagenet",
        input_tensor=image_input,
    )
    base.trainable = False

    # Verified Stage 1 image branch — unchanged.
    x = GlobalAveragePooling2D(name="image_global_pool")(base.output)
    x = Dense(256, activation="relu", name="image_dense")(x)
    x = BatchNormalization(name="image_batch_norm")(x)
    image_feat = Dropout(0.3, name="image_dropout")(x)

    # Verified Stage 1 metadata branch — unchanged.
    meta_input = Input(
        shape=(meta_dim,),
        name="meta_input",
    )
    m = Dense(64, activation="relu", name="metadata_dense")(meta_input)
    m = BatchNormalization(name="metadata_batch_norm")(m)
    meta_feat = Dropout(0.3, name="metadata_dropout")(m)

    # New Stage 3 text branch.
    text_input = Input(
        shape=(text_dim,),
        name="text_input",
    )
    t = Dense(64, activation="relu", name="text_dense")(text_input)
    t = BatchNormalization(name="text_batch_norm")(t)
    text_feat = Dropout(0.3, name="text_dropout")(t)

    combined = Concatenate(name="image_metadata_text_fusion")(
        [image_feat, meta_feat, text_feat]
    )

    # Verified Stage 1 fusion-head pattern.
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
        inputs=[image_input, meta_input, text_input],
        outputs=output,
        name=f"{backbone_name}_image_metadata_text_model",
    )

    return model, base


# =============================================================================
# TRAINING — VERIFIED STAGE 1 KERAS CONTROL FLOW
# =============================================================================

def make_callbacks(model_path: Path):
    return [
        EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=EARLY_STOPPING_PATIENCE,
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


def train_feature_extraction(
    model: Model,
    base: Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    model_path: Path,
) -> dict:
    callbacks = make_callbacks(model_path)

    base.trainable = False

    model.compile(
        optimizer=Adam(learning_rate=FE_LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FE_TOTAL_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    all_val_auc = history.history["val_auc"]

    return {
        "history_best_val_auc": float(max(all_val_auc)),
        "history_best_epoch": int(np.argmax(all_val_auc) + 1),
        "training_stopped_after_epoch": int(len(all_val_auc)),
    }


def train_fine_tuning(
    model: Model,
    base: Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    model_path: Path,
) -> dict:
    callbacks = make_callbacks(model_path)

    # Epoch 1 warm-up: frozen backbone, LR = base LR * 0.1.
    base.trainable = False

    model.compile(
        optimizer=Adam(
            learning_rate=FT_LEARNING_RATE * 0.1
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    print(
        f"Training warm-up: {FT_WARMUP_EPOCHS} "
        "epoch(s) with frozen backbone"
    )

    warmup_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FT_WARMUP_EPOCHS,
        verbose=1,
    )

    # Epochs 2..20: all backbone parameters trainable.
    base.trainable = True

    def cosine_lr(epoch, lr):
        phase2_epoch = epoch - FT_WARMUP_EPOCHS

        if phase2_epoch < 0:
            return FT_LEARNING_RATE * 0.1

        progress = phase2_epoch / max(
            1,
            FT_TOTAL_EPOCHS - FT_WARMUP_EPOCHS,
        )

        return float(
            FT_LEARNING_RATE
            * 0.5
            * (1 + np.cos(np.pi * progress))
        )

    fine_tuning_callbacks = callbacks + [
        LearningRateScheduler(cosine_lr, verbose=0)
    ]

    model.compile(
        optimizer=Adam(
            learning_rate=FT_LEARNING_RATE
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    print(
        "Training fine-tuning: epochs "
        f"{FT_WARMUP_EPOCHS + 1} to {FT_TOTAL_EPOCHS}"
    )

    finetune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=FT_TOTAL_EPOCHS,
        initial_epoch=FT_WARMUP_EPOCHS,
        callbacks=fine_tuning_callbacks,
        verbose=1,
    )

    all_val_auc = (
        warmup_history.history["val_auc"]
        + finetune_history.history["val_auc"]
    )

    # Exact Stage 1 history-based epoch accounting.
    history_best_auc = float(max(all_val_auc))
    history_best_epoch = int(np.argmax(all_val_auc) + 1)

    # ModelCheckpoint is active during fine-tuning, not during warm-up.
    ft_val_auc = finetune_history.history["val_auc"]
    checkpoint_best_epoch = (
        FT_WARMUP_EPOCHS + int(np.argmax(ft_val_auc)) + 1
    )
    checkpoint_best_val_auc = float(max(ft_val_auc))

    return {
        "warmup_val_auc": float(
            warmup_history.history["val_auc"][-1]
        ),
        "history_best_val_auc": history_best_auc,
        "history_best_epoch": history_best_epoch,
        "checkpoint_best_val_auc": checkpoint_best_val_auc,
        "checkpoint_best_epoch": int(checkpoint_best_epoch),
        "training_stopped_after_epoch": int(
            FT_WARMUP_EPOCHS + len(ft_val_auc)
        ),
    }


# =============================================================================
# LOCAL EVALUATION + SIIM SUBMISSION
# =============================================================================

def calculate_dataset_auc(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    label: str,
) -> float:
    """
    Same paired-batch prediction/label strategy as the verified
    calculate_train_auc() evaluator, usable for validation as well.
    """
    all_labels: list[float] = []
    all_predictions: list[float] = []

    total_batches = int(
        tf.data.experimental.cardinality(dataset).numpy()
    )

    for batch_index, (batch_inputs, batch_labels) in enumerate(
        dataset,
        start=1,
    ):
        predictions = model.predict(
            batch_inputs,
            verbose=0,
        ).reshape(-1)

        all_predictions.extend(predictions.tolist())
        all_labels.extend(batch_labels.numpy().tolist())

        if batch_index % 100 == 0:
            print(
                f"{label} AUC evaluation: "
                f"batch {batch_index}/{total_batches}"
            )

    return float(
        roc_auc_score(
            all_labels,
            all_predictions,
        )
    )


def generate_verified_siim_submission(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    metadata: np.ndarray,
    text_matrix: np.ndarray,
    backbone: str,
    output_path: Path,
) -> pd.DataFrame:
    sample = pd.read_csv(SIIM_SAMPLE_SUBMISSION)

    if len(sample) != EXPECTED_SIIM_ROWS:
        raise ValueError(
            f"sample_submission.csv: expected {EXPECTED_SIIM_ROWS} rows, "
            f"got {len(sample)}"
        )
    if "image_name" not in sample.columns:
        raise ValueError("sample_submission.csv is missing image_name")

    test_ids = normalise_ids(test_df["image_name"])
    sample_ids = normalise_ids(sample["image_name"])

    if set(test_ids) != set(sample_ids):
        raise RuntimeError(
            "SIIM test.csv and sample_submission.csv have different image-ID sets"
        )

    # Preserve the same row order all the way through prediction and output.
    if test_ids.tolist() != sample_ids.tolist():
        raise RuntimeError(
            "SIIM test.csv order does not match sample_submission.csv order"
        )

    assert_image_files_exist(
        test_ids.to_numpy(),
        SIIM_IMAGE_DIR,
        "SIIM",
    )

    dataset = make_trimodal_siim_dataset(
        test_df=test_df,
        metadata=metadata,
        text_matrix=text_matrix,
        test_image_dir=SIIM_IMAGE_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        backbone=backbone,
    )

    predictions = model.predict(
        dataset,
        verbose=1,
    ).reshape(-1)

    submission = pd.DataFrame(
        {
            "image_name": sample["image_name"].astype(str).to_numpy(),
            "target": predictions,
        }
    )

    if len(submission) != EXPECTED_SIIM_ROWS:
        raise RuntimeError(
            f"Submission has {len(submission)} rows; "
            f"expected {EXPECTED_SIIM_ROWS}"
        )
    if submission["image_name"].nunique() != EXPECTED_SIIM_ROWS:
        raise RuntimeError("Submission contains duplicate image IDs")
    if submission["target"].isna().any():
        raise RuntimeError("Submission contains missing predictions")
    if not np.isfinite(submission["target"]).all():
        raise RuntimeError("Submission contains non-finite predictions")
    if not (
        (submission["target"] >= 0.0)
        & (submission["target"] <= 1.0)
    ).all():
        raise RuntimeError("Submission predictions are outside [0,1]")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)

    print("\nSIIM submission integrity: PASS")
    print(f"Rows: {len(submission)}")
    print(f"Unique image IDs: {submission['image_name'].nunique()}")
    print("Exact test/sample ID set: True")
    print("Exact test/sample order: True")
    print("Finite predictions: True")
    print("Predictions bounded [0,1]: True")
    print(f"Saved: {output_path}")

    return submission


# =============================================================================
# DRY-RUN / MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Corrected Stage 3 trimodal experiment"
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["dry-run", "train"],
        help="dry-run validates the full pipeline without calling model.fit().",
    )
    parser.add_argument(
        "--backbone",
        required=True,
        choices=sorted(BACKBONE_FACTORIES),
    )
    parser.add_argument(
        "--training-mode",
        required=True,
        choices=["feature_extraction", "fine_tuning"],
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="ISIC-DICM-17K directory containing metadata CSVs and images/.",
    )
    parser.add_argument(
        "--stage2-notes-dir",
        type=Path,
        default=DEFAULT_STAGE2_NOTES_DIR,
        help="Directory containing the corrected Stage 2 train/validation/SIIM note CSVs.",
    )
    parser.add_argument(
        "--siim-dir",
        type=Path,
        default=DEFAULT_SIIM_DIR,
        help="SIIM-ISIC 2020 directory containing test.csv, sample_submission.csv and jpeg/test/.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help="Root directory for Stage 3 outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    global DATA_DIR, IMAGE_DIR
    global STAGE2_TRAIN_NOTES, STAGE2_VAL_NOTES, STAGE2_SIIM_NOTES
    global SIIM_TEST_CSV, SIIM_SAMPLE_SUBMISSION, SIIM_IMAGE_DIR
    global OUT_ROOT

    DATA_DIR = args.data_dir.expanduser().resolve()
    IMAGE_DIR = DATA_DIR / "images"

    stage2_notes_dir = args.stage2_notes_dir.expanduser().resolve()
    STAGE2_TRAIN_NOTES = stage2_notes_dir / "stage2_corrected_train_notes.csv"
    STAGE2_VAL_NOTES = stage2_notes_dir / "stage2_corrected_val_notes.csv"
    STAGE2_SIIM_NOTES = stage2_notes_dir / "stage2_corrected_siim_notes.csv"

    siim_dir = args.siim_dir.expanduser().resolve()
    SIIM_TEST_CSV = siim_dir / "test.csv"
    SIIM_SAMPLE_SUBMISSION = siim_dir / "sample_submission.csv"
    SIIM_IMAGE_DIR = siim_dir / "jpeg" / "test"

    OUT_ROOT = args.out_root.expanduser().resolve()

    random.seed(SEED)
    np.random.seed(SEED)
    set_reproducibility(SEED)

    assert_expected_stage1_constants()

    for path, description in [
        (DATA_DIR, "ISIC-DICM-17K data directory"),
        (IMAGE_DIR, "ISIC-DICM-17K image directory"),
        (STAGE2_TRAIN_NOTES, "corrected Stage 2 train notes"),
        (STAGE2_VAL_NOTES, "corrected Stage 2 validation notes"),
        (STAGE2_SIIM_NOTES, "corrected Stage 2 SIIM notes"),
        (SIIM_TEST_CSV, "SIIM test.csv"),
        (SIIM_SAMPLE_SUBMISSION, "SIIM sample_submission.csv"),
        (SIIM_IMAGE_DIR, "SIIM jpeg/test image directory"),
    ]:
        require_path(path, description)

    run_dir = (
        OUT_ROOT
        / args.training_mode
        / args.backbone
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STAGE 3 — OFFICIAL TRAIN/VALIDATION SPLIT")
    print("=" * 80)

    # prepare_dataframe() accepts the dataset directory and internally loads
    # train-set-metadata.csv and valid-set-metadata.csv.
    train_df, val_df, _, meta_dim = prepare_dataframe(
        DATA_DIR,
        run_dir / "stage1_split_audit",
        SEED,
    )

    if len(train_df) != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_TRAIN_ROWS} train rows, got {len(train_df)}"
        )
    if len(val_df) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VAL_ROWS} validation rows, got {len(val_df)}"
        )
    if meta_dim != META_DIM:
        raise RuntimeError(
            f"prepare_dataframe() meta_dim={meta_dim}; expected {META_DIM}"
        )

    assert_binary_labels(train_df, "Train")
    assert_binary_labels(val_df, "Validation")

    print(
        f"Train: {len(train_df)} | "
        f"class 0={(train_df['label'] == 0).sum()} | "
        f"class 1={(train_df['label'] == 1).sum()}"
    )
    print(
        f"Validation: {len(val_df)} | "
        f"class 0={(val_df['label'] == 0).sum()} | "
        f"class 1={(val_df['label'] == 1).sum()}"
    )

    print("\n" + "=" * 80)
    print("VERIFY TRAIN-DERIVED METADATA CONSISTENCY")
    print("=" * 80)

    metadata_parameters = get_training_metadata_parameters(
        DATA_DIR
    )

    verify_stage1_metadata_consistency(
        train_df,
        val_df,
        metadata_parameters,
    )

    print("Train/validation metadata consistency: PASS")
    print(
        "Train-derived parameters: "
        f"age_median={metadata_parameters['age_median']}, "
        f"age_min={metadata_parameters['age_min']}, "
        f"age_max={metadata_parameters['age_max']}, "
        f"sex_mode={metadata_parameters['sex_mode']}"
    )

    print("\n" + "=" * 80)
    print("CORRECTED STAGE 2 NOTE ALIGNMENT")
    print("=" * 80)

    train_notes = load_corrected_notes(
        STAGE2_TRAIN_NOTES,
        EXPECTED_TRAIN_ROWS,
        "Train",
    )
    val_notes = load_corrected_notes(
        STAGE2_VAL_NOTES,
        EXPECTED_VAL_ROWS,
        "Validation",
    )
    siim_notes = load_corrected_notes(
        STAGE2_SIIM_NOTES,
        EXPECTED_SIIM_ROWS,
        "SIIM",
    )

    train_df = attach_notes_to_stage1_split(
        train_df,
        train_notes,
        EXPECTED_TRAIN_ROWS,
        "Train",
    )
    val_df = attach_notes_to_stage1_split(
        val_df,
        val_notes,
        EXPECTED_VAL_ROWS,
        "Validation",
    )

    siim_df = pd.read_csv(SIIM_TEST_CSV)
    siim_df = attach_notes_to_siim(
        siim_df,
        siim_notes,
    )

    print("Train Stage 1 ↔ corrected Stage 2 IDs: PASS")
    print("Validation Stage 1 ↔ corrected Stage 2 IDs: PASS")
    print("SIIM test ↔ corrected Stage 2 IDs: PASS")

    print("\n" + "=" * 80)
    print("TF-IDF — FIT TRAINING NOTES ONLY")
    print("=" * 80)

    vectorizer = fit_tfidf_train_only(
        train_df["clinical_note"].tolist()
    )

    train_text = vectorizer.transform(
        train_df["clinical_note"]
    ).toarray().astype(np.float32)

    val_text = vectorizer.transform(
        val_df["clinical_note"]
    ).toarray().astype(np.float32)

    siim_text = vectorizer.transform(
        siim_df["clinical_note"]
    ).toarray().astype(np.float32)

    text_dim = int(train_text.shape[1])

    if text_dim <= 0:
        raise RuntimeError("TF-IDF produced zero text features")
    if val_text.shape[1] != text_dim:
        raise RuntimeError("Validation TF-IDF dimension differs from training")
    if siim_text.shape[1] != text_dim:
        raise RuntimeError("SIIM TF-IDF dimension differs from training")

    vectorizer_path = run_dir / "tfidf_vectorizer.joblib"
    joblib.dump(vectorizer, vectorizer_path)

    feature_names_path = run_dir / "tfidf_feature_names.txt"
    feature_names_path.write_text(
        "\n".join(
            vectorizer.get_feature_names_out().tolist()
        ),
        encoding="utf-8",
    )

    print("TF-IDF fit scope: TRAINING NOTES ONLY")
    print(f"Requested max_features: {TFIDF_MAX_FEATURES}")
    print(f"Actual fitted text dimension: {text_dim}")
    print(f"Train text shape: {train_text.shape}")
    print(f"Validation text shape: {val_text.shape}")
    print(f"SIIM text shape: {siim_text.shape}")

    print("\n" + "=" * 80)
    print("SIIM METADATA + ORDER CHECKS")
    print("=" * 80)

    siim_metadata = prepare_siim_metadata(
        siim_df,
        metadata_parameters,
    )

    if siim_metadata.shape != (
        EXPECTED_SIIM_ROWS,
        META_DIM,
    ):
        raise RuntimeError(
            f"Unexpected SIIM metadata shape: {siim_metadata.shape}"
        )

    sample = pd.read_csv(SIIM_SAMPLE_SUBMISSION)

    if len(sample) != EXPECTED_SIIM_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_SIIM_ROWS} sample rows, got {len(sample)}"
        )

    test_ids = normalise_ids(siim_df["image_name"])
    sample_ids = normalise_ids(sample["image_name"])

    if set(test_ids) != set(sample_ids):
        raise RuntimeError(
            "SIIM test.csv ID set differs from sample_submission.csv"
        )
    if test_ids.tolist() != sample_ids.tolist():
        raise RuntimeError(
            "SIIM test.csv row order differs from sample_submission.csv"
        )

    print(f"SIIM metadata shape: {siim_metadata.shape}")
    print("SIIM test/sample exact ID set: PASS")
    print("SIIM test/sample exact row order: PASS")

    print("\n" + "=" * 80)
    print("IMAGE PATH PREFLIGHT")
    print("=" * 80)

    train_ids = normalise_ids(
        train_df["image_id"]
    ).to_numpy()
    val_ids = normalise_ids(
        val_df["image_id"]
    ).to_numpy()
    siim_ids = normalise_ids(
        siim_df["image_name"]
    ).to_numpy()

    assert_image_files_exist(
        train_ids,
        IMAGE_DIR,
        "Train",
    )
    assert_image_files_exist(
        val_ids,
        IMAGE_DIR,
        "Validation",
    )
    assert_image_files_exist(
        siim_ids,
        SIIM_IMAGE_DIR,
        "SIIM",
    )

    print("Train image paths: PASS")
    print("Validation image paths: PASS")
    print("SIIM image paths: PASS")

    print("\n" + "=" * 80)
    print("BUILD DATASETS + MODEL")
    print("=" * 80)

    # Non-augmented deterministic evaluation datasets.
    train_eval_ds = make_trimodal_dataset(
        dataframe=train_df,
        text_matrix=train_text,
        image_dir=IMAGE_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        meta_dim=meta_dim,
        seed=SEED,
        is_train=False,
        backbone_name=args.backbone,
    )

    val_ds = make_trimodal_dataset(
        dataframe=val_df,
        text_matrix=val_text,
        image_dir=IMAGE_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        meta_dim=meta_dim,
        seed=SEED,
        is_train=False,
        backbone_name=args.backbone,
    )

    siim_ds = make_trimodal_siim_dataset(
        test_df=siim_df,
        metadata=siim_metadata,
        text_matrix=siim_text,
        test_image_dir=SIIM_IMAGE_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        backbone=args.backbone,
    )

    model, base = build_trimodal_model(
        img_size=IMG_SIZE,
        meta_dim=meta_dim,
        text_dim=text_dim,
        backbone_name=args.backbone,
    )

    # Force one batch through each pipeline during dry-run so image loading,
    # tensor shapes, input names and model compatibility are tested.
    train_eval_batch = next(iter(train_eval_ds.take(1)))
    val_batch = next(iter(val_ds.take(1)))
    siim_batch = next(iter(siim_ds.take(1)))

    train_inputs, train_labels = train_eval_batch
    val_inputs, val_labels = val_batch

    train_output = model(
        train_inputs,
        training=False,
    )
    val_output = model(
        val_inputs,
        training=False,
    )
    siim_output = model(
        siim_batch,
        training=False,
    )

    if train_output.shape[-1] != 1:
        raise RuntimeError(f"Unexpected train model output shape: {train_output.shape}")
    if val_output.shape[-1] != 1:
        raise RuntimeError(f"Unexpected validation model output shape: {val_output.shape}")
    if siim_output.shape[-1] != 1:
        raise RuntimeError(f"Unexpected SIIM model output shape: {siim_output.shape}")

    print(
        "Train batch shapes: "
        f"image={train_inputs['image_input'].shape}, "
        f"meta={train_inputs['meta_input'].shape}, "
        f"text={train_inputs['text_input'].shape}, "
        f"label={train_labels.shape}"
    )
    print(
        "Validation batch shapes: "
        f"image={val_inputs['image_input'].shape}, "
        f"meta={val_inputs['meta_input'].shape}, "
        f"text={val_inputs['text_input'].shape}, "
        f"label={val_labels.shape}"
    )
    print(
        "SIIM batch shapes: "
        f"image={siim_batch['image_input'].shape}, "
        f"meta={siim_batch['meta_input'].shape}, "
        f"text={siim_batch['text_input'].shape}"
    )
    print("Model forward pass on train/validation/SIIM first batch: PASS")

    dry_run_report = {
        "status": "PASS",
        "mode": "dry-run",
        "backbone": args.backbone,
        "training_mode": args.training_mode,
        "seed": SEED,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "siim_rows": int(len(siim_df)),
        "meta_dim": int(meta_dim),
        "tfidf_max_features": int(TFIDF_MAX_FEATURES),
        "tfidf_actual_dim": int(text_dim),
        "tfidf_fit_scope": "training_notes_only",
        "site_mapping": SITE_MAPPING,
        "siim_order_matches_sample_submission": True,
        "stage2_train_notes": str(STAGE2_TRAIN_NOTES),
        "stage2_val_notes": str(STAGE2_VAL_NOTES),
        "stage2_siim_notes": str(STAGE2_SIIM_NOTES),
    }

    dry_run_path = run_dir / "dry_run_stage3.json"
    with open(
        dry_run_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            dry_run_report,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("STAGE 3 DRY-RUN: PASS")
    print("=" * 80)
    print(f"Dry-run report: {dry_run_path}")

    if args.mode == "dry-run":
        print("No model.fit() call was made.")
        return

    # -------------------------------------------------------------------------
    # REAL TRAINING
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("START REAL STAGE 3 TRAINING")
    print("=" * 80)

    # Build a separate augmented training dataset only for model.fit().
    train_ds = make_trimodal_dataset(
        dataframe=train_df,
        text_matrix=train_text,
        image_dir=IMAGE_DIR,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        meta_dim=meta_dim,
        seed=SEED,
        is_train=True,
        backbone_name=args.backbone,
    )

    model_path = run_dir / "best_model.keras"

    if args.training_mode == "feature_extraction":
        training_summary = train_feature_extraction(
            model,
            base,
            train_ds,
            val_ds,
            model_path,
        )
    elif args.training_mode == "fine_tuning":
        training_summary = train_fine_tuning(
            model,
            base,
            train_ds,
            val_ds,
            model_path,
        )
    else:
        raise ValueError(
            f"Unsupported training mode: {args.training_mode}"
        )

    require_path(
        model_path,
        "Stage 3 selected best checkpoint",
    )

    print("\n" + "=" * 80)
    print("LOAD SELECTED CHECKPOINT + DETERMINISTIC LOCAL EVALUATION")
    print("=" * 80)

    best_model = tf.keras.models.load_model(
        str(model_path),
        compile=False,
    )

    # Reuse the verified batch-paired evaluator pattern for Train AUC.
    train_auc = calculate_train_auc(
        best_model,
        train_eval_ds,
    )

    validation_auc = calculate_dataset_auc(
        best_model,
        val_ds,
        "Validation",
    )

    print(f"Deterministic Train AUC: {train_auc:.6f}")
    print(f"Deterministic Validation AUC: {validation_auc:.6f}")

    print("\n" + "=" * 80)
    print("GENERATE VERIFIED SIIM SUBMISSION")
    print("=" * 80)

    submission_path = run_dir / "submission.csv"

    generate_verified_siim_submission(
        model=best_model,
        test_df=siim_df,
        metadata=siim_metadata,
        text_matrix=siim_text,
        backbone=args.backbone,
        output_path=submission_path,
    )

    results = {
        "stage": 3,
        "modality": "image_metadata_text",
        "backbone": args.backbone,
        "training_mode": args.training_mode,
        "seed": SEED,
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "train_rows": EXPECTED_TRAIN_ROWS,
        "validation_rows": EXPECTED_VAL_ROWS,
        "siim_rows": EXPECTED_SIIM_ROWS,
        "meta_dim": int(meta_dim),
        "tfidf_max_features": int(TFIDF_MAX_FEATURES),
        "tfidf_actual_dim": int(text_dim),
        "tfidf_fit_scope": "training_notes_only",
        "train_auc": float(train_auc),
        "validation_auc": float(validation_auc),
        "checkpoint_path": str(model_path),
        "submission_path": str(submission_path),
        "tfidf_vectorizer_path": str(vectorizer_path),
        "stage2_train_notes": str(STAGE2_TRAIN_NOTES),
        "stage2_val_notes": str(STAGE2_VAL_NOTES),
        "stage2_siim_notes": str(STAGE2_SIIM_NOTES),
        **training_summary,
    }

    results_path = run_dir / "results_stage3.json"
    with open(
        results_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("STAGE 3 TRAINING/EVALUATION COMPLETE")
    print("=" * 80)
    print(json.dumps(results, indent=2))
    print(
        "\nNext completion state after this: upload submission.csv "
        "to the available SIIM-ISIC 2020 Kaggle late-submission facility "
        "and record Public/Private AUC."
    )


if __name__ == "__main__":
    main()
