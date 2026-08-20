"""
Inference-only matched Stage 1 vs Stage 3 validation evaluation.

Evaluates the four dissertation comparison checkpoints:

Stage 1
- ResNet-50 Image + Metadata Fine-Tuning
- EfficientNet-B3 Image + Metadata Fine-Tuning

Stage 3
- ResNet-50 Image + Metadata + Corrected Synthetic Notes Fine-Tuning
- EfficientNet-B3 Image + Metadata + Corrected Synthetic Notes Fine-Tuning

No model.fit() call is made.

Outputs:
- validation probabilities
- exact sklearn ROC AUC
- confusion matrix at threshold 0.5
- accuracy
- sensitivity / recall
- specificity
- precision
- F1-score
- individual ROC curves
- individual confusion matrices
- matched Stage 1 vs Stage 3 ROC comparisons
- CSV and JSON metric summaries
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from run_backbone_experiment import (
    make_dataset,
    prepare_dataframe,
    set_reproducibility,
)

from stage3_train_trimodal import (
    EXPECTED_VAL_ROWS,
    META_DIM,
    SEED,
    IMG_SIZE,
    BATCH_SIZE,
    assert_binary_labels,
    attach_notes_to_stage1_split,
    load_corrected_notes,
    make_trimodal_dataset,
    normalise_ids,
    verify_stage1_metadata_consistency,
)

from evaluate_backbone_metadata_and_generate_submission import (
    get_training_metadata_parameters,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "isic-dicm-17k"
DEFAULT_STAGE2_NOTES_DIR = PROJECT_ROOT / "outputs" / "stage2_corrected"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "matched_stage1_stage3_evaluation"

THRESHOLD = 0.5


MODEL_SPECS = [
    {
        "key": "stage1_resnet50",
        "stage": 1,
        "backbone": "resnet50",
        "model_label": "Stage 1 ResNet-50 I+M FT",
        "checkpoint": (
            PROJECT_ROOT
            / "outputs"
            / "backbone_benchmark"
            / "fine_tuning"
            / "image_metadata"
            / "resnet50"
            / "best_model.keras"
        ),
        "recorded_validation_auc": 0.9012002944946289,
        "vectorizer": None,
    },
    {
        "key": "stage1_efficientnet_b3",
        "stage": 1,
        "backbone": "efficientnet_b3",
        "model_label": "Stage 1 EfficientNet-B3 I+M FT",
        "checkpoint": (
            PROJECT_ROOT
            / "outputs"
            / "backbone_benchmark"
            / "fine_tuning"
            / "image_metadata"
            / "efficientnet_b3"
            / "best_model.keras"
        ),
        "recorded_validation_auc": 0.8748614192008972,
        "vectorizer": None,
    },
    {
        "key": "stage3_resnet50",
        "stage": 3,
        "backbone": "resnet50",
        "model_label": "Stage 3 ResNet-50 Trimodal FT",
        "checkpoint": (
            PROJECT_ROOT
            / "outputs"
            / "stage3_corrected"
            / "fine_tuning"
            / "resnet50"
            / "best_model.keras"
        ),
        "recorded_validation_auc": 0.9095121269461252,
        "vectorizer": (
            PROJECT_ROOT
            / "outputs"
            / "stage3_corrected"
            / "fine_tuning"
            / "resnet50"
            / "tfidf_vectorizer.joblib"
        ),
    },
    {
        "key": "stage3_efficientnet_b3",
        "stage": 3,
        "backbone": "efficientnet_b3",
        "model_label": "Stage 3 EfficientNet-B3 Trimodal FT",
        "checkpoint": (
            PROJECT_ROOT
            / "outputs"
            / "stage3_corrected"
            / "fine_tuning"
            / "efficientnet_b3"
            / "best_model.keras"
        ),
        "recorded_validation_auc": 0.8661261210709911,
        "vectorizer": (
            PROJECT_ROOT
            / "outputs"
            / "stage3_corrected"
            / "fine_tuning"
            / "efficientnet_b3"
            / "tfidf_vectorizer.joblib"
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inference-only ROC/confusion-matrix evaluation for matched "
            "Stage 1 and Stage 3 dissertation models."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=(
            "ISIC-DICM-17K directory containing images/, "
            "train-set-metadata.csv and valid-set-metadata.csv."
        ),
    )

    parser.add_argument(
        "--stage2-notes-dir",
        type=Path,
        default=DEFAULT_STAGE2_NOTES_DIR,
        help="Directory containing corrected Stage 2 note CSV files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for post-hoc validation evaluation artefacts.",
    )

    return parser.parse_args()


def require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def require_dir(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {description}: {path}")


def preflight_validation_images(
    val_df: pd.DataFrame,
    image_dir: Path,
) -> None:
    missing: list[str] = []

    for image_id in normalise_ids(val_df["image_id"]):
        path = image_dir / f"{image_id}.jpg"
        if not path.is_file():
            missing.append(str(path))

    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(
            f"{len(missing)} validation images are missing. "
            f"First missing paths:\n{preview}"
        )

    print(
        f"Validation image preflight: PASS "
        f"({len(val_df)}/{len(val_df)} present)"
    )


def collect_probabilities(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    labels: list[float] = []
    probabilities: list[float] = []

    total_batches = int(
        tf.data.experimental.cardinality(dataset).numpy()
    )

    for batch_index, (batch_inputs, batch_labels) in enumerate(
        dataset,
        start=1,
    ):
        batch_probabilities = model.predict(
            batch_inputs,
            verbose=0,
        ).reshape(-1)

        probabilities.extend(batch_probabilities.tolist())
        labels.extend(batch_labels.numpy().tolist())

        if batch_index % 20 == 0 or batch_index == total_batches:
            print(
                f"{label}: inference batch "
                f"{batch_index}/{total_batches}"
            )

    y_true = np.asarray(labels, dtype=np.int32)
    y_prob = np.asarray(probabilities, dtype=np.float64)

    if len(y_true) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"{label}: expected {EXPECTED_VAL_ROWS} validation labels, "
            f"got {len(y_true)}"
        )

    if len(y_prob) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"{label}: expected {EXPECTED_VAL_ROWS} probabilities, "
            f"got {len(y_prob)}"
        )

    if not np.isfinite(y_prob).all():
        raise RuntimeError(f"{label}: non-finite predictions detected")

    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise RuntimeError(
            f"{label}: prediction probabilities outside [0, 1]"
        )

    return y_true, y_prob


def calculate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float | int]:
    y_pred = (y_prob >= THRESHOLD).astype(np.int32)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    if cm.shape != (2, 2):
        raise RuntimeError(
            f"Unexpected confusion-matrix shape: {cm.shape}"
        )

    tn, fp, fn, tp = cm.ravel()

    specificity_denominator = tn + fp
    specificity = (
        float(tn / specificity_denominator)
        if specificity_denominator > 0
        else float("nan")
    )

    return {
        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),
        "threshold": float(THRESHOLD),
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "sensitivity_recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "specificity": specificity,
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_roc_figure(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_label: str,
    output_path: Path,
) -> tuple[np.ndarray, np.ndarray, float]:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_value = float(roc_auc_score(y_true, y_prob))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"ROC AUC = {auc_value:.4f}",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="No-skill reference",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_label}\nValidation ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return fpr, tpr, auc_value


def save_confusion_matrix_figure(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_label: str,
    output_path: Path,
) -> None:
    y_pred = (y_prob >= THRESHOLD).astype(np.int32)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    # Light blue = correct classifications (diagonal).
    # Light red = misclassifications (off-diagonal).
    colour_layout = np.array(
        [
            [0, 1],
            [1, 0],
        ],
        dtype=np.int32,
    )

    cmap = ListedColormap(
        [
            "#DCEEFF",  # light blue
            "#FFDCDC",  # light red
        ]
    )

    fig, ax = plt.subplots(figsize=(6.5, 6))

    ax.imshow(
        colour_layout,
        cmap=cmap,
        vmin=0,
        vmax=1,
    )

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                f"{cm[row, col]:d}",
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold",
                color="black",
            )

    ax.set_xticks(
        [0, 1],
        labels=["NON-MEL (0)", "MEL (1)"],
    )
    ax.set_yticks(
        [0, 1],
        labels=["NON-MEL (0)", "MEL (1)"],
    )

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_title(
        f"{model_label}\n"
        f"Validation Confusion Matrix (threshold = {THRESHOLD:.1f})"
    )

    ax.set_xticks(
        np.arange(-0.5, 2, 1),
        minor=True,
    )
    ax.set_yticks(
        np.arange(-0.5, 2, 1),
        minor=True,
    )
    ax.grid(
        which="minor",
        linewidth=1.5,
        color="white",
    )
    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    fig.text(
        0.5,
        0.015,
        "Light blue: correct classification   |   Light red: misclassification",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_matched_roc_comparison(
    curves: dict[str, dict[str, object]],
    stage1_key: str,
    stage3_key: str,
    architecture_name: str,
    output_path: Path,
) -> None:
    stage1 = curves[stage1_key]
    stage3 = curves[stage3_key]

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        stage1["fpr"],
        stage1["tpr"],
        linewidth=2,
        label=(
            f"Stage 1 I+M FT "
            f"(AUC={stage1['auc']:.4f})"
        ),
    )

    ax.plot(
        stage3["fpr"],
        stage3["tpr"],
        linewidth=2,
        label=(
            f"Stage 3 Trimodal FT "
            f"(AUC={stage3['auc']:.4f})"
        ),
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="No-skill reference",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        f"{architecture_name}: Stage 1 vs Stage 3\n"
        "Validation ROC Comparison"
    )
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    image_dir = data_dir / "images"
    notes_dir = args.stage2_notes_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    require_dir(
        data_dir,
        "ISIC-DICM-17K data directory",
    )
    require_dir(
        image_dir,
        "ISIC-DICM-17K image directory",
    )

    val_notes_path = (
        notes_dir
        / "stage2_corrected_val_notes.csv"
    )

    require_file(
        val_notes_path,
        "corrected Stage 2 validation notes",
    )

    for spec in MODEL_SPECS:
        require_file(
            spec["checkpoint"],
            f"{spec['model_label']} checkpoint",
        )

        if spec["vectorizer"] is not None:
            require_file(
                spec["vectorizer"],
                f"{spec['model_label']} TF-IDF vectorizer",
            )

    set_reproducibility(SEED)

    print("=" * 80)
    print("MATCHED STAGE 1 VS STAGE 3 VALIDATION EVALUATION")
    print("INFERENCE ONLY - NO TRAINING")
    print("=" * 80)

    split_audit_dir = output_dir / "stage1_split_audit"

    train_df, val_df, _, meta_dim = prepare_dataframe(
        data_dir,
        split_audit_dir,
        SEED,
    )

    if len(val_df) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VAL_ROWS} validation rows, "
            f"got {len(val_df)}"
        )

    if meta_dim != META_DIM:
        raise RuntimeError(
            f"Expected metadata dimension {META_DIM}, "
            f"got {meta_dim}"
        )

    assert_binary_labels(
        val_df,
        "Validation",
    )

    metadata_parameters = (
        get_training_metadata_parameters(
            data_dir
        )
    )

    verify_stage1_metadata_consistency(
        train_df,
        val_df,
        metadata_parameters,
    )

    preflight_validation_images(
        val_df,
        image_dir,
    )

    val_notes = load_corrected_notes(
        val_notes_path,
        EXPECTED_VAL_ROWS,
        "Validation",
    )

    stage3_val_df = attach_notes_to_stage1_split(
        val_df.copy(),
        val_notes,
        EXPECTED_VAL_ROWS,
        "Validation",
    )

    results: list[dict[str, object]] = []
    roc_curves: dict[str, dict[str, object]] = {}

    reference_labels: np.ndarray | None = None

    for spec in MODEL_SPECS:
        print("\n" + "=" * 80)
        print(spec["model_label"])
        print("=" * 80)

        model = tf.keras.models.load_model(
            str(spec["checkpoint"]),
            compile=False,
        )

        if spec["stage"] == 1:
            dataset = make_dataset(
                dataframe=val_df,
                image_dir=image_dir,
                img_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                meta_dim=meta_dim,
                seed=SEED,
                is_train=False,
                modality="image_metadata",
                backbone_name=spec["backbone"],
            )

        else:
            vectorizer = joblib.load(
                spec["vectorizer"]
            )

            val_text = vectorizer.transform(
                stage3_val_df["clinical_note"]
            ).toarray().astype(np.float32)

            if val_text.shape[0] != EXPECTED_VAL_ROWS:
                raise RuntimeError(
                    f"{spec['model_label']}: unexpected text row count "
                    f"{val_text.shape[0]}"
                )

            if val_text.shape[1] != 39:
                raise RuntimeError(
                    f"{spec['model_label']}: expected saved TF-IDF "
                    f"dimension 39, got {val_text.shape[1]}"
                )

            dataset = make_trimodal_dataset(
                dataframe=stage3_val_df,
                text_matrix=val_text,
                image_dir=image_dir,
                img_size=IMG_SIZE,
                batch_size=BATCH_SIZE,
                meta_dim=meta_dim,
                seed=SEED,
                is_train=False,
                backbone_name=spec["backbone"],
            )

        y_true, y_prob = collect_probabilities(
            model,
            dataset,
            spec["model_label"],
        )

        if reference_labels is None:
            reference_labels = y_true.copy()
        elif not np.array_equal(
            reference_labels,
            y_true,
        ):
            raise RuntimeError(
                f"{spec['model_label']}: validation labels/order "
                "differ from the other matched models"
            )

        metrics = calculate_metrics(
            y_true,
            y_prob,
        )

        auc_delta = (
            float(metrics["roc_auc"])
            - float(spec["recorded_validation_auc"])
        )

        result = {
            "key": spec["key"],
            "stage": int(spec["stage"]),
            "backbone": spec["backbone"],
            "model": spec["model_label"],
            "validation_rows": int(len(y_true)),
            "recorded_validation_auc": float(
                spec["recorded_validation_auc"]
            ),
            "posthoc_sklearn_roc_auc": float(
                metrics["roc_auc"]
            ),
            "auc_difference_posthoc_minus_recorded": float(
                auc_delta
            ),
            "threshold": float(metrics["threshold"]),
            "accuracy": float(metrics["accuracy"]),
            "sensitivity_recall": float(
                metrics["sensitivity_recall"]
            ),
            "specificity": float(
                metrics["specificity"]
            ),
            "precision": float(
                metrics["precision"]
            ),
            "f1_score": float(
                metrics["f1_score"]
            ),
            "tn": int(metrics["tn"]),
            "fp": int(metrics["fp"]),
            "fn": int(metrics["fn"]),
            "tp": int(metrics["tp"]),
            "checkpoint": str(
                spec["checkpoint"]
            ),
            "evaluation_scope": (
                "official ISIC-DICM-17K validation split"
            ),
            "training_performed": False,
        }

        model_dir = output_dir / spec["key"]
        model_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        prediction_df = pd.DataFrame(
            {
                "image_id": val_df[
                    "image_id"
                ].astype(str).to_numpy(),
                "label": y_true,
                "probability": y_prob,
                "prediction_at_0_5": (
                    y_prob >= THRESHOLD
                ).astype(np.int32),
            }
        )

        prediction_df.to_csv(
            model_dir
            / "validation_predictions.csv",
            index=False,
        )

        fpr, tpr, auc_value = save_roc_figure(
            y_true,
            y_prob,
            spec["model_label"],
            model_dir / "validation_roc_curve.png",
        )

        save_confusion_matrix_figure(
            y_true,
            y_prob,
            spec["model_label"],
            model_dir
            / "validation_confusion_matrix.png",
        )

        with open(
            model_dir / "validation_metrics.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                result,
                f,
                indent=2,
            )

        roc_curves[spec["key"]] = {
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc_value,
        }

        results.append(result)

        print(
            f"Recorded validation AUC: "
            f"{spec['recorded_validation_auc']:.10f}"
        )
        print(
            f"Post-hoc sklearn ROC AUC: "
            f"{metrics['roc_auc']:.10f}"
        )
        print(
            f"AUC difference: "
            f"{auc_delta:+.10f}"
        )
        print(
            f"Threshold: {THRESHOLD:.1f}"
        )
        print(
            f"Confusion matrix: "
            f"TN={metrics['tn']} "
            f"FP={metrics['fp']} "
            f"FN={metrics['fn']} "
            f"TP={metrics['tp']}"
        )
        print(
            f"Accuracy={metrics['accuracy']:.6f} | "
            f"Sensitivity={metrics['sensitivity_recall']:.6f} | "
            f"Specificity={metrics['specificity']:.6f} | "
            f"Precision={metrics['precision']:.6f} | "
            f"F1={metrics['f1_score']:.6f}"
        )

        tf.keras.backend.clear_session()

    save_matched_roc_comparison(
        roc_curves,
        "stage1_resnet50",
        "stage3_resnet50",
        "ResNet-50",
        output_dir
        / "resnet50_stage1_vs_stage3_validation_roc.png",
    )

    save_matched_roc_comparison(
        roc_curves,
        "stage1_efficientnet_b3",
        "stage3_efficientnet_b3",
        "EfficientNet-B3",
        output_dir
        / "efficientnet_b3_stage1_vs_stage3_validation_roc.png",
    )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        output_dir / "matched_validation_metrics.csv",
        index=False,
    )

    with open(
        output_dir / "matched_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("MATCHED EVALUATION COMPLETE")
    print("=" * 80)
    print("No model.fit() call was made.")
    print(f"Threshold for confusion matrices: {THRESHOLD}")
    print(f"Results directory: {output_dir}")
    print("\nSummary:")
    print(
        results_df[
            [
                "stage",
                "backbone",
                "recorded_validation_auc",
                "posthoc_sklearn_roc_auc",
                "accuracy",
                "sensitivity_recall",
                "specificity",
                "precision",
                "f1_score",
                "tn",
                "fp",
                "fn",
                "tp",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
