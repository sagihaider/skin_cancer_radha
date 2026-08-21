from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from run_metaformer_experiment import (
    SkinLesionDataset,
    build_metaformer_model,
    build_transforms,
    prepare_dataframe,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Train AUC for a saved MetaFormer checkpoint."
    )

    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)

    parser.add_argument(
        "--backbone",
        choices=["metaformer_0", "metaformer_1", "metaformer_2"],
        required=True,
    )

    parser.add_argument(
        "--modality",
        choices=["image", "image_metadata"],
        default="image",
    )

    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_df, _, meta_dim = prepare_dataframe(args.data_dir)

    # Deterministic preprocessing for evaluation.
    _, evaluation_transform = build_transforms(args.img_size)

    train_dataset = SkinLesionDataset(
        dataframe=train_df,
        image_dir=args.image_dir,
        transform=evaluation_transform,
        modality=args.modality,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_metaformer_model(
        backbone=args.backbone,
        modality=args.modality,
        meta_dim=meta_dim,
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():
        for batch_index, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            if args.modality == "image":
                outputs = model(images)
            else:
                metadata = batch["metadata"].to(
                    device,
                    non_blocking=True,
                )
                outputs = model(images, metadata)

            outputs = outputs.squeeze(1)
            probabilities = torch.sigmoid(outputs)

            all_labels.extend(
                batch["label"].cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            if batch_index % 100 == 0:
                print(
                    f"Processed batch "
                    f"{batch_index}/{len(train_loader)}"
                )

    train_auc = roc_auc_score(
        all_labels,
        all_probabilities,
    )

    print("\n" + "=" * 70)
    print("Training-set evaluation complete")
    print("=" * 70)
    print(f"Checkpoint epoch : {checkpoint.get('epoch')}")
    print(
        "Validation AUC   : "
        f"{checkpoint.get('validation_auc'):.6f}"
    )
    print(f"Train AUC        : {train_auc:.6f}")


if __name__ == "__main__":
    main()