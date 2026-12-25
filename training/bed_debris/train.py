"""Train a first obstruction-alarm baseline on reviewed camera frames."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from training.bed_debris.dataset import AlarmFrames, IMAGE_HEIGHT, IMAGE_WIDTH
from training.bed_debris.metrics import confusion, require_plate_controls
from training.bed_debris.model import create_model
from training.bed_debris.sampling import (blended_plate_weights, focused_frame_weights,
                                          targeted_run_weights)


SEED = 17
WEIGHT_DECAY = 0.01


def train_epoch(model, loader, optimizer, loss_fn, scaler, device) -> float:
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = loss_fn(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, loss_fn, device) -> tuple[float, dict]:
    model.eval()
    total_loss = 0.0
    scores, labels_all = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images).flatten()
        total_loss += loss_fn(logits, labels.to(device)).item() * len(images)
        scores.extend(torch.sigmoid(logits).cpu().tolist())
        labels_all.extend(int(label) for label in labels.tolist())
    return total_loss / len(loader.dataset), confusion(scores, labels_all)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init-checkpoint", type=Path,
                                help="Initialize model weights from a previous checkpoint")
    initialization.add_argument("--random-init", action="store_true",
                                help="Start from random weights (the default without a checkpoint)")
    parser.add_argument("--augmentation-profile", choices=("baseline", "wide", "none"),
                        default="baseline")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-width", type=int, default=IMAGE_WIDTH)
    parser.add_argument("--image-height", type=int, default=IMAGE_HEIGHT)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--positive-weight", type=float,
                        help="Positive loss weight; defaults to clear/obstructed frame ratio")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--pooling", choices=("average", "maximum"), default="average")
    parser.add_argument("--architecture", choices=("mobilenet_v3_small", "mobilenet_v3_large",
                                                    "shufflenet_v2_x1_0",
                                                    "mobilenet_v3_small_guarded",
                                                    "mobilenet_v3_small_guarded_plate",
                                                    "mobilenet_v3_small_guarded_spatial",
                                                    "mobilenet_v3_small_guarded_spatial_masked",
                                                    "mobilenet_v3_small_spatial_masked",
                                                    "mobilenet_v3_small_spatial_bed_roi"),
                        default="mobilenet_v3_small")
    parser.add_argument("--run-balanced", action="store_true",
                        help="Sample capture runs equally within each class")
    parser.add_argument("--plate-balanced", action="store_true",
                        help="Sample classes, physical plates, and runs equally")
    parser.add_argument("--plate-balance-strength", type=float,
                        help="Blend ordinary frame sampling (0) with full plate balance (1)")
    parser.add_argument("--early-positive-boost", type=float,
                        help="Increase sampling of the first visible positive frames")
    parser.add_argument("--early-positive-frames", type=int, default=4)
    parser.add_argument("--reflective-clear-boost", type=float, default=1.0)
    parser.add_argument("--reflective-plate", action="append", default=[])
    parser.add_argument("--targeted-plate", action="append", default=[],
                        help="Plate ID to emphasize with run-balanced targeted sampling")
    parser.add_argument("--targeted-run", action="append", default=[],
                        help="Specific plate-ID/run-name to emphasize without targeting its whole plate")
    parser.add_argument("--targeted-run-boost", type=float, default=3.0)
    parser.add_argument("--targeted-early-boost", type=float, default=4.0)
    parser.add_argument("--targeted-early-frames", type=int, default=3)
    parser.add_argument("--save-all-epochs", action="store_true",
                        help="Also save each epoch checkpoint for timing evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(row.get("review_status") == "pending" for row in
           (json.loads(line) for line in args.labels.read_text().splitlines())):
        raise ValueError("Augmented frames are pending visual review; training is blocked")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but unavailable")
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    require_plate_controls([json.loads(line) for line in args.labels.read_text().splitlines()])
    image_size = (args.image_width, args.image_height)
    train = AlarmFrames(args.labels, args.image_root, "train", training=True,
                        image_size=image_size, augmentation_profile=args.augmentation_profile)
    validation = AlarmFrames(args.labels, args.image_root, "validation", training=False,
                             image_size=image_size)
    sampler = None
    if sum((args.run_balanced, args.plate_balanced,
            args.plate_balance_strength is not None,
            args.early_positive_boost is not None,
            bool(args.targeted_plate or args.targeted_run))) > 1:
        raise ValueError("Choose one sampling mode")
    if args.run_balanced:
        run_counts = Counter((row["run"], int(row["label"])) for row in train.rows)
        class_runs = Counter(label for _, label in run_counts)
        weights = [1 / (class_runs[int(row["label"])] *
                        run_counts[(row["run"], int(row["label"]))])
                   for row in train.rows]
        sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    elif args.plate_balanced:
        run_counts = Counter((int(row["label"]), row["physical_plate_id"], row["run"])
                             for row in train.rows)
        plate_counts = Counter((label, plate) for label, plate, _ in run_counts)
        class_plates = Counter(label for label, _ in plate_counts)
        weights = [1 / (class_plates[int(row["label"])] *
                        plate_counts[(int(row["label"]), row["physical_plate_id"])] *
                        run_counts[(int(row["label"]), row["physical_plate_id"], row["run"])])
                   for row in train.rows]
        sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    elif args.plate_balance_strength is not None:
        weights = blended_plate_weights(train.rows, args.plate_balance_strength)
        sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    elif args.early_positive_boost is not None:
        weights = focused_frame_weights(
            train.rows, early_frames=args.early_positive_frames,
            early_boost=args.early_positive_boost,
            reflective_clear_boost=args.reflective_clear_boost,
            reflective_plates=set(args.reflective_plate))
        sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    elif args.targeted_plate or args.targeted_run:
        weights = targeted_run_weights(
            train.rows, target_plates=set(args.targeted_plate),
            target_runs=set(args.targeted_run),
            run_boost=args.targeted_run_boost,
            early_boost=args.targeted_early_boost,
            early_frames=args.targeted_early_frames)
        sampler = WeightedRandomSampler(weights, num_samples=len(train), replacement=True)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=sampler is None,
                              sampler=sampler, num_workers=0)
    val_loader = DataLoader(validation, batch_size=args.batch_size, num_workers=0)
    checkpoint = None
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        if (checkpoint.get("pooling", "average") != args.pooling or
                checkpoint.get("architecture", "mobilenet_v3_small") != args.architecture or
                tuple(checkpoint.get("image_size", image_size)) != image_size):
            raise ValueError("Initial checkpoint architecture, pooling, or image size differs")
    model = create_model(pretrained=False,
                         pooling=args.pooling,
                         architecture=args.architecture).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=WEIGHT_DECAY)
    positive = sum(int(row["label"]) for row in train.rows)
    clear = len(train.rows) - positive
    if not positive or not clear:
        raise ValueError("Training needs clear and obstructed frames")
    if args.positive_weight is not None:
        positive_weight = args.positive_weight
    elif args.plate_balance_strength is not None:
        positive_weight = (sum(weight for weight, row in zip(weights, train.rows)
                               if not int(row["label"])) /
                           sum(weight for weight, row in zip(weights, train.rows)
                               if int(row["label"])))
    else:
        positive_weight = (1.0 if args.run_balanced or args.plate_balanced or
                           args.targeted_plate or args.targeted_run else clear / positive)
    if positive_weight <= 0:
        raise ValueError("Positive weight must be greater than zero")
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([positive_weight], device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    best = (-1.0, -1.0)
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, scaler, device)
        val_loss, metrics = validate(model, val_loader, loss_fn, device)
        record = {"epoch": epoch, "train_loss": train_loss,
                  "validation_loss": val_loss, "positive_weight": positive_weight,
                  "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                  "weight_decay": WEIGHT_DECAY, "seed": SEED,
                  "run_balanced": args.run_balanced,
                  "plate_balanced": args.plate_balanced,
                  "plate_balance_strength": args.plate_balance_strength,
                  "early_positive_boost": args.early_positive_boost,
                  "early_positive_frames": args.early_positive_frames,
                  "reflective_clear_boost": args.reflective_clear_boost,
                  "reflective_plates": args.reflective_plate,
                  "targeted_plates": args.targeted_plate,
                  "targeted_runs": args.targeted_run,
                  "targeted_run_boost": args.targeted_run_boost,
                  "targeted_early_boost": args.targeted_early_boost,
                  "targeted_early_frames": args.targeted_early_frames,
                  "augmentation_profile": args.augmentation_profile,
                  **metrics}
        history.append(record)
        print(json.dumps(record), flush=True)
        payload = {"state_dict": model.state_dict(),
                        "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate,
                        "weight_decay": WEIGHT_DECAY,
                        "seed": SEED,
                        "pooling": args.pooling,
                        "architecture": args.architecture,
                        "run_balanced": args.run_balanced,
                        "plate_balanced": args.plate_balanced,
                        "plate_balance_strength": args.plate_balance_strength,
                        "early_positive_boost": args.early_positive_boost,
                        "early_positive_frames": args.early_positive_frames,
                        "reflective_clear_boost": args.reflective_clear_boost,
                        "reflective_plates": args.reflective_plate,
                        "targeted_plates": args.targeted_plate,
                        "targeted_runs": args.targeted_run,
                        "targeted_run_boost": args.targeted_run_boost,
                        "targeted_early_boost": args.targeted_early_boost,
                        "targeted_early_frames": args.targeted_early_frames,
                        "augmentation_profile": args.augmentation_profile,
                        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
                        "initialization": "checkpoint" if checkpoint is not None else "random",
                        "image_size": list(image_size),
                        "positive_weight": positive_weight,
                        "epoch": epoch, "validation": metrics}
        if args.save_all_epochs:
            torch.save(payload, args.output / f"epoch-{epoch:02}.pt")
        rank = (metrics["balanced_accuracy"], metrics["recall"])
        if rank > best:
            best = rank
            torch.save(payload, args.output / "best.pt")
    (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


if __name__ == "__main__":
    main()
