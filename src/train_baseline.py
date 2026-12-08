"""
Leave-one-source-out cross-dataset generalization experiment.

Trains a ResNet18 glaucoma classifier on a MIX of several source datasets, then
evaluates that same model, with no fine-tuning, on one held-out source it never saw
during training. The gap between how well it does on its training sources' own
held-out test data, versus the never-seen holdout source, is the generalization gap
this project measures -- the multi-source analogue of the original single-dataset
baseline (see git history / results/baseline_ORIGA.json for that version).

Method notes:

  * --image-variant selects which unified label file to train from:
      disc  -> data/unified_labels.csv       (disc-cropped, data/archive/)
      full  -> data/unified_labels_full.csv  (full fundus,  data/archive_2/)
    Full fundus photographs have the optic disc occupying only 2-4% of the frame
    (measured per-dataset from each one's own disc mask), which is what caused the
    very first G1020 attempt to fail. Training on "full" revisits that risk on
    datasets with known-good labels -- it may or may not work, and that is an open
    question this flag lets you test rather than something assumed either way.

  * For EACH training source independently: 20% is held out as that source's own
    in-domain test set (stratified by label), and the remaining 80% is split 75/25
    into train/val (also stratified by label). Pooling those 75% train slices across
    all training sources, and the 25% val slices likewise, gives a combined 60/20/20
    split overall, while guaranteeing every source contributes its own fixed share
    to train/val regardless of how small it is.

  * The held-out source (--holdout-source) is never touched until final evaluation:
    100% of it is scored by the finished model, zero-shot.

  * AUC is the primary metric because it needs no decision threshold: it measures how
    well the model ranks glaucomatous eyes above normal ones. Accuracy is reported for
    completeness but is misleading on its own, since these datasets range from 26% to
    90% normal and a model that always predicts "normal" scores artificially high.
    Balanced accuracy -- the mean of sensitivity and specificity -- is the
    threshold-dependent metric to read instead.

  * Each configuration is run over several seeds. With only a few hundred validation
    images a single run's AUC is noisy, so results are reported as mean +/- std.

Usage:
    python src/train_baseline.py --image-variant full \\
        --train-sources ORIGA REFUGE-train PAPILA --holdout-source DRISHTI-GS --seeds 3

    python src/train_baseline.py --image-variant disc \\
        --train-sources ORIGA --holdout-source REFUGE --seeds 3

Run from the project root so data/ and checkpoints/ resolve correctly.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torch.amp import autocast, GradScaler

from datasets import FundusDataset, load_unified_labels

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMG_SIZE = 224
DECISION_THRESHOLD = 0.5  # affects only the threshold-dependent metrics, never AUC

METRIC_KEYS = ["auc", "balanced_accuracy", "accuracy", "sensitivity", "specificity"]


def set_seed(seed: int) -> None:
    """Fix every random number generator the script uses.

    Randomness enters through the train/val/test split, the initial weights of the new
    classifier layer, the order batches are drawn in, and the random flips and shifts.
    Seeding all of it makes a run repeatable, so a difference between two configurations
    can be attributed to the configuration rather than to chance.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    """Give each DataLoader worker process its own deterministic seed."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_transforms():
    """Transforms for square, disc-centred crops.

    Both paths resize the whole crop to a fixed square rather than cropping into it, so
    the disc margin is never cut off and training and evaluation see the same framing.

    Horizontal flips are safe: mirroring a fundus image turns a left eye into a right
    eye, which the model will meet anyway. Vertical flips are deliberately omitted,
    because they swap the superior and inferior neuroretinal rim and the asymmetry
    between those is itself a glaucoma sign.
    """
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        # Absorbs the fact that crop boxes are not identically centred or scaled.
        transforms.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, eval_transform


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(dropout: float = 0.0):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    num_features = model.fc.in_features
    if dropout > 0:
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(num_features, 2))
    else:
        model.fc = nn.Linear(num_features, 2)
    return model


def make_loader(df, transform, args, shuffle: bool, seed: int, num_workers=None):
    generator = torch.Generator()
    generator.manual_seed(seed)
    workers = args.num_workers if num_workers is None else num_workers
    return DataLoader(
        FundusDataset(df, transform=transform),
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=(workers > 0),
        pin_memory=True,
    )


@torch.no_grad()
def predict(model, dataloader, device):
    """Run the model over a loader and return (labels, P(glaucoma)) as numpy arrays."""
    model.eval()
    all_labels, all_probs_pos = [], []
    for images, labels in dataloader:
        logits = model(images.to(device, non_blocking=True))
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs_pos.extend(probs.cpu().numpy().tolist())
        all_labels.extend(labels.numpy().tolist())
    return np.array(all_labels), np.array(all_probs_pos)


def compute_metrics(labels: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= DECISION_THRESHOLD).astype(int)

    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = float("nan")  # only one class present in this split

    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # recall, glaucoma
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")  # recall, normal

    return {
        "n": int(len(labels)),
        "n_glaucoma": int(labels.sum()),
        "auc": round(float(auc), 4),
        "accuracy": round(float((preds == labels).mean()), 4),
        "balanced_accuracy": round(float((sensitivity + specificity) / 2), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
    }


def build_splits(unified, train_sources: list, seed: int) -> tuple:
    """Per-source 80/20 test hold-out, then per-source 75/25 train/val, pooled.

    Each training source is split independently so that a small source (e.g.
    DRISHTI-GS, 101 images) contributes its own fixed 60/20/20 share regardless of
    how much bigger the other sources are, rather than a single global split being
    dominated by whichever source has the most images.

    Returns (pooled_train_df, pooled_val_df, {source: test_df}).
    """
    train_parts, val_parts, test_dfs = [], [], {}

    for source in train_sources:
        source_df = unified[unified["dataset"] == source]
        if len(source_df) == 0:
            raise ValueError(f"No rows found for training source '{source}' in this label file")

        train80, test20 = train_test_split(
            source_df, test_size=0.2, stratify=source_df["label"], random_state=seed
        )
        test_dfs[source] = test20

        train_part, val_part = train_test_split(
            train80, test_size=0.25, stratify=train80["label"], random_state=seed
        )
        train_parts.append(train_part)
        val_parts.append(val_part)

        print(
            f"  {source:14s}: {len(train_part):4d} train / {len(val_part):4d} val / {len(test20):4d} test "
            f"(glaucoma: {int(train_part['label'].sum())}/{int(val_part['label'].sum())}/{int(test20['label'].sum())})"
        )

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    return train_df, val_df, test_dfs


def run_once(args, unified, seed: int) -> dict:
    print(f"\n{'=' * 70}\nSEED {seed}\n{'=' * 70}")
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    train_transform, eval_transform = build_transforms()

    print(f"Pooling {len(args.train_sources)} training source(s):")
    train_df, val_df, test_dfs = build_splits(unified, args.train_sources, seed)
    print(
        f"  POOLED TOTAL: {len(train_df)} train / {len(val_df)} val "
        f"(glaucoma: {int(train_df['label'].sum())}/{int(val_df['label'].sum())})"
    )

    train_loader = make_loader(train_df, train_transform, args, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, eval_transform, args, shuffle=False, seed=seed, num_workers=0)

    # Counteract the normal:glaucoma imbalance in the pooled training set, so the loss
    # is not minimised simply by predicting the majority class. This weights by LABEL
    # only, not by source -- a larger source (e.g. ORIGA, 650 images) still dominates
    # gradient updates over a smaller one (e.g. DRISHTI-GS, 101 images) regardless of
    # their class balances. Per-source balanced sampling would fix this but is not
    # implemented here; worth noting as a limitation when interpreting results.
    class_counts = train_df["label"].value_counts().sort_index()
    class_weights = torch.tensor(
        [1.0 / class_counts.get(0, 1), 1.0 / class_counts.get(1, 1)], dtype=torch.float32
    )
    class_weights = class_weights / class_weights.sum() * 2
    print(f"Class weights (normal, glaucoma): {[round(w, 3) for w in class_weights.tolist()]}")

    model = build_model(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    scaler = GradScaler("cuda")
    # AdamW rather than Adam(weight_decay=...): Adam folds the L2 term into the gradient,
    # where it is divided by the same adaptive per-parameter scaling as the loss gradient,
    # so it decays large-gradient weights far less than the configured value implies.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    sources_tag = "+".join(args.train_sources)
    best_path = CHECKPOINT_DIR / f"resnet18_{sources_tag}_seed{seed}.pt"

    best_auc = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        epoch_labels, epoch_probs = [], []

        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * images.size(0)

            # Training predictions, taken from the passes we already did. Comparing train
            # AUC against val AUC each epoch shows whether the model is underfitting
            # (both low) or overfitting (train climbing while val stays flat).
            epoch_probs.extend(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy().tolist())
            epoch_labels.extend(labels.detach().cpu().numpy().tolist())

        scheduler.step()
        train_loss = running_loss / len(train_df)
        train_auc = roc_auc_score(np.array(epoch_labels), np.array(epoch_probs))
        val_auc = compute_metrics(*predict(model, val_loader, device))["auc"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_auc": round(float(train_auc), 4),
            "val_auc": val_auc,
        })
        print(
            f"Epoch {epoch + 1}/{args.epochs} - train_loss={train_loss:.4f} "
            f"- train_auc={train_auc:.4f} - val_auc={val_auc:.4f}"
        )

        if val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch + 1
            epochs_without_improvement = 0
            torch.save(model.state_dict(), best_path)
            print(f"  -> new best (val AUC={best_auc:.4f}), saved")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"  -> early stopping: no val AUC improvement for {args.patience} epochs")
                break

    model.load_state_dict(torch.load(best_path, map_location=device))
    print(f"\nLoaded best checkpoint from epoch {best_epoch} (val AUC={best_auc:.4f})")

    results = {
        "seed": seed,
        "best_epoch": best_epoch,
        "history": history,
        "val": compute_metrics(*predict(model, val_loader, device)),
        "in_domain_test": {},
    }

    # Each training source's own held-out 20% -- these images were never used for
    # training or epoch selection, but came from a source the model DID train on.
    for source, test_df in test_dfs.items():
        test_loader = make_loader(test_df, eval_transform, args, shuffle=False, seed=seed, num_workers=0)
        results["in_domain_test"][source] = compute_metrics(*predict(model, test_loader, device))

    # The held-out source: 100% of it, completely untouched until this line. This is
    # the zero-shot generalization test -- the model has never seen this source's
    # images, label distribution, or acquisition characteristics in any form.
    holdout_df = unified[unified["dataset"] == args.holdout_source]
    if len(holdout_df) == 0:
        raise ValueError(f"No rows found for holdout source '{args.holdout_source}' in this label file")
    holdout_loader = make_loader(holdout_df, eval_transform, args, shuffle=False, seed=seed, num_workers=0)
    results["holdout"] = compute_metrics(*predict(model, holdout_loader, device))
    results["holdout_source"] = args.holdout_source

    # Headline quantity: mean in-domain AUC (across training sources' own test sets)
    # minus the holdout AUC. This is the multi-source analogue of the single-dataset
    # auc_drop metric -- there is no longer one "home" dataset, since the model trained
    # on several, so the in-domain side is averaged across all of them.
    mean_in_domain_auc = float(np.mean([m["auc"] for m in results["in_domain_test"].values()]))
    results["mean_in_domain_auc"] = round(mean_in_domain_auc, 4)
    results["generalization_gap"] = round(mean_in_domain_auc - results["holdout"]["auc"], 4)

    return results


def aggregate(per_seed: list, keys: list) -> dict:
    """Mean +/- std of each metric across seeds."""
    out = {}
    for key in keys:
        values = np.array([s[key] for s in per_seed], dtype=float)
        out[key] = {
            "mean": round(float(np.nanmean(values)), 4),
            "std": round(float(np.nanstd(values)), 4),
        }
    return out


def summarise(per_seed: list) -> dict:
    train_sources = list(per_seed[0]["in_domain_test"].keys())
    return {
        "in_domain_test": {
            s: aggregate([seed_result["in_domain_test"][s] for seed_result in per_seed], METRIC_KEYS)
            for s in train_sources
        },
        "holdout": aggregate([s["holdout"] for s in per_seed], METRIC_KEYS),
        "mean_in_domain_auc": aggregate(per_seed, ["mean_in_domain_auc"])["mean_in_domain_auc"],
        "generalization_gap": aggregate(per_seed, ["generalization_gap"])["generalization_gap"],
    }


def print_summary(args, per_seed: list, summary: dict) -> None:
    print(f"\n{'=' * 70}")
    print(f"SUMMARY: trained on {'+'.join(args.train_sources)}, holdout={args.holdout_source}, "
          f"{len(per_seed)} seed(s), mean +/- std")
    print("=" * 70)

    def fmt(block):
        return (
            f"AUC {block['auc']['mean']:.3f}+/-{block['auc']['std']:.3f}  "
            f"bal_acc {block['balanced_accuracy']['mean']:.3f}  "
            f"sens {block['sensitivity']['mean']:.3f}  "
            f"spec {block['specificity']['mean']:.3f}"
        )

    print("  In-domain test, per training source (seen during training, held out from it):")
    for source, block in summary["in_domain_test"].items():
        print(f"    {source:14s}: {fmt(block)}")

    print(f"\n  Mean in-domain AUC: {summary['mean_in_domain_auc']['mean']:.3f} "
          f"+/- {summary['mean_in_domain_auc']['std']:.3f}")

    print(f"\n  Holdout ({args.holdout_source}, never seen during training):")
    print(f"    {fmt(summary['holdout'])}")

    gap = summary["generalization_gap"]
    print(f"\n  GENERALIZATION GAP (mean in-domain AUC - holdout AUC): "
          f"{gap['mean']:+.3f} +/- {gap['std']:.3f}")


def main(args):
    label_file = "unified_labels.csv" if args.image_variant == "disc" else "unified_labels_full.csv"
    unified = load_unified_labels(PROJECT_ROOT / "data" / label_file)
    print(f"Loaded {len(unified)} rows from data/{label_file} (--image-variant {args.image_variant})")

    if args.holdout_source in args.train_sources:
        raise ValueError("--holdout-source must not also appear in --train-sources")

    seeds = [args.seed + i for i in range(args.seeds)]

    per_seed = [run_once(args, unified, seed) for seed in seeds]
    summary = summarise(per_seed)
    print_summary(args, per_seed, summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    sources_tag = "+".join(args.train_sources)
    results_path = RESULTS_DIR / f"multisource_{sources_tag}_holdout-{args.holdout_source}.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "train_sources": args.train_sources,
                "holdout_source": args.holdout_source,
                "config": vars(args),
                "seeds": seeds,
                "summary": summary,
                "per_seed": per_seed,
            },
            f,
            indent=2,
        )
    print(f"\nSaved results to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-variant", choices=["disc", "full"], default="full",
                        help="disc = data/unified_labels.csv (archive/); full = data/unified_labels_full.csv (archive_2/)")
    parser.add_argument("--train-sources", nargs="+", required=True,
                         help="e.g. --train-sources ORIGA REFUGE-train PAPILA")
    parser.add_argument("--holdout-source", required=True,
                         help="e.g. --holdout-source DRISHTI-GS; never touched until final eval")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    parser.add_argument("--dropout", type=float, default=0.0, help="dropout before the final layer")
    parser.add_argument("--patience", type=int, default=7, help="early-stopping patience, in epochs")
    parser.add_argument("--seed", type=int, default=42, help="first seed; later seeds count up")
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds to average over")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    main(args)
