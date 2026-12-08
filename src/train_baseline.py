"""
Baseline for the cross-dataset generalization experiment.

Trains a ResNet18 glaucoma classifier on one dataset, then evaluates that same model,
with no fine-tuning, on the other datasets. The difference in AUC is the domain-shift
gap this project sets out to measure.

Method notes:

  * Inputs are the disc-cropped fundus images indexed by src/data_prep/unify_labels.py.
    The optic disc occupies only a few percent of a full fundus photograph, so training
    on uncropped images leaves almost no usable signal after resizing to 224x224.

  * The training dataset is split 60/20/20. The best epoch is selected on val; test is
    evaluated once, at the end. Selecting and reporting on the same split would inflate
    the in-domain score and so exaggerate the measured gap.

  * AUC is the primary metric because it needs no decision threshold: it measures how
    well the model ranks glaucomatous eyes above normal ones. Accuracy is reported for
    completeness but is misleading on its own, since these datasets are 74-90% normal
    and a model that always predicts "normal" scores that high. Balanced accuracy -- the
    mean of sensitivity and specificity -- is the threshold-dependent metric to read.

  * Each configuration is run over several seeds. With only a few hundred validation
    images a single run's AUC is noisy, so results are reported as mean +/- std.

Usage:
    python src/train_baseline.py --train-dataset ORIGA
    python src/train_baseline.py --train-dataset REFUGE --seeds 3

Run from the project root so data/ and checkpoints/ resolve correctly.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import models, transforms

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


def make_loader(df, transform, args, shuffle: bool, seed: int):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        FundusDataset(df, transform=transform),
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )


@torch.no_grad()
def predict(model, dataloader, device):
    """Run the model over a loader and return (labels, P(glaucoma)) as numpy arrays."""
    model.eval()
    all_labels, all_probs_pos = [], []
    for images, labels in dataloader:
        logits = model(images.to(device))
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


def run_once(args, unified, seed: int) -> dict:
    print(f"\n{'=' * 70}\nSEED {seed}\n{'=' * 70}")
    set_seed(seed)
    device = get_device()
    print(f"Using device: {device}")

    train_transform, eval_transform = build_transforms()

    source_df = unified[unified["dataset"] == args.train_dataset].copy()

    # Stratified 60/20/20. val drives epoch selection; test is read only at the end.
    train_df, holdout_df = train_test_split(
        source_df, test_size=0.4, stratify=source_df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        holdout_df, test_size=0.5, stratify=holdout_df["label"], random_state=seed
    )
    print(
        f"{args.train_dataset}: {len(train_df)} train / {len(val_df)} val / {len(test_df)} test "
        f"(glaucoma: {int(train_df['label'].sum())}/{int(val_df['label'].sum())}/{int(test_df['label'].sum())})"
    )

    train_loader = make_loader(train_df, train_transform, args, shuffle=True, seed=seed)
    val_loader = make_loader(val_df, eval_transform, args, shuffle=False, seed=seed)
    test_loader = make_loader(test_df, eval_transform, args, shuffle=False, seed=seed)

    # Counteract the normal:glaucoma imbalance so the loss is not minimised simply by
    # predicting the majority class.
    class_counts = train_df["label"].value_counts().sort_index()
    class_weights = torch.tensor(
        [1.0 / class_counts.get(0, 1), 1.0 / class_counts.get(1, 1)], dtype=torch.float32
    )
    class_weights = class_weights / class_weights.sum() * 2
    print(f"Class weights (normal, glaucoma): {[round(w, 3) for w in class_weights.tolist()]}")

    model = build_model(dropout=args.dropout).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    # AdamW rather than Adam(weight_decay=...): Adam folds the L2 term into the gradient,
    # where it is divided by the same adaptive per-parameter scaling as the loss gradient,
    # so it decays large-gradient weights far less than the configured value implies.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    CHECKPOINT_DIR.mkdir(exist_ok=True)
    best_path = CHECKPOINT_DIR / f"resnet18_{args.train_dataset}_seed{seed}.pt"

    best_auc = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    history = []

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        epoch_labels, epoch_probs = [], []

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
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
        "in_domain_test": compute_metrics(*predict(model, test_loader, device)),
        "cross_dataset": {},
    }

    for other in [d for d in unified["dataset"].unique() if d != args.train_dataset]:
        other_loader = make_loader(
            unified[unified["dataset"] == other], eval_transform, args, shuffle=False, seed=seed
        )
        results["cross_dataset"][other] = compute_metrics(*predict(model, other_loader, device))

    # The headline quantity: AUC lost by moving to a dataset the model never trained on.
    in_domain_auc = results["in_domain_test"]["auc"]
    results["auc_drop"] = {
        other: round(in_domain_auc - metrics["auc"], 4)
        for other, metrics in results["cross_dataset"].items()
    }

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
    datasets = list(per_seed[0]["cross_dataset"].keys())
    return {
        "in_domain_test": aggregate([s["in_domain_test"] for s in per_seed], METRIC_KEYS),
        "cross_dataset": {
            d: aggregate([s["cross_dataset"][d] for s in per_seed], METRIC_KEYS) for d in datasets
        },
        "auc_drop": aggregate([s["auc_drop"] for s in per_seed], datasets),
    }


def print_summary(args, per_seed: list, summary: dict) -> None:
    print(f"\n{'=' * 70}")
    print(f"SUMMARY: trained on {args.train_dataset}, {len(per_seed)} seed(s), mean +/- std")
    print("=" * 70)

    def fmt(block):
        return (
            f"AUC {block['auc']['mean']:.3f}+/-{block['auc']['std']:.3f}  "
            f"bal_acc {block['balanced_accuracy']['mean']:.3f}  "
            f"sens {block['sensitivity']['mean']:.3f}  "
            f"spec {block['specificity']['mean']:.3f}"
        )

    print(f"  In-domain test ({args.train_dataset:6s}) : {fmt(summary['in_domain_test'])}")
    for other, block in summary["cross_dataset"].items():
        print(f"  Cross-dataset  ({other:6s}) : {fmt(block)}")

    print("\n  AUC drop (in-domain test -> other dataset):")
    for other, block in summary["auc_drop"].items():
        print(f"    {args.train_dataset} -> {other:6s}: {block['mean']:+.3f} +/- {block['std']:.3f}")


def main(args):
    unified = load_unified_labels()
    seeds = [args.seed + i for i in range(args.seeds)]

    per_seed = [run_once(args, unified, seed) for seed in seeds]
    summary = summarise(per_seed)
    print_summary(args, per_seed, summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    results_path = RESULTS_DIR / f"baseline_{args.train_dataset}.json"
    with open(results_path, "w") as f:
        json.dump(
            {
                "train_dataset": args.train_dataset,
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
    parser.add_argument("--train-dataset", default="ORIGA", choices=["G1020", "ORIGA", "REFUGE"])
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
