"""
Cup-to-disc ratio (CDR) audit.

Checks whether a dataset's labels agree with its own optic-disc/optic-cup segmentation
masks, with no model and no training involved. For each image: measure the vertical
cup-to-disc ratio from the masks, then test whether that measurement separates the
dataset's own "glaucoma" images from its own "normal" images.

Why this matters: this project's first G1020 training run sat at chance (val AUC ~0.52)
no matter what was tried. Running this audit on G1020 showed its own masks don't
separate its own labels either (AUC ~0.52, Cohen's d ~0.1) -- i.e. the dataset's two
descriptions of each eye (the label, and the segmentation) disagree with each other.
Run on ORIGA, the same code reproduces ORIGA's own stored expert CDR to 3 decimal
places and separates its labels strongly (AUC ~0.83, d ~1.3), which is what confirms
the measurement itself is correct rather than broken.

Always run this BEFORE training on a new dataset. A dataset that fails this audit
(AUC near 0.5) should not be used as a training source -- see
results/cdr_audit_archive.json for the result on the original three datasets, and
results/cdr_audit_archive_2.json for the SMDG-19 download.

Supports two input layouts:
  --source archive    data/archive/{G1020,ORIGA,REFUGE}, each with its own CSV/JSON
                       label file and a Masks/ folder of 0=background/1=disc/2=cup
                       PNGs the same size as the full image.
  --source archive_2  data/archive_2, the SMDG-19 standardized download: one shared
                       "metadata - standardized.csv" indexes every dataset, with
                       separate 0/255 disc and cup mask images per dataset.

Usage:
    python src/data_prep/audit_cdr.py --source archive
    python src/data_prep/audit_cdr.py --source archive_2
    python src/data_prep/audit_cdr.py --source archive_2 --dataset REFUGE
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"


def vertical_cdr(disc_mask: np.ndarray, cup_mask: np.ndarray) -> float | None:
    """Vertical cup-to-disc ratio: cup height / disc height, in pixels.

    This is the standard clinical definition (vCDR). Height is used rather than area
    because it is what ophthalmologists conventionally measure, and it is directly
    comparable to the ExpCDR/cdr_avg columns some datasets ship.
    """
    if disc_mask.sum() == 0 or cup_mask.sum() == 0:
        return None  # no cup annotated for this image -- cannot compute a ratio
    disc_rows = np.where(disc_mask.any(axis=1))[0]
    cup_rows = np.where(cup_mask.any(axis=1))[0]
    disc_height = disc_rows.max() - disc_rows.min() + 1
    cup_height = cup_rows.max() - cup_rows.min() + 1
    return cup_height / disc_height


def summarise(name: str, cdrs: np.ndarray, labels: np.ndarray, n_skipped: int) -> dict:
    """AUC, effect size and a distribution test for labels vs CDR. All three are
    reported together because no single one is enough on its own: AUC and Cohen's d
    can be small by chance in a tiny sample, and a KS p-value alone cannot show
    whether the dataset's method of measuring CDR agrees with its own labels.
    """
    normal, glaucoma = labels == 0, labels == 1
    n0, n1 = int(normal.sum()), int(glaucoma.sum())
    if n0 == 0 or n1 == 0:
        print(f"{name}: insufficient classes (normal={n0}, glaucoma={n1}, skipped={n_skipped})")
        return {"dataset": name, "insufficient_classes": True, "n0": n0, "n1": n1}

    pooled_sd = np.sqrt(
        ((n0 - 1) * cdrs[normal].var(ddof=1) + (n1 - 1) * cdrs[glaucoma].var(ddof=1))
        / (n0 + n1 - 2)
    )
    cohens_d = (cdrs[glaucoma].mean() - cdrs[normal].mean()) / pooled_sd
    ks = stats.ks_2samp(cdrs[normal], cdrs[glaucoma])
    auc = roc_auc_score(labels, cdrs)

    result = {
        "dataset": name,
        "n": int(len(cdrs)),
        "n_normal": n0,
        "n_glaucoma": n1,
        "n_skipped": int(n_skipped),
        "mean_cdr_normal": round(float(cdrs[normal].mean()), 4),
        "mean_cdr_glaucoma": round(float(cdrs[glaucoma].mean()), 4),
        "cohens_d": round(float(cohens_d), 4),
        "ks_pvalue": float(ks.pvalue),
        "auc": round(float(auc), 4),
    }
    verdict = "USABLE" if auc > 0.65 and abs(cohens_d) > 0.5 else "DO NOT TRAIN ON THIS"
    print(
        f"{name:12s} n={len(cdrs):4d} (normal {n0:4d} / glaucoma {n1:4d}, skipped {n_skipped:4d})  "
        f"mean CDR normal={result['mean_cdr_normal']:.3f} glaucoma={result['mean_cdr_glaucoma']:.3f}  "
        f"d={cohens_d:+.2f}  KS p={ks.pvalue:.4f}  AUC={auc:.3f}   -> {verdict}"
    )
    result["verdict"] = verdict
    return result


# --------------------------------------------------------------------------------------
# data/archive layout: one CSV/JSON per dataset, full-size images, Masks/ with
# 0=background, 1=disc, 2=cup.
# --------------------------------------------------------------------------------------
def audit_archive_g1020() -> dict:
    csv_path = DATA_DIR / "archive" / "G1020" / "G1020.csv"
    masks_dir = DATA_DIR / "archive" / "G1020" / "Masks"
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    cdrs, labels, skipped = [], [], 0
    for row in rows:
        mask_path = masks_dir / row["imageID"].replace(".jpg", ".png")
        if not mask_path.exists():
            skipped += 1
            continue
        m = np.array(Image.open(mask_path))
        vcdr = vertical_cdr(m >= 1, m == 2)
        if vcdr is None:
            skipped += 1
            continue
        cdrs.append(vcdr)
        labels.append(int(row["binaryLabels"]))

    return summarise("G1020", np.array(cdrs), np.array(labels), skipped)


def audit_archive_origa() -> dict:
    csv_path = DATA_DIR / "archive" / "ORIGA" / "OrigaList.csv"
    masks_dir = DATA_DIR / "archive" / "ORIGA" / "Masks"
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    cdrs, labels, skipped = [], [], 0
    for row in rows:
        if not row.get("Glaucoma") or not row.get("Filename"):
            skipped += 1
            continue
        mask_path = masks_dir / row["Filename"].replace(".jpg", ".png")
        if not mask_path.exists():
            skipped += 1
            continue
        m = np.array(Image.open(mask_path))
        vcdr = vertical_cdr(m >= 1, m == 2)
        if vcdr is None:
            skipped += 1
            continue
        cdrs.append(vcdr)
        labels.append(int(row["Glaucoma"]))

    return summarise("ORIGA", np.array(cdrs), np.array(labels), skipped)


def audit_archive_refuge() -> dict:
    masks_dir = DATA_DIR / "archive" / "REFUGE"
    cdrs, labels, skipped = [], [], 0
    for split in ["train", "val"]:
        index_path = masks_dir / split / "index.json"
        with open(index_path) as f:
            index = json.load(f)
        for entry in index.values():
            if "Label" not in entry:
                continue
            mask_path = masks_dir / split / "Masks" / entry["ImgName"].replace(".jpg", ".png")
            if not mask_path.exists():
                skipped += 1
                continue
            m = np.array(Image.open(mask_path))
            vcdr = vertical_cdr(m >= 1, m == 2)
            if vcdr is None:
                skipped += 1
                continue
            cdrs.append(vcdr)
            labels.append(int(entry["Label"]))

    return summarise("REFUGE", np.array(cdrs), np.array(labels), skipped)


def audit_archive() -> list:
    return [audit_archive_g1020(), audit_archive_origa(), audit_archive_refuge()]


# --------------------------------------------------------------------------------------
# data/archive_2 layout: SMDG-19 standardized download. One shared metadata CSV; masks
# are 0-255 grayscale with soft (anti-aliased) edges rather than clean 0/1/2 labels, so
# a >127 threshold is used to binarize.
# --------------------------------------------------------------------------------------
# The metadata CSV's path columns are written as "/optic-disc/NAME.png", but the actual
# files sit one directory deeper on disk, at "optic-disc/optic-disc/NAME.png". Also,
# "Not Visible" appears as a literal string in these columns when no cup was annotated.
def _smdg_real_path(archive_2_dir: Path, column_value: str) -> Path:
    folder, fname = column_value.lstrip("/").split("/", 1)
    return archive_2_dir / folder / folder / fname


def _smdg_usable(value: str) -> bool:
    return bool(value) and value.strip() not in ("", "Not Visible") and "/" in value


def _smdg_dataset_prefix(name: str) -> str:
    match = re.match(r"^([A-Za-z]+)", name)
    return match.group(1) if match else name


SMDG_PREFIX_TO_LABEL = {
    "G": "G1020",
    "ORIGA": "ORIGA",
    "REFUGE": "REFUGE",
    "PAPILA": "PAPILA",
    "DRISHTI": "DRISHTI-GS",
}


def audit_archive_2(only_dataset: str = None) -> list:
    archive_2_dir = DATA_DIR / "archive_2"
    csv_path = archive_2_dir / "metadata - standardized.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for prefix, label in SMDG_PREFIX_TO_LABEL.items():
        if only_dataset and label != only_dataset:
            continue
        items = [r for r in rows if _smdg_dataset_prefix(r["names"]) == prefix and r["types"] in ("0", "1")]

        cdrs, labels, skipped = [], [], 0
        for row in items:
            if not _smdg_usable(row["fundus_od_seg"]) or not _smdg_usable(row["fundus_oc_seg"]):
                skipped += 1
                continue
            try:
                disc = np.array(Image.open(_smdg_real_path(archive_2_dir, row["fundus_od_seg"]))) > 127
                cup = np.array(Image.open(_smdg_real_path(archive_2_dir, row["fundus_oc_seg"]))) > 127
            except FileNotFoundError:
                skipped += 1
                continue
            vcdr = vertical_cdr(disc, cup)
            if vcdr is None:
                skipped += 1
                continue
            cdrs.append(vcdr)
            labels.append(int(row["types"]))

        results.append(summarise(label, np.array(cdrs), np.array(labels), skipped))

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["archive", "archive_2"], default="archive_2")
    parser.add_argument("--dataset", default=None, help="restrict to one dataset (archive_2 only)")
    args = parser.parse_args()

    print(f"CDR audit -- source: {args.source}\n")
    if args.source == "archive":
        results = audit_archive()
    else:
        results = audit_archive_2(only_dataset=args.dataset)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"cdr_audit_{args.source}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
