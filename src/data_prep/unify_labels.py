"""
Builds one unified label index across the datasets in data/archive/,
since every public glaucoma dataset ships its labels in a different format:

  - G1020:  G1020.csv          -> imageID, binaryLabels
  - ORIGA:  OrigaList.csv      -> Eye, Filename, ExpCDR, Set, Glaucoma
  - REFUGE: train/val/test/index.json -> {"0": {"ImgName":..., "Label":...}, ...}

IMPORTANT -- this script writes TWO separate output files, for two separate image
variants, because they come from two separate downloads with different image sets:

  data/unified_labels.csv       -- disc-CROPPED images, from data/archive/.
                                    Source datasets: G1020, ORIGA, REFUGE.
  data/unified_labels_full.csv  -- FULL fundus photographs, from data/archive_2/
                                    (the SMDG-19 standardized download).
                                    Source datasets: ORIGA, REFUGE-train, REFUGE-val,
                                    PAPILA, DRISHTI-GS. G1020 is excluded -- see below.

Why disc crops exist at all: on a full fundus photograph the optic disc (where every
glaucoma sign lives: cup-to-disc ratio, neuroretinal rim thinning) occupies only
2-4% of the frame (measured directly from each dataset's own disc mask). Resizing a
full image to 224x224 shrinks the disc to a ~15x15 pixel smudge. The original archive
ships pre-cropped, disc-centred versions of G1020/ORIGA/REFUGE, which is what
unified_labels.csv indexes.

data/archive_2 (SMDG-19) does NOT ship an equivalent pre-made disc crop -- only full
fundus images plus disc/cup segmentation masks -- so unified_labels_full.csv indexes
the full images as-is. Training on this file is therefore repeating the same small-disc
risk that caused the first G1020 failure, on datasets whose labels are known-good this
time (see audit_cdr.py). Whether that risk actually bites is an open, testable question,
not a settled one -- that's what src/train_baseline.py's --image-variant flag is for.

G1020 is excluded from BOTH files. audit_cdr.py shows its own labels don't correlate
with its own segmentation masks (AUC ~0.52 either way it's measured), so it is not a
usable source dataset regardless of image variant.

REFUGE is split into two dataset values, "REFUGE-train" and "REFUGE-val", because they
are different cameras: measured mean RGB on the full images is (71,42,20) for the
"train" half and (113,76,61) for the "val" half, a difference several times larger than
seen between any other dataset's own internal splits. Treating them as one dataset
would hide a real acquisition-domain split inside what looks like a single source.

Output columns (same schema for both files):
  image_path  - path to the image, relative to the project root
  label       - 0 (no glaucoma) / 1 (glaucoma), as an int
  dataset     - unified_labels.csv:      "G1020" / "ORIGA" / "REFUGE"
                unified_labels_full.csv: "ORIGA" / "REFUGE-train" / "REFUGE-val" /
                                          "PAPILA" / "DRISHTI-GS"
  split       - dataset's own official split string where one exists, else ""

Run from anywhere:
    python src/data_prep/unify_labels.py
"""

import csv
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCHIVE_DIR = PROJECT_ROOT / "data" / "archive"
ARCHIVE_2_DIR = PROJECT_ROOT / "data" / "archive_2"

# Smallest acceptable crop edge, in pixels. Anything below this is a failed crop,
# not a usable image (see the filtering note in main()).
MIN_CROP_PX = 64


def load_g1020() -> pd.DataFrame:
    csv_path = ARCHIVE_DIR / "G1020" / "G1020.csv"
    # G1020 nests its crops one level deeper, under Images_Cropped/img/.
    images_dir = ARCHIVE_DIR / "G1020" / "Images_Cropped" / "img"
    df = pd.read_csv(csv_path)
    rows = []
    for _, row in df.iterrows():
        rows.append({
            "image_path": str((images_dir / row["imageID"]).relative_to(PROJECT_ROOT)),
            "label": int(row["binaryLabels"]),
            "dataset": "G1020",
            "split": "",
        })
    return pd.DataFrame(rows)


def load_origa() -> pd.DataFrame:
    csv_path = ARCHIVE_DIR / "ORIGA" / "OrigaList.csv"
    images_dir = ARCHIVE_DIR / "ORIGA" / "Images_Cropped"
    df = pd.read_csv(csv_path)
    rows = []
    for _, row in df.iterrows():
        # A couple of rows in this file are missing a label (seen while inspecting
        # the raw csv) -- skip anything that doesn't parse cleanly instead of crashing.
        if pd.isna(row.get("Glaucoma")) or pd.isna(row.get("Filename")):
            continue
        rows.append({
            "image_path": str((images_dir / row["Filename"]).relative_to(PROJECT_ROOT)),
            "label": int(row["Glaucoma"]),
            "dataset": "ORIGA",
            "split": row["Set"],  # "A" or "B"
        })
    return pd.DataFrame(rows)


def load_refuge() -> pd.DataFrame:
    # Note: REFUGE's "test" split has no ground-truth labels in this download (its
    # labels were never publicly released as part of the original grand challenge),
    # so we only use train + val, which both have real Label values.
    rows = []
    for split in ["train", "val"]:
        index_path = ARCHIVE_DIR / "REFUGE" / split / "index.json"
        images_dir = ARCHIVE_DIR / "REFUGE" / split / "Images_Cropped"
        with open(index_path) as f:
            index = json.load(f)
        for entry in index.values():
            if "Label" not in entry:
                continue
            rows.append({
                "image_path": str((images_dir / entry["ImgName"]).relative_to(PROJECT_ROOT)),
                "label": int(entry["Label"]),
                "dataset": "REFUGE",
                "split": split,
            })
    return pd.DataFrame(rows)


def _smdg_source_tag(name: str) -> str:
    """Map an SMDG row's "names" value (e.g. "REFUGE1-train-12") to our dataset tag.

    REFUGE splits into "REFUGE-train"/"REFUGE-val" because, per the module docstring,
    they are measurably different cameras and should not be pooled under one name.
    """
    prefix = re.match(r"^([A-Za-z]+)", name).group(1)
    if prefix == "REFUGE":
        return "REFUGE-train" if "-train-" in name else "REFUGE-val"
    return {"ORIGA": "ORIGA", "PAPILA": "PAPILA", "DRISHTI": "DRISHTI-GS"}.get(prefix)


def load_smdg_full() -> pd.DataFrame:
    """Full-fundus images from data/archive_2 (SMDG-19), G1020 excluded.

    The metadata CSV's own path columns (e.g. "fundus") are written as
    "/full-fundus/NAME.png", but the file actually sits one directory deeper on disk,
    at "full-fundus/full-fundus/NAME.png" -- same quirk documented and handled in
    src/data_prep/audit_cdr.py, which this loader deliberately mirrors.
    """
    csv_path = ARCHIVE_2_DIR / "metadata - standardized.csv"
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            source = _smdg_source_tag(row["names"])
            if source is None or row["types"] not in ("0", "1"):
                continue  # G1020, and any row without a clean 0/1 label, excluded
            folder, fname = row["fundus"].lstrip("/").split("/", 1)
            image_path = ARCHIVE_2_DIR / folder / folder / fname
            rows.append({
                "image_path": str(image_path.relative_to(PROJECT_ROOT)),
                "label": int(row["types"]),
                "dataset": source,
                "split": "",
            })
    return pd.DataFrame(rows)


def _write_unified(frames: list, out_path: Path, min_px: int = None) -> None:
    """Shared finalisation: drop missing files, optionally drop undersized images,
    write the CSV, and print per-dataset counts. Used for both output files so the
    two variants get identical sanity checks.
    """
    unified = pd.concat(frames, ignore_index=True)

    exists_mask = unified["image_path"].apply(lambda p: (PROJECT_ROOT / p).exists())
    missing = unified[~exists_mask]
    if len(missing) > 0:
        print(f"WARNING: {len(missing)} rows point at files that don't exist, dropping them:")
        print(missing.head(10))
    unified = unified[exists_mask].reset_index(drop=True)

    if min_px is not None:
        # A handful of G1020 crops are degenerate (the disc detector that produced them
        # failed, leaving 1x1 or 3x3 pixel files). Upsampling those to 224x224 feeds the
        # model pure noise with a confident label attached, so drop them rather than
        # letting them quietly poison training. Only relevant to the disc-crop variant.
        def _big_enough(p: str) -> bool:
            try:
                with Image.open(PROJECT_ROOT / p) as im:
                    return min(im.size) >= min_px
            except Exception:
                return False

        size_mask = unified["image_path"].apply(_big_enough)
        too_small = unified[~size_mask]
        if len(too_small) > 0:
            print(f"WARNING: {len(too_small)} images smaller than {min_px}px (or unreadable), dropping them:")
            for _, row in too_small.iterrows():
                print(f"  {row['image_path']} (dataset={row['dataset']}, label={row['label']})")
        unified = unified[size_mask].reset_index(drop=True)

    unified.to_csv(out_path, index=False)

    print(f"\nWrote {len(unified)} rows to {out_path}")
    print("\nPer-dataset counts and class balance:")
    print(unified.groupby(["dataset", "label"]).size().unstack(fill_value=0))
    print("\nPer-dataset split breakdown:")
    print(unified.groupby(["dataset", "split"]).size().unstack(fill_value=0))


def main():
    print("=" * 70)
    print("Disc-cropped variant (data/archive/) -> data/unified_labels.csv")
    print("=" * 70)
    _write_unified(
        [load_g1020(), load_origa(), load_refuge()],
        PROJECT_ROOT / "data" / "unified_labels.csv",
        min_px=MIN_CROP_PX,
    )

    print("\n" + "=" * 70)
    print("Full-fundus variant (data/archive_2/) -> data/unified_labels_full.csv")
    print("=" * 70)
    _write_unified(
        [load_smdg_full()],
        PROJECT_ROOT / "data" / "unified_labels_full.csv",
    )


if __name__ == "__main__":
    main()
