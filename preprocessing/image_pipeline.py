"""
KRISHI-INTELLIGENCE -- Image Preprocessing Pipeline
====================================================
Prepares the PlantVillage dataset for training the EfficientNet-B3
crop disease classifier.

Pipeline stages
---------------
  Part 1  : Load and Validate the Dataset
  Part 2  : Build the Class Label Encoder
  Part 3  : Stratified Train / Validation / Test Split
  Part 4  : Define the Augmentation Pipelines
  Part 5  : Build PyTorch Dataset Class
  Part 6  : Create and Save DataLoaders
  Part 7  : Verification and Final Summary

Usage (run from project root)
------------------------------
  python preprocessing/image_pipeline.py

Dependencies
------------
  pip install albumentations opencv-python torch torchvision scikit-learn numpy
"""

# ---------------------------------------------------------------------------
# Standard-library imports
# ---------------------------------------------------------------------------
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party imports
# ---------------------------------------------------------------------------
import cv2
import numpy as np
import torch
import torch.utils.data as data
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Replace with the root folder of your PlantVillage dataset.
# Expected layout:
#   DATASET_ROOT/
#     +-- Apple___Apple_scab/
#     |     +-- img001.jpg
#     +-- Apple___healthy/
#     +-- ...  (one subfolder per class)
DATASET_ROOT: str = r"c:\agri-chain AI\data\raw\plantvillage\color"

# Image file extensions accepted (case-insensitive)
SUPPORTED_EXTENSIONS: set[str] = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"
}

# Minimum images per class before a warning is emitted
MIN_CLASS_THRESHOLD: int = 100

# Output directory for all processed artefacts
CNN_OUTPUT_DIR: Path = Path("data/processed/cnn")

# DataLoader settings
BATCH_SIZE:   int = 32
NUM_WORKERS:  int = 4
PIN_MEMORY:   bool = True

# EfficientNet-B3 / ImageNet normalisation constants
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)


# ===========================================================================
# Helpers
# ===========================================================================

def _section(title: str) -> None:
    """Print a visible section separator with a title."""
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def _progress(msg: str) -> None:
    print(f"\n  --> {msg}")


def _done(msg: str) -> None:
    print(f"  [OK] {msg}")


def confirm_overwrite(paths: list[Path]) -> bool:
    """
    If any of *paths* already exist, ask the user for confirmation before
    overwriting.

    Returns
    -------
    bool
        ``True``  -- safe to proceed (no conflicts, or user approved).
        ``False`` -- user declined; caller should abort.
    """
    existing = [p for p in paths if p.exists()]
    if not existing:
        return True

    print("\n  [OVERWRITE CHECK]  The following output files already exist:")
    for p in existing:
        print(f"       {p}")

    while True:
        answer = input("\n  Overwrite these files? [y/N]: ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("", "n", "no"):
            print("  Aborted by user -- existing files were NOT overwritten.")
            return False
        print("  Please type 'y' or 'n'.")


# ===========================================================================
# Part 1 -- Load and Validate the Dataset
# ===========================================================================

def load_dataset(
    dataset_root: str | Path,
) -> list[tuple[Path, str]]:
    """
    Recursively scan *dataset_root* for images and build a list of
    ``(image_path, class_label)`` tuples.

    Each **direct sub-folder** of *dataset_root* is treated as one class.

    Parameters
    ----------
    dataset_root:
        Root directory of the PlantVillage dataset.

    Returns
    -------
    list[tuple[Path, str]]
        Ordered list of ``(absolute_image_path, class_label)`` pairs.

    Raises
    ------
    FileNotFoundError
        If *dataset_root* does not exist.
    ValueError
        If the placeholder path has not been replaced, or no sub-folders exist.
    """

    if str(dataset_root).strip() == "PASTE-YOUR-PATH-HERE":
        raise ValueError(
            "\n"
            "  [CONFIG ERROR]  DATASET_ROOT has not been set.\n"
            "  Open preprocessing/image_pipeline.py and replace\n"
            '  DATASET_ROOT = "PASTE-YOUR-PATH-HERE"\n'
            "  with the actual path to your PlantVillage dataset.\n"
        )

    root = Path(dataset_root).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"\n"
            f"  [PATH ERROR]  Dataset root not found:\n"
            f"    {root}\n"
            f"  Please verify the path in DATASET_ROOT.\n"
        )

    if not root.is_dir():
        raise NotADirectoryError(
            f"\n"
            f"  [PATH ERROR]  DATASET_ROOT points to a file, not a folder:\n"
            f"    {root}\n"
        )

    class_dirs: list[Path] = sorted(
        entry for entry in root.iterdir() if entry.is_dir()
    )

    if not class_dirs:
        raise ValueError(
            f"\n"
            f"  [STRUCTURE ERROR]  No sub-folders found under:\n"
            f"    {root}\n"
            f"  Each class must have its own sub-folder.\n"
        )

    dataset: list[tuple[Path, str]] = []
    for class_dir in class_dirs:
        label: str = class_dir.name
        for image_path in class_dir.rglob("*"):
            if (
                image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                dataset.append((image_path, label))

    return dataset


def print_validation_summary(dataset: list[tuple[Path, str]]) -> None:
    """Print a formatted validation summary for the loaded dataset."""

    if not dataset:
        print("  WARNING: No images were loaded. Check DATASET_ROOT.")
        return

    label_counts: Counter[str] = Counter(label for _, label in dataset)
    total_images:  int = sum(label_counts.values())
    total_classes: int = len(label_counts)

    most_cls,  most_cnt  = label_counts.most_common(1)[0]
    least_cls, least_cnt = label_counts.most_common()[-1]

    print(f"\n  {'Total images found':<32}: {total_images:>7,}")
    print(f"  {'Total unique classes found':<32}: {total_classes:>7,}")
    print(f"\n  {'Class with MOST images':<32}: {most_cls}")
    print(f"  {'  -> image count':<32}: {most_cnt:>7,}")
    print(f"\n  {'Class with FEWEST images':<32}: {least_cls}")
    print(f"  {'  -> image count':<32}: {least_cnt:>7,}")

    sparse = [(c, n) for c, n in label_counts.items() if n < MIN_CLASS_THRESHOLD]
    if sparse:
        print(
            f"\n  WARNING: {len(sparse)} class(es) have fewer than "
            f"{MIN_CLASS_THRESHOLD} images:"
        )
        for cls, cnt in sorted(sparse, key=lambda x: x[1]):
            print(f"       - {cls:<50}  ({cnt} images)")
    else:
        print(
            f"\n  OK  All {total_classes} classes meet the minimum threshold "
            f"of {MIN_CLASS_THRESHOLD} images."
        )


# ===========================================================================
# Part 2 -- Build the Class Label Encoder
# ===========================================================================

def build_label_encoder(
    dataset: list[tuple[Path, str]],
    output_dir: Path,
) -> tuple[dict[str, int], dict[str, str]]:
    """
    Build alphabetically-ordered integer encodings for every class and persist
    them as JSON.

    Artefacts written
    -----------------
    ``class_indices.json``   -- {class_name: int_index, ...}
    ``index_to_class.json``  -- {"0": class_name, ...}
    """

    unique_classes: list[str] = sorted({label for _, label in dataset})
    class_to_index: dict[str, int] = {cls: idx for idx, cls in enumerate(unique_classes)}
    index_to_class: dict[str, str] = {str(idx): cls for cls, idx in class_to_index.items()}

    output_dir.mkdir(parents=True, exist_ok=True)

    ci_path  = output_dir / "class_indices.json"
    itc_path = output_dir / "index_to_class.json"

    with ci_path.open("w", encoding="utf-8") as fh:
        json.dump(class_to_index, fh, indent=2, ensure_ascii=False)

    with itc_path.open("w", encoding="utf-8") as fh:
        json.dump(index_to_class, fh, indent=2, ensure_ascii=False)

    print(f"\n  Saved  class_indices.json  -> {ci_path}")
    print(f"  Saved  index_to_class.json -> {itc_path}")
    print(f"\n  {'Index':<6}  Class Name")
    print(f"  {'-----':<6}  ----------")
    for cls, idx in class_to_index.items():
        print(f"  {idx:<6}  {cls}")

    return class_to_index, index_to_class


# ===========================================================================
# Part 3 -- Stratified Train / Validation / Test Split
# ===========================================================================

def stratified_split(
    dataset: list[tuple[Path, str]],
    train_ratio: float = 0.70,
    random_state: int = 42,
) -> tuple[
    list[tuple[Path, str]],
    list[tuple[Path, str]],
    list[tuple[Path, str]],
]:
    """
    Two-step stratified split: 70 % train / 15 % val / 15 % test.

    Step 1: full dataset -> 70 % train + 30 % temp  (stratified)
    Step 2: temp         -> 50 % val  + 50 % test   (stratified)
    """
    labels: list[str]  = [label for _, label in dataset]
    temp_ratio: float  = round(1.0 - train_ratio, 10)

    train_set, temp_set, _, temp_labels = train_test_split(
        dataset, labels,
        test_size=temp_ratio,
        stratify=labels,
        random_state=random_state,
    )

    val_set, test_set = train_test_split(
        temp_set,
        test_size=0.5,
        stratify=temp_labels,
        random_state=random_state,
    )

    return train_set, val_set, test_set


def print_split_summary(
    train_set: list[tuple[Path, str]],
    val_set:   list[tuple[Path, str]],
    test_set:  list[tuple[Path, str]],
    expected_classes: int,
) -> None:
    """Print a table of split sizes and class-coverage verification."""

    def _cls(split: list[tuple[Path, str]]) -> set[str]:
        return {label for _, label in split}

    total = len(train_set) + len(val_set) + len(test_set)

    print(f"\n  {'Split':<12}  {'Images':>8}  {'% of total':>12}  {'Classes':>9}")
    print(f"  {'-----':<12}  {'------':>8}  {'----------':>12}  {'-------':>9}")
    for name, split in [("Train", train_set), ("Validation", val_set), ("Test", test_set)]:
        n = len(split)
        print(f"  {name:<12}  {n:>8,}  {n/total*100:>11.1f}%  {len(_cls(split)):>9}")
    print(f"\n  {'Total':<12}  {total:>8,}")

    print(f"\n  Class coverage check (expected {expected_classes} in each split):")
    all_ok = True
    for name, cls_set in [("Train", _cls(train_set)), ("Validation", _cls(val_set)), ("Test", _cls(test_set))]:
        missing = expected_classes - len(cls_set)
        status  = "OK  -- all classes present" if missing == 0 else f"WARNING -- {missing} MISSING"
        if missing:
            all_ok = False
        print(f"    {name:<12}: {len(cls_set):>3} classes  |  {status}")

    if all_ok:
        print(f"\n  All {expected_classes} classes represented in all three splits.")


# ===========================================================================
# Part 4 -- Define the Augmentation Pipelines
# ===========================================================================

def build_train_transform() -> A.Compose:
    """
    Training augmentation pipeline.

    Applies random crop, flip, rotation, colour jitter, Gaussian noise,
    ImageNet normalisation, and tensor conversion -- in that order.
    Augmentations are applied ONLY to the training set.
    """
    return A.Compose([
        A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=15, p=0.5),
        A.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.2, hue=0.1,
            p=0.5,
        ),
        A.GaussNoise(std_range=(0.1, 0.22), p=0.3),
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ])


def build_val_test_transform() -> A.Compose:
    """
    Validation / test pipeline.

    Only resizes, normalises, and converts to tensor.
    No random augmentations are applied.
    """
    return A.Compose([
        A.Resize(height=224, width=224),
        A.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ToTensorV2(),
    ])


def _describe_transform(pipeline: A.Compose) -> None:
    """Print the ordered list of transforms inside *pipeline*."""
    for i, t in enumerate(pipeline.transforms, 1):
        print(f"    {i:>2}. {type(t).__name__}")


# ===========================================================================
# Part 5 -- Build PyTorch Dataset Class
# ===========================================================================

class PlantVillageDataset(data.Dataset):
    """
    PyTorch Dataset for the PlantVillage image collection.

    Parameters
    ----------
    samples:
        List of ``(image_path, class_label_str)`` tuples.
    class_to_index:
        Mapping from class-name strings to integer indices.
    transform:
        Albumentations ``Compose`` pipeline to apply to every image.
    """

    def __init__(
        self,
        samples: list[tuple[Path, str]],
        class_to_index: dict[str, int],
        transform: A.Compose,
    ) -> None:
        self.samples        = samples
        self.class_to_index = class_to_index
        self.transform      = transform

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.samples)

    # ------------------------------------------------------------------
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """
        Load the image at *index*, apply the transform, and return
        ``(tensor, integer_label)``.

        If an image fails to load (corrupt file, missing path, etc.),
        a warning is printed and the **next** valid sample is returned
        instead of crashing.
        """
        # Walk forward until a valid image is found
        max_attempts = len(self.samples)
        for attempt in range(max_attempts):
            idx = (index + attempt) % max_attempts
            img_path, label_str = self.samples[idx]

            try:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    raise ValueError("cv2.imread returned None")
                rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                aug   = self.transform(image=rgb)
                image = aug["image"]          # torch.Tensor [C, H, W]
                label = self.class_to_index[label_str]
                return image, label

            except Exception as exc:  # noqa: BLE001
                print(
                    f"\n  [DATASET WARNING]  Failed to load image "
                    f"(attempt {attempt + 1}): {img_path}\n"
                    f"  Reason: {exc}\n"
                    f"  Skipping to next sample.",
                    file=sys.stderr,
                )

        raise RuntimeError(
            f"Could not load any image after {max_attempts} attempts "
            f"starting at index {index}."
        )


# ===========================================================================
# Part 6 -- Create and Save DataLoaders
# ===========================================================================

def create_dataloaders(
    train_dataset: PlantVillageDataset,
    val_dataset:   PlantVillageDataset,
    test_dataset:  PlantVillageDataset,
    output_dir:    Path,
) -> tuple[data.DataLoader, data.DataLoader, data.DataLoader]:
    """
    Construct three DataLoaders and persist them with ``torch.save``.

    Saved artefacts
    ---------------
    ``train_loader.pth``, ``val_loader.pth``, ``test_loader.pth``

    Settings
    --------
    - batch_size  : 32
    - num_workers : 4
    - pin_memory  : True
    - shuffle     : True for train, False for val/test
    """

    _common = dict(
        batch_size  = BATCH_SIZE,
        num_workers = NUM_WORKERS,
        pin_memory  = PIN_MEMORY,
    )

    train_loader = data.DataLoader(train_dataset, shuffle=True,  **_common)
    val_loader   = data.DataLoader(val_dataset,   shuffle=False, **_common)
    test_loader  = data.DataLoader(test_dataset,  shuffle=False, **_common)

    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train_loader.pth"
    val_path   = output_dir / "val_loader.pth"
    test_path  = output_dir / "test_loader.pth"

    torch.save(train_loader, train_path)
    torch.save(val_loader,   val_path)
    torch.save(test_loader,  test_path)

    print(f"\n  Saved  train_loader.pth -> {train_path}")
    print(f"  Saved  val_loader.pth   -> {val_path}")
    print(f"  Saved  test_loader.pth  -> {test_path}")

    return train_loader, val_loader, test_loader


# ===========================================================================
# Part 7 -- Verification and Final Summary
# ===========================================================================

def verify_and_summarize(
    train_loader: data.DataLoader,
    val_loader:   data.DataLoader,
    test_loader:  data.DataLoader,
    train_set:    list[tuple[Path, str]],
    val_set:      list[tuple[Path, str]],
    test_set:     list[tuple[Path, str]],
    class_to_index: dict[str, int],
) -> None:
    """
    Load one batch from the training DataLoader, run sanity checks,
    and print the final completion summary.

    Checks
    ------
    - Image tensor shape  : must be torch.Size([32, 3, 224, 224])
    - Label tensor shape  : must be torch.Size([32])
    - Pixel value range   : min ~-2.1, max ~+2.6 (post-normalisation)
    - Unique labels in batch
    """

    _section("Part 7 -- Batch Verification")
    _progress("Loading one batch from train_loader ...")

    images, labels = next(iter(train_loader))

    img_shape   = images.shape
    lbl_shape   = labels.shape
    pix_min     = float(images.min().item())
    pix_max     = float(images.max().item())
    unique_lbls = sorted(labels.unique().tolist())

    # ------------------------------------------------------------------
    # Shape checks
    # ------------------------------------------------------------------
    expected_img = torch.Size([BATCH_SIZE, 3, 224, 224])
    expected_lbl = torch.Size([BATCH_SIZE])

    img_ok = (img_shape == expected_img)
    lbl_ok = (lbl_shape == expected_lbl)

    print(f"\n  Image tensor shape : {img_shape}  {'OK' if img_ok else 'MISMATCH -- expected ' + str(expected_img)}")
    print(f"  Label tensor shape : {lbl_shape}  {'OK' if lbl_ok else 'MISMATCH -- expected ' + str(expected_lbl)}")
    print(f"\n  Pixel value range after normalisation:")
    print(f"    min = {pix_min:.4f}  (expected ~-2.1)")
    print(f"    max = {pix_max:.4f}  (expected ~+2.6)")
    print(f"\n  Unique class indices in this batch  ({len(unique_lbls)} classes):")
    index_to_class_inv = {v: k for k, v in class_to_index.items()}
    for idx in unique_lbls:
        print(f"    [{idx:>2}]  {index_to_class_inv.get(idx, '?')}")

    # ------------------------------------------------------------------
    # Final completion summary
    # ------------------------------------------------------------------
    total     = len(train_set) + len(val_set) + len(test_set)
    train_cls = len({label for _, label in train_set})
    val_cls   = len({label for _, label in val_set})
    test_cls  = len({label for _, label in test_set})

    bar = "=" * 60
    print(f"\n\n{bar}")
    print(f"  IMAGE PREPROCESSING COMPLETE")
    print(bar)
    print(f"\n  Total images processed     : {total:,}")
    print(f"  Train set                  : {len(train_set):,} images across {train_cls} classes")
    print(f"  Validation set             : {len(val_set):,} images across {val_cls} classes")
    print(f"  Test set                   : {len(test_set):,} images across {test_cls} classes")
    print(f"\n  Augmentation pipeline      : APPLIED to train / NOT APPLIED to val and test")
    print(f"  All files saved to         : {CNN_OUTPUT_DIR.resolve()}")
    print(f"\n{bar}\n")


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    """Run the complete KRISHI-INTELLIGENCE image preprocessing pipeline."""

    # -----------------------------------------------------------------------
    # Pre-flight check: overwrite guard for all output files
    # -----------------------------------------------------------------------
    output_files: list[Path] = [
        CNN_OUTPUT_DIR / "class_indices.json",
        CNN_OUTPUT_DIR / "index_to_class.json",
        CNN_OUTPUT_DIR / "train_loader.pth",
        CNN_OUTPUT_DIR / "val_loader.pth",
        CNN_OUTPUT_DIR / "test_loader.pth",
    ]
    if not confirm_overwrite(output_files):
        sys.exit(0)

    # -----------------------------------------------------------------------
    # Part 1 -- Load and validate dataset
    # -----------------------------------------------------------------------
    _section("Part 1/7 -- Load and Validate the Dataset")
    _progress(f"Scanning dataset root: {DATASET_ROOT}")

    try:
        dataset = load_dataset(DATASET_ROOT)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    print_validation_summary(dataset)
    _done(f"Loaded {len(dataset):,} images")

    # -----------------------------------------------------------------------
    # Part 2 -- Build class label encoder
    # -----------------------------------------------------------------------
    _section("Part 2/7 -- Build the Class Label Encoder")
    _progress("Sorting classes alphabetically and assigning integer indices ...")

    class_to_index, index_to_class = build_label_encoder(dataset, CNN_OUTPUT_DIR)

    _done(f"Encoder built -- {len(class_to_index)} classes")

    # -----------------------------------------------------------------------
    # Part 3 -- Stratified split
    # -----------------------------------------------------------------------
    _section("Part 3/7 -- Stratified Train / Validation / Test Split")
    _progress("Splitting dataset 70% / 15% / 15% with stratify=labels, random_state=42 ...")

    train_set, val_set, test_set = stratified_split(dataset)
    print_split_summary(train_set, val_set, test_set, len(class_to_index))

    _done(
        f"Split complete -- "
        f"train={len(train_set):,}  val={len(val_set):,}  test={len(test_set):,}"
    )

    # -----------------------------------------------------------------------
    # Part 4 -- Augmentation pipelines
    # -----------------------------------------------------------------------
    _section("Part 4/7 -- Define the Augmentation Pipelines")
    _progress("Building Albumentations transform pipelines ...")

    train_transform    = build_train_transform()
    val_test_transform = build_val_test_transform()

    print("\n  Training pipeline (augmentations ACTIVE):")
    _describe_transform(train_transform)
    print("\n  Validation / Test pipeline (deterministic):")
    _describe_transform(val_test_transform)

    _done("Augmentation pipelines ready")

    # -----------------------------------------------------------------------
    # Part 5 -- PyTorch Dataset objects
    # -----------------------------------------------------------------------
    _section("Part 5/7 -- Build PyTorch Dataset Objects")
    _progress("Instantiating PlantVillageDataset for each split ...")

    train_dataset = PlantVillageDataset(train_set, class_to_index, train_transform)
    val_dataset   = PlantVillageDataset(val_set,   class_to_index, val_test_transform)
    test_dataset  = PlantVillageDataset(test_set,  class_to_index, val_test_transform)

    print(f"\n  train_dataset : {len(train_dataset):,} samples  (with augmentation)")
    print(f"  val_dataset   : {len(val_dataset):,} samples  (no augmentation)")
    print(f"  test_dataset  : {len(test_dataset):,} samples  (no augmentation)")

    _done("Dataset objects created")

    # -----------------------------------------------------------------------
    # Part 6 -- DataLoaders
    # -----------------------------------------------------------------------
    _section("Part 6/7 -- Create and Save DataLoaders")
    _progress(
        f"Creating DataLoaders  "
        f"(batch={BATCH_SIZE}, workers={NUM_WORKERS}, pin_memory={PIN_MEMORY}) ..."
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset, CNN_OUTPUT_DIR
    )

    _done("DataLoaders saved")

    # -----------------------------------------------------------------------
    # Part 7 -- Verification and summary
    # -----------------------------------------------------------------------
    verify_and_summarize(
        train_loader, val_loader, test_loader,
        train_set, val_set, test_set,
        class_to_index,
    )


if __name__ == "__main__":
    main()
