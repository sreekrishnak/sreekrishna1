import json
import shutil
from pathlib import Path
from collections import Counter

# ==========================================
# PATHS
# ==========================================

OLD_DATASET = Path(
    r"E:\yolo\ppe_detection\datasets\PPE_COMBINED"
)

NEW_DATASET = Path(
    r"E:\yolo\ppe_new_dataset"
)

OUTPUT = Path(
    r"E:\yolo\ppe_detection\datasets\PPE_COMBINED_MERGED"
)

# ==========================================
# FINAL CLASSES
# ==========================================

CLASS_NAMES = [
    "gloves",
    "helmet",
    "mask",
    "safety vest",
    "shoe"
]

NEW_CLASS_MAPPING = {
    "gloves": 0,
    "hardhat": 1,
    "mask": 2,
    "safety vest": 3
}

OLD_CLASS_MAPPING = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4
}

SPLITS = {
    "train": ("train", "train"),
    "val": ("val", "valid"),
    "test": ("test", "test")
}

# ==========================================
# SAFETY CHECK
# ==========================================

if OUTPUT.exists():
    raise FileExistsError(
        f"Destination already exists: {OUTPUT}\n"
        "Rename or inspect it before running again."
    )

if not OLD_DATASET.exists() or not NEW_DATASET.exists():
    raise FileNotFoundError("Dataset folder missing.")

# ==========================================
# CREATE OUTPUT FOLDERS
# ==========================================

for split in SPLITS:
    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )

print("\nPPE DATASET MERGING STARTED")

# ==========================================
# MERGE OLD YOLO DATASET
# ==========================================

def merge_old_dataset(split):

    source_images = OLD_DATASET / "images" / split
    source_labels = OLD_DATASET / "labels" / split

    counts = Counter()
    copied = 0

    for image in source_images.iterdir():

        if not image.is_file():
            continue

        label = source_labels / (image.stem + ".txt")

        if not label.exists():
            continue

        output_lines = []

        for line in label.read_text().splitlines():

            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                old_id = int(parts[0])
            except ValueError:
                continue

            if old_id not in OLD_CLASS_MAPPING:
                continue

            new_id = OLD_CLASS_MAPPING[old_id]

            output_lines.append(
                str(new_id) + " " + " ".join(parts[1:])
            )

            counts[new_id] += 1

        if not output_lines:
            continue

        new_name = "old_" + image.name

        shutil.copy2(
            image,
            OUTPUT / "images" / split / new_name
        )

        (OUTPUT / "labels" / split /
         (Path(new_name).stem + ".txt")).write_text(
            "\n".join(output_lines) + "\n"
        )

        copied += 1

    print(
        f"OLD {split}: {copied} images | "
        f"Annotations: {dict(counts)}"
    )


# ==========================================
# CONVERT AND MERGE NEW COCO DATASET
# ==========================================

def merge_new_dataset(split, source_split):

    annotation_file = (
        NEW_DATASET / source_split /
        "_annotations.coco.json"
    )

    with open(annotation_file, "r", encoding="utf-8") as f:
        coco = json.load(f)

    categories = {
        item["id"]: item["name"].strip().casefold()
        for item in coco["categories"]
    }

    image_info = {
        item["id"]: item
        for item in coco["images"]
    }

    annotations = {}

    for ann in coco["annotations"]:

        category = categories.get(ann["category_id"])

        if category not in NEW_CLASS_MAPPING:
            continue

        annotations.setdefault(
            ann["image_id"], []
        ).append(ann)

    counts = Counter()
    copied = 0

    for image_id, anns in annotations.items():

        info = image_info.get(image_id)

        if info is None:
            continue

        image_path = NEW_DATASET / source_split / info["file_name"]

        if not image_path.is_file():
            continue

        width = info["width"]
        height = info["height"]

        if width <= 0 or height <= 0:
            continue

        output_lines = []

        for ann in anns:

            x, y, w, h = ann["bbox"]

            if w <= 0 or h <= 0:
                continue

            category = categories[ann["category_id"]]
            class_id = NEW_CLASS_MAPPING[category]

            # Convert COCO bbox to YOLO format

            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height

            box_width = w / width
            box_height = h / height

            # Clip boxes to image boundaries

            x_center = max(0, min(1, x_center))
            y_center = max(0, min(1, y_center))
            box_width = min(1, max(0, box_width))
            box_height = min(1, max(0, box_height))

            output_lines.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{box_width:.6f} "
                f"{box_height:.6f}"
            )

            counts[class_id] += 1

        if not output_lines:
            continue

        # Unique filenames prevent overwriting

        new_name = f"new_{image_id}_{image_path.name}"

        shutil.copy2(
            image_path,
            OUTPUT / "images" / split / new_name
        )

        (OUTPUT / "labels" / split /
         (Path(new_name).stem + ".txt")).write_text(
            "\n".join(output_lines) + "\n"
        )

        copied += 1

    print(
        f"NEW {split}: {copied} images | "
        f"Annotations: {dict(counts)}"
    )


# ==========================================
# RUN MERGING
# ==========================================

for split, source_splits in SPLITS.items():

    old_split, new_split = source_splits

    print(f"\n========== {split.upper()} ==========")

    merge_old_dataset(old_split)

    merge_new_dataset(split, new_split)


# ==========================================
# CREATE DATA YAML
# ==========================================

yaml_content = """path: E:/yolo/ppe_detection/datasets/PPE_COMBINED_MERGED
train: images/train
val: images/val
test: images/test

nc: 5

names:
  0: gloves
  1: helmet
  2: mask
  3: safety vest
  4: shoe
"""

(OUTPUT / "data.yaml").write_text(
    yaml_content, encoding="utf-8"
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n================================")
print("PPE DATASET MERGING COMPLETED")
print("================================")

for split in SPLITS:

    images = list(
        (OUTPUT / "images" / split).iterdir()
    )

    labels = list(
        (OUTPUT / "labels" / split).glob("*.txt")
    )

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))

print("\nFinal classes:", CLASS_NAMES)
print("Dataset:", OUTPUT)
print("YAML:", OUTPUT / "data.yaml")
