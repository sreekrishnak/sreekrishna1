import os
import json
import shutil
import hashlib
from pathlib import Path
from collections import Counter

BASE = Path(r"E:\yolo")

OUTPUT = Path(r"E:\yolo\ppe_detection\datasets\PPE_COMBINED")

DATASETS = [
    BASE / "ppe_dataset-Folder- ppe_dataset_2- Job 2.coco",
    BASE / "ppe_dataset-Uploaded on 12-08-26 at 3-47 pm- Job 2.coco",
    BASE / "PPE.v9-v5.coco",
    BASE / "ppe_v2_temp"
]

CLASSES = [
    "gloves",
    "helmet",
    "mask",
    "safety vest",
    "shoe",
    "glasses",
    "cap"
]

CLASS_MAP = {
    "gloves": 0,
    "glove": 0,

    "helmet": 1,
    "safety-helmet": 1,

    "mask": 2,

    "safety vest": 3,
    "safety-vest": 3,
    "vest": 3,

    "shoe": 4,
    "boots": 4,
    "boot": 4,

    "glass": 5,
    "glasses": 5,

    "cap": 6
}

SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "test": "test"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

for split in ["train", "val", "test"]:
    (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)

used_hashes = set()
used_names = set()

report = {
    split: {
        "images": 0,
        "annotations": 0,
        "classes": Counter(),
        "duplicates": 0,
        "invalid": 0
    }
    for split in ["train", "val", "test"]
}


def image_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def convert_bbox(bbox, width, height):

    x, y, w, h = bbox

    if width <= 0 or height <= 0:
        return None

    if w <= 0 or h <= 0:
        return None

    if x < 0 or y < 0:
        return None

    if x + w > width or y + h > height:
        return None

    xc = (x + w / 2) / width
    yc = (y + h / 2) / height

    nw = w / width
    nh = h / height

    return xc, yc, nw, nh


print("\nSTARTING DATASET MERGING\n")

for dataset_index, dataset in enumerate(DATASETS):

    print("\nPROCESSING:", dataset.name)

    if not dataset.exists():
        print("DATASET NOT FOUND:", dataset)
        continue

    for original_split, final_split in SPLIT_MAP.items():

        split_dir = dataset / original_split

        if not split_dir.exists():
            continue

        json_path = split_dir / "_annotations.coco.json"

        if not json_path.exists():
            print("Missing annotation:", json_path)
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        categories = {
            category["id"]: category["name"].strip().lower()
            for category in coco.get("categories", [])
        }

        annotations_by_image = {}

        for ann in coco.get("annotations", []):
            annotations_by_image.setdefault(
                ann["image_id"], []
            ).append(ann)

        for img in coco.get("images", []):

            image_id = img["id"]
            filename = img["file_name"]

            source_image = split_dir / filename

            if not source_image.exists():
                print("MISSING IMAGE:", source_image)
                report[final_split]["invalid"] += 1
                continue

            if source_image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                digest = image_hash(source_image)
            except OSError:
                report[final_split]["invalid"] += 1
                continue

            if digest in used_hashes:
                report[final_split]["duplicates"] += 1
                continue

            # Prevent the same image appearing in different splits.
            used_hashes.add(digest)

            width = img.get("width", 0)
            height = img.get("height", 0)

            if width <= 0 or height <= 0:
                report[final_split]["invalid"] += 1
                continue

            unique_name = (
                f"d{dataset_index}_{original_split}_"
                f"{Path(filename).stem}_{digest[:10]}"
            )

            image_destination = (
                OUTPUT / "images" / final_split /
                (unique_name + source_image.suffix.lower())
            )

            label_destination = (
                OUTPUT / "labels" / final_split /
                (unique_name + ".txt")
            )

            label_lines = []

            for ann in annotations_by_image.get(image_id, []):

                category_id = ann["category_id"]

                if category_id not in categories:
                    report[final_split]["invalid"] += 1
                    continue

                class_name = categories[category_id]

                if class_name not in CLASS_MAP:
                    continue

                new_class_id = CLASS_MAP[class_name]

                bbox = ann.get("bbox", [])

                if len(bbox) != 4:
                    report[final_split]["invalid"] += 1
                    continue

                converted = convert_bbox(
                    bbox, width, height
                )

                if converted is None:
                    report[final_split]["invalid"] += 1
                    continue

                xc, yc, bw, bh = converted

                label_lines.append(
                    f"{new_class_id} "
                    f"{xc:.6f} {yc:.6f} "
                    f"{bw:.6f} {bh:.6f}"
                )

                report[final_split]["annotations"] += 1
                report[final_split]["classes"][class_name] += 1

            shutil.copy2(source_image, image_destination)

            with open(label_destination, "w") as f:
                f.write("\n".join(label_lines))

            report[final_split]["images"] += 1


yaml_content = f"""path: {OUTPUT.as_posix()}
train: images/train
val: images/val
test: images/test

nc: 7

names:
"""

for i, name in enumerate(CLASSES):
    yaml_content += f"  {i}: '{name}'\n"

with open(OUTPUT / "data.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)


print("\n" + "=" * 60)
print("FINAL DATASET REPORT")
print("=" * 60)

for split, values in report.items():

    print("\n", split.upper())
    print("Images:", values["images"])
    print("Valid annotations:", values["annotations"])
    print("Duplicates:", values["duplicates"])
    print("Invalid:", values["invalid"])

    print("Class distribution:")

    for name in CLASSES:
        print(name, ":", values["classes"].get(name, 0))

print("\nTOTAL IMAGES:",
      sum(x["images"] for x in report.values()))

print("TOTAL ANNOTATIONS:",
      sum(x["annotations"] for x in report.values()))

print("\nDATASET YAML:", OUTPUT / "data.yaml")

print("\nDATASET MERGING COMPLETED")