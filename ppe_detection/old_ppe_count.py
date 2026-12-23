from pathlib import Path
from collections import Counter

dataset = Path(r"E:\yolo\ppe_detection\ppe_dataset_combined")

classes = {
    0: "Gloves",
    1: "Helmet",
    2: "Mask",
    3: "Safety Vest",
    4: "Shoe"
}

total = Counter()

for split in ["train", "val", "test"]:

    label_folder = dataset / "labels" / split
    counts = Counter()

    if not label_folder.exists():
        print(f"Missing folder: {label_folder}")
        continue

    for file in label_folder.glob("*.txt"):
        with open(file, "r") as f:
            for line in f:
                values = line.strip().split()

                if values:
                    class_id = int(values[0])

                    if class_id in classes:
                        counts[class_id] += 1

    print(f"\n========== {split.upper()} ==========")

    for cid, name in classes.items():
        print(f"{name}: {counts[cid]}")

    total.update(counts)

print("\n========== FINAL TOTAL ==========")

for cid, name in classes.items():
    print(f"{name}: {total[cid]}")

print("\nTOTAL ANNOTATIONS:", sum(total.values()))