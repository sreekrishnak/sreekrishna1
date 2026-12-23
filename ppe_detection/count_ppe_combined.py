from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(r"E:\yolo\ppe_detection\datasets\PPE_COMBINED")

classes = {
    0: "gloves",
    1: "helmet",
    2: "mask",
    3: "safety vest",
    4: "shoe",
    5: "glasses",
    6: "cap"
}

splits = ["train", "val", "test"]

grand_total = Counter()

print("\n========== PPE_COMBINED CLASS COUNTS ==========")

for split in splits:

    label_dir = BASE / "labels" / split
    counts = Counter()
    images_per_class = Counter()

    for file in label_dir.glob("*.txt"):

        found = set()

        with open(file, "r") as f:
            for line in f:
                parts = line.strip().split()

                if parts:
                    class_id = int(float(parts[0]))
                    counts[class_id] += 1
                    found.add(class_id)

        for class_id in found:
            images_per_class[class_id] += 1

    print(f"\n========== {split.upper()} ==========")
    print(f"{'Class':<18} {'Objects':<12} {'Images'}")

    for class_id, name in classes.items():
        print(f"{name:<18} {counts[class_id]:<12} {images_per_class[class_id]}")

    grand_total.update(counts)

print("\n========== OVERALL TOTAL ==========")
print(f"{'Class':<18} {'Objects'}")

for class_id, name in classes.items():
    print(f"{name:<18} {grand_total[class_id]}")

print("\nTotal annotations:", sum(grand_total.values()))
