from pathlib import Path

BASE = Path(r"E:\yolo\ppe_detection\datasets\PPE_COMBINED")

splits = ["train", "val", "test"]

counts = {}

for split in splits:
    folder = BASE / "images" / split
    counts[split] = len(list(folder.glob("*.*")))

total = sum(counts.values())

print("\n========== PPE_COMBINED SPLIT PERCENTAGE ==========")

for split in splits:
    percentage = (counts[split] / total) * 100

    name = {
        "train": "Training",
        "val": "Validation",
        "test": "Testing"
    }[split]

    print(f"{name:<15}: {counts[split]:>6} images | {percentage:.2f}%")

print("-" * 50)
print(f"{'Total':<15}: {total:>6} images | 100.00%")

