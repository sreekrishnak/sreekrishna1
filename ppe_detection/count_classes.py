
from pathlib import Path
from collections import Counter
import yaml

# Dataset configuration
yaml_path = Path("datasets/PPE_COMBINED/data.yaml")

with open(yaml_path, "r") as f:
    data = yaml.safe_load(f)

names = data["names"]
dataset_path = Path(data["path"])

if isinstance(names, dict):
    class_names = names
else:
    class_names = dict(enumerate(names))

total_counts = Counter()
split_counts = {}

for split in ["train", "val", "test"]:

    image_path = dataset_path / data[split]

    label_path = Path(
        str(image_path).replace("images", "labels")
    )

    counts = Counter()

    if label_path.exists():
        for file in label_path.rglob("*.txt"):
            with open(file, "r") as f:
                for line in f:
                    values = line.strip().split()

                    if values:
                        class_id = int(values[0])
                        counts[class_id] += 1

    split_counts[split] = counts
    total_counts.update(counts)

print("\n========== PPE ANNOTATION REPORT ==========")

for class_id, name in class_names.items():

    train = split_counts["train"][int(class_id)]
    val = split_counts["val"][int(class_id)]
    test = split_counts["test"][int(class_id)]
    total = total_counts[int(class_id)]

    print(f"\nClass: {name}")
    print(f"Train annotations : {train}")
    print(f"Validation        : {val}")
    print(f"Test annotations  : {test}")
    print(f"TOTAL             : {total}")

print("\n===========================================")
print("TOTAL ANNOTATIONS:", sum(total_counts.values()))
