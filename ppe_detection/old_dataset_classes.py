import zipfile
import json
from collections import Counter

zip_path = r"E:\yolo\Personal Protective Equipment - Combined Model.v8i.coco.zip"

total_counts = Counter()
split_counts = {}

with zipfile.ZipFile(zip_path, "r") as z:

    for file in z.namelist():

        if file.endswith("_annotations.coco.json"):

            split = file.split("/")[0]

            with z.open(file) as f:
                data = json.load(f)

            counts = Counter()

            category_names = {
                c["id"]: c["name"]
                for c in data["categories"]
            }

            for annotation in data["annotations"]:
                counts[annotation["category_id"]] += 1

            split_counts[split] = counts
            total_counts.update(counts)

            print(f"\n{split.upper()}")

            for cid, name in category_names.items():
                print(f"{name}: {counts[cid]}")

print("\n========== OLD DATASET TOTAL ==========")

for cid, count in total_counts.items():
    print(f"{cid}: {count}")

print("\nTOTAL ANNOTATIONS:", sum(total_counts.values()))