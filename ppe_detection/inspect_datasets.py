import os
import json

BASE = r"E:\yolo"

DATASETS = [
    os.path.join(BASE, "ppe_dataset-Folder- ppe_dataset_2- Job 2.coco"),
    os.path.join(BASE, "ppe_dataset-Uploaded on 12-08-26 at 3-47 pm- Job 2.coco"),
    os.path.join(BASE, "PPE.v9-v5.coco"),
    os.path.join(BASE, "ppe_v2_temp")
]

for dataset in DATASETS:
    print("\n" + "=" * 60)
    print("DATASET:", os.path.basename(dataset))

    total_images = 0
    total_annotations = 0

    for split in ["train", "valid", "test"]:
        split_path = os.path.join(dataset, split)

        if not os.path.isdir(split_path):
            continue

        image_count = 0

        for f in os.listdir(split_path):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                image_count += 1

        print("\nSPLIT:", split)
        print("Images:", image_count)

        total_images += image_count

        for filename in os.listdir(split_path):
            if filename.endswith(".json"):
                path = os.path.join(split_path, filename)

                with open(path, "r", encoding="utf-8") as file:
                    data = json.load(file)

                categories = data.get("categories", [])
                annotations = data.get("annotations", [])

                print("JSON:", filename)
                print("JSON images:", len(data.get("images", [])))
                print("Annotations:", len(annotations))

                total_annotations += len(annotations)

                print("CLASSES:")

                for category in categories:
                    print(category["id"], "->", category["name"])

    print("\nTOTAL IMAGES:", total_images)
    print("TOTAL ANNOTATIONS:", total_annotations)

print("\nINSPECTION COMPLETED")