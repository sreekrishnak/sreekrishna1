
import shutil
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# PPE IMAGE CLASSIFICATION USING YOLO26m
# ==========================================

BASE = Path(r"E:\yolo\ppe_detection")

# Dataset location
INPUT_FOLDER = BASE / "datasets" / "PPE_COMBINED" / "images"

# Output folders
TRUE_FOLDER = BASE / "TRUE"
FALSE_FOLDER = BASE / "FALSE"

# Trained model
MODEL_PATH = (
    BASE / "runs" / "detect" / "runs" /
    "ppe_yolo26m_gpu" / "weights" / "best.pt"
)

# Confidence threshold
THRESHOLD = 0.80

# Image extensions
EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}

# ==========================================
# CREATE OUTPUT FOLDERS
# ==========================================

TRUE_FOLDER.mkdir(parents=True, exist_ok=True)
FALSE_FOLDER.mkdir(parents=True, exist_ok=True)

# ==========================================
# CHECK MODEL AND DATASET
# ==========================================

if not MODEL_PATH.exists():
    print("ERROR: YOLO26m model not found!")
    print(MODEL_PATH)
    raise SystemExit

if not INPUT_FOLDER.exists():
    print("ERROR: PPE dataset folder not found!")
    print(INPUT_FOLDER)
    raise SystemExit

# ==========================================
# LOAD MODEL
# ==========================================

print("=" * 50)
print("PPE IMAGE CLASSIFICATION")
print("=" * 50)

print("\nLoading YOLO26m model...")

model = YOLO(str(MODEL_PATH))

# ==========================================
# FIND ALL IMAGES
# ==========================================

images = []

for split in ["train", "val", "test"]:

    split_folder = INPUT_FOLDER / split

    if split_folder.exists():

        split_images = [
            p for p in split_folder.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        ]

        print(f"{split.upper()} images: {len(split_images)}")

        images.extend(split_images)

print("\nTOTAL IMAGES FOUND:", len(images))

if not images:
    print("ERROR: No images found!")
    raise SystemExit

# ==========================================
# PROCESS IMAGES
# ==========================================

true_count = 0
false_count = 0
error_count = 0

print("\nStarting GPU detection...")
print("Confidence threshold: 80%")
print("=" * 50)

for index, image_path in enumerate(images, 1):

    try:

        results = model.predict(
            source=str(image_path),
            conf=0.01,
            device=0,
            verbose=False
        )

        max_confidence = 0.0

        for result in results:

            if result.boxes is not None and len(result.boxes) > 0:

                confidence = float(
                    result.boxes.conf.max().item()
                )

                max_confidence = max(
                    max_confidence,
                    confidence
                )

        # Classification
        if max_confidence >= THRESHOLD:

            destination = TRUE_FOLDER
            true_count += 1
            status = "TRUE"

        else:

            destination = FALSE_FOLDER
            false_count += 1
            status = "FALSE"

        # Preserve original filename and dataset split
        relative_path = image_path.relative_to(INPUT_FOLDER)

        output_folder = destination / relative_path.parent
        output_folder.mkdir(parents=True, exist_ok=True)

        shutil.copy2(
            image_path,
            output_folder / image_path.name
        )

        print(
            f"[{index}/{len(images)}] "
            f"{status} | "
            f"{max_confidence * 100:.2f}% | "
            f"{image_path.name}"
        )

    except Exception as error:

        error_count += 1

        print(
            f"ERROR [{index}/{len(images)}] "
            f"{image_path.name}: {error}"
        )

# ==========================================
# FINAL REPORT
# ==========================================

print("\n")
print("=" * 50)
print("CLASSIFICATION COMPLETED")
print("=" * 50)

print("Total images found :", len(images))
print("TRUE images        :", true_count)
print("FALSE images       :", false_count)
print("Processing errors  :", error_count)

print("\nTRUE folder:")
print(TRUE_FOLDER)

print("\nFALSE folder:")
print(FALSE_FOLDER)

print("\nTOTAL CHECK:")
print(true_count + false_count + error_count)

print("=" * 50)

