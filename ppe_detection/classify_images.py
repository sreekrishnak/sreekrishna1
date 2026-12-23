
from ultralytics import YOLO
from pathlib import Path
import shutil
import torch

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(r"E:\yolo\ppe_detection")

INPUT_FOLDER = BASE_DIR / "input_images"
TRUE_FOLDER = BASE_DIR / "TRUE"
FALSE_FOLDER = BASE_DIR / "FALSE"

# ==========================================
# 2. AUTOMATICALLY FIND BEST.PT
# ==========================================

print("\nSearching for trained YOLO model...")

model_files = list(
    (BASE_DIR / "runs").rglob("best.pt")
)

if not model_files:
    raise FileNotFoundError(
        "No best.pt found inside the runs folder!"
    )

# Select the most recently modified model
MODEL_PATH = max(
    model_files,
    key=lambda p: p.stat().st_mtime
)

print("Model found:", MODEL_PATH)

# ==========================================
# 3. LOAD YOLO MODEL
# ==========================================

print("\nLoading YOLO26m model...")

model = YOLO(str(MODEL_PATH))

if torch.cuda.is_available():
    DEVICE = 0
    print("GPU:", torch.cuda.get_device_name(0))
else:
    DEVICE = "cpu"
    print("GPU unavailable. Using CPU.")

# ==========================================
# 4. CREATE FOLDERS
# ==========================================

INPUT_FOLDER.mkdir(exist_ok=True)
TRUE_FOLDER.mkdir(exist_ok=True)
FALSE_FOLDER.mkdir(exist_ok=True)

# ==========================================
# 5. CONFIDENCE THRESHOLD
# ==========================================

CONFIDENCE_THRESHOLD = 0.90

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
]

# ==========================================
# 6. PROCESS IMAGES
# ==========================================

images = [
    file for file in INPUT_FOLDER.iterdir()
    if file.is_file()
    and file.suffix.lower() in IMAGE_EXTENSIONS
]

if not images:
    print("\nNo images found in input_images folder!")
    print("Please add images and run again.")
    raise SystemExit

true_count = 0
false_count = 0

print("\nStarting PPE detection...")
print("=" * 50)

for image_path in images:

    results = model.predict(
        source=str(image_path),
        conf=0.01,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    # Get detection confidence values
    if result.boxes is not None and len(result.boxes) > 0:

        confidences = result.boxes.conf.tolist()
        highest_confidence = max(confidences)

    else:
        highest_confidence = 0.0

    confidence_percentage = highest_confidence * 100

    # ======================================
    # 7. TRUE / FALSE CLASSIFICATION
    # ======================================

    if highest_confidence >= CONFIDENCE_THRESHOLD:

        destination = TRUE_FOLDER
        true_count += 1
        status = "TRUE"

    else:

        destination = FALSE_FOLDER
        false_count += 1
        status = "FALSE"

    # Copy original image
    shutil.copy2(
        image_path,
        destination / image_path.name
    )

    print(
        f"{image_path.name} | "
        f"Confidence: {confidence_percentage:.2f}% | "
        f"Result: {status}"
    )

# ==========================================
# 8. FINAL REPORT
# ==========================================

print("\n" + "=" * 50)
print("PPE CLASSIFICATION COMPLETED")
print("=" * 50)

print("Total images:", len(images))
print("TRUE images:", true_count)
print("FALSE images:", false_count)

print("\nTRUE folder:", TRUE_FOLDER)
print("FALSE folder:", FALSE_FOLDER)

print("\nAll images classified successfully!")
