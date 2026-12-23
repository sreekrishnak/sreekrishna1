
import torch
from ultralytics import YOLO
from pathlib import Path

# =====================================
# PPE YOLO26m GPU TRAINING
# =====================================

DATA = Path(
    r"E:\yolo\ppe_detection\datasets\PPE_COMBINED_MERGED\data.yaml"
)

PROJECT = Path(
    r"E:\yolo\ppe_detection\runs\ppe"
)

NAME = "YOLO26m_MERGED_5CLASS"

# =====================================
# CHECK GPU
# =====================================

print("=" * 50)
print("PPE YOLO26m GPU TRAINING")
print("=" * 50)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is not available!")

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA:", torch.version.cuda)

# =====================================
# CHECK DATASET
# =====================================

if not DATA.exists():
    raise FileNotFoundError(
        f"Dataset YAML not found: {DATA}"
    )

# Prevent overwriting an earlier training run

if (PROJECT / NAME).exists():
    raise FileExistsError(
        "Training output already exists. "
        "Choose a different training name."
    )

# =====================================
# LOAD YOLO26m
# =====================================

print("\nLoading YOLO26m pretrained model...")

model = YOLO("yolo26m.pt")

# =====================================
# START TRAINING
# =====================================

print("\nStarting GPU training...")

results = model.train(

    data=str(DATA),

    epochs=100,

    imgsz=640,

    batch=4,

    device=0,

    workers=2,

    patience=25,

    optimizer="auto",

    pretrained=True,

    amp=True,

    cache=False,

    save=True,

    save_period=10,

    plots=True,

    val=True,

    project=str(PROJECT),

    name=NAME,

    exist_ok=False,

    verbose=True
)

# =====================================
# TRAINING COMPLETED
# =====================================

print("\n" + "=" * 50)
print("YOLO26m TRAINING COMPLETED")
print("=" * 50)

print("Best model:")
print(PROJECT / NAME / "weights" / "best.pt")

print("Last model:")
print(PROJECT / NAME / "weights" / "last.pt")

print("\nGPU:", torch.cuda.get_device_name(0))
