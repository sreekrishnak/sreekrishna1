import torch
from ultralytics import YOLO
from pathlib import Path

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available!")

    print("PPE YOLO26m GPU TRAINING")
    print("GPU:", torch.cuda.get_device_name(0))

    DATA = "datasets/PPE_COMBINED/data.yaml"

    if not Path(DATA).exists():
        raise FileNotFoundError("Dataset YAML not found!")

    model = YOLO("yolo26m.pt")

    results = model.train(
        data=DATA,
        epochs=100,
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        patience=20,
        amp=True,
        cache=False,
        save=True,
        plots=True,
        project="runs",
        name="ppe_yolo26m_gpu",
        exist_ok=True
    )

    print("Training completed!")

if __name__ == "__main__":
    main()