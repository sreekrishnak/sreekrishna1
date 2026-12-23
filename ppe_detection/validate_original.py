from ultralytics import YOLO

def main():
    model = YOLO(r"E:\yolo\ppe_detection\best.pt")

    print("\n========== PPE_COMBINED VALIDATION ==========")

    results = model.val(
        data=r"E:\yolo\ppe_detection\datasets\PPE_COMBINED\data.yaml",
        split="test",
        imgsz=640,
        batch=2,
        device=0,
        workers=0,
        plots=True
    )

    print("\n========== FINAL RESULTS ==========")
    print("Precision:", results.box.mp)
    print("Recall:", results.box.mr)
    print("mAP50:", results.box.map50)
    print("mAP50-95:", results.box.map)

if __name__ == "__main__":
    main()
