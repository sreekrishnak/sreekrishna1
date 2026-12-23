from ultralytics import YOLO

print("Loading YOLO26m model...")

model = YOLO("yolo26m.pt")

print("YOLO26m loaded successfully!")

print("Model task:", model.task)
print("Model type:", type(model).__name__)