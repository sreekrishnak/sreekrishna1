
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from pathlib import Path
import torch
import cv2
import numpy as np
import base64
import os

# ==========================================
# FLASK APPLICATION
# ==========================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_PATH = BASE_DIR / "best.pt"

if not MODEL_PATH.exists():
    raise FileNotFoundError("best.pt model not found")

DEVICE = "cpu"

torch.set_num_threads(2)

print("=" * 40)
print("PPE DETECTION SYSTEM")
print("=" * 40)

print("Device:", DEVICE)
print("Model:", MODEL_PATH)

# Load YOLO26m model
model = YOLO(str(MODEL_PATH))

print("Model loaded successfully")
print("Model classes:", model.names)

# ==========================================
# PPE CLASSES
# ==========================================

ALLOWED_CLASSES = {
    0: "gloves",
    1: "helmet",
    2: "mask",
    3: "safety vest",
    4: "shoe"
}

# ==========================================
# IMAGE CONFIGURATION
# ==========================================

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "webp"
}


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# PPE DETECTION
# ==========================================

@app.route("/detect", methods=["POST"])
def detect():

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No image selected"
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "success": False,
            "error": "Invalid image format"
        }), 400

    try:

        # Read image
        image_bytes = file.read()

        if not image_bytes:

            return jsonify({
                "success": False,
                "error": "Empty image"
            }), 400

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            return jsonify({
                "success": False,
                "error": "Invalid image"
            }), 400

        # ==================================
        # YOLO26m PREDICTION
        # ==================================

        results = model.predict(
            source=image,
            imgsz=640,
            conf=0.25,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        # ==================================
        # FILTER FIVE PPE CLASSES
        # ==================================

        detections = []

        annotated_image = image.copy()

        for box in result.boxes:

            class_id = int(box.cls[0])

            # Ignore glasses and cap
            if class_id not in ALLOWED_CLASSES:
                continue

            confidence = float(box.conf[0])

            class_name = ALLOWED_CLASSES[class_id]

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # Draw bounding box
            cv2.rectangle(
                annotated_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Detection label
            label = "{}: {:.1f}%".format(
                class_name,
                confidence * 100
            )

            cv2.putText(
                annotated_image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            detections.append({

                "class": class_name,

                "class_id": class_id,

                "confidence": round(
                    confidence * 100,
                    2
                ),

                "box": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }

            })

        # ==================================
        # ENCODE RESULT IMAGE
        # ==================================

        success, encoded_image = cv2.imencode(
            ".jpg",
            annotated_image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        if not success:

            raise RuntimeError("Image encoding failed")

        image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        image_data = (
            "data:image/jpeg;base64,"
            + image_base64
        )

        # ==================================
        # CLASS COUNTS
        # ==================================

        class_counts = {
            name: 0
            for name in ALLOWED_CLASSES.values()
        }

        for detection in detections:

            class_counts[detection["class"]] += 1

        # ==================================
        # JSON RESPONSE
        # ==================================

        return jsonify({

            "success": True,

            "image": image_data,

            "total_detections": len(detections),

            "detections": detections,

            "class_counts": class_counts,

            "classes": list(
                ALLOWED_CLASSES.values()
            ),

            "device": DEVICE

        })

    except Exception as error:

        print("Detection error:", str(error))

        return jsonify({

            "success": False,

            "error": "Detection failed"

        }), 500


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error": "Image exceeds 4 MB"

    }), 413


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health")
def health():

    return jsonify({

        "status": "running",

        "project": "YOLO26m PPE Detection",

        "device": DEVICE,

        "model_loaded": model is not None,

        "classes": list(
            ALLOWED_CLASSES.values()
        )

    })


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
