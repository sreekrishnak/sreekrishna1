
import os
import io
import base64
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch

from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024


# ==========================================
# YOLO MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "best.pt"

DEVICE = "cpu"

CONFIDENCE = 0.25

IMAGE_SIZE = 640

torch.set_num_threads(2)

# Detect PPE classes 0-4
ALLOWED_CLASSES = {
    0: "gloves",
    1: "helmet",
    2: "mask",
    3: "safety vest",
    4: "shoe"
}


# ==========================================
# LOAD YOLO MODEL
# ==========================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"YOLO model not found: {MODEL_PATH}"
    )

print("Loading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("YOLO model loaded successfully!")


# ==========================================
# HOME ROUTE
# ==========================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "PPE Detection API is running",
        "model": "YOLO26m",
        "device": DEVICE
    })


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "status": "healthy",
        "model_loaded": model is not None
    })


# ==========================================
# PPE DETECTION ROUTE
# ==========================================

@app.route("/detect", methods=["POST"])
def detect():

    try:

        # Check image upload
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

        # Read image bytes
        image_bytes = file.read()

        if not image_bytes:

            return jsonify({
                "success": False,
                "error": "Empty image file"
            }), 400

        # Decode image
        image_array = np.frombuffer(
            image_bytes,
            np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:

            return jsonify({
                "success": False,
                "error": "Invalid image format"
            }), 400

        # ==================================
        # YOLO PREDICTION
        # ==================================

        results = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            device=DEVICE,
            verbose=False
        )

        result = results[0]

        detections = []

        class_counts = Counter()

        # ==================================
        # EXTRACT DETECTIONS
        # ==================================

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())

                # Ignore glasses and cap
                if class_id not in ALLOWED_CLASSES:
                    continue

                class_name = ALLOWED_CLASSES[class_id]

                confidence = float(
                    box.conf[0].item()
                ) * 100

                coordinates = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .tolist()
                )

                x1, y1, x2, y2 = map(
                    int, coordinates
                )

                detections.append({

                    "class": class_name,

                    "class_id": class_id,

                    "confidence": round(
                        confidence, 2
                    ),

                    "box": {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }

                })

                class_counts[class_name] += 1

        # ==================================
        # GENERATE ANNOTATED IMAGE
        # ==================================

        annotated_image = result.plot()

        # Encode image as JPEG
        success, buffer = cv2.imencode(
            ".jpg",
            annotated_image,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not success:

            return jsonify({
                "success": False,
                "error": "Unable to encode result image"
            }), 500

        # Convert to Base64
        image_base64 = base64.b64encode(
            buffer.tobytes()
        ).decode("utf-8")

        image_data = (
            "data:image/jpeg;base64,"
            + image_base64
        )

        # ==================================
        # API RESPONSE
        # ==================================

        return jsonify({

            "success": True,

            "image": image_data,

            "total_detections": len(detections),

            "detections": detections,

            "class_counts": dict(class_counts),

            "classes": list(ALLOWED_CLASSES.values()),

            "device": DEVICE

        }), 200

    except Exception as e:

        print("Detection Error:", str(e))

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({

        "success": False,

        "error": "Image size must be less than 4 MB"

    }), 413


# ==========================================
# LOCAL EXECUTION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
