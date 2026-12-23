
import os
import io
import base64
from collections import Counter

import cv2
import numpy as np

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from ultralytics import YOLO


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

# ==========================================
# PPE CLASS NAMES
# ==========================================

PPE_CLASSES = {
    0: "Gloves",
    1: "Helmet",
    2: "Mask",
    3: "Safety Vest",
    4: "Shoe"
}

# ==========================================
# LOAD YOLO MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)

print("===================================")
print("PPE DETECTION MODEL LOADED")
print("MODEL CLASSES:", model.names)
print("NUMBER OF CLASSES:", len(model.names))
print("===================================")


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


# ==========================================
# API STATUS
# ==========================================

@app.route("/health", methods=["GET"])
@app.route("/api", methods=["GET"])
def health():
    return jsonify({
        "success": True,
        "message": "PPE Detection API is running",
        "model": "YOLO26m",
        "device": "cpu",
        "classes": PPE_CLASSES
    })


# ==========================================
# PPE DETECTION
# ==========================================

@app.route("/detect", methods=["POST"])
def detect():

    try:

        if "image" not in request.files:
            return jsonify({
                "success": False,
                "message": "No image uploaded"
            }), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({
                "success": False,
                "message": "Please select an image"
            }), 400

        # Read uploaded image
        image_bytes = image_file.read()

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
                "message": "Invalid image file"
            }), 400

        # ==================================
        # RUN YOLO DETECTION
        # ==================================

        results = model.predict(
            source=image,
            conf=0.15,
            iou=0.45,
            imgsz=640,
            verbose=False
        )

        result = results[0]

        detections = []
        class_counts = Counter()

        # ==================================
        # PROCESS ALL DETECTIONS
        # ==================================

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())

                confidence = float(
                    box.conf[0].item()
                )

                # Use the actual model class name
                class_name = model.names.get(
                    class_id,
                    f"Class {class_id}"
                )

                class_name = str(class_name)

                # Bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(
                        confidence * 100, 2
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
        # ANNOTATED IMAGE
        # ==================================

        annotated_image = result.plot()

        success, buffer = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:
            raise ValueError(
                "Could not encode annotated image"
            )

        image_base64 = base64.b64encode(
            buffer
        ).decode("utf-8")

        # ==================================
        # CLASS SUMMARY
        # ==================================

        summary = {
            class_name: class_counts.get(
                class_name, 0
            )
            for class_name in PPE_CLASSES.values()
        }

        # ==================================
        # API RESPONSE
        # ==================================

        return jsonify({

            "success": True,

            "message": "PPE detection completed",

            "model": "YOLO26m",

            "total_detections": len(detections),

            "detections": detections,

            "class_counts": summary,

            "annotated_image": (
                "data:image/jpeg;base64,"
                + image_base64
            )

        })

    except Exception as e:

        print("DETECTION ERROR:", str(e))

        return jsonify({
            "success": False,
            "message": str(e)
        }), 500


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "message": "Image size must be below 4 MB"
    }), 413


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
