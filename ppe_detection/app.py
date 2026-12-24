
import os
import io
import base64
from pathlib import Path

import cv2
import numpy as np

from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO

# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)
@app.route("/health", methods=["GET"])
def health():
    return {
        "success": True,
        "message": "PPE Detection API is healthy"
    }, 200

CORS(
    app,
    resources={
        r"/*": {
            "origins": [
                "https://sreekrishna1.vercel.app"
            ]
        }
    }
)

app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024

# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"

CLASS_NAMES = {
    0: "gloves",
    1: "helmet",
    2: "mask",
    3: "safety vest",
    4: "shoe"
}

CONFIDENCE_THRESHOLD = 0.25

# Load model
try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))
    print("YOLO26m model loaded successfully!")

except Exception as e:
    model = None
    print(f"Model loading error: {e}")


# ==========================================
# HOME / HEALTH CHECK
# ==========================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "message": "SafeVision AI PPE Detection API is running",
        "model": "YOLO26m",
        "device": "cpu"
    }), 200


# ==========================================
# PPE DETECTION API
# ==========================================

@app.route("/detect", methods=["POST", "OPTIONS"])
def detect():

    try:

        # Check model
        if model is None:
            return jsonify({
                "success": False,
                "error": "YOLO model is not loaded"
            }), 500

        # Check uploaded image
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image uploaded. Use field name 'image'."
            }), 400

        image_file = request.files["image"]

        if image_file.filename == "":
            return jsonify({
                "success": False,
                "error": "Please select an image"
            }), 400

        # Read image
        image_bytes = image_file.read()

        if not image_bytes:
            return jsonify({
                "success": False,
                "error": "Uploaded image is empty"
            }), 400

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

        # ======================================
        # RUN YOLO DETECTION
        # ======================================

        results = model.predict(
            source=image,
            conf=CONFIDENCE_THRESHOLD,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # ======================================
        # EXTRACT DETECTIONS
        # ======================================

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())

                coordinates = (
                    box.xyxy[0]
                    .cpu()
                    .numpy()
                    .astype(int)
                    .tolist()
                )

                class_name = CLASS_NAMES.get(
                    class_id,
                    result.names.get(class_id, f"class_{class_id}")
                )

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "name": class_name,
                    "confidence": round(confidence, 4),
                    "box": coordinates
                })

        # ======================================
        # GENERATE ANNOTATED IMAGE
        # ======================================

        annotated_image = result.plot()

        success, encoded_image = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:
            return jsonify({
                "success": False,
                "error": "Could not encode detected image"
            }), 500

        image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        # ======================================
        # RETURN JSON RESPONSE
        # ======================================

        return jsonify({
            "success": True,
            "message": "PPE detection completed successfully",
            "model": "YOLO26m",
            "device": "cpu",
            "total_detections": len(detections),
            "detections": detections,
            "image": image_base64,
            "image_base64": image_base64
        }), 200

    except Exception as e:

        app.logger.exception("Detection error")

        return jsonify({
            "success": False,
            "error": str(e),
            "message": "PPE detection failed"
        }), 500


# ==========================================
# FILE SIZE ERROR HANDLER
# ==========================================

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "Image size exceeds 4 MB limit"
    }), 413


# ==========================================
# GLOBAL ERROR HANDLER
# ==========================================

@app.errorhandler(500)
def internal_server_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
