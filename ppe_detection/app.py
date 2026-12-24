import os
import io
import base64

from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
from PIL import Image


app = Flask(__name__)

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

# =====================================
# MODEL CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)

# Your original seven-class model:
# 0 gloves
# 1 helmet
# 2 mask
# 3 safety vest
# 4 shoe
# 5 glasses
# 6 cap

ALLOWED_CLASSES = [0, 1, 2, 3, 4]

CLASS_NAMES = {
    0: "gloves",
    1: "helmet",
    2: "mask",
    3: "safety vest",
    4: "shoe"
}


# =====================================
# HEALTH CHECK
# =====================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "message": "SafeVision AI PPE Detection API is running",
        "model": "YOLO26m",
        "device": "cpu"
    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "status": "healthy"
    })


# =====================================
# PPE DETECTION
# =====================================

@app.route("/detect", methods=["POST"])
def detect():

    try:

        if "file" not in request.files:

            return jsonify({
                "success": False,
                "error": "No image uploaded"
            }), 400

        file = request.files["file"]

        if file.filename == "":

            return jsonify({
                "success": False,
                "error": "No image selected"
            }), 400

        image = Image.open(file.stream).convert("RGB")

        # YOLO PREDICTION

        results = model.predict(
            source=image,
            conf=0.25,
            imgsz=640,
            device="cpu",
            classes=ALLOWED_CLASSES,
            verbose=False
        )

        result = results[0]

        # GET DETECTIONS

        detections = []

        for box in result.boxes:

            class_id = int(box.cls[0])

            confidence = float(box.conf[0])

            detections.append({

                "class_id": class_id,

                "class_name": CLASS_NAMES.get(
                    class_id,
                    "unknown"
                ),

                "confidence": round(confidence, 4)

            })

        # DRAW BOUNDING BOXES

        annotated_image = result.plot()

        # CONVERT IMAGE TO BASE64

        import cv2

        success, encoded_image = cv2.imencode(
            ".jpg",
            annotated_image
        )

        if not success:

            raise RuntimeError(
                "Unable to encode detection image"
            )

        image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        return jsonify({

            "success": True,

            "detections": detections,

            "total_detections": len(detections),

            "annotated_image":
                "data:image/jpeg;base64," + image_base64

        })

    except Exception as e:

        app.logger.exception("Detection failed")

        return jsonify({

            "success": False,

            "error": str(e)

        }), 500


# =====================================
# START SERVER
# =====================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000))
    )