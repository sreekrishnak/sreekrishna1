
// ==========================================
// PPE VISION AI - FRONTEND
// YOLO26m + FLASK + RENDER
// ==========================================

// CORRECT RENDER BACKEND URL
const API_BASE_URL =
    "https://sree-krishna-ppe-detectionfrom-flask.onrender.com";

const DETECT_ENDPOINT = `${API_BASE_URL}/detect`;

// ==========================================
// HTML ELEMENTS
// ==========================================

const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");
const detectButton = document.getElementById("detectButton");
const statusText = document.getElementById("status");

const totalElement = document.getElementById("total");
const categoriesElement = document.getElementById("categories");
const averageElement = document.getElementById("average");

const detectionsElement = document.getElementById("detections");
const placeholder = document.getElementById("placeholder");
const downloadButton = document.getElementById("downloadButton");
const dropArea = document.getElementById("dropArea");

// ==========================================
// VARIABLES
// ==========================================

const MAX_FILE_SIZE = 4 * 1024 * 1024;

let selectedImage = null;
let previewURL = null;

// ==========================================
// STATUS
// ==========================================

function updateStatus(message) {
    statusText.textContent = message;
}

// ==========================================
// IMAGE PREVIEW AND UPLOAD
// ==========================================

function handleImage(file) {

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        updateStatus("Please select a valid image.");
        return;
    }

    if (file.size > MAX_FILE_SIZE) {
        updateStatus("Image size must be less than 4 MB.");
        return;
    }

    selectedImage = file;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = URL.createObjectURL(file);

    previewImage.src = previewURL;
    previewImage.style.display = "block";

    resultImage.style.display = "none";
    placeholder.style.display = "flex";

    downloadButton.style.display = "none";

    totalElement.textContent = "0";
    categoriesElement.textContent = "0";
    averageElement.textContent = "0%";

    detectionsElement.innerHTML =
        "<p>No detections available yet.</p>";

    detectButton.disabled = false;

    updateStatus("Image uploaded successfully. Ready for detection.");
}

// File selection
imageInput.addEventListener("change", function () {
    handleImage(imageInput.files[0]);
});

// ==========================================
// DRAG AND DROP
// ==========================================

dropArea.addEventListener("dragover", function (event) {

    event.preventDefault();
    dropArea.classList.add("drag-over");

});

dropArea.addEventListener("dragleave", function () {

    dropArea.classList.remove("drag-over");

});

dropArea.addEventListener("drop", function (event) {

    event.preventDefault();

    dropArea.classList.remove("drag-over");

    const file = event.dataTransfer.files[0];

    handleImage(file);

});

// ==========================================
// DISPLAY RESULTS
// ==========================================

function displayResults(data) {

    const detections = data.detections || [];

    // Base64 annotated image
    const imageData = data.image || data.image_base64;

    if (imageData) {

        const imageSource = imageData.startsWith("data:")
            ? imageData
            : "data:image/jpeg;base64," + imageData;

        resultImage.src = imageSource;
        resultImage.style.display = "block";

        placeholder.style.display = "none";

        downloadButton.href = imageSource;
        downloadButton.download = "ppe-detection-result.jpg";
        downloadButton.style.display = "inline-block";

    }

    // Total detections
    totalElement.textContent =
        data.total_detections ?? detections.length;

    // Unique PPE categories
    const uniqueClasses = [
        ...new Set(
            detections.map(item =>
                item.class_name || item.name || item.class || "Unknown"
            )
        )
    ];

    categoriesElement.textContent = uniqueClasses.length;

    // Average confidence
    const averageConfidence = detections.length
        ? detections.reduce((sum, item) => {

            let confidence = Number(item.confidence);

            // Convert decimal confidence into percentage
            if (confidence <= 1) {
                confidence *= 100;
            }

            return sum + confidence;

        }, 0) / detections.length
        : 0;

    averageElement.textContent =
        averageConfidence.toFixed(2) + "%";

    // Detection details
    detectionsElement.innerHTML = "";

    if (detections.length === 0) {

        detectionsElement.innerHTML =
            "<p>No PPE objects detected.</p>";

        return;
    }

    detections.forEach(function (item) {

        const card = document.createElement("div");

        card.className = "detection-item";

        const name = document.createElement("h3");

        name.textContent =
            item.class_name || item.name || item.class || "Unknown";

        const confidence = document.createElement("p");

        let score = Number(item.confidence);

        if (score <= 1) {
            score *= 100;
        }

        confidence.textContent =
            "Confidence: " + score.toFixed(2) + "%";

        card.appendChild(name);
        card.appendChild(confidence);

        detectionsElement.appendChild(card);

    });

}

// ==========================================
// RUN PPE DETECTION
// ==========================================

async function detectPPE() {

    if (!selectedImage) {

        updateStatus("Please upload an image first.");
        return;

    }

    detectButton.disabled = true;

    updateStatus("Connecting to Render backend...");

    try {

        const formData = new FormData();

        // IMPORTANT: Must match Flask request.files["image"]
        formData.append("image", selectedImage);

        updateStatus("Uploading image to YOLO26m...");

        const response = await fetch(
            DETECT_ENDPOINT,
            {
                method: "POST",
                body: formData
            }
        );

        const data = await response.json();

        if (!response.ok || !data.success) {

            throw new Error(
                data.error || data.message ||
                "PPE detection failed."
            );

        }

        displayResults(data);

        updateStatus(
            "Detection completed successfully! " +
            data.total_detections + " objects detected."
        );

        console.log("PPE Detection Results:", data);

    } catch (error) {

        console.error("Detection Error:", error);

        updateStatus(
            "Upload/Detection Error: " + error.message
        );

    } finally {

        detectButton.disabled = false;

    }

}

// ==========================================
// BUTTON EVENT
// ==========================================

detectButton.addEventListener("click", detectPPE);

// ==========================================
// INITIALIZATION
// ==========================================

previewImage.style.display = "none";
resultImage.style.display = "none";
downloadButton.style.display = "none";

detectButton.disabled = true;

console.log("PPE Vision AI Frontend Loaded Successfully!");
console.log("Backend:", API_BASE_URL);
console.log("Detection endpoint:", DETECT_ENDPOINT);
