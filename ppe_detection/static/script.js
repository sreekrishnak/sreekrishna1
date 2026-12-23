
// ==========================================
// PPE DETECTION SYSTEM - FRONTEND
// YOLO26m + RENDER API
// ==========================================

// Render backend URL
const API_URL = "https://sree-krishna-ppe-detectionfrom-flask.onrender.com";

// HTML elements
const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const detectButton = document.getElementById("detectButton");
const statusText = document.getElementById("status");

const resultImage = document.getElementById("resultImage");
const results = document.getElementById("results");
const totalDetections = document.getElementById("totalDetections");
const classTypes = document.getElementById("classTypes");
const detectionList = document.getElementById("detectionList");

// Maximum image size: 4 MB
const MAX_FILE_SIZE = 4 * 1024 * 1024;

// Store selected image
let selectedFile = null;


// ==========================================
// SHOW STATUS MESSAGE
// ==========================================

function showStatus(message, type) {
    statusText.textContent = message;
    statusText.className = "status " + type;
}


// ==========================================
// IMAGE INPUT CHANGE
// ==========================================

imageInput.addEventListener("change", function () {

    const file = imageInput.files[0];

    if (!file) {
        return;
    }

    // Check image format
    if (!file.type.startsWith("image/")) {
        showStatus("Please select a valid image.", "error");
        imageInput.value = "";
        return;
    }

    // Check image size
    if (file.size > MAX_FILE_SIZE) {
        showStatus("Image size must be less than 4 MB.", "error");
        imageInput.value = "";
        return;
    }

    selectedFile = file;

    // Preview selected image
    const reader = new FileReader();

    reader.onload = function (event) {
        previewImage.src = event.target.result;
        previewImage.classList.remove("hidden");
    };

    reader.readAsDataURL(file);

    // Reset previous results
    resultImage.src = "";
    resultImage.classList.add("hidden");

    results.classList.add("hidden");

    showStatus("Image uploaded successfully. Click Detect PPE.", "success");
});


// ==========================================
// DETECT BUTTON
// ==========================================

detectButton.addEventListener("click", async function () {

    if (!selectedFile) {
        showStatus("Please upload an image first.", "error");
        return;
    }

    // Disable button during detection
    detectButton.disabled = true;
    detectButton.textContent = "Detecting...";

    showStatus("Processing image. Please wait...", "loading");

    try {

        // Create form data
        const formData = new FormData();

        formData.append("image", selectedFile);

        // Send image to Render backend
        const response = await fetch(`${API_URL}/detect`, {
            method: "POST",
            body: formData
        });

        // Convert response to JSON
        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Detection failed.");
        }

        // Display detection results
        displayResults(data);

        showStatus("PPE detection completed successfully!", "success");

    } catch (error) {

        console.error("Detection Error:", error);

        showStatus(
            "Error: " + error.message +
            " Please try again.",
            "error"
        );

    } finally {

        // Enable button again
        detectButton.disabled = false;
        detectButton.textContent = "Detect PPE";
    }
});


// ==========================================
// DISPLAY DETECTION RESULTS
// ==========================================

function displayResults(data) {

    const detections = data.detections || [];

    // Display annotated image
    if (data.image) {
        resultImage.src = data.image;
        resultImage.classList.remove("hidden");
    }

    // Total detections
    totalDetections.textContent = data.total_detections ?? detections.length;

    // Number of different detected classes
    classTypes.textContent = new Set(
        detections.map(item => item.class)
    ).size;

    // Clear previous detection list
    detectionList.innerHTML = "";

    // Check whether objects were detected
    if (detections.length === 0) {

        detectionList.innerHTML =
            "<p>No PPE objects detected in this image.</p>";

    } else {

        detections.forEach(function (item, index) {

            const detectionItem = document.createElement("div");

            detectionItem.className = "detection-item";

            const className = document.createElement("span");
            className.textContent = item.class || "Unknown";

            const confidence = document.createElement("span");

            const confidenceValue = Number(item.confidence || 0);

            confidence.textContent =
                (confidenceValue * 100).toFixed(2) + "%";

            detectionItem.appendChild(className);
            detectionItem.appendChild(confidence);

            detectionList.appendChild(detectionItem);
        });
    }

    // Show results section
    results.classList.remove("hidden");
}


// ==========================================
// CHECK BACKEND CONNECTION
// ==========================================

async function checkBackend() {

    try {

        const response = await fetch(`${API_URL}/health`);

        if (!response.ok) {
            throw new Error("Backend is not responding.");
        }

        const data = await response.json();

        if (data.success) {
            console.log("PPE Backend Connected Successfully!");
            console.log("Model:", data.model || "YOLO26m");
        } else {
            console.warn("Backend responded, but reports an issue.");
        }

    } catch (error) {

        console.error("Backend Connection Error:", error);

        showStatus(
            "Backend is unavailable. Please try again later.",
            "error"
        );
    }
}


// ==========================================
// INITIALIZE APPLICATION
// ==========================================

document.addEventListener("DOMContentLoaded", function () {

    console.log("PPE Detection System Started");

    checkBackend();
});
