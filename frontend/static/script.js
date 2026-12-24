const API_URL = "https://sree-krishna-ppe-detectionfrom-flask.onrender.com";
// ==========================================
// PPE VISION AI - FRONTEND
// YOLO26m + FLASK
// ==========================================

// API CONFIGURATION
// For separately hosted Flask backend, enter its URL here.
// Example: https://your-backend.example.com
const API_BASE_URL = "http://127.0.0.1:5000";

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

// ==========================================
// STATUS MESSAGE
// ==========================================

function updateStatus(message) {
    statusText.textContent = message;
}

// ==========================================
// IMAGE PREVIEW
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

    const imageURL = URL.createObjectURL(file);

    previewImage.src = imageURL;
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
// DISPLAY DETECTION RESULTS
// ==========================================

function displayResults(data) {

    const detections = data.detections || [];

    // Annotated image
    resultImage.src = data.image;
    resultImage.style.display = "block";

    placeholder.style.display = "none";

    // Download image
    downloadButton.href = data.image;
    downloadButton.style.display = "inline-block";

    // Total detections
    totalElement.textContent =
        data.total_detections ?? detections.length;

    // Unique PPE categories
    const uniqueClasses = [
        ...new Set(detections.map(item => item.class))
    ];

    categoriesElement.textContent = uniqueClasses.length;

    // Average confidence
    const averageConfidence = detections.length
        ? detections.reduce(
            (sum, item) => sum + Number(item.confidence), 0
        ) / detections.length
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
        name.textContent = item.class;

        const confidence = document.createElement("p");
        confidence.textContent =
            "Confidence: " + item.confidence + "%";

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

    updateStatus("Detecting PPE... Please wait.");

    try {

        const formData = new FormData();

        formData.append("image", selectedImage);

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
                data.error || "PPE detection failed."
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

        updateStatus("Error: " + error.message);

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
