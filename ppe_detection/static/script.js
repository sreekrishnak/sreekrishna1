
// ==========================================
// PPE DETECTION SYSTEM - FRONTEND
// YOLO26m + RENDER API
// ==========================================

// Render Backend API URL
const API_URL =
    "https://sree-krishna-ppe-detectionfrom-flask.onrender.com";

// ==========================================
// HTML ELEMENTS
// ==========================================

const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");
const detectButton = document.getElementById("detectButton");
const statusText = document.getElementById("status");

// Optional result elements
const resultsContainer = document.getElementById("results");
const totalDetections = document.getElementById("totalDetections");
const detectionList = document.getElementById("detectionList");

// ==========================================
// IMAGE UPLOAD AND PREVIEW
// ==========================================

if (imageInput) {

    imageInput.addEventListener("change", function () {

        const file = this.files[0];

        if (!file) return;

        // Validate image type
        if (!file.type.startsWith("image/")) {
            showStatus("Please select a valid image.", "error");
            this.value = "";
            return;
        }

        // Validate image size (4 MB)
        if (file.size > 4 * 1024 * 1024) {
            showStatus("Image size must be less than 4 MB.", "error");
            this.value = "";
            return;
        }

        const reader = new FileReader();

        reader.onload = function (event) {

            if (previewImage) {
                previewImage.src = event.target.result;
                previewImage.style.display = "block";
            }

            if (resultImage) {
                resultImage.src = "";
                resultImage.style.display = "none";
            }

            if (resultsContainer) {
                resultsContainer.style.display = "none";
            }

            showStatus("Image uploaded successfully. Ready for detection.", "success");
        };

        reader.readAsDataURL(file);

    });

}

// ==========================================
// PPE DETECTION
// ==========================================

if (detectButton) {

    detectButton.addEventListener("click", async function () {

        const file = imageInput?.files[0];

        if (!file) {
            showStatus("Please upload an image first.", "error");
            return;
        }

        if (file.size > 4 * 1024 * 1024) {
            showStatus("Image size must be less than 4 MB.", "error");
            return;
        }

        // Disable button during detection
        detectButton.disabled = true;
        detectButton.textContent = "Detecting...";

        showStatus("Connecting to YOLO26m API...", "loading");

        try {

            // Prepare image
            const formData = new FormData();

            formData.append("image", file);

            showStatus("Detecting PPE objects. Please wait...", "loading");

            // Send image to Render API
            const response = await fetch(`${API_URL}/detect`, {

                method: "POST",

                body: formData

            });

            const result = await response.json();

            // Check API response
            if (!response.ok || !result.success) {

                throw new Error(
                    result.error || "PPE detection failed."
                );

            }

            // ==================================
            // DISPLAY ANNOTATED IMAGE
            // ==================================

            if (resultImage && result.image) {

                resultImage.src = result.image;
                resultImage.style.display = "block";

            }

            // ==================================
            // DISPLAY DETECTION RESULTS
            // ==================================

            displayResults(result);

            showStatus("PPE detection completed successfully!", "success");

        } catch (error) {

            console.error("Detection Error:", error);

            showStatus(
                "Error: " + error.message,
                "error"
            );

        } finally {

            // Enable button again
            detectButton.disabled = false;
            detectButton.textContent = "Detect";

        }

    });

}

// ==========================================
// DISPLAY DETECTION RESULTS
// ==========================================

function displayResults(result) {

    const detections = result.detections || [];

    // Total detections
    if (totalDetections) {

        totalDetections.textContent =
            result.total_detections ?? detections.length;

    }

    // Detection list
    if (detectionList) {

        detectionList.innerHTML = "";

        if (detections.length === 0) {

            detectionList.textContent =
                "No PPE objects detected.";

        } else {

            detections.forEach(function (item) {

                const div = document.createElement("div");

                div.className = "detection-item";

                const name = document.createElement("strong");
                name.textContent = item.class;

                const confidence = document.createElement("span");
                confidence.textContent =
                    ` - ${item.confidence}% confidence`;

                div.appendChild(name);
                div.appendChild(confidence);

                detectionList.appendChild(div);

            });

        }

    }

    // Display results container
    if (resultsContainer) {

        resultsContainer.style.display = "block";

    }

    console.log("Detection Results:", result);

}

// ==========================================
// STATUS MESSAGE
// ==========================================

function showStatus(message, type) {

    if (!statusText) return;

    statusText.textContent = message;

    statusText.className = "status " + type;

}

// ==========================================
// API CONNECTION CHECK
// ==========================================

async function checkAPIConnection() {

    try {

        const response = await fetch(`${API_URL}/health`);

        const result = await response.json();

        if (response.ok && result.success) {

            console.log("PPE Detection API Connected:", result);

            showStatus("PPE Detection API connected successfully.", "success");

        } else {

            throw new Error("API health check failed.");

        }

    } catch (error) {

        console.error("API Connection Error:", error);

        showStatus(
            "Unable to connect to PPE Detection API. Please try again.",
            "error"
        );

    }

}

// Check API when page loads
checkAPIConnection();
