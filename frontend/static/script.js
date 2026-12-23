
// ==========================================
// PPE DETECTION SYSTEM - FRONTEND
// YOLO26m BASE64 IMAGE SUPPORT
// ==========================================

// ==========================================
// API CONFIGURATION
// ==========================================

// For local testing:
const API_BASE_URL = "http://127.0.0.1:5000";

// After hosting your Flask backend, replace the URL above
// with your actual backend deployment URL.

// ==========================================
// HTML ELEMENTS
// ==========================================

const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");
const detectButton = document.getElementById("detectButton");
const statusText = document.getElementById("status");

// Optional result elements
const detectionResults = document.getElementById("detectionResults");
const totalDetections = document.getElementById("totalDetections");

// ==========================================
// IMAGE UPLOAD AND PREVIEW
// ==========================================

imageInput.addEventListener("change", function () {

    const imageFile = imageInput.files[0];

    if (!imageFile) {
        return;
    }

    // Validate image format
    if (!imageFile.type.startsWith("image/")) {
        statusText.textContent = "Please select a valid image.";
        imageInput.value = "";
        return;
    }

    // Validate image size (4 MB)
    if (imageFile.size > 4 * 1024 * 1024) {
        statusText.textContent = "Image size must be less than 4 MB.";
        imageInput.value = "";
        return;
    }

    // Display preview
    const imageURL = URL.createObjectURL(imageFile);

    previewImage.src = imageURL;
    previewImage.style.display = "block";

    // Clear previous results
    resultImage.src = "";
    resultImage.style.display = "none";

    if (detectionResults) {
        detectionResults.innerHTML = "";
    }

    if (totalDetections) {
        totalDetections.textContent = "";
    }

    statusText.textContent = "Image uploaded successfully. Ready for detection.";

    detectButton.disabled = false;
});


// ==========================================
// PPE DETECTION
// ==========================================

detectButton.addEventListener("click", async function () {

    const imageFile = imageInput.files[0];

    if (!imageFile) {
        statusText.textContent = "Please upload an image first.";
        return;
    }

    // Disable button during detection
    detectButton.disabled = true;

    statusText.textContent = "Detecting PPE... Please wait.";

    try {

        // Create FormData
        const formData = new FormData();

        formData.append("image", imageFile);

        // Send image to Flask backend
        const response = await fetch(
            `${API_BASE_URL}/detect`,
            {
                method: "POST",
                body: formData
            }
        );

        // Read response
        const data = await response.json();

        // Check API response
        if (!response.ok || !data.success) {
            throw new Error(
                data.error || "PPE detection failed."
            );
        }

        // ==================================
        // DISPLAY RESULT IMAGE
        // ==================================

        resultImage.src = data.image;

        resultImage.style.display = "block";

        // ==================================
        // DISPLAY TOTAL DETECTIONS
        // ==================================

        if (totalDetections) {

            totalDetections.textContent =
                `Total Detections: ${data.total_detections}`;
        }

        // ==================================
        // DISPLAY DETECTION DETAILS
        // ==================================

        if (detectionResults) {

            detectionResults.innerHTML = "";

            if (data.detections.length === 0) {

                detectionResults.textContent =
                    "No PPE objects detected.";

            } else {

                data.detections.forEach(function (item) {

                    const resultItem = document.createElement("div");

                    resultItem.className = "detection-item";

                    resultItem.textContent =
                        `${item.class} - ${item.confidence}% confidence`;

                    detectionResults.appendChild(resultItem);

                });
            }
        }

        // ==================================
        // DISPLAY CLASS COUNTS
        // ==================================

        let countMessage = "";

        if (data.class_counts) {

            for (const [className, count] of Object.entries(data.class_counts)) {

                countMessage += `${className}: ${count} | `;
            }
        }

        // ==================================
        // SUCCESS MESSAGE
        // ==================================

        statusText.textContent =
            `Detection completed successfully! Total objects: ${data.total_detections}.`;

        console.log("Detection Results:", data);

        console.log("Class Counts:", data.class_counts);

        console.log("Detection Details:", data.detections);

    } catch (error) {

        console.error("Detection Error:", error);

        statusText.textContent =
            "Error: " + error.message;

    } finally {

        // Enable button again
        detectButton.disabled = false;

    }

});


// ==========================================
// INITIAL STATUS
// ==========================================

if (resultImage) {
    resultImage.style.display = "none";
}

if (previewImage) {
    previewImage.style.display = "none";
}

detectButton.disabled = true;

console.log("PPE Detection Frontend Loaded Successfully!");
