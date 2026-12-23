
// ==========================================
// PPE DETECTION SYSTEM - FRONTEND
// YOLO26m + FLASK API
// ==========================================


// ==========================================
// API CONFIGURATION
// ==========================================

// When frontend and backend are deployed together on Vercel:
const API_BASE_URL = "";

// API endpoint configured through Vercel routing
const DETECT_ENDPOINT = `${API_BASE_URL}/api/detect`;


// If you host Flask separately, change the above settings:
// const API_BASE_URL = "https://your-backend-url.com";
// const DETECT_ENDPOINT = `${API_BASE_URL}/detect`;


// ==========================================
// HTML ELEMENTS
// ==========================================

const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");
const detectButton = document.getElementById("detectButton");
const statusText = document.getElementById("status");

const detectionResults =
    document.getElementById("detectionResults");

const totalDetections =
    document.getElementById("totalDetections");


// ==========================================
// CONFIGURATION
// ==========================================

const MAX_FILE_SIZE = 4 * 1024 * 1024;

let selectedImage = null;


// ==========================================
// STATUS MESSAGE
// ==========================================

function updateStatus(message, type = "info") {

    if (!statusText) return;

    statusText.textContent = message;

    statusText.className = type;

}


// ==========================================
// IMAGE PREVIEW
// ==========================================

if (imageInput) {

    imageInput.addEventListener("change", function () {

        const file = imageInput.files[0];

        if (!file) return;


        // Validate image type
        if (!file.type.startsWith("image/")) {

            updateStatus(
                "Please select a valid image.",
                "error"
            );

            imageInput.value = "";

            return;
        }


        // Validate image size
        if (file.size > MAX_FILE_SIZE) {

            updateStatus(
                "Image size must be less than 4 MB.",
                "error"
            );

            imageInput.value = "";

            return;
        }


        selectedImage = file;


        // Display preview
        const imageURL = URL.createObjectURL(file);

        if (previewImage) {

            previewImage.src = imageURL;

            previewImage.style.display = "block";
        }


        // Clear previous result
        if (resultImage) {

            resultImage.src = "";

            resultImage.style.display = "none";
        }


        if (detectionResults) {

            detectionResults.innerHTML = "";
        }


        if (totalDetections) {

            totalDetections.textContent = "";
        }


        if (detectButton) {

            detectButton.disabled = false;
        }


        updateStatus(
            "Image uploaded successfully. Ready for detection.",
            "success"
        );

    });

}


// ==========================================
// DISPLAY DETECTION RESULTS
// ==========================================

function displayResults(data) {

    // Display annotated image
    if (resultImage && data.image) {

        resultImage.src = data.image;

        resultImage.style.display = "block";
    }


    // Display total detections
    if (totalDetections) {

        totalDetections.textContent =
            `Total Detections: ${data.total_detections}`;
    }


    // Display individual detections
    if (detectionResults) {

        detectionResults.innerHTML = "";

        if (!data.detections || data.detections.length === 0) {

            detectionResults.textContent =
                "No PPE objects detected.";

            return;
        }


        data.detections.forEach(function (item) {

            const resultItem = document.createElement("div");

            resultItem.className = "detection-item";

            resultItem.textContent =
                `${item.class} - ${item.confidence}% confidence`;

            detectionResults.appendChild(resultItem);

        });

    }

}


// ==========================================
// PPE CLASS COUNTS
// ==========================================

function displayClassCounts(counts) {

    if (!detectionResults || !counts) return;

    const heading = document.createElement("h3");

    heading.textContent = "PPE Detection Summary";

    detectionResults.appendChild(heading);


    Object.entries(counts).forEach(function ([name, count]) {

        const item = document.createElement("p");

        item.textContent = `${name}: ${count}`;

        detectionResults.appendChild(item);

    });

}


// ==========================================
// DETECTION FUNCTION
// ==========================================

async function detectPPE() {

    if (!selectedImage) {

        updateStatus(
            "Please upload an image first.",
            "error"
        );

        return;
    }


    try {

        detectButton.disabled = true;

        updateStatus(
            "Detecting PPE... Please wait.",
            "loading"
        );


        // Create FormData
        const formData = new FormData();

        formData.append("image", selectedImage);


        // Send image to Flask backend
        const response = await fetch(
            DETECT_ENDPOINT,
            {
                method: "POST",
                body: formData
            }
        );


        // Read server response
        const data = await response.json();


        // Check response
        if (!response.ok || !data.success) {

            throw new Error(
                data.error || "PPE detection failed."
            );
        }


        // Display annotated image and results
        displayResults(data);


        // Display class counts
        displayClassCounts(data.class_counts);


        // Success message
        updateStatus(
            `Detection completed successfully! ${data.total_detections} objects detected.`,
            "success"
        );


        // Console output
        console.log("PPE Detection Results:", data);

        console.log("Total Detections:", data.total_detections);

        console.log("Class Counts:", data.class_counts);

        console.log("Device:", data.device);


    } catch (error) {

        console.error("PPE Detection Error:", error);

        updateStatus(
            "Error: " + error.message,
            "error"
        );

    } finally {

        detectButton.disabled = false;

    }

}


// ==========================================
// DETECT BUTTON EVENT
// ==========================================

if (detectButton) {

    detectButton.addEventListener(
        "click",
        detectPPE
    );

    detectButton.disabled = true;

}


// ==========================================
// INITIALIZATION
// ==========================================

if (previewImage) {

    previewImage.style.display = "none";

}

if (resultImage) {

    resultImage.style.display = "none";

}

console.log(
    "PPE Detection Frontend Loaded Successfully!"
);
