
// ==========================================
// PPE DETECTION SYSTEM - FRONTEND
// YOLO26m BASE64 IMAGE SUPPORT
// ==========================================

const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");
const detectButton = document.getElementById("detectButton");
const statusText = document.getElementById("status");
const dropArea = document.getElementById("dropArea");

let selectedFile = null;
let previewURL = null;

// ==========================================
// IMAGE SELECTION
// ==========================================

function selectImage(file) {

    if (!file) return;

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {

        statusText.textContent =
            "Please select a JPG, PNG or WEBP image.";

        return;
    }

    if (file.size > 10 * 1024 * 1024) {

        statusText.textContent =
            "Image must be smaller than 10 MB.";

        return;
    }

    selectedFile = file;

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = URL.createObjectURL(file);

    previewImage.src = previewURL;
    previewImage.style.display = "block";

    resultImage.style.display = "none";

    document.getElementById("downloadButton").style.display =
        "none";

    document.getElementById("placeholder").style.display =
        "flex";

    statusText.textContent =
        "Image selected successfully.";

    detectButton.disabled = false;
}

// ==========================================
// FILE INPUT
// ==========================================

imageInput.addEventListener("change", function () {

    selectImage(this.files[0]);

});

// ==========================================
// DRAG AND DROP
// ==========================================

dropArea.addEventListener("dragover", function (event) {

    event.preventDefault();

    dropArea.classList.add("dragging");

});

dropArea.addEventListener("dragleave", function () {

    dropArea.classList.remove("dragging");

});

dropArea.addEventListener("drop", function (event) {

    event.preventDefault();

    dropArea.classList.remove("dragging");

    const file = event.dataTransfer.files[0];

    selectImage(file);

});

// ==========================================
// PPE DETECTION
// ==========================================

detectButton.addEventListener("click", async function () {

    if (!selectedFile) {

        statusText.textContent =
            "Please select an image first.";

        return;
    }

    const formData = new FormData();

    formData.append("image", selectedFile);

    detectButton.disabled = true;

    statusText.textContent =
        "YOLO26m is analysing your image...";

    try {

        // Send image to Flask backend

        const response = await fetch("/detect", {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Detection failed."
            );

        }

        // ==================================
        // BASE64 IMAGE DISPLAY
        // ==================================

        if (!data.image ||
            !data.image.startsWith("data:image/")) {

            throw new Error(
                "Invalid detection image received from server."
            );

        }

        const resultURL = data.image;

        resultImage.onload = function () {

            document.getElementById("placeholder").style.display =
                "none";

            resultImage.style.display = "block";

        };

        resultImage.onerror = function () {

            statusText.textContent =
                "Detection completed, but output image could not load.";

        };

        resultImage.src = resultURL;

        // ==================================
        // DOWNLOAD DETECTED IMAGE
        // ==================================

        const downloadButton =
            document.getElementById("downloadButton");

        downloadButton.href = data.image;

        downloadButton.download =
            "ppe_detection_result.jpg";

        downloadButton.style.display = "block";

        // ==================================
        // DETECTION STATISTICS
        // ==================================

        const detections = Array.isArray(data.detections)
            ? data.detections
            : [];

        document.getElementById("total").textContent =
            data.total_detections ?? detections.length;

        const uniqueClasses = new Set(
            detections.map(item => item.class)
        );

        document.getElementById("categories").textContent =
            uniqueClasses.size;

        // ==================================
        // AVERAGE CONFIDENCE
        // ==================================

        const average = detections.length

            ? detections.reduce(
                (sum, item) => sum + Number(item.confidence || 0),
                0
            ) / detections.length

            : 0;

        document.getElementById("average").textContent =
            average.toFixed(2) + "%";

        // ==================================
        // DISPLAY DETECTION DETAILS
        // ==================================

        const detectionArea =
            document.getElementById("detections");

        detectionArea.innerHTML = "";

        if (detections.length === 0) {

            detectionArea.textContent =
                "No PPE objects detected.";

        }

        detections.forEach(item => {

            const div = document.createElement("div");

            div.className = "detection-item";

            const title = document.createElement("h3");

            title.textContent = item.class;

            const confidence = document.createElement("p");

            confidence.textContent =
                "Confidence: " +
                Number(item.confidence).toFixed(2) +
                "%";

            div.appendChild(title);

            div.appendChild(confidence);

            detectionArea.appendChild(div);

        });

        // ==================================
        // SUCCESS MESSAGE
        // ==================================

        statusText.textContent =
            "PPE detection completed successfully!";

    }

    catch (error) {

        console.error("Detection error:", error);

        statusText.textContent =
            error.message || "Something went wrong.";

    }

    finally {

        detectButton.disabled = false;

    }

});

// ==========================================
// END OF SCRIPT
// ==========================================
