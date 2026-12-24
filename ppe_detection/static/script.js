// ========================================
// SAFEVISION AI - PPE DETECTION
// ========================================

// CHANGE THIS TO YOUR ACTUAL RENDER URL
const API_BASE_URL = "https://YOUR-RENDER-URL.onrender.com";

// HTML ELEMENTS
const imageInput = document.getElementById("imageInput");
const previewImage = document.getElementById("previewImage");
const resultImage = document.getElementById("resultImage");
const runButton = document.getElementById("runDetection");

const detectionOutput = document.getElementById("detectionOutput");
const detectedObjects = document.getElementById("detectedObjects");

let selectedFile = null;


// ========================================
// IMAGE UPLOAD
// ========================================

imageInput.addEventListener("change", function (event) {

    const file = event.target.files[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        alert("Please upload a valid image.");
        return;
    }

    selectedFile = file;

    const reader = new FileReader();

    reader.onload = function (e) {
        previewImage.src = e.target.result;
        previewImage.style.display = "block";

        resultImage.style.display = "none";
    };

    reader.readAsDataURL(file);

    detectionOutput.textContent = "Image uploaded successfully.";

    detectedObjects.innerHTML = "";

});


// ========================================
// RUN DETECTION
// ========================================

runButton.addEventListener("click", async function () {

    if (!selectedFile) {
        alert("Please upload an image first.");
        return;
    }

    runButton.disabled = true;
    runButton.textContent = "Detecting...";

    detectionOutput.textContent = "Connecting to detection server...";

    detectedObjects.innerHTML = "";

    try {

        const formData = new FormData();

        formData.append("file", selectedFile);

        const response = await fetch(
            API_BASE_URL + "/detect",
            {
                method: "POST",
                body: formData
            }
        );

        if (!response.ok) {
            throw new Error("Server error: " + response.status);
        }

        const data = await response.json();

        if (!data.success) {
            throw new Error(data.error || "Detection failed.");
        }

        // DISPLAY DETECTED IMAGE

        if (data.annotated_image) {

            resultImage.src = data.annotated_image;
            resultImage.style.display = "block";

        }

        // DISPLAY DETECTION RESULTS

        displayResults(data.detections || []);

        detectionOutput.textContent =
            "PPE Detection completed successfully!";

    }

    catch (error) {

        console.error(error);

        detectionOutput.textContent =
            "Detection failed: " + error.message;

    }

    finally {

        runButton.disabled = false;
        runButton.textContent = "Run PPE Detection";

    }

});


// ========================================
// DISPLAY RESULTS
// ========================================

function displayResults(detections) {

    detectedObjects.innerHTML = "";

    if (detections.length === 0) {

        detectedObjects.textContent =
            "No PPE objects detected.";

        return;

    }

    detections.forEach(function (item) {

        const card = document.createElement("div");

        card.className = "detection-card";

        const name = document.createElement("h4");

        name.textContent = item.class_name;

        const confidence = document.createElement("p");

        confidence.textContent =
            "Confidence: " +
            (Number(item.confidence) * 100).toFixed(2) +
            "%";

        card.appendChild(name);
        card.appendChild(confidence);

        detectedObjects.appendChild(card);

    });

}