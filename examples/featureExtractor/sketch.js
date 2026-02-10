/*
 * ml5.js FeatureExtractor Transfer Learning Example
 *
 * Upload images, assign labels, train a model, then classify or predict on new images.
 * All hyperparameters (task, version, alpha, epochs, hiddenUnits, learningRate, batchSize)
 * are configurable from the UI.
 */

let fe;
let currentImage;
let imageCount = {};

const alphasByVersion = {
  1: [0.25, 0.5, 0.75, 1.0],
  2: [0.5, 0.75, 1.0],
};

function logToPage(message, type = "info") {
  const consoleDiv = document.getElementById("console-log");
  const timestamp = new Date().toLocaleTimeString();
  const entry = document.createElement("div");
  entry.className = `log-entry log-${type}`;
  entry.textContent = `[${timestamp}] ${message}`;
  consoleDiv.appendChild(entry);
  consoleDiv.scrollTop = consoleDiv.scrollHeight;
}

const originalLog = console.log;
const originalWarn = console.warn;
const originalError = console.error;

console.log = function (...args) {
  originalLog.apply(console, args);
  logToPage(
    args.map((a) => (typeof a === "object" ? JSON.stringify(a) : a)).join(" "),
    "info"
  );
};

console.warn = function (...args) {
  originalWarn.apply(console, args);
  logToPage(
    args.map((a) => (typeof a === "object" ? JSON.stringify(a) : a)).join(" "),
    "warn"
  );
};

console.error = function (...args) {
  originalError.apply(console, args);
  logToPage(
    args.map((a) => (typeof a === "object" ? JSON.stringify(a) : a)).join(" "),
    "error"
  );
};

function setStatus(text) {
  document.getElementById("status").textContent = text;
}

function setResults(text) {
  document.getElementById("results").textContent = text;
}

function getOptions() {
  return {
    task: document.getElementById("taskInput").value,
    version: parseInt(document.getElementById("versionInput").value),
    alpha: parseFloat(document.getElementById("alphaInput").value),
    epochs: parseInt(document.getElementById("epochsInput").value) || 20,
    hiddenUnits: parseInt(document.getElementById("hiddenUnitsInput").value) || 100,
    learningRate: parseFloat(document.getElementById("learningRateInput").value) || 0.0001,
    batchSize: parseFloat(document.getElementById("batchSizeInput").value) || 0.4,
  };
}

function updateAlphaOptions() {
  const version = parseInt(document.getElementById("versionInput").value);
  const alphaSelect = document.getElementById("alphaInput");
  const alphas = alphasByVersion[version];

  alphaSelect.innerHTML = "";
  alphas.forEach((a) => {
    const option = document.createElement("option");
    option.value = a;
    option.textContent = a;
    alphaSelect.appendChild(option);
  });
  alphaSelect.value = alphas[alphas.length - 1];
}

function updateInferButton() {
  const task = document.getElementById("taskInput").value;
  document.getElementById("inferBtn").textContent =
    task === "classification" ? "Classify" : "Predict";
}

function initFeatureExtractor() {
  const opts = getOptions();

  document.getElementById("addBtn").disabled = true;
  document.getElementById("trainBtn").disabled = true;
  document.getElementById("inferBtn").disabled = true;
  document.getElementById("saveBtn").disabled = true;
  document.getElementById("loadBtn").disabled = true;

  imageCount = {};
  updateInferButton();

  setStatus(`Loading MobileNet v${opts.version} (alpha ${opts.alpha})...`);
  console.log(
    `Initializing FeatureExtractor: task=${opts.task}, version=${opts.version}, ` +
    `alpha=${opts.alpha}, epochs=${opts.epochs}, hiddenUnits=${opts.hiddenUnits}, ` +
    `lr=${opts.learningRate}, batchSize=${opts.batchSize}`
  );

  fe = ml5.featureExtractor("MobileNet", opts, () => {
    console.log("MobileNet ready!");
    setStatus(
      `MobileNet v${opts.version} (alpha ${opts.alpha}) loaded [${opts.task}]. ` +
      `Upload images and add labels to train.`
    );
    document.getElementById("addBtn").disabled = false;
    document.getElementById("loadBtn").disabled = false;
  });
}

function setup() {
  const canvas = createCanvas(400, 300);
  canvas.parent("canvas-container");
  background(220);
  fill(100);
  textAlign(CENTER, CENTER);
  textSize(14);
  text("Upload an image to get started", width / 2, height / 2);

  document.getElementById("taskInput").addEventListener("change", updateInferButton);
  document.getElementById("versionInput").addEventListener("change", updateAlphaOptions);
  document.getElementById("initBtn").addEventListener("click", initFeatureExtractor);
  document.getElementById("imageBtn").addEventListener("click", () => {
    document.getElementById("imageInput").click();
  });
  document.getElementById("imageInput").addEventListener("change", handleImageUpload);
  document.getElementById("addBtn").addEventListener("click", addCurrentImage);
  document.getElementById("trainBtn").addEventListener("click", trainModel);
  document.getElementById("inferBtn").addEventListener("click", inferCurrentImage);
  document.getElementById("saveBtn").addEventListener("click", saveModel);
  document.getElementById("loadBtn").addEventListener("click", () => {
    document.getElementById("loadInput").click();
  });
  document.getElementById("loadInput").addEventListener("change", loadModel);

  initFeatureExtractor();
}

function handleImageUpload(event) {
  const file = event.target.files[0];
  if (!file) return;

  console.log("Loading image: " + file.name);
  const reader = new FileReader();
  reader.onload = function (e) {
    loadImage(e.target.result, (img) => {
      currentImage = img;
      displayImage(img);
      console.log("Image loaded: " + img.width + "x" + img.height);
    });
  };
  reader.readAsDataURL(file);
}

function displayImage(img) {
  background(220);
  const aspectRatio = img.width / img.height;
  let dw, dh, x, y;

  if (aspectRatio > width / height) {
    dw = width;
    dh = width / aspectRatio;
    x = 0;
    y = (height - dh) / 2;
  } else {
    dh = height;
    dw = height * aspectRatio;
    x = (width - dw) / 2;
    y = 0;
  }

  image(img, x, y, dw, dh);
}

function addCurrentImage() {
  if (!currentImage) {
    console.warn("No image loaded. Upload an image first.");
    return;
  }

  const label = document.getElementById("labelInput").value.trim();
  if (!label) {
    console.warn("Enter a label before adding the image.");
    return;
  }

  const finalLabel = fe.config.task === "regression" ? Number(label) : label;
  if (fe.config.task === "regression" && isNaN(finalLabel)) {
    console.warn("For regression, the label must be a number.");
    return;
  }

  setStatus("Adding image...");
  fe.addImage(currentImage.canvas, finalLabel, () => {
    imageCount[label] = (imageCount[label] || 0) + 1;
    const summary = Object.entries(imageCount)
      .map(([k, v]) => `${k}: ${v}`)
      .join(", ");
    console.log(`Added image with label "${label}" (${summary})`);
    setStatus(`Images added: ${summary}`);
    document.getElementById("trainBtn").disabled = false;
  });
}

function trainModel() {
  fe.config.epochs = parseInt(document.getElementById("epochsInput").value) || 20;
  fe.config.hiddenUnits = parseInt(document.getElementById("hiddenUnitsInput").value) || 100;
  fe.config.learningRate = parseFloat(document.getElementById("learningRateInput").value) || 0.0001;
  fe.config.batchSize = parseFloat(document.getElementById("batchSizeInput").value) || 0.4;

  setStatus("Training...");
  console.log(
    `Training started (epochs: ${fe.config.epochs}, hiddenUnits: ${fe.config.hiddenUnits}, ` +
    `lr: ${fe.config.learningRate}, batchSize: ${fe.config.batchSize})...`
  );

  fe.train(
    (epoch, logs) => {
      setStatus(`Training epoch ${epoch + 1} - loss: ${logs.loss.toFixed(5)}`);
    },
    () => {
      console.log("Training complete!");
      setStatus("Training complete! You can now run inference.");
      document.getElementById("inferBtn").disabled = false;
      document.getElementById("saveBtn").disabled = false;
    }
  );
}

function inferCurrentImage() {
  if (!currentImage) {
    console.warn("No image loaded. Upload an image first.");
    return;
  }

  if (fe.config.task === "classification") {
    setStatus("Classifying...");
    fe.classify(currentImage.canvas, (results) => {
      const text = results
        .map((r) => `${r.label}: ${(r.confidence * 100).toFixed(1)}%`)
        .join("  |  ");
      setResults(text);
      console.log("Classification: " + text);
      setStatus("Classification complete.");
    });
  } else {
    setStatus("Predicting...");
    fe.predict(currentImage.canvas, (results) => {
      const text = `Predicted value: ${results[0].value.toFixed(4)}`;
      setResults(text);
      console.log("Prediction: " + text);
      setStatus("Prediction complete.");
    });
  }
}

function saveModel() {
  console.log("Saving model...");
  fe.save("my-model", () => {
    console.log("Model saved!");
  });
}

function loadModel(event) {
  const files = event.target.files;
  if (files.length === 0) return;

  setStatus("Loading model...");
  console.log("Loading model from files...");
  fe.load(Array.from(files), () => {
    console.log("Model loaded!");
    setStatus("Model loaded. You can now run inference.");
    document.getElementById("inferBtn").disabled = false;
    document.getElementById("saveBtn").disabled = false;
  });
}
