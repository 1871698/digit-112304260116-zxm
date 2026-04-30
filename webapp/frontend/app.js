const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");

const drawModeBtn = document.getElementById("draw-mode-btn");
const uploadModeBtn = document.getElementById("upload-mode-btn");
const drawModePanel = document.getElementById("draw-mode-panel");
const uploadModePanel = document.getElementById("upload-mode-panel");

const predictBtn = document.getElementById("predict-btn");
const predictUploadBtn = document.getElementById("predict-upload-btn");
const debugBtn = document.getElementById("debug-btn");
const debugUploadBtn = document.getElementById("debug-upload-btn");
const clearBtn = document.getElementById("clear-btn");
const clearUploadBtn = document.getElementById("clear-upload-btn");
const brushSize = document.getElementById("brush-size");

const imageUpload = document.getElementById("image-upload");
const uploadBox = document.getElementById("upload-box");
const uploadPreview = document.getElementById("upload-preview");

const statusText = document.getElementById("status-text");
const predictionValue = document.getElementById("prediction-value");
const confidenceValue = document.getElementById("confidence-value");
const probabilityList = document.getElementById("probability-list");
const debugGallery = document.getElementById("debug-gallery");

let drawing = false;
let currentMode = "draw";
let uploadedImageDataUrl = "";
let activeStroke = null;
let strokes = [];

function resetCanvas() {
  ctx.fillStyle = "#0f1216";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#ffffff";
}

function redrawCanvas() {
  resetCanvas();
  strokes.forEach((stroke) => renderStroke(ctx, stroke, 1.0));
}

function resetResult() {
  statusText.textContent = "等待输入";
  predictionValue.textContent = "?";
  confidenceValue.textContent = "置信度 --";
  probabilityList.innerHTML = "";
  debugGallery.innerHTML = "";
}

function setStatusLoading(message = "识别中...") {
  statusText.textContent = message;
  predictionValue.textContent = "...";
  confidenceValue.textContent = "置信度 --";
}

function pointerPosition(event) {
  const rect = canvas.getBoundingClientRect();
  const clientX = event.touches ? event.touches[0].clientX : event.clientX;
  const clientY = event.touches ? event.touches[0].clientY : event.clientY;
  return {
    x: (clientX - rect.left) * (canvas.width / rect.width),
    y: (clientY - rect.top) * (canvas.height / rect.height),
  };
}

function createStroke() {
  return {
    width: Number(brushSize.value) * 2,
    points: [],
  };
}

function addPointToStroke(stroke, point) {
  const points = stroke.points;
  const last = points[points.length - 1];
  if (last) {
    const dx = point.x - last.x;
    const dy = point.y - last.y;
    if (Math.hypot(dx, dy) < 1.4) {
      return;
    }
  }
  points.push(point);
}

function renderStroke(targetCtx, stroke, scale = 1.0, transform = null) {
  if (!stroke || stroke.points.length === 0) {
    return;
  }

  const points = stroke.points.map((point) => {
    if (!transform) {
      return point;
    }
    return {
      x: transform.offsetX + point.x * transform.scale,
      y: transform.offsetY + point.y * transform.scale,
    };
  });

  targetCtx.save();
  targetCtx.strokeStyle = "#ffffff";
  targetCtx.lineCap = "round";
  targetCtx.lineJoin = "round";
  targetCtx.lineWidth = stroke.width * scale;

  if (points.length === 1) {
    const point = points[0];
    targetCtx.beginPath();
    targetCtx.arc(point.x, point.y, (stroke.width * scale) / 2, 0, Math.PI * 2);
    targetCtx.fillStyle = "#ffffff";
    targetCtx.fill();
    targetCtx.restore();
    return;
  }

  targetCtx.beginPath();
  targetCtx.moveTo(points[0].x, points[0].y);
  for (let i = 1; i < points.length - 1; i += 1) {
    const current = points[i];
    const next = points[i + 1];
    const midX = (current.x + next.x) / 2;
    const midY = (current.y + next.y) / 2;
    targetCtx.quadraticCurveTo(current.x, current.y, midX, midY);
  }
  const last = points[points.length - 1];
  targetCtx.lineTo(last.x, last.y);
  targetCtx.stroke();
  targetCtx.restore();
}

function getCurrentImageDataUrl() {
  if (currentMode === "draw") {
    return exportDrawDataUrl();
  }
  return uploadedImageDataUrl;
}

function startDrawing(event) {
  if (currentMode !== "draw") {
    return;
  }
  drawing = true;
  activeStroke = createStroke();
  addPointToStroke(activeStroke, pointerPosition(event));
  strokes.push(activeStroke);
  redrawCanvas();
  event.preventDefault();
}

function draw(event) {
  if (!drawing || currentMode !== "draw" || !activeStroke) {
    return;
  }
  addPointToStroke(activeStroke, pointerPosition(event));
  redrawCanvas();
  event.preventDefault();
}

function stopDrawing() {
  drawing = false;
  activeStroke = null;
}

function computeStrokeBounds() {
  const points = strokes.flatMap((stroke) => stroke.points);
  if (!points.length) {
    return null;
  }

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  strokes.forEach((stroke) => {
    const pad = stroke.width;
    stroke.points.forEach((point) => {
      minX = Math.min(minX, point.x - pad);
      minY = Math.min(minY, point.y - pad);
      maxX = Math.max(maxX, point.x + pad);
      maxY = Math.max(maxY, point.y + pad);
    });
  });

  return { minX, minY, maxX, maxY };
}

function exportDrawDataUrl() {
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = 560;
  exportCanvas.height = 560;
  const exportCtx = exportCanvas.getContext("2d");

  exportCtx.fillStyle = "#0f1216";
  exportCtx.fillRect(0, 0, exportCanvas.width, exportCanvas.height);

  const bounds = computeStrokeBounds();
  if (!bounds) {
    return exportCanvas.toDataURL("image/png");
  }

  const width = Math.max(bounds.maxX - bounds.minX, 1);
  const height = Math.max(bounds.maxY - bounds.minY, 1);
  const targetSide = exportCanvas.width * 0.62;
  const scale = targetSide / Math.max(width, height);
  const offsetX = (exportCanvas.width - width * scale) / 2 - bounds.minX * scale;
  const offsetY = (exportCanvas.height - height * scale) / 2 - bounds.minY * scale;

  const transform = { scale, offsetX, offsetY };
  strokes.forEach((stroke) => renderStroke(exportCtx, stroke, scale, transform));
  return exportCanvas.toDataURL("image/png");
}

function renderProbabilities(items) {
  probabilityList.innerHTML = "";
  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "probability-item";
    row.innerHTML = `
      <span>${item.digit}</span>
      <div class="bar">
        <div class="bar-fill" style="width: ${(item.probability * 100).toFixed(2)}%"></div>
      </div>
      <strong>${(item.probability * 100).toFixed(2)}%</strong>
    `;
    probabilityList.appendChild(row);
  });
}

function renderDebugCandidates(candidates) {
  debugGallery.innerHTML = "";
  candidates.forEach((candidate) => {
    const card = document.createElement("article");
    card.className = `debug-card${candidate.selected ? " is-selected" : ""}`;

    const top3 = candidate.top3
      .map((item) => `${item.digit}: ${(item.probability * 100).toFixed(1)}%`)
      .join(" / ");

    card.innerHTML = `
      <div class="debug-badge">${candidate.selected ? "已选中" : "候选"}</div>
      <img src="${candidate.preview}" alt="${candidate.name} 预处理结果" />
      <h4>${candidate.name}</h4>
      <p>预测：${candidate.prediction}</p>
      <p>置信度：${(candidate.confidence * 100).toFixed(2)}%</p>
      <p>评分：${candidate.score.toFixed(4)}</p>
      <p class="debug-top3">Top3: ${top3}</p>
    `;
    debugGallery.appendChild(card);
  });
}

async function requestPrediction(imageDataUrl, source) {
  setStatusLoading("识别中...");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ image: imageDataUrl, source }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "识别失败");
    }

    statusText.textContent = "识别完成";
    predictionValue.textContent = payload.prediction;
    confidenceValue.textContent = `置信度 ${(payload.confidence * 100).toFixed(2)}%`;
    renderProbabilities(payload.probabilities);
  } catch (error) {
    statusText.textContent = error.message;
    predictionValue.textContent = "!";
    confidenceValue.textContent = "请检查模型文件或重试";
    probabilityList.innerHTML = "";
  }
}

async function requestDebug(imageDataUrl, source) {
  setStatusLoading("生成预处理预览中...");
  debugGallery.innerHTML = "";

  try {
    const response = await fetch("/api/debug-preprocess", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ image: imageDataUrl, source }),
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "预处理调试失败");
    }

    statusText.textContent = `预处理预览已生成，当前最佳候选：${payload.selected_candidate}`;
    predictionValue.textContent = payload.prediction.prediction;
    confidenceValue.textContent = `置信度 ${(payload.prediction.confidence * 100).toFixed(2)}%`;
    renderProbabilities(payload.prediction.probabilities);
    renderDebugCandidates(payload.candidates);
  } catch (error) {
    statusText.textContent = error.message;
    debugGallery.innerHTML = "";
  }
}

function activateMode(mode) {
  currentMode = mode;
  const drawActive = mode === "draw";

  drawModeBtn.classList.toggle("is-active", drawActive);
  uploadModeBtn.classList.toggle("is-active", !drawActive);
  drawModePanel.classList.toggle("is-active", drawActive);
  uploadModePanel.classList.toggle("is-active", !drawActive);

  resetResult();
}

function setUploadedPreview(dataUrl) {
  uploadedImageDataUrl = dataUrl;
  if (dataUrl) {
    uploadPreview.src = dataUrl;
    uploadPreview.classList.add("is-visible");
    uploadBox.classList.add("has-image");
  } else {
    uploadPreview.src = "";
    uploadPreview.classList.remove("is-visible");
    uploadBox.classList.remove("has-image");
  }
}

function handleUploadFile(file) {
  if (!file) {
    return;
  }

  if (!file.type.startsWith("image/")) {
    statusText.textContent = "请上传图片文件";
    return;
  }

  const reader = new FileReader();
  reader.onload = () => {
    setUploadedPreview(reader.result);
    statusText.textContent = "图片已加载，可以开始识别或查看预处理";
  };
  reader.readAsDataURL(file);
}

function clearUpload() {
  imageUpload.value = "";
  setUploadedPreview("");
  resetResult();
}

function clearDraw() {
  strokes = [];
  activeStroke = null;
  redrawCanvas();
  resetResult();
}

drawModeBtn.addEventListener("click", () => activateMode("draw"));
uploadModeBtn.addEventListener("click", () => activateMode("upload"));

canvas.addEventListener("mousedown", startDrawing);
canvas.addEventListener("mousemove", draw);
canvas.addEventListener("mouseup", stopDrawing);
canvas.addEventListener("mouseleave", stopDrawing);
canvas.addEventListener("touchstart", startDrawing, { passive: false });
canvas.addEventListener("touchmove", draw, { passive: false });
canvas.addEventListener("touchend", stopDrawing);

predictBtn.addEventListener("click", () => {
  requestPrediction(exportDrawDataUrl(), "draw");
});

predictUploadBtn.addEventListener("click", () => {
  if (!uploadedImageDataUrl) {
    statusText.textContent = "请先上传一张图片";
    return;
  }
  requestPrediction(uploadedImageDataUrl, "upload");
});

debugBtn.addEventListener("click", () => {
  requestDebug(exportDrawDataUrl(), "draw");
});

debugUploadBtn.addEventListener("click", () => {
  if (!uploadedImageDataUrl) {
    statusText.textContent = "请先上传一张图片";
    return;
  }
  requestDebug(uploadedImageDataUrl, "upload");
});

clearBtn.addEventListener("click", clearDraw);
clearUploadBtn.addEventListener("click", clearUpload);

imageUpload.addEventListener("change", (event) => {
  const [file] = event.target.files;
  handleUploadFile(file);
});

uploadBox.addEventListener("dragover", (event) => {
  event.preventDefault();
  uploadBox.classList.add("is-dragover");
});

uploadBox.addEventListener("dragleave", () => {
  uploadBox.classList.remove("is-dragover");
});

uploadBox.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadBox.classList.remove("is-dragover");
  const [file] = event.dataTransfer.files;
  handleUploadFile(file);
});

resetCanvas();
resetResult();
