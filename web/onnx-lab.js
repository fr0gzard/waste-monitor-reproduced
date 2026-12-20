/**
 * Client-side EMOv2-5M ONNX Runtime Web Inference Lab.
 *
 * Matches `EMOv2OnnxExportWrapper` (`src/waste_monitor/export_onnx.py`):
 *   Input:  images      [1, 3, S, S] float32 RGB in [0, 1] (letterboxed with 114/255)
 *   Outputs:
 *     cls_logits  [1, N, C]
 *     boxes_xyxy  [1, N, 4]
 *     mask_coeffs [1, N, K]
 *     prototypes  [1, K, Hp, Wp]
 */

const ORT_CDN_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js";
const ORT_WASM_DIR = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const CLASS_PRESETS = {
  zerowaste: ["rigid_plastic", "cardboard", "metal", "soft_plastic"],
  taco: ["bottle", "can", "carton", "cup", "glass", "plastic_bag"],
};

const PALETTE = [
  [245, 158, 11], // amber
  [56, 189, 248], // sky
  [52, 211, 153], // emerald
  [251, 113, 133], // rose
  [167, 139, 250], // violet
  [251, 191, 36], // yellow
];

let ortLoadPromise = null;

function ensureOrtLoaded() {
  if (window.ort) return Promise.resolve(window.ort);
  if (ortLoadPromise) return ortLoadPromise;
  ortLoadPromise = new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = ORT_CDN_URL;
    script.async = true;
    script.onload = () => {
      if (window.ort) {
        window.ort.env.wasm.wasmPaths = ORT_WASM_DIR;
        resolve(window.ort);
      } else {
        reject(new Error("onnxruntime-web loaded without global `ort`"));
      }
    };
    script.onerror = () =>
      reject(new Error("Failed to load onnxruntime-web from CDN (check internet connection)"));
    document.head.appendChild(script);
  });
  return ortLoadPromise;
}

function sigmoid(x) {
  return 1.0 / (1.0 + Math.exp(-x));
}

/**
 * Letterbox an HTMLImageElement onto a square canvas of `size x size`
 * using the exact gray (114, 114, 114) padding used in `src/waste_monitor/data.py`.
 */
function letterboxToTensor(img, size) {
  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "rgb(114, 114, 114)";
  ctx.fillRect(0, 0, size, size);

  const scale = Math.min(size / img.naturalWidth, size / img.naturalHeight);
  const nw = Math.round(img.naturalWidth * scale);
  const nh = Math.round(img.naturalHeight * scale);
  const padX = Math.floor((size - nw) / 2);
  const padY = Math.floor((size - nh) / 2);
  ctx.drawImage(img, padX, padY, nw, nh);

  const imgData = ctx.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i += 1) {
    const p = i * 4;
    chw[i] = imgData[p] / 255.0;
    chw[plane + i] = imgData[p + 1] / 255.0;
    chw[2 * plane + i] = imgData[p + 2] / 255.0;
  }
  return { chw, letterboxCanvas: off };
}

function decodeDetections(outputs, confThreshold, maxDets = 40) {
  const clsTensor = outputs.cls_logits;
  const boxTensor = outputs.boxes_xyxy;
  const coeffTensor = outputs.mask_coeffs;
  const protoTensor = outputs.prototypes;

  const numQueries = clsTensor.dims[1];
  const numClasses = clsTensor.dims[2];
  const numProtos = coeffTensor.dims[2];
  const protoH = protoTensor.dims[2];
  const protoW = protoTensor.dims[3];

  const clsData = clsTensor.data;
  const boxData = boxTensor.data;
  const coeffData = coeffTensor.data;
  const protoData = protoTensor.data;

  const dets = [];
  for (let i = 0; i < numQueries; i += 1) {
    let bestClass = 0;
    let bestScore = -1;
    const base = i * numClasses;
    for (let c = 0; c < numClasses; c += 1) {
      const s = sigmoid(clsData[base + c]);
      if (s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }
    if (bestScore < confThreshold) continue;

    const b = i * 4;
    const x1 = boxData[b];
    const y1 = boxData[b + 1];
    const x2 = boxData[b + 2];
    const y2 = boxData[b + 3];
    if (x2 <= x1 + 1.0 || y2 <= y1 + 1.0) continue;

    const coeffs = coeffData.subarray(i * numProtos, (i + 1) * numProtos);
    dets.push({ x1, y1, x2, y2, score: bestScore, classId: bestClass, coeffs });
  }

  dets.sort((a, b) => b.score - a.score);
  return {
    dets: dets.slice(0, maxDets),
    numClasses,
    numProtos,
    protoH,
    protoW,
    protoData,
  };
}

function renderMasksOnCanvas(canvas, letterboxCanvas, decoded, classNames, inputSize) {
  const ctx = canvas.getContext("2d");
  canvas.width = inputSize;
  canvas.height = inputSize;
  ctx.drawImage(letterboxCanvas, 0, 0);

  const { dets, numProtos, protoH, protoW, protoData } = decoded;
  const scaleX = protoW / inputSize;
  const scaleY = protoH / inputSize;
  const protoPlane = protoH * protoW;

  // Draw prototype masks cropped cleanly to each predicted bounding box
  const maskCanvas = document.createElement("canvas");
  maskCanvas.width = protoW;
  maskCanvas.height = protoH;
  const mctx = maskCanvas.getContext("2d");

  for (const d of dets) {
    const col = PALETTE[d.classId % PALETTE.length];
    const px1 = Math.max(0, Math.floor(d.x1 * scaleX));
    const py1 = Math.max(0, Math.floor(d.y1 * scaleY));
    const px2 = Math.min(protoW - 1, Math.ceil(d.x2 * scaleX));
    const py2 = Math.min(protoH - 1, Math.ceil(d.y2 * scaleY));

    const maskImg = mctx.createImageData(protoW, protoH);
    const out = maskImg.data;
    for (let y = py1; y <= py2; y += 1) {
      const rowOffset = y * protoW;
      for (let x = px1; x <= px2; x += 1) {
        const idx = rowOffset + x;
        let logit = 0.0;
        for (let k = 0; k < numProtos; k += 1) {
          logit += d.coeffs[k] * protoData[k * protoPlane + idx];
        }
        if (logit >= 0.0) {
          const p = idx * 4;
          out[p] = col[0];
          out[p + 1] = col[1];
          out[p + 2] = col[2];
          out[p + 3] = 130;
        }
      }
    }
    mctx.putImageData(maskImg, 0, 0);
    ctx.drawImage(maskCanvas, 0, 0, inputSize, inputSize);
  }

  // Draw boxes + readable labels on top of masks
  ctx.lineWidth = 2;
  ctx.font = "600 13px Inter, sans-serif";
  for (const d of dets) {
    const col = PALETTE[d.classId % PALETTE.length];
    const stroke = `rgb(${col[0]}, ${col[1]}, ${col[2]})`;
    ctx.strokeStyle = stroke;
    ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

    const name = classNames[d.classId] || `class_${d.classId}`;
    const label = `${name} ${d.score.toFixed(2)}`;
    const tw = ctx.measureText(label).width + 10;
    const ty = Math.max(20, d.y1);
    ctx.fillStyle = "rgba(11, 15, 23, 0.85)";
    ctx.fillRect(d.x1, ty - 18, tw, 18);
    ctx.fillStyle = stroke;
    ctx.fillText(label, d.x1 + 5, ty - 4);
  }
}

export function initOnnxLab() {
  const btnLoadModel = document.getElementById("btn-load-onnx");
  const onnxInput = document.getElementById("onnx-file-input");
  const btnUploadImg = document.getElementById("btn-upload-preview");
  const imageInput = document.getElementById("image-upload");
  const presetSelect = document.getElementById("onnx-class-preset");
  const confSlider = document.getElementById("onnx-conf-slider");
  const confVal = document.getElementById("onnx-conf-val");
  const statusEl = document.getElementById("onnx-status");
  const metricsEl = document.getElementById("onnx-metrics");
  const canvas = document.getElementById("onnx-canvas");

  if (!btnLoadModel || !btnUploadImg || !canvas) return;

  let session = null;
  let modelInputSize = 640;
  let loadedImage = null;
  let cachedOutputs = null;
  let cachedLetterbox = null;
  let lastInferMs = null;

  function getActiveClassNames(numClasses) {
    const preset = presetSelect.value;
    if (preset === "zerowaste") return CLASS_PRESETS.zerowaste;
    if (preset === "taco") return CLASS_PRESETS.taco;
    return Array.from({ length: numClasses }, (_, i) => `class_${i}`);
  }

  function redrawFromCache() {
    if (!cachedOutputs || !cachedLetterbox) return;
    const conf = parseFloat(confSlider.value);
    const decoded = decodeDetections(cachedOutputs, conf);
    // Auto-select matching class preset on first run if user left default
    if (decoded.numClasses === 6 && presetSelect.value === "zerowaste") {
      presetSelect.value = "taco";
    } else if (decoded.numClasses === 4 && presetSelect.value === "taco") {
      presetSelect.value = "zerowaste";
    }
    const classNames = getActiveClassNames(decoded.numClasses);
    renderMasksOnCanvas(canvas, cachedLetterbox, decoded, classNames, modelInputSize);
    canvas.hidden = false;

    const counts = {};
    for (const d of decoded.dets) {
      const name = classNames[d.classId] || `class_${d.classId}`;
      counts[name] = (counts[name] || 0) + 1;
    }
    const summary = Object.entries(counts)
      .map(([k, v]) => `<span class="count-chip">${k}: <strong>${v}</strong></span>`)
      .join("");
    metricsEl.innerHTML = `
      <span class="count-chip"><strong>${decoded.dets.length}</strong> dets @ conf≥${conf.toFixed(2)}</span>
      <span class="count-chip">${modelInputSize}×${modelInputSize} px · <strong>${lastInferMs.toFixed(0)} ms</strong> (WASM)</span>
      ${summary}
    `;
  }

  async function runInferenceOnLoadedImage() {
    if (!loadedImage) return;
    if (!session) {
      // Local image preview even before an ONNX model is loaded
      const { letterboxCanvas } = letterboxToTensor(loadedImage, modelInputSize);
      canvas.width = modelInputSize;
      canvas.height = modelInputSize;
      canvas.getContext("2d").drawImage(letterboxCanvas, 0, 0);
      canvas.hidden = false;
      statusEl.textContent =
        "Photo loaded in preview mode. Click 'Load .onnx Model' (e.g. zerowaste_emov2_5m.onnx) to run live masks.";
      return;
    }

    try {
      statusEl.textContent = `Running EMOv2-5M (${modelInputSize}×${modelInputSize} px) in browser…`;
      const { chw, letterboxCanvas } = letterboxToTensor(loadedImage, modelInputSize);
      const inputTensor = new window.ort.Tensor("float32", chw, [
        1,
        3,
        modelInputSize,
        modelInputSize,
      ]);
      const t0 = performance.now();
      const outputs = await session.run({ images: inputTensor });
      lastInferMs = performance.now() - t0;
      cachedOutputs = outputs;
      cachedLetterbox = letterboxCanvas;
      redrawFromCache();
      statusEl.textContent = `Inference complete in ${lastInferMs.toFixed(0)} ms — drag the confidence slider to filter masks live.`;
    } catch (err) {
      statusEl.textContent = `Inference failed: ${err.message}`;
    }
  }

  async function loadSessionFromBuffer(buffer, label, externalData = null) {
    try {
      statusEl.textContent = `Loading ONNX Runtime Web & "${label}"…`;
      const ort = await ensureOrtLoaded();
      const opts = { executionProviders: ["wasm"] };
      if (externalData && externalData.length > 0) {
        opts.externalData = externalData;
      }
      session = await ort.InferenceSession.create(buffer, opts);
      // Infer static square input size from model metadata when exposed
      const meta = session.inputMetadata && session.inputMetadata[0];
      if (meta && Array.isArray(meta.shape) && typeof meta.shape[2] === "number" && meta.shape[2] > 0) {
        modelInputSize = meta.shape[2];
      } else {
        modelInputSize = 640;
      }
      statusEl.textContent = `Model "${label}" ready (${modelInputSize}×${modelInputSize} px, O2O NMS-Free). Upload any waste photo to segment!`;
      if (loadedImage) {
        await runInferenceOnLoadedImage();
      }
    } catch (err) {
      statusEl.textContent = `Could not load "${label}": ${err.message}`;
    }
  }

  // Auto-probe web/models/zerowaste_emov2_5m.onnx (+ optional .onnx.data sidecar)
  (async () => {
    try {
      const head = await fetch("models/zerowaste_emov2_5m.onnx", { method: "HEAD" });
      if (!head.ok) return;
      const modelBuf = await (await fetch("models/zerowaste_emov2_5m.onnx")).arrayBuffer();
      const extData = [];
      const dataHead = await fetch("models/zerowaste_emov2_5m.onnx.data", { method: "HEAD" });
      if (dataHead.ok) {
        const dataBuf = await (await fetch("models/zerowaste_emov2_5m.onnx.data")).arrayBuffer();
        extData.push({ path: "zerowaste_emov2_5m.onnx.data", data: new Uint8Array(dataBuf) });
      }
      await loadSessionFromBuffer(modelBuf, "zerowaste_emov2_5m.onnx", extData);
    } catch {
      // Optional bundled model not present; user can load any local .onnx file
    }
  })();

  btnLoadModel.addEventListener("click", () => onnxInput.click());
  onnxInput.addEventListener("change", async () => {
    const files = Array.from(onnxInput.files || []);
    const onnxFile = files.find((f) => f.name.endsWith(".onnx"));
    if (!onnxFile) return;
    const buf = await onnxFile.arrayBuffer();
    const extData = [];
    for (const f of files) {
      if (f !== onnxFile && f.name.endsWith(".data")) {
        extData.push({ path: f.name, data: new Uint8Array(await f.arrayBuffer()) });
      }
    }
    await loadSessionFromBuffer(buf, onnxFile.name, extData);
  });

  btnUploadImg.addEventListener("click", () => imageInput.click());
  imageInput.addEventListener("change", () => {
    const file = imageInput.files && imageInput.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        loadedImage = img;
        cachedOutputs = null;
        runInferenceOnLoadedImage();
      };
      img.src = String(reader.result);
    };
    reader.readAsDataURL(file);
  });

  confSlider.addEventListener("input", () => {
    confVal.textContent = parseFloat(confSlider.value).toFixed(2);
    redrawFromCache();
  });

  presetSelect.addEventListener("change", () => {
    redrawFromCache();
  });
}
