/**
 * predict.js
 * Pipeline analisis citra pengelasan sederhana dengan fokus internal pada jalur las (Weld Seam):
 * 1. Deteksi area jalur las otomatis secara internal (menghilangkan dominasi latar belakang,
 *    permukaan logam luar sambungan, bayangan, dan pantulan cahaya).
 * 2. Jika deteksi jalur las gagal, otomatis fallback ke gambar asli dengan pemberitahuan jelas.
 * 3. Preprocessing konsisten (Gaussian 3x3 ringan + Mild Luminance CLAHE + Resize 224x224 RGB [-1, 1]).
 * 4. Klasifikasi 6 kategori menggunakan model MobileNetV2 ROI (fallback ke model full-image bila perlu).
 * 5. Komputasi Grad-CAM aktual yang dibatasi mask jalur las dengan transparansi wajar
 *    agar gambar asli tetap terlihat jelas dan tidak tertutup merah seluruhnya.
 */

const DEFAULT_CLASSES = [
  "Good Weld",
  "Burn Through",
  "Contamination",
  "Lack of Fusion",
  "Misalignment",
  "Lack of Penetration"
];

const CATEGORY_COLORS = {
  "Good Weld": "#198754",
  "Burn Through": "#DC3545",
  "Contamination": "#FD7E14",
  "Lack of Fusion": "#0D6EFD",
  "Misalignment": "#6F42C1",
  "Lack of Penetration": "#FFC107"
};

const CLASS_DESCRIPTIONS = {
  "Good Weld": "Jalur pengelasan tampak seragam, kontur riak teratur, dan penyatuan sambungan baik tanpa indikasi cacat dominan.",
  "Burn Through": "Terindikasi lubang atau penembusan berlebih pada jalur las akibat masukan panas terlalu tinggi.",
  "Contamination": "Terindikasi pengotor (oksida, minyak, debu, atau inklusi) di sepanjang permukaan jalur pengelasan.",
  "Lack of Fusion": "Logam las pada jalur sambungan tampak tidak menyatu sempurna dengan logam induk atau lapisan sebelumnya.",
  "Misalignment": "Kedua sisi pelat sambungan tidak sejajar secara geometris di sepanjang jalur pengelasan.",
  "Lack of Penetration": "Akar sambungan las belum terisi logam cair secara penuh sehingga kedalaman penetrasi kurang."
};

const CLASS_RECOMMENDATIONS = {
  "Good Weld": "Kondisi jalur las dinilai baik oleh model. Lanjutkan inspeksi visual berkala sesuai standar mutu.",
  "Burn Through": "Periksa parameter arus las dan kecepatan gerak obor, evaluasi kerusakan pelat dasar, serta lakukan perbaikan sambungan.",
  "Contamination": "Bersihkan permukaan aluminium dari oksida/minyak dan periksa aliran gas pelindung argon serta elektroda tungsten.",
  "Lack of Fusion": "Evaluasi sudut obor dan masukan panas pada tepi kampuh; lakukan pengujian tak rusak (NDT) untuk memastikan fusi.",
  "Misalignment": "Periksa penjepitan benda kerja (fixture) dan keselarasan pelat sebelum proses pengelasan ulang.",
  "Lack of Penetration": "Evaluasi celah akar (root gap), arus las, dan kecepatan pengelasan serta verifikasi dengan uji NDT."
};

// Model validasi gambar las vs non-las (wajib berjalan sebelum klasifikasi cacat)
const VALIDATOR_MODEL_PATH = "model/validator_tfjs/model.json";
const VALIDATOR_METRICS_PATH = "model/validator_metrics.json";
let VALIDATOR_THRESHOLD = 0.78;

// Model utama fokus ROI jalur las + fallback model full-image
const ROI_MODEL_PATH = "model/roi_tfjs/model.json";
const ROI_BB_PATH = "model/roi_gradcam_backbone_tfjs/model.json";
const ROI_HD_PATH = "model/roi_gradcam_head_tfjs/model.json";
const FULL_MODEL_PATH = "model/tensorflowjs/model.json";
const FULL_BB_PATH = "model/gradcam_backbone_tfjs/model.json";
const FULL_HD_PATH = "model/gradcam_head_tfjs/model.json";
const LABELS_PATH = "model/class_labels.json";

// Model YOLOv8n 3 kelas (Bad Weld, Good Weld, Defect) via ONNX Runtime Web
const YOLO_ONNX_PATH = "https://raw.githubusercontent.com/NAWACIME/welding-photo-inspection/main/model/object_detection/yolo_3class.onnx";
const YOLO_INPUT_SIZE = 320;
const YOLO_CLASSES = ["Bad Weld", "Good Weld", "Defect"];
const YOLO_COLORS = {
  "Good Weld": "#198754",
  "Bad Weld": "#DC3545",
  "Defect": "#FD7E14"
};

let validatorModel = null;
let roiModel = null;
let roiBackbone = null;
let roiHead = null;
let fullModel = null;
let fullBackbone = null;
let fullHead = null;
let yoloSession = null;
let yoloLoadPromise = null;
let classLabels = [...DEFAULT_CLASSES];
let selectedFile = null;
let lastGradcamState = null;

document.addEventListener("DOMContentLoaded", () => {
  initInspectionPage();
});

async function initInspectionPage() {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("imageInput");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const resetBtn = document.getElementById("resetBtn");
  const uploadAnotherBtn = document.getElementById("uploadAnotherBtn");
  const downloadBtn = document.getElementById("downloadDetectionBtn");

  if (!dropzone || !fileInput) return;

  await loadModels();

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) handleFileSelection(e.target.files[0]);
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files[0]) handleFileSelection(files[0]);
  });

  if (analyzeBtn) analyzeBtn.addEventListener("click", () => runAnalysis());
  if (resetBtn) resetBtn.addEventListener("click", () => resetInspection());
  if (uploadAnotherBtn) {
    uploadAnotherBtn.addEventListener("click", () => {
      resetInspection();
      fileInput.click();
    });
  }
  const uploadAnotherBeadBtn = document.getElementById("uploadAnotherBeadBtn");
  if (uploadAnotherBeadBtn) {
    uploadAnotherBeadBtn.addEventListener("click", () => {
      resetInspection();
      fileInput.click();
    });
  }
  if (downloadBtn) {
    downloadBtn.addEventListener("click", () => downloadDetectionResult());
  }

  const zoomOrigBtn = document.getElementById("zoomOriginalBtn");
  const zoomMaskBtn = document.getElementById("zoomMaskBtn");
  const zoomDetBtn = document.getElementById("zoomDetectionBtn");
  const zoomClose = document.getElementById("zoomModalClose");
  const zoomBackdrop = document.getElementById("zoomModalBackdrop");
  const opacitySlider = document.getElementById("heatmapOpacitySlider");
  if (zoomOrigBtn) zoomOrigBtn.addEventListener("click", () => openZoomModal("originalCanvas", "A. ORIGINAL IMAGE"));
  if (zoomMaskBtn) zoomMaskBtn.addEventListener("click", () => openZoomModal("maskCanvas", "B. WELD BEAD MASK"));
  if (zoomDetBtn) zoomDetBtn.addEventListener("click", () => openZoomModal("gradcamCanvas", "C. AI ANALYSIS RESULT"));
  const zoomYoloBtn = document.getElementById("zoomYoloBtn");
  if (zoomYoloBtn) zoomYoloBtn.addEventListener("click", () => openZoomModal("yoloCanvas", "D. YOLO DETECTION RESULT (3 KELAS)"));
  if (zoomClose) zoomClose.addEventListener("click", closeZoomModal);
  if (zoomBackdrop) zoomBackdrop.addEventListener("click", closeZoomModal);
  if (opacitySlider) {
    opacitySlider.addEventListener("input", () => {
      setText("heatmapOpacityValue", `${opacitySlider.value}%`);
      if (lastGradcamState) drawGradcamCanvas();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeZoomModal();
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const url = btn.getAttribute("data-sample");
      if (!url) return;
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error("Sampel tidak ditemukan.");
        const blob = await res.blob();
        const name = url.split("/").pop() || "sample.png";
        handleFileSelection(new File([blob], name, { type: "image/png" }));
      } catch (err) {
        showValidationError(`Gagal memuat sampel: ${err.message}`);
      }
    });
  });
}

/**
 * Memuat model TensorFlow.js ROI jalur las (utama) dan full-image (fallback).
 */
async function loadModels() {
  const modelAlert = document.getElementById("modelErrorAlert");
  const modelErrorMsg = document.getElementById("modelErrorMessage");
  const analyzeBtn = document.getElementById("analyzeBtn");

  if (typeof tf === "undefined") {
    showModelError(modelAlert, modelErrorMsg, "TensorFlow.js belum termuat.");
    if (analyzeBtn) analyzeBtn.disabled = true;
    return;
  }

  try {
    const [lblRes, valMetaRes] = await Promise.all([
      fetch(LABELS_PATH, { cache: "no-store" }).catch(() => null),
      fetch(VALIDATOR_METRICS_PATH, { cache: "no-store" }).catch(() => null)
    ]);
    if (lblRes && lblRes.ok) {
      const parsed = await lblRes.json();
      if (Array.isArray(parsed?.classes)) classLabels = parsed.classes;
    }
    if (valMetaRes && valMetaRes.ok) {
      const valParsed = await valMetaRes.json();
      if (typeof valParsed?.recommended_welding_threshold === "number") {
        VALIDATOR_THRESHOLD = valParsed.recommended_welding_threshold;
      }
    }

    // Muat model validator (WELDING vs NON-WELDING) & model ROI utama
    const [vM, rM, rB, rH] = await Promise.all([
      tf.loadLayersModel(VALIDATOR_MODEL_PATH),
      tf.loadLayersModel(ROI_MODEL_PATH),
      tf.loadLayersModel(ROI_BB_PATH),
      tf.loadLayersModel(ROI_HD_PATH)
    ]);
    validatorModel = vM;
    roiModel = rM;
    roiBackbone = rB;
    roiHead = rH;

    // Muat model full-image secara asinkron sebagai fallback bila jalur las gagal terdeteksi
    Promise.all([
      tf.loadLayersModel(FULL_MODEL_PATH),
      tf.loadLayersModel(FULL_BB_PATH),
      tf.loadLayersModel(FULL_HD_PATH)
    ])
      .then(([fM, fB, fH]) => {
        fullModel = fM;
        fullBackbone = fB;
        fullHead = fH;
      })
      .catch(() => {
        // Fallback opsional; jika gagal tetap pakai roiModel
      });

    // Muat model YOLOv8n 3 kelas (ONNX Runtime Web) secara paralel non-blokir
    if (typeof ort !== "undefined") {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
      yoloLoadPromise = ort.InferenceSession.create(YOLO_ONNX_PATH, { executionProviders: ["wasm"] })
        .then((sess) => {
          yoloSession = sess;
          return sess;
        })
        .catch(() => {
          yoloSession = null;
          return null;
        });
    }

    if (modelAlert) modelAlert.style.display = "none";
  } catch (err) {
    roiModel = null;
    showModelError(
      modelAlert,
      modelErrorMsg,
      "Model CNN TensorFlow.js (model/roi_tfjs/model.json) belum tersedia atau gagal dimuat."
    );
    if (analyzeBtn) analyzeBtn.disabled = true;
  }
}

function handleFileSelection(file) {
  const validationEl = document.getElementById("fileValidationAlert");
  const previewBox = document.getElementById("previewBox");
  const previewImg = document.getElementById("previewImage");
  const analyzeBtn = document.getElementById("analyzeBtn");

  if (validationEl) validationEl.style.display = "none";

  const allowedTypes = ["image/jpeg", "image/jpg", "image/png"];
  if (!allowedTypes.includes(file.type) && !/\.(jpg|jpeg|png)$/i.test(file.name)) {
    selectedFile = null;
    if (previewBox) previewBox.classList.remove("visible");
    if (analyzeBtn) analyzeBtn.disabled = true;
    showValidationError("Format file tidak valid. Harap unggah gambar JPG, JPEG, atau PNG.");
    return;
  }

  if (file.size > 15 * 1024 * 1024) {
    selectedFile = null;
    if (previewBox) previewBox.classList.remove("visible");
    if (analyzeBtn) analyzeBtn.disabled = true;
    showValidationError("Ukuran file melebihi batas 15 MB.");
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImg.onload = () => {
      setText("previewFileDim", `Dimensi: ${previewImg.naturalWidth} × ${previewImg.naturalHeight} px`);
    };
    previewImg.src = ev.target.result;
    setText("previewFileName", `Nama File: ${file.name}`);
    setText("previewFileSize", `Ukuran: ${(file.size / 1024).toFixed(1)} KB`);
    if (previewBox) previewBox.classList.add("visible");
    if (analyzeBtn) analyzeBtn.disabled = !roiModel;
  };
  reader.readAsDataURL(file);
}

/**
 * Menjalankan identifikasi area jalur las internal, preprocessing, klasifikasi CNN,
 * serta visualisasi Grad-CAM yang dibatasi pada area jalur pengelasan.
 */
async function runAnalysis() {
  const loadingPanel = document.getElementById("loadingIndicator");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const previewImg = document.getElementById("previewImage");

  if (!roiModel || !validatorModel || !selectedFile || !previewImg?.src) {
    showValidationError("Silakan pilih gambar hasil pengelasan dan pastikan seluruh model CNN sudah termuat.");
    return;
  }

  if (loadingPanel) loadingPanel.classList.add("visible");
  if (analyzeBtn) analyzeBtn.disabled = true;
  updateLoadingProgress(10);

  try {
    await new Promise((r) => setTimeout(r, 25));
    const imgW = previewImg.naturalWidth || 224;
    const imgH = previewImg.naturalHeight || 224;

    // 0. VALIDASI WAJIB: Pastikan gambar adalah hasil pengelasan sebelum menjalankan model cacat
    updateLoadingProgress(30);
    await new Promise((r) => setTimeout(r, 15));
    const valCanvas = resizeFullCanvas(previewImg);
    const valProbs = tf.tidy(() => {
      const t = tf.browser.fromPixels(valCanvas, 3).toFloat().div(127.5).sub(1.0);
      const out = validatorModel.predict(t.expandDims(0));
      const outT = Array.isArray(out) ? out[0] : out;
      return Array.from(outT.dataSync());
    });
    const weldingProb = valProbs[1] ?? 0;

    if (weldingProb < VALIDATOR_THRESHOLD) {
      updateLoadingProgress(100);
      renderNonWeldingRejection(weldingProb);
      return;
    }

    // 1. Segmentasi Badan Weld Bead & Validasi Kualitas Mask (Section 3 & 4)
    updateLoadingProgress(55);
    await new Promise((r) => setTimeout(r, 15));
    const seamResult = segmentWeldBeadInternal(previewImg, imgW, imgH);
    if (!seamResult.valid) {
      updateLoadingProgress(100);
      renderWeldBeadFailure(seamResult.quality);
      return;
    }

    // 2. Siapkan input Soft-Masked Weld Bead ROI 224x224 konsisten dengan training
    const inputCanvas = preprocessSoftMaskedWeldBead(previewImg, seamResult);

    const activeModel = roiModel;
    const activeBackbone = roiBackbone;
    const activeHead = roiHead;

    // 3. Klasifikasi CNN 6 kelas
    updateLoadingProgress(75);
    await new Promise((r) => setTimeout(r, 15));
    const rawProbs = tf.tidy(() => {
      let t = tf.browser.fromPixels(inputCanvas, 3).toFloat().div(127.5).sub(1.0);
      const out = activeModel.predict(t.expandDims(0));
      const outT = Array.isArray(out) ? out[0] : out;
      return Array.from(outT.dataSync());
    });

    const sumP = rawProbs.reduce((a, b) => a + b, 0);
    const probabilities = Math.abs(sumP - 1.0) > 0.05 ? softmaxArray(rawProbs) : rawProbs;
    let topIdx = 0;
    for (let i = 1; i < probabilities.length; i++) {
      if (probabilities[i] > probabilities[topIdx]) topIdx = i;
    }

    // 4. Jalankan YOLOv8n 3 kelas (jika sesi ONNX siap) & hitung Grad-CAM fokus weld bead
    updateLoadingProgress(86);
    await new Promise((r) => setTimeout(r, 15));
    if (!yoloSession && yoloLoadPromise) {
      await yoloLoadPromise;
    }
    const yoloDetections = yoloSession ? await runYoloDetection(previewImg, imgW, imgH, 0.25, 0.45) : null;

    updateLoadingProgress(93);
    await new Promise((r) => setTimeout(r, 15));
    const { x1, y1, x2, y2 } = seamResult.box;
    const regionW = Math.max(1, x2 - x1);
    const regionH = Math.max(1, y2 - y1);

    let fullHeatmap = null;
    if (activeBackbone && activeHead) {
      const regionHmap = tf.tidy(() => {
        let t = tf.browser.fromPixels(inputCanvas, 3).toFloat().div(127.5).sub(1.0);
        const convMaps = activeBackbone.predict(t.expandDims(0));
        const gradFn = tf.grad((cMap) => activeHead.predict(cMap).gather([topIdx], 1).squeeze());
        const grads = gradFn(convMaps);
        const pooled = grads.mean([0, 1, 2]);
        const weighted = convMaps.squeeze([0]).mul(pooled).sum(-1);
        const relu = tf.relu(weighted);
        const maxV = relu.max();
        const norm = tf.where(maxV.greater(1e-8), relu.div(maxV), relu);
        const upsampled = tf.image.resizeBilinear(norm.expandDims(0).expandDims(-1), [regionH, regionW]).squeeze();
        return Float32Array.from(upsampled.dataSync());
      });

      fullHeatmap = new Float32Array(imgW * imgH);
      for (let ry = 0; ry < regionH; ry++) {
        const dstY = y1 + ry;
        if (dstY < 0 || dstY >= imgH) continue;
        for (let rx = 0; rx < regionW; rx++) {
          const dstX = x1 + rx;
          if (dstX < 0 || dstX >= imgW) continue;
          const fullIdx = dstY * imgW + dstX;
          if (seamResult.seamMaskFull[fullIdx] > 0) {
            fullHeatmap[fullIdx] = regionHmap[ry * regionW + rx];
          }
        }
      }
    }

    updateLoadingProgress(100);
    renderResults(previewImg, imgW, imgH, probabilities, topIdx, fullHeatmap, seamResult, weldingProb, yoloDetections);
  } catch (err) {
    showValidationError(`Terjadi kesalahan saat menganalisis gambar: ${err.message}`);
  } finally {
    if (loadingPanel) loadingPanel.classList.remove("visible");
    if (analyzeBtn) analyzeBtn.disabled = !roiModel || !validatorModel;
  }
}

/**
 * Menghentikan seluruh proses analisis dan menampilkan pesan penolakan resmi untuk gambar non-pengelasan.
 */
function renderNonWeldingRejection(weldingProb) {
  const emptyState = document.getElementById("resultsEmptyState");
  const beadFailPanel = document.getElementById("weldBeadFailedPanel");
  const classPanel = document.getElementById("classificationPanel");
  const bottomSec = document.getElementById("bottomResultsSection");
  const nonWeldingPanel = document.getElementById("nonWeldingPanel");

  if (emptyState) emptyState.style.display = "none";
  if (beadFailPanel) beadFailPanel.style.display = "none";
  if (classPanel) classPanel.style.display = "none";
  if (bottomSec) bottomSec.style.display = "none";
  if (nonWeldingPanel) nonWeldingPanel.style.display = "block";

  setText(
    "validatorRejectScore",
    `Probabilitas gambar las: ${(weldingProb * 100).toFixed(1)}% (ambang minimum ${(VALIDATOR_THRESHOLD * 100).toFixed(0)}%)`
  );
}

/**
 * Menghentikan analisis jika segmentasi badan jalur las (weld bead) gagal validasi kualitas mask.
 */
function renderWeldBeadFailure(quality) {
  const emptyState = document.getElementById("resultsEmptyState");
  const nonWeldingPanel = document.getElementById("nonWeldingPanel");
  const beadFailPanel = document.getElementById("weldBeadFailedPanel");
  const classPanel = document.getElementById("classificationPanel");
  const bottomSec = document.getElementById("bottomResultsSection");

  if (emptyState) emptyState.style.display = "none";
  if (nonWeldingPanel) nonWeldingPanel.style.display = "none";
  if (classPanel) classPanel.style.display = "none";
  if (bottomSec) bottomSec.style.display = "none";
  if (beadFailPanel) beadFailPanel.style.display = "block";

  setText("weldBeadFailReason", quality?.reason || "Segmentasi gagal validasi.");
}

/**
 * Menampilkan hasil lengkap dengan urutan A. Original, B. Weld Bead Mask, C. AI Analysis Result, D. YOLO.
 */
function renderResults(imgEl, imgW, imgH, probabilities, topIdx, fullHeatmap, seamResult, weldingProb, yoloDetections = null) {
  const emptyState = document.getElementById("resultsEmptyState");
  const nonWeldingPanel = document.getElementById("nonWeldingPanel");
  const beadFailPanel = document.getElementById("weldBeadFailedPanel");
  const classPanel = document.getElementById("classificationPanel");
  const bottomSec = document.getElementById("bottomResultsSection");

  if (emptyState) emptyState.style.display = "none";
  if (nonWeldingPanel) nonWeldingPanel.style.display = "none";
  if (beadFailPanel) beadFailPanel.style.display = "none";
  if (classPanel) classPanel.style.display = "block";
  if (bottomSec) bottomSec.style.display = "block";

  setText("validationStatusBadge", `WELDING IMAGE · ${(weldingProb * 100).toFixed(1)}%`);

  const topClass = classLabels[topIdx] || DEFAULT_CLASSES[topIdx];
  const topProb = probabilities[topIdx] || 0;
  const catColor = CATEGORY_COLORS[topClass] || "#343A40";
  const areaPctStr = `${(seamResult.quality.areaFrac * 100).toFixed(1)}%`;

  const focusBadge = document.getElementById("seamFocusBadge");
  if (focusBadge) focusBadge.textContent = `Weld Bead Mask (${areaPctStr})`;
  setText(
    "maskCoverageNote",
    `Mask badan weld bead & tepi sambungan (weld toe) teridentifikasi pada ${areaPctStr} luas citra dengan rasio kontras ${seamResult.quality.contrastRatio.toFixed(2)}x.`
  );

  // BAGIAN KANAN: Kategori tertinggi, confidence score, penjelasan, grafik 6 kelas
  const badgeEl = document.getElementById("resultCategoryBadge");
  if (badgeEl) {
    badgeEl.style.backgroundColor = catColor;
    badgeEl.style.borderColor = catColor;
    badgeEl.style.color = topClass === "Lack of Penetration" ? "#212529" : "#FFFFFF";
  }
  setText("resultPredictedClass", topClass);
  setText("resultConfidence", `Confidence Score: ${(topProb * 100).toFixed(2)}%`);
  setText("resultClassDescription", CLASS_DESCRIPTIONS[topClass] || "-");

  const probContainer = document.getElementById("probabilityBarsContainer");
  if (probContainer) {
    const ranked = classLabels
      .map((label, idx) => ({ label, prob: probabilities[idx] ?? 0 }))
      .sort((a, b) => b.prob - a.prob);
    probContainer.innerHTML = "";
    ranked.forEach((item) => {
      const pct = (item.prob * 100).toFixed(2);
      const col = CATEGORY_COLORS[item.label] || "#343A40";
      const barDiv = document.createElement("div");
      barDiv.className = "prob-item";
      barDiv.innerHTML = `
        <div class="prob-header">
          <span style="display:inline-flex;align-items:center;gap:6px;">
            <span class="legend-swatch" style="background:${col};"></span>
            ${item.label}
          </span>
          <span>${pct}%</span>
        </div>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" style="width:${pct}%;background-color:${col};"></div>
        </div>
      `;
      probContainer.appendChild(barDiv);
    });
  }

  // BAGIAN BAWAH 1: A. ORIGINAL IMAGE
  const origCanvas = document.getElementById("originalCanvas");
  if (origCanvas) {
    origCanvas.width = imgW;
    origCanvas.height = imgH;
    const oCtx = origCanvas.getContext("2d");
    oCtx.clearRect(0, 0, imgW, imgH);
    oCtx.drawImage(imgEl, 0, 0, imgW, imgH);
  }

  // BAGIAN BAWAH 2: B. WELD BEAD MASK (badan weld bead + tepi weld toe dalam hijau transparan)
  const maskCanvas = document.getElementById("maskCanvas");
  if (maskCanvas) {
    maskCanvas.width = imgW;
    maskCanvas.height = imgH;
    const mCtx = maskCanvas.getContext("2d");
    mCtx.clearRect(0, 0, imgW, imgH);
    mCtx.drawImage(imgEl, 0, 0, imgW, imgH);

    const offM = document.createElement("canvas");
    offM.width = imgW;
    offM.height = imgH;
    const omCtx = offM.getContext("2d");
    const imM = omCtx.createImageData(imgW, imgH);
    const md = imM.data;
    for (let i = 0; i < seamResult.seamMaskFull.length; i++) {
      const p = i * 4;
      if (seamResult.seamMaskFull[i] > 0) {
        md[p] = 25; md[p + 1] = 135; md[p + 2] = 84; md[p + 3] = 115;
      } else {
        md[p] = 18; md[p + 1] = 20; md[p + 2] = 22; md[p + 3] = 145;
      }
    }
    omCtx.putImageData(imM, 0, 0);
    mCtx.drawImage(offM, 0, 0);

    // Garis batas tipis ROI weld bead
    mCtx.strokeStyle = "#FFC107";
    mCtx.lineWidth = Math.max(2, Math.round(Math.min(imgW, imgH) * 0.004));
    mCtx.strokeRect(
      seamResult.box.x1,
      seamResult.box.y1,
      seamResult.box.x2 - seamResult.box.x1,
      seamResult.box.y2 - seamResult.box.y1
    );
  }

  // BAGIAN BAWAH 3: C. AI ANALYSIS RESULT (Grad-CAM terfokus badan weld bead)
  lastGradcamState = { imgEl, imgW, imgH, fullHeatmap };
  drawGradcamCanvas();

  // BAGIAN BAWAH 4: D. YOLO DETECTION RESULT (3 kelas: Good Weld, Bad Weld, Defect)
  const odPill = document.getElementById("odAvailabilityPill");
  const yoloUnavail = document.getElementById("yoloUnavailableBox");
  const yoloActive = document.getElementById("yoloActivePanel");
  const zoomYoloBtn = document.getElementById("zoomYoloBtn");

  const yoloCounts = { "Good Weld": 0, "Bad Weld": 0, "Defect": 0 };
  const hasYolo = Array.isArray(yoloDetections);
  if (hasYolo) {
    yoloDetections.forEach((d) => {
      if (Object.prototype.hasOwnProperty.call(yoloCounts, d.label)) yoloCounts[d.label]++;
    });
    if (odPill) {
      odPill.textContent = `YOLO Aktif (${yoloDetections.length} deteksi)`;
      odPill.className = "pill pill-dark";
    }
    if (yoloUnavail) yoloUnavail.style.display = "none";
    if (yoloActive) yoloActive.style.display = "block";
    if (zoomYoloBtn) zoomYoloBtn.style.display = "inline-flex";

    setText("yoloTotalCount", String(yoloDetections.length));
    setText("yoloGoodCount", String(yoloCounts["Good Weld"]));
    setText("yoloBadCount", String(yoloCounts["Bad Weld"]));
    setText("yoloDefectCount", String(yoloCounts["Defect"]));

    renderYoloComparison(imgEl, imgW, imgH, yoloDetections);
  } else {
    if (odPill) {
      odPill.textContent = "YOLO ONNX: Gagal Dimuat";
      odPill.className = "pill";
    }
    if (yoloUnavail) {
      yoloUnavail.textContent = "Model YOLOv8n ONNX tidak dapat dijalankan di browser (periksa ONNX Runtime Web). Tidak dibuat bounding box acak maupun dari Grad-CAM.";
      yoloUnavail.style.display = "block";
    }
    if (yoloActive) yoloActive.style.display = "none";
    if (zoomYoloBtn) zoomYoloBtn.style.display = "none";
  }

  // BAGIAN BAWAH 5: Tabel DETECTION RESULTS & INSPECTION SUMMARY (Bahasa Indonesia Sederhana & Jujur)
  const confPct = (topProb * 100).toFixed(2);
  const confStr = `${confPct}%`;
  const valStr = `Jalur pengelasan teridentifikasi (${areaPctStr} luas citra) · Validasi gambar ${(weldingProb * 100).toFixed(1)}%`;
  const isGood = topClass === "Good Weld";
  const isLowConf = topProb < 0.60;

  const yoloRightSummary = hasYolo
    ? ` | YOLO 3 Kelas: ${yoloDetections.length} kotak (Good Weld: ${yoloCounts["Good Weld"]}, Bad Weld: ${yoloCounts["Bad Weld"]}, Defect: ${yoloCounts["Defect"]})`
    : "";

  setText(
    "detectionSummaryRightText",
    isGood
      ? `Badan jalur las teridentifikasi. MobileNetV2: Good Weld (${confStr})${yoloRightSummary}.`
      : `Badan jalur las teridentifikasi. MobileNetV2: ${topClass} (${confStr})${yoloRightSummary}.`
  );

  const detBody = document.getElementById("detectionResultsBody");
  if (detBody) {
    const badgeCol = CATEGORY_COLORS[topClass] || "#343A40";
    const textCol = topClass === "Lack of Penetration" ? "#212529" : "#FFFFFF";
    let rowsHtml = `
      <tr>
        <td>1</td>
        <td>
          <span class="pill" style="background-color:${badgeCol};border-color:${badgeCol};color:${textCol};">
            ${topClass}
          </span>
        </td>
        <td><strong>${confStr}</strong></td>
        <td>Klasifikasi CNN MobileNetV2 (6 kategori · badan weld bead)</td>
      </tr>
    `;

    if (hasYolo) {
      if (yoloDetections.length === 0) {
        rowsHtml += `
          <tr>
            <td>2</td>
            <td><span class="pill">YOLO Object Detection</span></td>
            <td>-</td>
            <td>Tidak ada objek terdeteksi di atas ambang keyakinan 25% oleh model YOLOv8n 3 kelas.</td>
          </tr>
        `;
      } else {
        yoloDetections.forEach((det, idx) => {
          const yCol = YOLO_COLORS[det.label] || "#343A40";
          const yConf = `${(det.confidence * 100).toFixed(1)}%`;
          const coords = `[${Math.round(det.x1)}, ${Math.round(det.y1)}, ${Math.round(det.x2)}, ${Math.round(det.y2)}]`;
          rowsHtml += `
            <tr>
              <td>${idx + 2}</td>
              <td>
                <span class="pill" style="background-color:${yCol};border-color:${yCol};color:#FFFFFF;">
                  YOLO · ${det.label}
                </span>
              </td>
              <td><strong>${yConf}</strong></td>
              <td>Bounding box terdeteksi pada koordinat piksel ${coords}</td>
            </tr>
          `;
        });
      }
    }
    detBody.innerHTML = rowsHtml;
  }

  setText("sumValidation", valStr);
  setText("sumCategory", topClass);
  setText("sumConfidence", confStr);
  setText(
    "sumDetectionStatus",
    hasYolo
      ? `Total ${yoloDetections.length} lokasi — Good Weld: ${yoloCounts["Good Weld"]}, Bad Weld: ${yoloCounts["Bad Weld"]}, Defect: ${yoloCounts["Defect"]}`
      : "Model YOLO ONNX tidak tersedia pada sesi browser ini."
  );

  let condText = "";
  if (hasYolo) {
    const hasBadOrDefect = yoloCounts["Bad Weld"] > 0 || yoloCounts["Defect"] > 0;
    if (hasBadOrDefect && !isGood) {
      condText = `Sistem menemukan indikasi area bermasalah pada jalur pengelasan melalui model YOLO (Bad Weld: ${yoloCounts["Bad Weld"]}, Defect: ${yoloCounts["Defect"]}, Good Weld: ${yoloCounts["Good Weld"]}). Berdasarkan klasifikasi MobileNetV2 pada badan weld bead, kategori yang paling mungkin adalah ${topClass} (${confStr}). Diperlukan pemeriksaan lanjutan untuk memastikan kondisi cacat.`;
    } else if (!hasBadOrDefect && yoloCounts["Good Weld"] > 0 && isGood) {
      condText = `Model YOLO mendeteksi ${yoloCounts["Good Weld"]} area Good Weld tanpa indikasi Bad Weld/Defect, sejalan dengan klasifikasi MobileNetV2 yaitu Good Weld (${confStr}).`;
    } else {
      condText = `Model YOLO mendeteksi ${yoloDetections.length} area (Good Weld: ${yoloCounts["Good Weld"]}, Bad Weld: ${yoloCounts["Bad Weld"]}, Defect: ${yoloCounts["Defect"]}), sedangkan klasifikasi MobileNetV2 memprediksi ${topClass} (${confStr}). Perlu tinjauan visual operator karena kedua model dilatih pada taksonomi kelas yang berbeda (3 kelas vs 6 kelas).`;
    }
  } else {
    condText = isLowConf
      ? `Jalur pengelasan berhasil diidentifikasi, namun prediksi AI (${confStr}) belum cukup meyakinkan. Diperlukan pemeriksaan lebih lanjut.`
      : `Jalur pengelasan berhasil diidentifikasi. Berdasarkan analisis CNN, kategori yang paling mungkin adalah ${topClass} dengan tingkat keyakinan model sebesar ${confStr}.`;
  }
  setText("sumCondition", condText);
  setText("sumRecommendation", CLASS_RECOMMENDATIONS[topClass] || "-");

  bottomSec?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function drawGradcamCanvas() {
  const gradCanvas = document.getElementById("gradcamCanvas");
  if (!gradCanvas || !lastGradcamState) return;
  const { imgEl, imgW, imgH, fullHeatmap } = lastGradcamState;
  const slider = document.getElementById("heatmapOpacitySlider");
  const opacityFrac = slider ? Math.min(1, Math.max(0, Number(slider.value) / 100)) : 0.45;
  const maxAlpha = Math.round(opacityFrac * 255);

  gradCanvas.width = imgW;
  gradCanvas.height = imgH;
  const gCtx = gradCanvas.getContext("2d");
  gCtx.clearRect(0, 0, imgW, imgH);
  gCtx.drawImage(imgEl, 0, 0, imgW, imgH);

  if (fullHeatmap && maxAlpha > 0) {
    const off = document.createElement("canvas");
    off.width = imgW;
    off.height = imgH;
    const offCtx = off.getContext("2d");
    const imData = offCtx.createImageData(imgW, imgH);
    const d = imData.data;

    for (let i = 0; i < fullHeatmap.length; i++) {
      const v = fullHeatmap[i];
      if (v > 0.14) {
        const scaled = (v - 0.14) / 0.86;
        const [r, g, b] = jetColor(scaled);
        const p = i * 4;
        d[p] = r;
        d[p + 1] = g;
        d[p + 2] = b;
        d[p + 3] = Math.round(scaled * maxAlpha);
      }
    }
    offCtx.putImageData(imData, 0, 0);
    gCtx.drawImage(off, 0, 0);
  }
}

function openZoomModal(canvasId, title) {
  const srcCanvas = document.getElementById(canvasId);
  const modal = document.getElementById("imageZoomModal");
  const modalImg = document.getElementById("zoomModalImg");
  if (!srcCanvas || srcCanvas.width === 0 || !modal || !modalImg) return;
  setText("zoomModalTitle", title);
  modalImg.src = srcCanvas.toDataURL("image/png");
  modal.style.display = "flex";
}

function closeZoomModal() {
  const modal = document.getElementById("imageZoomModal");
  if (modal) modal.style.display = "none";
}

function downloadDetectionResult() {
  const yoloCanvas = document.getElementById("yoloCanvas");
  const yoloActive = document.getElementById("yoloActivePanel");
  const useYolo = yoloActive && yoloActive.style.display !== "none" && yoloCanvas && yoloCanvas.width > 0;
  const targetCanvas = useYolo ? yoloCanvas : document.getElementById("gradcamCanvas");
  if (!targetCanvas || targetCanvas.width === 0) return;
  const link = document.createElement("a");
  const baseName = selectedFile?.name ? selectedFile.name.replace(/\.[^.]+$/, "") : "welding";
  link.download = `detection_result_${baseName}.png`;
  link.href = targetCanvas.toDataURL("image/png");
  link.click();
}

// ============================================================================
// Inferensi YOLOv8n 3 Kelas via ONNX Runtime Web (Letterbox 320x320 + NMS)
// ============================================================================
async function runYoloDetection(imgEl, imgW, imgH, confThresh = 0.25, iouThresh = 0.45) {
  const sz = YOLO_INPUT_SIZE;
  const r = Math.min(sz / imgW, sz / imgH);
  const newW = Math.round(imgW * r);
  const newH = Math.round(imgH * r);
  const padX = (sz - newW) / 2;
  const padY = (sz - newH) / 2;

  const lb = document.createElement("canvas");
  lb.width = sz;
  lb.height = sz;
  const lCtx = lb.getContext("2d");
  lCtx.fillStyle = "rgb(114, 114, 114)";
  lCtx.fillRect(0, 0, sz, sz);
  lCtx.drawImage(imgEl, 0, 0, imgW, imgH, Math.round(padX - 0.1), Math.round(padY - 0.1), newW, newH);

  const rgba = lCtx.getImageData(0, 0, sz, sz).data;
  const area = sz * sz;
  const chw = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const p = i * 4;
    chw[i] = rgba[p] / 255.0;
    chw[area + i] = rgba[p + 1] / 255.0;
    chw[2 * area + i] = rgba[p + 2] / 255.0;
  }

  const inputName = yoloSession.inputNames[0];
  const outputName = yoloSession.outputNames[0];
  const tensor = new ort.Tensor("float32", chw, [1, 3, sz, sz]);
  const resMap = await yoloSession.run({ [inputName]: tensor });
  const out = resMap[outputName];
  const data = out.data;
  const numBoxes = out.dims[2]; // [1, 7, 2100]

  const rawBoxes = [];
  for (let i = 0; i < numBoxes; i++) {
    let bestCls = 0;
    let bestConf = data[4 * numBoxes + i];
    for (let c = 1; c < YOLO_CLASSES.length; c++) {
      const sc = data[(4 + c) * numBoxes + i];
      if (sc > bestConf) {
        bestConf = sc;
        bestCls = c;
      }
    }
    if (bestConf < confThresh) continue;

    const cx = data[0 * numBoxes + i];
    const cy = data[1 * numBoxes + i];
    const w = data[2 * numBoxes + i];
    const h = data[3 * numBoxes + i];

    const x1 = Math.max(0, (cx - w / 2 - padX) / r);
    const y1 = Math.max(0, (cy - h / 2 - padY) / r);
    const x2 = Math.min(imgW, (cx + w / 2 - padX) / r);
    const y2 = Math.min(imgH, (cy + h / 2 - padY) / r);
    if (x2 - x1 < 4 || y2 - y1 < 4) continue;

    rawBoxes.push({
      classId: bestCls,
      label: YOLO_CLASSES[bestCls],
      confidence: bestConf,
      x1,
      y1,
      x2,
      y2
    });
  }

  return nmsPerClass(rawBoxes, iouThresh);
}

function boxIou(a, b) {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
  const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / Math.max(1e-6, areaA + areaB - inter);
}

function nmsPerClass(boxes, iouThresh) {
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  for (const cand of sorted) {
    let suppressed = false;
    for (const k of kept) {
      if (k.classId === cand.classId && boxIou(k, cand) > iouThresh) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push(cand);
  }
  return kept;
}

function renderYoloComparison(imgEl, imgW, imgH, detections) {
  const yo = document.getElementById("yoloOrigCanvas");
  if (yo) {
    yo.width = imgW;
    yo.height = imgH;
    yo.getContext("2d").drawImage(imgEl, 0, 0, imgW, imgH);
  }

  const yc = document.getElementById("yoloCanvas");
  if (!yc) return;
  yc.width = imgW;
  yc.height = imgH;
  const ctx = yc.getContext("2d");
  ctx.clearRect(0, 0, imgW, imgH);
  ctx.drawImage(imgEl, 0, 0, imgW, imgH);

  const lw = Math.max(2, Math.round(Math.min(imgW, imgH) * 0.005));
  const fontSize = Math.max(13, Math.round(Math.min(imgW, imgH) * 0.026));
  ctx.font = `700 ${fontSize}px Inter, Segoe UI, sans-serif`;

  detections.forEach((det) => {
    const col = YOLO_COLORS[det.label] || "#DC3545";
    const bw = det.x2 - det.x1;
    const bh = det.y2 - det.y1;
    ctx.strokeStyle = col;
    ctx.lineWidth = lw;
    ctx.strokeRect(det.x1, det.y1, bw, bh);

    const text = `${det.label} ${(det.confidence * 100).toFixed(1)}%`;
    const tm = ctx.measureText(text);
    const padH = 6;
    const boxH = fontSize + padH * 1.4;
    const boxW = tm.width + padH * 2;
    const labelY = det.y1 >= boxH + 2 ? det.y1 - boxH : det.y1 + 2;
    const labelX = Math.min(Math.max(0, det.x1), Math.max(0, imgW - boxW));

    ctx.fillStyle = col;
    ctx.fillRect(labelX, labelY, boxW, boxH);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillText(text, labelX + padH, labelY + fontSize + 1);
  });
}

// ============================================================================
// Segmentasi Badan Weld Bead + Validasi Kualitas Mask + Soft-Masked Input
// ============================================================================
function segmentWeldBeadInternal(imgEl, imgW, imgH) {
  const maxSide = 256;
  const scale = maxSide / Math.max(imgW, imgH);
  const ws = Math.max(48, Math.round(imgW * scale));
  const hs = Math.max(48, Math.round(imgH * scale));

  const work = document.createElement("canvas");
  work.width = ws;
  work.height = hs;
  const wCtx = work.getContext("2d");
  wCtx.drawImage(imgEl, 0, 0, ws, hs);
  const rgba = wCtx.getImageData(0, 0, ws, hs).data;

  const total = ws * hs;
  const gray = new Float32Array(total);
  const sat = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const maxC = Math.max(r, g, b), minC = Math.min(r, g, b);
    sat[i] = maxC > 0 ? ((maxC - minC) / maxC) * 255 : 0;
  }

  // 1. Cek kekuatan sinyal tekstur mentah untuk menolak citra datar / tanpa jalur las
  const blurRaw = gaussianBlurSep(gray, ws, hs, [0.22, 0.56, 0.22]);
  const rawBg = boxBlurSep(boxBlurSep(blurRaw, ws, hs, 9), ws, hs, 9);
  const rawDev = new Float32Array(total);
  for (let i = 0; i < total; i++) rawDev[i] = Math.abs(blurRaw[i] - rawBg[i]);
  const rawGrad = sobelMagnitude(blurRaw, ws, hs);
  if (percentileFloat(rawDev, 0.95) < 6.0 || percentileFloat(rawGrad, 0.95) < 12.0) {
    return {
      box: { x1: 0, y1: 0, x2: imgW, y2: imgH },
      seamMaskFull: new Uint8Array(imgW * imgH),
      softMaskFull: new Float32Array(imgW * imgH),
      valid: false,
      quality: { areaFrac: 0, contrastRatio: 1, reason: "Permukaan citra datar tanpa kontur jalur las." }
    };
  }

  // 2. Deteksi fisik Torch Nozzle / Hood gelap yang menempel tepi frame
  const darkRaw = new Uint8Array(total);
  for (let i = 0; i < total; i++) darkRaw[i] = gray[i] < 58 ? 1 : 0;
  const darkComps = findConnectedComponents(darkRaw, ws, hs);
  const borderHood = new Uint8Array(total);
  for (const dc of darkComps) {
    if (dc.area < total * 0.035) continue;
    let touchesEdge = false;
    for (const idx of dc.pixels) {
      const cx = idx % ws, cy = (idx / ws) | 0;
      if (cx <= 2 || cy <= 2 || cx >= ws - 3 || cy >= hs - 3) { touchesEdge = true; break; }
    }
    if (touchesEdge) {
      for (const idx of dc.pixels) borderHood[idx] = 1;
    }
  }
  const hoodZone = binaryDilate(borderHood, ws, hs, 14);
  const torchArc = new Uint8Array(total);
  for (let i = 0; i < total; i++) torchArc[i] = (gray[i] > 180 && hoodZone[i]) ? 1 : 0;
  const dHood = binaryDilate(borderHood, ws, hs, 5);
  const dArc = binaryDilate(torchArc, ws, hs, 6);
  const torchSuppress = new Uint8Array(total);
  for (let i = 0; i < total; i++) torchSuppress[i] = (dHood[i] || dArc[i]) ? 1 : 0;

  // 3. Ekstraksi fitur seimbang kawah las & manik las dingin
  const den = gaussianBlurSep(gray, ws, hs, [0.22, 0.56, 0.22]);
  const clahe = applyCLAHE8x8(den, ws, hs, 1.8);
  const bgLow = boxBlurSep(boxBlurSep(clahe, ws, hs, 9), ws, hs, 9);
  const localDev = new Float32Array(total);
  for (let i = 0; i < total; i++) localDev[i] = Math.sqrt(Math.abs(clahe[i] - bgLow[i]) + 1e-3);

  const opened = morphDilate(morphErode(clahe, ws, hs, 8), ws, hs, 8);
  const closed = morphErode(morphDilate(clahe, ws, hs, 8), ws, hs, 8);
  const morphE = new Float32Array(total);
  for (let i = 0; i < total; i++) morphE[i] = Math.sqrt(Math.max(0, clahe[i] - opened[i]) + Math.max(0, closed[i] - clahe[i]) + 1e-3);

  const gRaw = sobelMagnitude(clahe, ws, hs);
  const gradE = new Float32Array(total);
  for (let i = 0; i < total; i++) gradE[i] = Math.sqrt(gRaw[i] + 1e-3);

  let satMean = 0;
  for (let i = 0; i < total; i++) satMean += sat[i];
  satMean /= total;
  let satSq = 0;
  for (let i = 0; i < total; i++) satSq += (sat[i] - satMean) ** 2;
  const hasColorSat = Math.sqrt(satSq / total) > 8.0;
  const satBg = hasColorSat ? boxBlurSep(boxBlurSep(sat, ws, hs, 9), ws, hs, 9) : null;
  const satDev = new Float32Array(total);
  if (hasColorSat) {
    for (let i = 0; i < total; i++) satDev[i] = Math.sqrt(Math.abs(sat[i] - satBg[i]) + 1e-3);
  }

  function robNorm(arr) {
    const lo = percentileFloat(arr, 0.15);
    const hi = percentileFloat(arr, 0.98);
    const span = Math.max(hi - lo, 1e-5);
    const res = new Float32Array(arr.length);
    for (let i = 0; i < arr.length; i++) res[i] = Math.min(1, Math.max(0, (arr[i] - lo) / span));
    return res;
  }

  const dN = robNorm(localDev), mN = robNorm(morphE), gN = robNorm(gradE);
  const sN = hasColorSat ? robNorm(satDev) : null;

  const mbX = Math.max(4, Math.round(ws * 0.04));
  const mbY = Math.max(4, Math.round(hs * 0.035));
  const rawEnergy = new Float32Array(total);
  for (let y = 0; y < hs; y++) {
    for (let x = 0; x < ws; x++) {
      const i = y * ws + x;
      if (torchSuppress[i]) { rawEnergy[i] = 0; continue; }
      let bw = 1.0;
      if (x < mbX || x >= ws - mbX) bw *= 0.25;
      if (y < mbY) bw *= 0.25;
      else if (y >= hs - mbY) bw *= 0.90;
      let c = 0.15 * dN[i] + 0.45 * mN[i] + 0.40 * gN[i];
      if (sN) c = 0.85 * c + 0.15 * sN[i];
      rawEnergy[i] = c * bw;
    }
  }

  const energy = boxBlurSep(boxBlurSep(rawEnergy, ws, hs, 3), ws, hs, 3);
  let eMax = 1e-6, eSum = 0;
  for (let i = 0; i < total; i++) {
    if (energy[i] > eMax) eMax = energy[i];
    eSum += energy[i];
  }
  const eNorm = new Float32Array(total);
  for (let i = 0; i < total; i++) eNorm[i] = Math.min(1, energy[i] / eMax);
  const meanE = eSum / total;
  let sq = 0;
  for (let i = 0; i < total; i++) sq += (energy[i] - meanE) ** 2;
  const statT = (meanE + 0.35 * Math.sqrt(sq / total)) / eMax;
  const otsuT = computeOtsuThreshold(eNorm);
  const th = Math.min(Math.max(otsuT * 0.88, statT, percentileFloat(eNorm, 0.60)), percentileFloat(eNorm, 0.84));

  let bin = new Uint8Array(total);
  for (let i = 0; i < total; i++) bin[i] = (eNorm[i] >= th && !torchSuppress[i]) ? 1 : 0;
  bin = binaryDilate(binaryErode(bin, ws, hs, 1), ws, hs, 1);
  bin = binaryErode(binaryDilate(bin, ws, hs, 4), ws, hs, 4);

  const comps = findConnectedComponents(bin, ws, hs);
  const cands = [];
  for (const c of comps) {
    if (c.area < total * 0.010) continue;
    let gSum = 0, eCSum = 0;
    for (const idx of c.pixels) { gSum += gray[idx]; eCSum += energy[idx]; }
    if ((gSum / c.area) > 195 && c.area < total * 0.045) continue;
    const distC = Math.hypot(c.cx / ws - 0.5, c.cy / hs - 0.5);
    const centW = Math.max(0.45, 1.0 - 0.60 * distC);
    const aspect = Math.max(c.w / Math.max(c.h, 1), c.h / Math.max(c.w, 1));
    const elong = Math.min(1.55, 0.85 + 0.14 * aspect);
    cands.push({ ...c, score: c.area * (eCSum / c.area) * centW * elong });
  }

  if (cands.length === 0) {
    return {
      box: { x1: 0, y1: 0, x2: imgW, y2: imgH },
      seamMaskFull: new Uint8Array(imgW * imgH),
      softMaskFull: new Float32Array(imgW * imgH),
      valid: false,
      quality: { areaFrac: 0, contrastRatio: 1, reason: "Tidak ditemukan kandidat wilayah weld bead." }
    };
  }

  cands.sort((a, b) => b.score - a.score);
  const top = cands[0];
  let seamS = new Uint8Array(total);
  for (const idx of top.pixels) seamS[idx] = 1;

  // Hitung orientasi sumbu utama weld bead via kovarians
  let mX = 0, mY = 0, cntT = top.pixels.length;
  for (const idx of top.pixels) { mX += idx % ws; mY += (idx / ws) | 0; }
  mX /= cntT; mY /= cntT;
  let cxx = 0, cyy = 0, cxy = 0;
  for (const idx of top.pixels) {
    const dx = (idx % ws) - mX, dy = ((idx / ws) | 0) - mY;
    cxx += dx * dx; cyy += dy * dy; cxy += dx * dy;
  }
  const trace = cxx + cyy, det = cxx * cyy - cxy * cxy;
  const disc = Math.sqrt(Math.max(0, (trace * trace) / 4 - det));
  const eig1 = trace / 2 + disc;
  let ax = cxy !== 0 ? eig1 - cyy : (cxx >= cyy ? 1 : 0);
  let ay = cxy !== 0 ? cxy : (cxx >= cyy ? 0 : 1);
  const axLen = Math.hypot(ax, ay) || 1;
  ax /= axLen; ay /= axLen;

  for (let k = 1; k < cands.length; k++) {
    const c = cands[k];
    if (c.score >= top.score * 0.25) {
      const perp = Math.abs((c.cx - mX) * (-ay) + (c.cy - mY) * ax);
      if (perp < Math.max(ws, hs) * 0.34) {
        for (const idx of c.pixels) seamS[idx] = 1;
      }
    }
  }

  // Jembatan tegak lurus antar kedua weld toe + closing + hole-filling
  const isVert = Math.abs(ay) >= Math.abs(ax);
  const maxBridge = Math.round((isVert ? ws : hs) * 0.24);
  if (isVert) {
    for (let y = 0; y < hs; y++) {
      let x0 = -1, x1 = -1;
      for (let x = 0; x < ws; x++) {
        if (seamS[y * ws + x]) { if (x0 < 0) x0 = x; x1 = x; }
      }
      if (x0 >= 0 && (x1 - x0) <= maxBridge) {
        for (let x = x0; x <= x1; x++) seamS[y * ws + x] = 1;
      }
    }
  } else {
    for (let x = 0; x < ws; x++) {
      let y0 = -1, y1 = -1;
      for (let y = 0; y < hs; y++) {
        if (seamS[y * ws + x]) { if (y0 < 0) y0 = y; y1 = y; }
      }
      if (y0 >= 0 && (y1 - y0) <= maxBridge) {
        for (let y = y0; y <= y1; y++) seamS[y * ws + x] = 1;
      }
    }
  }

  seamS = binaryErode(binaryDilate(seamS, ws, hs, 6), ws, hs, 6);
  seamS = floodFillHoles(seamS, ws, hs);
  seamS = binaryDilate(seamS, ws, hs, 1);
  for (let i = 0; i < total; i++) if (torchSuppress[i]) seamS[i] = 0;

  let minX = ws, maxX = -1, minY = hs, maxY = -1, seamPx = 0;
  let eIn = 0, eOut = 0, nOut = 0;
  for (let y = 0; y < hs; y++) {
    for (let x = 0; x < ws; x++) {
      const i = y * ws + x;
      if (seamS[i]) {
        seamPx++;
        eIn += energy[i];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      } else {
        nOut++;
        eOut += energy[i];
      }
    }
  }

  if (seamPx === 0) {
    return {
      box: { x1: 0, y1: 0, x2: imgW, y2: imgH },
      seamMaskFull: new Uint8Array(imgW * imgH),
      softMaskFull: new Float32Array(imgW * imgH),
      valid: false,
      quality: { areaFrac: 0, contrastRatio: 1, reason: "Mask jalur las kosong setelah validasi." }
    };
  }

  const areaFrac = seamPx / total;
  const contrastRatio = nOut > 0 ? (eIn / seamPx) / ((eOut / nOut) + 1e-6) : 1.0;
  const valid = areaFrac >= 0.03 && areaFrac <= 0.60 && contrastRatio >= 1.35;

  const ox1 = Math.floor(minX / scale);
  const oy1 = Math.floor(minY / scale);
  const ox2 = Math.ceil((maxX + 1) / scale);
  const oy2 = Math.ceil((maxY + 1) / scale);
  const padX = Math.max(12, Math.round(0.05 * (ox2 - ox1)));
  const padY = Math.max(12, Math.round(0.05 * (oy2 - oy1)));
  const box = {
    x1: Math.max(0, ox1 - padX),
    y1: Math.max(0, oy1 - padY),
    x2: Math.min(imgW, ox2 + padX),
    y2: Math.min(imgH, oy2 + padY)
  };

  // Feather mask lembut untuk peredaman latar di luar weld bead (bg=0.22)
  const seamFloat = new Float32Array(total);
  for (let i = 0; i < total; i++) seamFloat[i] = seamS[i];
  const blurS = boxBlurSep(boxBlurSep(seamFloat, ws, hs, 3), ws, hs, 3);
  const softSmall = new Float32Array(total);
  for (let i = 0; i < total; i++) softSmall[i] = 0.22 + 0.78 * Math.max(seamFloat[i], blurS[i]);

  const seamMaskFull = new Uint8Array(imgW * imgH);
  const softMaskFull = new Float32Array(imgW * imgH);
  for (let y = 0; y < imgH; y++) {
    const sy = Math.min(hs - 1, Math.floor(y * scale));
    const dstRow = y * imgW;
    const srcRow = sy * ws;
    for (let x = 0; x < imgW; x++) {
      const sx = Math.min(ws - 1, Math.floor(x * scale));
      seamMaskFull[dstRow + x] = seamS[srcRow + sx];
      softMaskFull[dstRow + x] = softSmall[srcRow + sx];
    }
  }

  return {
    box,
    seamMaskFull,
    softMaskFull,
    valid,
    quality: {
      areaFrac,
      contrastRatio,
      reason: valid ? "OK" : `Kualitas segmentasi tidak mencukupi (luas ${(areaFrac * 100).toFixed(1)}%, kontras ${contrastRatio.toFixed(2)}x).`
    }
  };
}

function resizeFullCanvas(imgEl) {
  const c = document.createElement("canvas");
  c.width = 224;
  c.height = 224;
  c.getContext("2d").drawImage(imgEl, 0, 0, 224, 224);
  return c;
}

function preprocessSoftMaskedWeldBead(imgEl, seamResult) {
  const { box, softMaskFull } = seamResult;
  const imgW = imgEl.naturalWidth || 224;
  const rw = Math.max(1, box.x2 - box.x1);
  const rh = Math.max(1, box.y2 - box.y1);

  // Terapkan soft-mask pada area ROI resolusi asli lalu resize bilinear 224x224
  const roiC = document.createElement("canvas");
  roiC.width = rw;
  roiC.height = rh;
  const roiCtx = roiC.getContext("2d");
  roiCtx.drawImage(imgEl, box.x1, box.y1, rw, rh, 0, 0, rw, rh);
  const roiImg = roiCtx.getImageData(0, 0, rw, rh);
  const rd = roiImg.data;
  for (let ry = 0; ry < rh; ry++) {
    const srcRow = (box.y1 + ry) * imgW + box.x1;
    for (let rx = 0; rx < rw; rx++) {
      const a = softMaskFull[srcRow + rx];
      const p = (ry * rw + rx) * 4;
      rd[p] = clampByte(rd[p] * a);
      rd[p + 1] = clampByte(rd[p + 1] * a);
      rd[p + 2] = clampByte(rd[p + 2] * a);
    }
  }
  roiCtx.putImageData(roiImg, 0, 0);

  const size = 224;
  const c = document.createElement("canvas");
  c.width = size;
  c.height = size;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(roiC, 0, 0, rw, rh, 0, 0, size, size);

  const imgData = ctx.getImageData(0, 0, size, size);
  const d = imgData.data;
  const total = size * size;
  const Y = new Float32Array(total);
  const Cb = new Float32Array(total);
  const Cr = new Float32Array(total);

  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const r = d[p], g = d[p + 1], b = d[p + 2];
    Y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    Cb[i] = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    Cr[i] = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
  }

  const Yblur = gaussianBlurSep(Y, size, size, [0.22, 0.56, 0.22]);
  const Yenh = applyCLAHE8x8(Yblur, size, size, 1.5);

  for (let i = 0; i < total; i++) {
    const p = i * 4;
    const yv = Yenh[i];
    const cb = Cb[i] - 128;
    const cr = Cr[i] - 128;
    d[p] = clampByte(yv + 1.402 * cr);
    d[p + 1] = clampByte(yv - 0.344136 * cb - 0.714136 * cr);
    d[p + 2] = clampByte(yv + 1.772 * cb);
    d[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return c;
}

function floodFillHoles(bin, w, h) {
  const pw = w + 2, ph = h + 2;
  const visited = new Uint8Array(pw * ph);
  const queue = new Int32Array(pw * ph);
  let head = 0, tail = 0;
  queue[tail++] = 0;
  visited[0] = 1;
  const dx = [-1, 1, 0, 0], dy = [0, 0, -1, 1];
  while (head < tail) {
    const idx = queue[head++];
    const px = idx % pw, py = (idx / pw) | 0;
    for (let k = 0; k < 4; k++) {
      const nx = px + dx[k], ny = py + dy[k];
      if (nx < 0 || nx >= pw || ny < 0 || ny >= ph) continue;
      const ni = ny * pw + nx;
      if (visited[ni]) continue;
      const isBorder = nx === 0 || nx === pw - 1 || ny === 0 || ny === ph - 1;
      const isBg = isBorder || bin[(ny - 1) * w + (nx - 1)] === 0;
      if (isBg) { visited[ni] = 1; queue[tail++] = ni; }
    }
  }
  const out = new Uint8Array(bin);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!visited[(y + 1) * pw + (x + 1)]) out[y * w + x] = 1;
    }
  }
  return out;
}

function computeOtsuThreshold(norm01) {
  const hist = new Int32Array(256);
  for (let i = 0; i < norm01.length; i++) hist[clampByte(norm01[i] * 255)]++;
  const total = norm01.length;
  let sumAll = 0;
  for (let b = 0; b < 256; b++) sumAll += b * hist[b];
  let sumB = 0, wB = 0, maxVar = -1, bestT = 128;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const vBetween = wB * wF * (mB - mF) * (mB - mF);
    if (vBetween > maxVar) { maxVar = vBetween; bestT = t; }
  }
  return bestT / 255;
}

// ============================================================================
// Utilitas Pengolahan Citra & Helper
// ============================================================================
function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

function gaussianBlurSep(src, w, h, k) {
  const half = (k.length - 1) >> 1;
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -half; t <= half; t++) s += src[row + Math.min(w - 1, Math.max(0, x + t))] * k[t + half];
      tmp[row + x] = s;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -half; t <= half; t++) s += tmp[Math.min(h - 1, Math.max(0, y + t)) * w + x] * k[t + half];
      out[y * w + x] = s;
    }
  }
  return out;
}

function boxBlurSep(src, w, h, r) {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  const win = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -r; t <= r; t++) s += src[row + Math.min(w - 1, Math.max(0, x + t))];
      tmp[row + x] = s / win;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let s = 0;
      for (let t = -r; t <= r; t++) s += tmp[Math.min(h - 1, Math.max(0, y + t)) * w + x];
      out[y * w + x] = s / win;
    }
  }
  return out;
}

function applyCLAHE8x8(gray, w, h, clipLimit) {
  const tilesX = 8, tilesY = 8;
  const tileW = w / tilesX, tileH = h / tilesY;
  const luts = new Array(tilesY * tilesX);

  for (let ty = 0; ty < tilesY; ty++) {
    const y0 = Math.floor(ty * tileH), y1 = Math.min(h, Math.floor((ty + 1) * tileH));
    for (let tx = 0; tx < tilesX; tx++) {
      const x0 = Math.floor(tx * tileW), x1 = Math.min(w, Math.floor((tx + 1) * tileW));
      const hist = new Int32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) { hist[clampByte(gray[y * w + x])]++; count++; }
      }
      const limit = Math.max(1, Math.round(clipLimit * (count / 256)));
      let excess = 0;
      for (let b = 0; b < 256; b++) {
        if (hist[b] > limit) { excess += hist[b] - limit; hist[b] = limit; }
      }
      const add = Math.floor(excess / 256);
      for (let b = 0; b < 256; b++) hist[b] += add;
      const lut = new Float32Array(256);
      let cdf = 0;
      for (let b = 0; b < 256; b++) { cdf += hist[b]; lut[b] = Math.min(255, (cdf / Math.max(1, count)) * 255); }
      luts[ty * tilesX + tx] = lut;
    }
  }

  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = (y + 0.5) / tileH - 0.5;
    const ty0 = Math.max(0, Math.min(tilesY - 1, Math.floor(fy)));
    const ty1 = Math.min(tilesY - 1, ty0 + 1);
    const wy = Math.max(0, Math.min(1, fy - ty0));
    for (let x = 0; x < w; x++) {
      const fx = (x + 0.5) / tileW - 0.5;
      const tx0 = Math.max(0, Math.min(tilesX - 1, Math.floor(fx)));
      const tx1 = Math.min(tilesX - 1, tx0 + 1);
      const wx = Math.max(0, Math.min(1, fx - tx0));
      const v = clampByte(gray[y * w + x]);
      const v00 = luts[ty0 * tilesX + tx0][v], v10 = luts[ty0 * tilesX + tx1][v];
      const v01 = luts[ty1 * tilesX + tx0][v], v11 = luts[ty1 * tilesX + tx1][v];
      out[y * w + x] = (v00 * (1 - wx) + v10 * wx) * (1 - wy) + (v01 * (1 - wx) + v11 * wx) * wy;
    }
  }
  return out;
}

function morphErode(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let m = 255;
      for (let t = -r; t <= r; t++) { const v = src[row + Math.min(w - 1, Math.max(0, x + t))]; if (v < m) m = v; }
      tmp[row + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = 255;
      for (let t = -r; t <= r; t++) { const v = tmp[Math.min(h - 1, Math.max(0, y + t)) * w + x]; if (v < m) m = v; }
      out[y * w + x] = m;
    }
  }
  return out;
}

function morphDilate(src, w, h, r) {
  const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let t = -r; t <= r; t++) { const v = src[row + Math.min(w - 1, Math.max(0, x + t))]; if (v > m) m = v; }
      tmp[row + x] = m;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let m = 0;
      for (let t = -r; t <= r; t++) { const v = tmp[Math.min(h - 1, Math.max(0, y + t)) * w + x]; if (v > m) m = v; }
      out[y * w + x] = m;
    }
  }
  return out;
}

function binaryDilate(src, w, h, r) {
  const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let t = -r; t <= r; t++) { if (src[row + Math.min(w - 1, Math.max(0, x + t))]) { v = 1; break; } }
      tmp[row + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let t = -r; t <= r; t++) { if (tmp[Math.min(h - 1, Math.max(0, y + t)) * w + x]) { v = 1; break; } }
      out[y * w + x] = v;
    }
  }
  return out;
}

function binaryErode(src, w, h, r) {
  const tmp = new Uint8Array(w * h), out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let v = 1;
      for (let t = -r; t <= r; t++) { if (!src[row + Math.min(w - 1, Math.max(0, x + t))]) { v = 0; break; } }
      tmp[row + x] = v;
    }
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 1;
      for (let t = -r; t <= r; t++) { if (!tmp[Math.min(h - 1, Math.max(0, y + t)) * w + x]) { v = 0; break; } }
      out[y * w + x] = v;
    }
  }
  return out;
}

function sobelMagnitude(src, w, h) {
  const out = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const a = src[(y - 1) * w + (x - 1)], b = src[(y - 1) * w + x], c = src[(y - 1) * w + (x + 1)];
      const d = src[y * w + (x - 1)], f = src[y * w + (x + 1)];
      const g = src[(y + 1) * w + (x - 1)], hh = src[(y + 1) * w + x], ii = src[(y + 1) * w + (x + 1)];
      const gx = -a + c - 2 * d + 2 * f - g + ii;
      const gy = -a - 2 * b - c + g + 2 * hh + ii;
      out[y * w + x] = Math.sqrt(gx * gx + gy * gy);
    }
  }
  return out;
}

function percentileFloat(arr, q) {
  const copy = Float32Array.from(arr).sort();
  return copy[Math.min(copy.length - 1, Math.max(0, Math.floor(q * (copy.length - 1))))];
}

function findConnectedComponents(bin, w, h) {
  const total = w * h, visited = new Uint8Array(total), queue = new Int32Array(total);
  const dx = [-1, 0, 1, -1, 1, -1, 0, 1], dy = [-1, -1, -1, 0, 0, 1, 1, 1];
  const comps = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const s = y * w + x;
      if (bin[s] && !visited[s]) {
        let head = 0, tail = 0;
        queue[tail++] = s; visited[s] = 1;
        const pixels = [];
        let minX = x, maxX = x, minY = y, maxY = y, sumX = 0, sumY = 0;
        while (head < tail) {
          const idx = queue[head++];
          pixels.push(idx);
          const cx = idx % w, cy = (idx / w) | 0;
          sumX += cx; sumY += cy;
          if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
          for (let k = 0; k < 8; k++) {
            const nx = cx + dx[k], ny = cy + dy[k];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
              const ni = ny * w + nx;
              if (bin[ni] && !visited[ni]) { visited[ni] = 1; queue[tail++] = ni; }
            }
          }
        }
        comps.push({
          area: pixels.length,
          cx: sumX / pixels.length,
          cy: sumY / pixels.length,
          w: maxX - minX + 1,
          h: maxY - minY + 1,
          pixels
        });
      }
    }
  }
  return comps;
}

function jetColor(v) {
  const x = Math.min(1, Math.max(0, v));
  const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 3))));
  const g = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 2))));
  const b = Math.round(255 * Math.min(1, Math.max(0, 1.5 - Math.abs(4 * x - 1))));
  return [r, g, b];
}

function softmaxArray(logits) {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sumExps = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sumExps);
}

function showModelError(alertEl, msgEl, text) {
  if (alertEl) alertEl.style.display = "flex";
  if (msgEl) msgEl.textContent = text;
}

function showValidationError(text) {
  const el = document.getElementById("fileValidationAlert");
  const msg = document.getElementById("fileValidationMessage");
  if (el && msg) { msg.textContent = text; el.style.display = "flex"; }
}

function setText(id, txt) {
  const el = document.getElementById(id);
  if (el) el.textContent = txt;
}

function updateLoadingProgress(pct) {
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  const bar = document.getElementById("loadingProgressBar");
  if (bar) bar.style.width = `${clamped}%`;
  setText("loadingPercentText", `${clamped}%`);
}

function resetInspection() {
  selectedFile = null;
  lastGradcamState = null;
  updateLoadingProgress(0);
  const fileInput = document.getElementById("imageInput");
  const previewBox = document.getElementById("previewBox");
  const previewImg = document.getElementById("previewImage");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const emptyState = document.getElementById("resultsEmptyState");
  const nonWeldingPanel = document.getElementById("nonWeldingPanel");
  const beadFailPanel = document.getElementById("weldBeadFailedPanel");
  const classPanel = document.getElementById("classificationPanel");
  const bottomSec = document.getElementById("bottomResultsSection");
  const validationEl = document.getElementById("fileValidationAlert");

  if (fileInput) fileInput.value = "";
  if (previewImg) previewImg.src = "";
  if (previewBox) previewBox.classList.remove("visible");
  if (analyzeBtn) analyzeBtn.disabled = true;
  if (validationEl) validationEl.style.display = "none";
  if (emptyState) emptyState.style.display = "block";
  if (nonWeldingPanel) nonWeldingPanel.style.display = "none";
  if (beadFailPanel) beadFailPanel.style.display = "none";
  if (classPanel) classPanel.style.display = "none";
  if (bottomSec) bottomSec.style.display = "none";
}
