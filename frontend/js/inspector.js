/* Tab 1 Controller: Single Image Recognition & 6-Step DIP Pipeline Inspector */

(function () {
  const state = {
    currentFile: null,
    currentSample: null,
    busy: false,
  };

  function getDipOptions() {
    return {
      enable_auto_gamma: document.getElementById("optAutoGamma").checked,
      enable_clahe_lab: document.getElementById("optClaheLab").checked,
      enable_denoise: document.getElementById("optDenoise").checked,
      denoise_method: document.getElementById("optDenoiseMethod").value,
      enable_homomorphic: document.getElementById("optHomomorphic").checked,
      enable_adaptive_sharpen: document.getElementById("optAdaptiveSharpen").checked,
      enable_roi_crop: document.getElementById("optRoiCrop").checked,
    };
  }

  function renderAnalysis(data) {
    const pred = data.prediction;
    const gStyle = window.VNTS.groupStyle(pred.group);

    const badge = document.getElementById("predGroupBadge");
    const isUncertain = Boolean(data.diagnostics && data.diagnostics.is_uncertain);
    if (isUncertain) {
      badge.style.background = "rgba(217, 119, 6, 0.16)";
      badge.style.color = "#F59E0B";
      badge.textContent = `CẢNH BÁO ĐỘ TIN CẬY THẤP · ${pred.code}`;
    } else {
      badge.style.background = gStyle.bg;
      badge.style.color = gStyle.fg;
      badge.textContent = `${pred.code} · ${pred.group_name_vi}`;
    }

    document.getElementById("predTitle").textContent = pred.name_vi;
    const descBase = pred.description;
    const marginPct = ((data.diagnostics.confidence_margin || 0) * 100).toFixed(1);
    document.getElementById("predDescription").textContent = isUncertain
      ? `Nghi ngờ biển báo nằm ngoài danh mục đã học hoặc ảnh quá mờ (chênh lệch Top1–Top2 chỉ ${marginPct}%). Gợi ý gần nhất: ${descBase}`
      : descBase;

    document.getElementById("kpiConfidence").textContent = `${(pred.confidence * 100).toFixed(1)}%`;
    const m4PipeMs = data.timings_ms.m4_pipeline_ms || data.timings_ms.end_to_end_ms;
    document.getElementById("kpiLatency").textContent = `${m4PipeMs.toFixed(1)} ms`;
    document.getElementById("kpiLatency").title = `M4 Pipeline (DIP + ONNX): ${m4PipeMs.toFixed(1)} ms | Tổng API (+Grad-CAM & Baselines): ${data.timings_ms.end_to_end_ms.toFixed(1)} ms`;
    document.getElementById("kpiFftHf").textContent = data.diagnostics.hf_energy_ratio.toFixed(3);
    document.getElementById("kpiContrast").textContent =
      `${data.diagnostics.rms_contrast_before.toFixed(0)} → ${data.diagnostics.rms_contrast_after.toFixed(0)}`;

    // Top-3 Confidence Bars
    const top3El = document.getElementById("top3ProbList");
    top3El.innerHTML = data.top3
      .map((item, idx) => {
        const pct = (item.confidence * 100).toFixed(1);
        const barColor = idx === 0 ? "var(--qcvn-emerald)" : "var(--accent-primary)";
        return `
          <div>
            <div class="prob-item-head">
              <span><strong>${item.code}</strong> · ${item.name_vi}</span>
              <span class="mono">${pct}%</span>
            </div>
            <div class="prob-track">
              <div class="prob-fill" style="width: ${pct}%; background-color: ${barColor};"></div>
            </div>
          </div>
        `;
      })
      .join("");

    // Baseline vs Proposed Side-by-Side Comparison
    const cmpGrid = document.getElementById("baselineCompareGrid");
    const cards = [];
    if (data.baselines.m1_hog_svm) {
      const b1 = data.baselines.m1_hog_svm;
      cards.push(`
        <div class="compare-card">
          <div class="compare-tag">Baseline 1 · Cổ điển (HOG+SVM)</div>
          <div class="compare-pred">${b1.prediction.code} · ${b1.prediction.name_vi}</div>
          <div class="compare-meta mono">Conf: ${(b1.prediction.confidence * 100).toFixed(1)}% · ${b1.latency_ms} ms</div>
        </div>
      `);
    }
    if (data.baselines.m2_raw_cnn) {
      const b2 = data.baselines.m2_raw_cnn;
      cards.push(`
        <div class="compare-card">
          <div class="compare-tag">Baseline 2 · Raw CNN (Không DIP)</div>
          <div class="compare-pred">${b2.prediction.code} · ${b2.prediction.name_vi}</div>
          <div class="compare-meta mono">Conf: ${(b2.prediction.confidence * 100).toFixed(1)}% · ${b2.latency_ms} ms</div>
        </div>
      `);
    }
    const backboneName = data.model_backbone || "Proposed CNN";
    cards.push(`
      <div class="compare-card highlight">
        <div class="compare-tag" style="color: var(--qcvn-emerald);">Proposed M4 · Adaptive DIP + ${backboneName}</div>
        <div class="compare-pred">${pred.code} · ${pred.name_vi}</div>
        <div class="compare-meta mono">Conf: ${(pred.confidence * 100).toFixed(1)}% · ONNX ${data.timings_ms.m4_onnx_inference_ms} ms</div>
      </div>
    `);
    cmpGrid.innerHTML = cards.join("");

    // Diagnostic telemetry string
    const diag = data.diagnostics;
    const denoiseInfo = diag.applied_denoise_method ? ` · Denoise=${diag.applied_denoise_method}` : "";
    document.getElementById("dipDiagnosticSummary").textContent =
      `Size ${diag.original_size[0]}×${diag.original_size[1]} · Luma ${diag.mean_luminance_before}→${diag.mean_luminance_after} · γ=${diag.applied_gamma}${denoiseInfo} · ROI=${diag.roi_candidates_count}`;

    // 6-Step Intermediate Images Grid
    const stepsGrid = document.getElementById("intermediateStepsGrid");
    stepsGrid.innerHTML = data.intermediate_steps
      .map(
        (step) => `
          <article class="step-card">
            <div class="step-img-wrap">
              <img src="${step.image_base64}" alt="${step.title}" loading="lazy" />
            </div>
            <div class="step-body">
              <h4 class="step-title">${step.title}</h4>
              <p class="step-desc">${step.description}</p>
            </div>
          </article>
        `
      )
      .join("");

    // Histograms & ROI Proposal row
    const histGrid = document.getElementById("histogramGrid");
    if (data.histograms && data.histograms.before_base64) {
      histGrid.innerHTML = `
        <article class="step-card">
          <div class="step-img-wrap"><img src="${data.histograms.before_base64}" alt="Histogram trước tiền xử lý" /></div>
          <div class="step-body">
            <h4 class="step-title">Biểu đồ Histogram RGB (Trước DIP)</h4>
            <p class="step-desc">Phân bố mức xám/màu gốc trước khi chuẩn hóa Gamma &amp; CLAHE.</p>
          </div>
        </article>
        <article class="step-card">
          <div class="step-img-wrap"><img src="${data.histograms.after_base64}" alt="Histogram sau tiền xử lý" /></div>
          <div class="step-body">
            <h4 class="step-title">Biểu đồ Histogram RGB (Sau CLAHE kênh L)</h4>
            <p class="step-desc">Phân bố sáng được trải đều rộng hơn mà không bóp méo màu đỏ/vàng/xanh.</p>
          </div>
        </article>
        <article class="step-card">
          <div class="step-img-wrap"><img src="${data.histograms.roi_overlay_base64}" alt="Khung ứng viên ROI" /></div>
          <div class="step-body">
            <h4 class="step-title">Phát hiện vùng ứng viên ROI (HSV + Contour)</h4>
            <p class="step-desc">Tìm thấy ${diag.roi_candidates_count} ứng viên biển báo dựa trên hình dạng &amp; sắc độ.</p>
          </div>
        </article>
      `;
    }
  }

  async function runAnalyze() {
    if (state.busy || (!state.currentFile && !state.currentSample)) return;
    state.busy = true;
    const btn = document.getElementById("reRunAnalyzeBtn");
    btn.disabled = true;
    try {
      const data = await window.VNTS.api.analyzeImage({
        file: state.currentFile,
        sampleFilename: state.currentSample,
        options: getDipOptions(),
      });
      renderAnalysis(data);
    } catch (err) {
      alert(`Lỗi phân tích ảnh: ${err.message}`);
    } finally {
      state.busy = false;
      btn.disabled = false;
    }
  }

  // Expose helper so Tab 2 Dashcam can send captured frame into Tab 1
  window.VNTS.inspectBlobInTab1 = function inspectBlobInTab1(blob) {
    state.currentFile = new File([blob], "dashcam_capture.jpg", { type: "image/jpeg" });
    state.currentSample = null;
    document.getElementById("optRoiCrop").checked = true;
    document.querySelectorAll(".sample-chip").forEach((el) => el.classList.remove("selected"));
    window.VNTS.switchTab("inspector");
    runAnalyze();
  };

  document.addEventListener("vnts:ready", (ev) => {
    const { meta } = ev.detail;
    const listEl = document.getElementById("sampleListContainer");
    const samples = meta.samples || [];

    if (!samples.length) {
      listEl.innerHTML = `<div class="loading-note">Chưa có ảnh mẫu trong data/samples/.</div>`;
      return;
    }

    listEl.innerHTML = samples
      .map(
        (s, idx) => `
          <button type="button" class="sample-chip ${idx === 0 ? "selected" : ""}" data-sample="${s.filename}" data-condition="${s.condition}">
            <img class="sample-thumb" src="/samples/${s.filename}" alt="${s.label}" />
            <div class="sample-info">
              <div class="sample-name">${s.label}</div>
              <div class="sample-code mono">Expected: ${s.expected_code}</div>
            </div>
          </button>
        `
      )
      .join("");

    listEl.querySelectorAll(".sample-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        listEl.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("selected"));
        chip.classList.add("selected");
        state.currentFile = null;
        state.currentSample = chip.dataset.sample;
        document.getElementById("optRoiCrop").checked = chip.dataset.condition === "multi_roi";
        runAnalyze();
      });
    });

    // Auto-run first curated sample immediately on boot
    state.currentSample = samples[0].filename;
    runAnalyze();
  });

  // Upload & drag-and-drop handlers
  document.addEventListener("DOMContentLoaded", () => {
    const fileInput = document.getElementById("imageFileInput");
    const dropzone = document.getElementById("imageDropzone");

    function handleFile(file) {
      if (!file || !file.type.startsWith("image/")) return;
      state.currentFile = file;
      state.currentSample = null;
      document.querySelectorAll(".sample-chip").forEach((c) => c.classList.remove("selected"));
      runAnalyze();
    }

    fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag-over"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
      handleFile(e.dataTransfer.files[0]);
    });

    document.getElementById("reRunAnalyzeBtn").addEventListener("click", runAnalyze);
    [
      "optAutoGamma",
      "optClaheLab",
      "optDenoise",
      "optDenoiseMethod",
      "optHomomorphic",
      "optAdaptiveSharpen",
      "optRoiCrop",
    ].forEach((id) => {
      document.getElementById(id).addEventListener("change", runAnalyze);
    });
  });
})();
