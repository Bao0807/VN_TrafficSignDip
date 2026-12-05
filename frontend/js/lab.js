/* Tab 3 Controller: Interactive Stress Test Lab & Quantitative Experiment Dashboard */

(function () {
  let totalClassesCount = 49;
  let activeBackboneName = "MobileNetV3-Small";

  function getFigureCaption(fname) {
    const map = {
      "fig01_dataset_class_distribution.png": `Hình 1 · Phân bố ${totalClassesCount} lớp dữ liệu VNTS (Train/Val/Test không rò rỉ)`,
      "fig02_dip_preprocessing_before_after.png": "Hình 2 · Minh họa trước/sau Tiền xử lý Không gian, Tần số 2D-FFT & HSV",
      "fig03_model_comparison.png": "Hình 3 · So sánh định lượng 4 mô hình (Baseline M1/M2/M3 vs Proposed M4)",
      "fig04_confusion_matrix_proposed.png": `Hình 4 · Ma trận nhầm lẫn chuẩn hóa (%) của Proposed M4 (${activeBackboneName})`,
      "fig05_robustness_stress_test.png": "Hình 5 · Đường cong độ bền vững qua 5 kịch bản Stress Test (Rubric 2.5)",
      "fig06_ablation_study.png": "Hình 6 · Kết quả thí nghiệm loại bỏ từng thành phần — Ablation Study",
      "fig07_qualitative_gradcam.png": "Hình 7 · Phân tích định tính Đúng/Sai kèm Bản đồ chú ý Grad-CAM",
    };
    return map[fname] || fname;
  }

  function renderStressResult(data) {
    const preview = document.getElementById("stressPreviewArea");
    preview.innerHTML = `
      <article class="step-card">
        <div class="step-img-wrap">
          <img src="${data.degraded_image_base64}" alt="Ảnh suy giảm" />
        </div>
        <div class="step-body">
          <h4 class="step-title">Ảnh bị suy giảm (${data.corruption}, mức ${data.severity})</h4>
          <p class="step-desc mono">PSNR: ${data.psnr_degraded_vs_orig.psnr_db} dB · SSIM: ${data.psnr_degraded_vs_orig.ssim}</p>
        </div>
      </article>
      <article class="step-card">
        <div class="step-img-wrap">
          <img src="${data.restored_image_base64}" alt="Ảnh khôi phục Adaptive DIP" />
        </div>
        <div class="step-body">
          <h4 class="step-title">Sau khôi phục Adaptive DIP (M4 Input)</h4>
          <p class="step-desc mono">Contrast: ${data.psnr_restored_vs_orig.rms_contrast} · γ=${data.diagnostics.applied_gamma} · HF=${data.diagnostics.hf_energy_ratio}</p>
        </div>
      </article>
    `;

    const cmp = document.getElementById("stressCompareGrid");
    const cards = [];
    if (data.baseline_hog_svm_result) {
      const b1 = data.baseline_hog_svm_result;
      cards.push(`
        <div class="compare-card">
          <div class="compare-tag">Baseline 1 · HOG+SVM</div>
          <div class="compare-pred">${b1.prediction.code} · ${b1.prediction.name_vi}</div>
          <div class="compare-meta mono">Conf: ${(b1.prediction.confidence * 100).toFixed(1)}% · ${b1.latency_ms} ms</div>
        </div>
      `);
    }
    if (data.baseline_raw_cnn_result) {
      const b2 = data.baseline_raw_cnn_result;
      cards.push(`
        <div class="compare-card">
          <div class="compare-tag">Baseline 2 · Raw CNN (No DIP)</div>
          <div class="compare-pred">${b2.prediction.code} · ${b2.prediction.name_vi}</div>
          <div class="compare-meta mono">Conf: ${(b2.prediction.confidence * 100).toFixed(1)}% · ${b2.latency_ms} ms</div>
        </div>
      `);
    }
    const p = data.proposed_result;
    const bbName = p.model_backbone || activeBackboneName;
    cards.push(`
      <div class="compare-card highlight">
        <div class="compare-tag" style="color: var(--qcvn-emerald);">Proposed M4 · Adaptive DIP + ${bbName}</div>
        <div class="compare-pred">${p.prediction.code} · ${p.prediction.name_vi}</div>
        <div class="compare-meta mono">Conf: ${(p.prediction.confidence * 100).toFixed(1)}% · ${p.latency_ms} ms</div>
      </div>
    `);
    cmp.innerHTML = cards.join("");
  }

  async function runStressTest() {
    const sampleFilename = document.getElementById("labSampleSelect").value;
    const corruption = document.getElementById("labCorruptionSelect").value;
    const severity = parseFloat(document.getElementById("labSeveritySlider").value);
    if (!sampleFilename) return;

    const btn = document.getElementById("btnRunStressTest");
    btn.disabled = true;
    try {
      const data = await window.VNTS.api.runStressTest({ sampleFilename, corruption, severity });
      renderStressResult(data);
    } catch (err) {
      alert(`Lỗi Stress Test: ${err.message}`);
    } finally {
      btn.disabled = false;
    }
  }

  function renderExperiments(exp) {
    const modelWrap = document.getElementById("modelBenchmarkTableWrap");
    const ablWrap = document.getElementById("ablationTableWrap");
    const gallery = document.getElementById("reportFiguresGallery");

    if (!exp.available || !exp.evaluation) {
      modelWrap.innerHTML = `<div class="loading-note">Chưa có dữ liệu thực nghiệm. Hãy chạy scripts/04_run_evaluation_suite.py</div>`;
      return;
    }

    const hasIndepRw = exp.evaluation.has_independent_real_world !== false;
    const models = exp.evaluation.models || {};
    const rowsHtml = Object.entries(models)
      .map(([k, m]) => {
        const hl = k === "m4_proposed" ? "row-highlight" : "";
        const fourthCol = hasIndepRw
          ? `${m.real_world_macro_f1.toFixed(2)}%`
          : (typeof m.test_ece_pct === "number" ? `${m.test_ece_pct.toFixed(2)}%` : "—");
        return `
          <tr class="${hl}">
            <td>${m.label}</td>
            <td class="mono">${m.test_accuracy.toFixed(2)}%</td>
            <td class="mono">${m.test_macro_f1.toFixed(2)}%</td>
            <td class="mono">${m.test_top3_accuracy.toFixed(2)}%</td>
            <td class="mono">${fourthCol}</td>
            <td class="mono">${m.stress_avg_f1.toFixed(2)}%</td>
            <td class="mono">${m.latency_ms.toFixed(2)} ms (${m.fps_cpu} FPS)</td>
          </tr>
        `;
      })
      .join("");

    modelWrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Mô hình / Cấu hình</th>
            <th>Test Acc</th>
            <th>Test Macro-F1</th>
            <th>Top-3 Acc</th>
            <th>${hasIndepRw ? "Real-World F1" : "Test ECE (↓)"}</th>
            <th>Stress Avg F1</th>
            <th>Tốc độ CPU</th>
          </tr>
        </thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;

    // Ablation Study Table
    const ablRows = (exp.evaluation.ablation || [])
      .map(
        (r, i) => `
          <tr class="${i === 0 ? "row-highlight" : ""}">
            <td>${r.variant}</td>
            <td class="mono">${r.clean_accuracy.toFixed(2)}%</td>
            <td class="mono">${r.clean_macro_f1.toFixed(2)}%</td>
            <td class="mono">${r.stress_macro_f1.toFixed(2)}%</td>
          </tr>
        `
      )
      .join("");

    let dipHtml = "";
    if (exp.dip_benchmark && exp.dip_benchmark.salt_pepper_4pct) {
      const dipRows = exp.dip_benchmark.salt_pepper_4pct
        .map(
          (r) => `
            <tr>
              <td>${r.method}</td>
              <td class="mono">${r.mean_psnr_db} dB</td>
              <td class="mono">${r.mean_ssim}</td>
              <td class="mono">${r.mean_contrast}</td>
            </tr>
          `
        )
        .join("");
      dipHtml = `
        <h3 class="card-title" style="margin: var(--space-5) 0 var(--space-3);">Benchmark Khử nhiễu Muối tiêu 4% (PSNR / SSIM — Lecture 03)</h3>
        <table class="data-table">
          <thead>
            <tr><th>Bộ lọc Xử lý ảnh</th><th>PSNR trung bình</th><th>SSIM</th><th>RMS Contrast</th></tr>
          </thead>
          <tbody>${dipRows}</tbody>
        </table>
      `;
    }

    ablWrap.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Biến thể thí nghiệm (Ablation)</th>
            <th>Clean Accuracy</th>
            <th>Clean Macro-F1</th>
            <th>Harsh Stress Macro-F1</th>
          </tr>
        </thead>
        <tbody>${ablRows}</tbody>
      </table>
      ${dipHtml}
    `;

    // 300-DPI Academic Report Figures Gallery
    const figs = exp.evaluation.figures || [];
    gallery.innerHTML = figs
      .map(
        (fname) => `
          <figure class="figure-card" style="margin:0;">
            <a href="/figures/${fname}" target="_blank" rel="noopener">
              <img src="/figures/${fname}" alt="${getFigureCaption(fname)}" loading="lazy" />
            </a>
            <figcaption class="figure-caption">${getFigureCaption(fname)}</figcaption>
          </figure>
        `
      )
      .join("");
  }

  document.addEventListener("vnts:ready", async (ev) => {
    const { meta } = ev.detail;
    totalClassesCount = (meta.classes || []).length || totalClassesCount;
    activeBackboneName = meta.model_backbone || activeBackboneName;
    const select = document.getElementById("labSampleSelect");
    const samples = (meta.samples || []).filter((s) => s.condition !== "multi_roi");
    select.innerHTML = samples
      .map((s) => `<option value="${s.filename}">${s.label} (${s.expected_code})</option>`)
      .join("");

    if (samples.length) {
      runStressTest();
    }

    try {
      const exp = await window.VNTS.api.getExperiments();
      renderExperiments(exp);
    } catch (err) {
      console.error("Failed to load experiments:", err);
    }
  });

  document.addEventListener("DOMContentLoaded", () => {
    const sevSlider = document.getElementById("labSeveritySlider");
    sevSlider.addEventListener("input", () => {
      document.getElementById("labSeverityValue").textContent = parseFloat(sevSlider.value).toFixed(2);
    });
    document.getElementById("btnRunStressTest").addEventListener("click", runStressTest);
  });
})();
