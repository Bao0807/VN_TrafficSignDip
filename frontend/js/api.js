/* Shared API client, Theme manager, and Tab Router for VNTS-DIP Studio */

window.VNTS = window.VNTS || {};

window.VNTS.api = {
  async getHealth() {
    const res = await fetch("/api/health");
    if (!res.ok) throw new Error(`Health check failed (${res.status})`);
    return res.json();
  },

  async getMetadata() {
    const res = await fetch("/api/metadata");
    if (!res.ok) throw new Error(`Metadata failed (${res.status})`);
    return res.json();
  },

  async getExperiments() {
    const res = await fetch("/api/experiments");
    if (!res.ok) throw new Error(`Experiments failed (${res.status})`);
    return res.json();
  },

  async analyzeImage({ file = null, sampleFilename = null, options = {} }) {
    const fd = new FormData();
    if (file) {
      fd.append("file", file);
    } else if (sampleFilename) {
      fd.append("sample_filename", sampleFilename);
    }
    fd.append("enable_auto_gamma", String(options.enable_auto_gamma ?? true));
    fd.append("enable_clahe_lab", String(options.enable_clahe_lab ?? true));
    fd.append("enable_denoise", String(options.enable_denoise ?? true));
    fd.append("denoise_method", options.denoise_method || "bilateral");
    fd.append("enable_homomorphic", String(options.enable_homomorphic ?? false));
    fd.append("enable_adaptive_sharpen", String(options.enable_adaptive_sharpen ?? true));
    fd.append("force_sharpen", String(options.force_sharpen ?? false));
    fd.append("enable_roi_crop", String(options.enable_roi_crop ?? false));

    const res = await fetch("/api/analyze-image", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Analyze request failed");
    }
    return res.json();
  },

  async runStressTest({ sampleFilename, corruption, severity }) {
    const fd = new FormData();
    fd.append("sample_filename", sampleFilename);
    fd.append("corruption", corruption);
    fd.append("severity", String(severity));
    const res = await fetch("/api/stress-test", { method: "POST", body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Stress test failed");
    }
    return res.json();
  },

  async analyzeDashcamFrame({ blob, confThreshold = 0.55, resetBuffer = false }) {
    const fd = new FormData();
    fd.append("file", blob, "frame.jpg");
    fd.append("detector_mode", "classical_roi");
    fd.append("conf_threshold", String(confThreshold));
    fd.append("reset_buffer", String(resetBuffer));
    const res = await fetch("/api/dashcam/frame", { method: "POST", body: fd });
    if (!res.ok) throw new Error(`Dashcam frame failed (${res.status})`);
    return res.json();
  },
};

window.VNTS.switchTab = function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });
};

window.VNTS.groupStyle = function groupStyle(group) {
  const map = {
    prohibition: { bg: "var(--qcvn-red-soft)", fg: "var(--qcvn-red)" },
    warning: { bg: "var(--qcvn-amber-soft)", fg: "var(--qcvn-amber)" },
    mandatory: { bg: "var(--qcvn-blue-soft)", fg: "var(--qcvn-blue)" },
    guidance: { bg: "var(--accent-primary-soft)", fg: "var(--accent-primary)" },
  };
  return map[group] || map.guidance;
};

document.addEventListener("DOMContentLoaded", async () => {
  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => window.VNTS.switchTab(btn.dataset.tab));
  });

  // Theme switcher (Dark OLED Slate <-> Crisp Light)
  const themeBtn = document.getElementById("themeToggleBtn");
  const savedTheme = localStorage.getItem("vnts_theme") || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);

  themeBtn.addEventListener("click", () => {
    const curr = document.documentElement.getAttribute("data-theme") || "dark";
    const next = curr === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("vnts_theme", next);
  });

  // Engine health & metadata boot
  const statusText = document.getElementById("engineStatusText");
  try {
    const [health, meta] = await Promise.all([
      window.VNTS.api.getHealth(),
      window.VNTS.api.getMetadata(),
    ]);
    window.VNTS.metadata = meta;
    const onnxReady = health.models && health.models.proposed_m4_onnx_ready;
    const bb = health.model_backbone || "ONNX";
    const sz = health.input_size ? ` · ${health.input_size}px` : "";
    statusText.textContent = onnxReady
      ? `${bb}${sz} · ${health.num_classes} lớp QCVN`
      : `Model chưa sẵn sàng`;

    document.dispatchEvent(new CustomEvent("vnts:ready", { detail: { health, meta } }));
  } catch (err) {
    statusText.textContent = "Mất kết nối API";
    console.error("Boot error:", err);
  }
});
