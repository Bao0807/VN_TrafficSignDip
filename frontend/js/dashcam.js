/* Tab 2 Controller: Motorcycle / Car Dashcam & Webcam ADAS HUD Simulator */

(function () {
  let running = false;
  let serverDemoMode = false;
  let serverFrameIdx = 0;
  let lastRawServerDataUrl = null;
  let webcamStream = null;
  let ws = null;
  let inFlight = false;
  let loopTimer = null;
  let lastSpokenCode = null;
  let lastSpokenTs = 0;
  const loggedKeys = new Set();

  const videoEl = () => document.getElementById("dashcamVideo");
  const canvasEl = () => document.getElementById("dashcamOverlayCanvas");
  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  function speakAlert(text, code) {
    if (!document.getElementById("optVoiceAlert").checked) return;
    if (!("speechSynthesis" in window)) return;
    const now = Date.now();
    if (code === lastSpokenCode && now - lastSpokenTs < 4500) return;
    lastSpokenCode = code;
    lastSpokenTs = now;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(`Chú ý biển báo ${text}`);
      utter.lang = "vi-VN";
      utter.rate = 1.08;
      window.speechSynthesis.speak(utter);
    } catch (_e) {}
  }

  function drawOverlay(detections, vw, vh) {
    const canvas = canvasEl();
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Subtle cockpit horizon guide ticks
    ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(vw * 0.44, vh * 0.5);
    ctx.lineTo(vw * 0.48, vh * 0.5);
    ctx.moveTo(vw * 0.52, vh * 0.5);
    ctx.lineTo(vw * 0.56, vh * 0.5);
    ctx.stroke();

    detections.forEach((d) => {
      const [x, y, w, h] = d.bbox;
      const color = d.group_color || "#2563EB";
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);

      const c = Math.max(8, Math.min(w, h) * 0.22);
      ctx.strokeStyle = "#F8FAFC";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
      ctx.moveTo(x + w - c, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + c);
      ctx.moveTo(x, y + h - c); ctx.lineTo(x, y + h); ctx.lineTo(x + c, y + h);
      ctx.moveTo(x + w - c, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - c);
      ctx.stroke();

      const label = `${d.code} · ${d.name_vi} (${Math.round(d.confidence * 100)}%)`;
      ctx.font = "600 13px 'JetBrains Mono', monospace";
      const tw = ctx.measureText(label).width;
      const tagH = 22;
      const tagX = Math.max(4, Math.min(vw - tw - 16, x));
      const tagY = Math.max(4, y - tagH - 4);
      ctx.fillStyle = color;
      ctx.fillRect(tagX, tagY, tw + 12, tagH);
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(label, tagX + 6, tagY + 15);
    });
  }

  function renderTelemetry(payload, vw, vh) {
    if (!running) return;
    document.getElementById("hudFpsChip").textContent =
      `FPS: ${payload.fps.toFixed(1)} | Latency: ${payload.latency_ms.toFixed(1)} ms`;
    drawOverlay(payload.detections || [], vw, vh);

    const alertsEl = document.getElementById("activeAlertsList");
    const alerts = payload.stable_alerts || [];
    if (alerts.length === 0) {
      alertsEl.innerHTML = `<div class="loading-note">Đang quét khung hình phía trước...</div>`;
    } else {
      alertsEl.innerHTML = alerts
        .map(
          (a) => `
            <div class="alert-card" style="border-left-color: ${a.group_color};">
              <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <strong class="mono" style="color:${a.group_color};">${a.code}</strong>
                <span class="mono" style="font-size:11px; color:var(--text-muted);">Vote ${a.votes}/${a.window} · ${Math.round(a.confidence * 100)}%</span>
              </div>
              <div style="font-weight:700; font-size:14px; margin:3px 0;">${a.name_vi}</div>
              <div style="font-size:12px; color:var(--text-secondary);">${a.description}</div>
            </div>`
        )
        .join("");

      const topAlert = alerts[0];
      speakAlert(topAlert.name_vi, topAlert.code);

      const logEl = document.getElementById("dashcamHistoryLog");
      const timeStr = new Date().toLocaleTimeString("vi-VN");
      const key = `${topAlert.code}_${Math.floor(Date.now() / 5000)}`;
      if (!loggedKeys.has(key)) {
        loggedKeys.add(key);
        if (logEl.querySelector(".loading-note")) logEl.innerHTML = "";
        const row = document.createElement("div");
        row.className = "history-row";
        row.innerHTML = `
          <span><strong class="mono" style="color:${topAlert.group_color};">${topAlert.code}</strong> · ${topAlert.name_vi}</span>
          <span class="mono" style="color:var(--text-muted);">${timeStr}</span>`;
        logEl.prepend(row);
      }
    }
  }

  function openSocket() {
    if (ws && ws.readyState === WebSocket.OPEN) return;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${window.location.host}/ws/dashcam`);
    ws.onmessage = (ev) => {
      inFlight = false;
      try {
        const data = JSON.parse(ev.data);
        if (data.status === "reset_ok") return;
        const v = videoEl();
        if (v.videoWidth > 0) renderTelemetry(data, v.videoWidth, v.videoHeight);
      } catch (_e) {}
    };
    ws.onclose = () => {
      inFlight = false;
      ws = null;
    };
  }

  function tickFrame() {
    if (!running) return;
    const v = videoEl();
    if (v.readyState >= 2 && v.videoWidth > 0 && !inFlight) {
      captureCanvas.width = v.videoWidth;
      captureCanvas.height = v.videoHeight;
      captureCtx.drawImage(v, 0, 0, captureCanvas.width, captureCanvas.height);

      const conf = parseFloat(document.getElementById("dashcamConfSlider").value);
      if (ws && ws.readyState === WebSocket.OPEN) {
        inFlight = true;
        const b64 = captureCanvas.toDataURL("image/jpeg", 0.72);
        ws.send(JSON.stringify({ frame_base64: b64, conf_threshold: conf, detector_mode: "classical_roi" }));
      } else {
        inFlight = true;
        captureCanvas.toBlob(
          async (blob) => {
            try {
              if (blob && running) {
                const payload = await window.VNTS.api.analyzeDashcamFrame({ blob, confThreshold: conf });
                renderTelemetry(payload, v.videoWidth, v.videoHeight);
              }
            } catch (_e) {
            } finally {
              inFlight = false;
            }
          },
          "image/jpeg",
          0.72
        );
      }
    }
    loopTimer = window.setTimeout(tickFrame, 100);
  }

  async function tickServerDemo(resetBuffer = false) {
    if (!running || !serverDemoMode) return;
    if (!inFlight) {
      inFlight = true;
      try {
        const conf = parseFloat(document.getElementById("dashcamConfSlider").value);
        const resp = await fetch(
          `/api/dashcam/demo-step?frame_idx=${serverFrameIdx}&conf_threshold=${conf}&reset_buffer=${resetBuffer}`
        );
        if (resp.ok) {
          const data = await resp.json();
          serverFrameIdx = (data.frame_idx + 3) % Math.max(1, data.total_frames);
          lastRawServerDataUrl = data.raw_frame_base64;

          const canvas = canvasEl();
          const ctx = canvas.getContext("2d");
          const img = new Image();
          img.onload = () => {
            if (canvas.width !== img.width || canvas.height !== img.height) {
              canvas.width = img.width;
              canvas.height = img.height;
            }
            ctx.drawImage(img, 0, 0);
          };
          img.src = data.annotated_frame_base64;

          document.getElementById("hudFpsChip").textContent =
            `FPS: ${data.fps.toFixed(1)} | Latency: ${data.latency_ms.toFixed(1)} ms`;
          renderAlertsOnly(data);
        }
      } catch (_e) {
      } finally {
        inFlight = false;
      }
    }
    loopTimer = window.setTimeout(() => tickServerDemo(false), 120);
  }

  function renderAlertsOnly(payload) {
    const alertsEl = document.getElementById("activeAlertsList");
    const alerts = payload.stable_alerts || [];
    if (alerts.length === 0) {
      alertsEl.innerHTML = `<div class="loading-note">Đang quét khung hình phía trước...</div>`;
      return;
    }
    alertsEl.innerHTML = alerts
      .map(
        (a) => `
          <div class="alert-card" style="border-left-color: ${a.group_color};">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
              <strong class="mono" style="color:${a.group_color};">${a.code}</strong>
              <span class="mono" style="font-size:11px; color:var(--text-muted);">Vote ${a.votes}/${a.window} · ${Math.round(a.confidence * 100)}%</span>
            </div>
            <div style="font-weight:700; font-size:14px; margin:3px 0;">${a.name_vi}</div>
            <div style="font-size:12px; color:var(--text-secondary);">${a.description}</div>
          </div>`
      )
      .join("");

    const topAlert = alerts[0];
    speakAlert(topAlert.name_vi, topAlert.code);

    const logEl = document.getElementById("dashcamHistoryLog");
    const timeStr = new Date().toLocaleTimeString("vi-VN");
    const key = `${topAlert.code}_${Math.floor(Date.now() / 5000)}`;
    if (!loggedKeys.has(key)) {
      loggedKeys.add(key);
      if (logEl.querySelector(".loading-note")) logEl.innerHTML = "";
      const row = document.createElement("div");
      row.className = "history-row";
      row.innerHTML = `
        <span><strong class="mono" style="color:${topAlert.group_color};">${topAlert.code}</strong> · ${topAlert.name_vi}</span>
        <span class="mono" style="color:var(--text-muted);">${timeStr}</span>`;
      logEl.prepend(row);
    }
  }

  function stopStream() {
    running = false;
    serverDemoMode = false;
    inFlight = false;
    if (loopTimer) clearTimeout(loopTimer);
    const v = videoEl();
    v.pause();
    v.style.display = "block";
    v.srcObject = null;
    v.removeAttribute("src");
    v.load();
    if (webcamStream) {
      webcamStream.getTracks().forEach((t) => t.stop());
      webcamStream = null;
    }
    if (ws && ws.readyState === WebSocket.OPEN) ws.close();
    ws = null;
    const c = canvasEl();
    c.getContext("2d").clearRect(0, 0, c.width, c.height);
    document.getElementById("btnStopDashcam").disabled = true;
    document.getElementById("btnInspectDashcamFrame").disabled = true;
    document.getElementById("hudFpsChip").textContent = "FPS: -- | Latency: -- ms";
  }

  function startProcessing(useServerDemo = false) {
    running = true;
    serverDemoMode = useServerDemo;
    document.getElementById("btnStopDashcam").disabled = false;
    document.getElementById("btnInspectDashcamFrame").disabled = false;
    if (useServerDemo) {
      serverFrameIdx = 0;
      videoEl().style.display = "none";
      tickServerDemo(true);
    } else {
      openSocket();
      tickFrame();
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    const slider = document.getElementById("dashcamConfSlider");
    const valEl = document.getElementById("dashcamConfValue");
    slider.addEventListener("input", () => {
      valEl.textContent = parseFloat(slider.value).toFixed(2);
    });

    document.getElementById("btnLoadDemoVideo").addEventListener("click", async () => {
      stopStream();
      const videoUrl = window.VNTS.metadata && window.VNTS.metadata.demo_video_url;
      if (!videoUrl) {
        startProcessing(true);
        return;
      }
      const v = videoEl();
      v.srcObject = null;
      v.src = videoUrl;
      try {
        await v.play();
        startProcessing(false);
      } catch (_err) {
        startProcessing(true);
      }
    });

    document.getElementById("dashcamVideoInput").addEventListener("change", async (e) => {
      const f = e.target.files && e.target.files[0];
      if (!f) return;
      stopStream();
      const v = videoEl();
      v.srcObject = null;
      v.src = URL.createObjectURL(f);
      await v.play();
      startProcessing();
    });

    document.getElementById("btnStartWebcam").addEventListener("click", async () => {
      stopStream();
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        alert("Trình duyệt không hỗ trợ Webcam trên giao thức này.");
        return;
      }
      try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 360 } },
          audio: false,
        });
        const v = videoEl();
        v.src = "";
        v.srcObject = webcamStream;
        await v.play();
        startProcessing();
      } catch (err) {
        alert(`Không thể mở Webcam: ${err.message}`);
      }
    });

    document.getElementById("btnStopDashcam").addEventListener("click", stopStream);

    document.getElementById("btnInspectDashcamFrame").addEventListener("click", async () => {
      if (serverDemoMode && lastRawServerDataUrl) {
        const resp = await fetch(lastRawServerDataUrl);
        const blob = await resp.blob();
        if (window.VNTS.inspectBlobInTab1) window.VNTS.inspectBlobInTab1(blob);
        return;
      }
      const v = videoEl();
      if (v.videoWidth === 0) return;
      captureCanvas.width = v.videoWidth;
      captureCanvas.height = v.videoHeight;
      captureCtx.drawImage(v, 0, 0, captureCanvas.width, captureCanvas.height);
      captureCanvas.toBlob((blob) => {
        if (blob && window.VNTS.inspectBlobInTab1) {
          window.VNTS.inspectBlobInTab1(blob);
        }
      }, "image/jpeg", 0.92);
    });

    document.getElementById("btnClearHistory").addEventListener("click", () => {
      loggedKeys.clear();
      document.getElementById("dashcamHistoryLog").innerHTML =
        `<div class="loading-note">Đã xóa lịch sử hành trình.</div>`;
    });
  });
})();
