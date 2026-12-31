(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  // ── Trạng thái toàn cục ───────────────────────────────────────────────────
  const state = {
    voices: [],
    selectedVoice: null,
    filter: "all",
    search: "",
    voicePage: 1,
    pageSize: 8,
    pendingDelete: null,
    engine: { state: "loading", mode: "v3turbo", precision: "fp32", sample_rate: 48000 },
    refFile: null,
    refBlobUrl: null,
    history: [],
    turns: [
      { voice: "", text: "Chào bạn, hôm nay chúng ta sẽ thử nghiệm bản thu đối thoại hai giọng ngay trên máy chủ riêng." },
      { voice: "", text: "Tuyệt vời! Chất lượng âm thanh 48 kHz nghe rất trong và tự nhiên." },
    ],
  };

  // ── Định dạng thời gian ───────────────────────────────────────────────────
  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    const d = Math.floor((sec - Math.floor(sec)) * 10);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${d}`;
  }

  function showAlert(el, msg, kind = "error") {
    if (!msg) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.dataset.kind = kind;
    el.textContent = msg;
    el.hidden = false;
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  // ── Thành phần chữ ký: Bàn đo sóng âm kiến trúc (WaveformPlayer) ─────────
  class WaveformPlayer {
    constructor({ canvasId, wrapId, playBtnId, readoutId, downloadBtnId, idleLabel = "Phát" }) {
      this.canvas = $(canvasId);
      this.wrap = $(wrapId);
      this.playBtn = $(playBtnId);
      this.readout = $(readoutId);
      this.downloadBtn = downloadBtnId ? $(downloadBtnId) : null;
      this.idleLabel = idleLabel;
      this.audio = new Audio();
      this.peaks = [];
      this.duration = 0;
      this.url = null;
      this.raf = null;

      this.playBtn.addEventListener("click", () => this.toggle());
      this.wrap.addEventListener("click", (e) => this.seekFromClick(e));
      this.audio.addEventListener("ended", () => {
        this.playBtn.textContent = this.idleLabel;
        this.draw();
        this.updateReadout();
      });
      window.addEventListener("resize", () => this.draw());
    }

    async loadBlob(blob, filename = "echoai-output.wav") {
      this.stop();
      if (this.url) URL.revokeObjectURL(this.url);
      this.url = URL.createObjectURL(blob);
      this.audio.src = this.url;
      if (this.downloadBtn) {
        this.downloadBtn.href = this.url;
        this.downloadBtn.download = filename;
      }

      const buf = await blob.arrayBuffer();
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      try {
        const decoded = await ctx.decodeAudioData(buf.slice(0));
        this.duration = decoded.duration;
        this.peaks = extractPeaks(decoded.getChannelData(0), 180);
      } catch {
        this.duration = 0;
        this.peaks = new Array(120).fill(0.25);
      } finally {
        ctx.close();
      }
      this.updateReadout();
      requestAnimationFrame(() => this.draw());
      return this.duration;
    }

    toggle() {
      if (!this.url) return;
      if (this.audio.paused) {
        this.audio.play();
        this.playBtn.textContent = "Tạm dừng";
        this.loop();
      } else {
        this.audio.pause();
        this.playBtn.textContent = this.idleLabel;
        if (this.raf) cancelAnimationFrame(this.raf);
      }
    }

    stop() {
      this.audio.pause();
      this.audio.currentTime = 0;
      this.playBtn.textContent = this.idleLabel;
      if (this.raf) cancelAnimationFrame(this.raf);
    }

    seekFromClick(e) {
      if (!this.duration) return;
      const rect = this.wrap.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      this.audio.currentTime = ratio * this.duration;
      this.updateReadout();
      this.draw();
    }

    loop() {
      this.updateReadout();
      this.draw();
      if (!this.audio.paused && !this.audio.ended) {
        this.raf = requestAnimationFrame(() => this.loop());
      }
    }

    updateReadout() {
      const cur = this.audio.currentTime || 0;
      const dur = this.duration || this.audio.duration || 0;
      this.readout.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
    }

    draw() {
      if (!this.canvas || !this.peaks.length) return;
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;

      this.canvas.width = Math.round(rect.width * dpr);
      this.canvas.height = Math.round(rect.height * dpr);
      const ctx = this.canvas.getContext("2d");
      ctx.scale(dpr, dpr);

      const w = rect.width;
      const h = rect.height;
      const mid = h / 2;
      const progress = this.duration > 0 ? (this.audio.currentTime / this.duration) : 0;
      const playX = progress * w;

      const ruleColor = cssVar("--color-rule");
      const baseColor = cssVar("--color-rule-strong");
      const accentColor = cssVar("--color-accent");
      const inkColor = cssVar("--color-ink");

      ctx.clearRect(0, 0, w, h);

      // Đường trục giữa (datum line) kiểu bản vẽ kiến trúc
      ctx.strokeStyle = ruleColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, mid);
      ctx.lineTo(w, mid);
      ctx.stroke();

      // Vạch chia tỷ lệ thời gian mỗi 20%
      for (let i = 1; i < 5; i++) {
        const gx = (w / 5) * i;
        ctx.beginPath();
        ctx.moveTo(gx, h - 6);
        ctx.lineTo(gx, h);
        ctx.stroke();
      }

      // Các cột biên độ sóng âm sắc nét
      const n = this.peaks.length;
      const step = w / n;
      const barW = Math.max(1.5, step * 0.55);

      for (let i = 0; i < n; i++) {
        const x = i * step + (step - barW) / 2;
        const amp = Math.max(0.04, this.peaks[i]) * (h * 0.42);
        ctx.fillStyle = x <= playX ? accentColor : baseColor;
        ctx.fillRect(x, mid - amp, barW, amp * 2);
      }

      // Kim đọc vị trí (redline cursor)
      if (progress > 0 && progress < 1) {
        ctx.strokeStyle = inkColor;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(playX, 0);
        ctx.lineTo(playX, h);
        ctx.stroke();
      }
    }
  }

  function extractPeaks(channelData, count) {
    const block = Math.max(1, Math.floor(channelData.length / count));
    const peaks = [];
    let maxVal = 0.01;
    for (let i = 0; i < count; i++) {
      const start = i * block;
      let peak = 0;
      for (let j = 0; j < block && start + j < channelData.length; j++) {
        const v = Math.abs(channelData[start + j]);
        if (v > peak) peak = v;
      }
      peaks.push(peak);
      if (peak > maxVal) maxVal = peak;
    }
    return peaks.map((p) => p / maxVal);
  }

  // Mã hóa AudioBuffer sang WAV 16-bit PCM ngay trong trình duyệt (dùng cho thu âm micro)
  function encodeWav16(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    let offset = 44;
    for (let i = 0; i < samples.length; i++, offset += 2) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  const ttsPlayer = new WaveformPlayer({
    canvasId: "tts-wave-canvas",
    wrapId: "tts-wave-wrap",
    playBtnId: "tts-play-btn",
    readoutId: "tts-time-readout",
    downloadBtnId: "tts-download-btn",
  });

  const refPlayer = new WaveformPlayer({
    canvasId: "ref-wave-canvas",
    wrapId: "ref-wave-wrap",
    playBtnId: "ref-play-btn",
    readoutId: "ref-time-readout",
    idleLabel: "Nghe mẫu",
  });

  const clonePlayer = new WaveformPlayer({
    canvasId: "clone-wave-canvas",
    wrapId: "clone-wave-wrap",
    playBtnId: "clone-play-btn",
    readoutId: "clone-time-readout",
    downloadBtnId: "clone-download-btn",
  });

  const convPlayer = new WaveformPlayer({
    canvasId: "conv-wave-canvas",
    wrapId: "conv-wave-wrap",
    playBtnId: "conv-play-btn",
    readoutId: "conv-time-readout",
    downloadBtnId: "conv-download-btn",
  });

  // ── Chuyển thẻ chế độ (đồng bộ URL hash) ──────────────────────────────────
  const tabs = Array.from(document.querySelectorAll(".mode-tab"));
  const panels = {
    tts: $("panel-tts"),
    clone: $("panel-clone"),
    conversation: $("panel-conversation"),
  };

  function activateTab(name, updateHash = true) {
    if (!panels[name]) name = "tts";
    tabs.forEach((btn) => {
      btn.setAttribute("aria-selected", btn.dataset.tab === name ? "true" : "false");
    });
    Object.entries(panels).forEach(([k, el]) => {
      el.hidden = k !== name;
    });
    if (updateHash && location.hash !== `#${name}`) {
      history.replaceState(null, "", `#${name}`);
    }
    requestAnimationFrame(() => {
      ttsPlayer.draw();
      refPlayer.draw();
      clonePlayer.draw();
      convPlayer.draw();
    });
  }

  tabs.forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.tab));
  });
  window.addEventListener("hashchange", () => activateTab(location.hash.replace("#", ""), false));
  activateTab(location.hash.replace("#", "") || "tts", false);

  // ── Trạng thái động cơ & Nạp model ────────────────────────────────────────
  let pollTimer = null;

  function renderEngineStatus(st) {
    state.engine = st;
    const chip = $("engine-status");
    const select = $("model-select");
    const key = `${st.mode}:${st.precision}`;
    if (Array.from(select.options).some((o) => o.value === key)) {
      select.value = key;
    }

    chip.dataset.state = st.state;
    if (st.state === "ready") {
      const khz = Math.round((st.sample_rate || 48000) / 1000);
      chip.textContent = `Sẵn sàng (${khz} kHz)`;
      $("btn-load-model").disabled = false;
      $("btn-tts-generate").disabled = false;
      if ($("btn-tts-stream")) $("btn-tts-stream").disabled = false;
      $("btn-clone-save").disabled = false;
      $("btn-clone-preview").disabled = false;
      $("btn-conv-generate").disabled = false;
    } else if (st.state === "loading") {
      chip.textContent = st.loading_message || "Đang nạp động cơ…";
      $("btn-load-model").disabled = true;
      $("btn-tts-generate").disabled = true;
      if ($("btn-tts-stream")) $("btn-tts-stream").disabled = true;
      $("btn-clone-save").disabled = true;
      $("btn-clone-preview").disabled = true;
      $("btn-conv-generate").disabled = true;
    } else if (st.state === "error") {
      chip.textContent = "Lỗi nạp động cơ";
      $("btn-load-model").disabled = false;
      showAlert($("tts-alert"), st.error || "Không thể nạp động cơ giọng nói EchoAI.");
    } else {
      chip.textContent = "Chưa nạp model";
      $("btn-load-model").disabled = false;
    }
  }

  async function refreshStatusAndVoices() {
    try {
      const res = await fetch("/api/voices");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderEngineStatus(data.status);
      if (data.status.state === "ready") {
        state.voices = data.voices || [];
        if (!state.selectedVoice && state.voices.length > 0) {
          state.selectedVoice = state.voices[0].id;
        }
        renderVoiceDirectory();
        renderSavedVoices();
        renderTurns();
        if (pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      } else if (data.status.state === "loading" && !pollTimer) {
        pollTimer = setInterval(refreshStatusAndVoices, 1500);
      }
    } catch (err) {
      renderEngineStatus({ ...state.engine, state: "error", error: String(err) });
    }
  }

  $("btn-load-model").addEventListener("click", async () => {
    const [mode, precision] = $("model-select").value.split(":");
    showAlert($("tts-alert"), "");
    try {
      const res = await fetch("/api/model/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, precision }),
      });
      const st = await res.json();
      renderEngineStatus(st);
      if (!pollTimer) {
        pollTimer = setInterval(refreshStatusAndVoices, 1500);
      }
    } catch (err) {
      showAlert($("tts-alert"), `Lỗi yêu cầu nạp động cơ: ${err.message}`);
    }
  });

  // ── Danh mục giọng nói (bảng kiến trúc bên phải) ──────────────────────────
  function classifyGender(v) {
    const g = `${v.gender || ""} ${v.description || ""}`.toLowerCase();
    if (g.includes("female") || g.includes("nữ")) return "female";
    if (g.includes("male") || g.includes("nam")) return "male";
    return "other";
  }

  function renderVoiceDirectory() {
    const loadingEl = $("voices-loading");
    const emptyEl = $("voices-empty");
    const wrapEl = $("voices-table-wrap");
    const tbody = $("voices-tbody");

    if (state.engine.state !== "ready") {
      loadingEl.hidden = false;
      emptyEl.hidden = true;
      wrapEl.hidden = true;
      return;
    }
    loadingEl.hidden = true;

    const q = state.search.trim().toLowerCase();
    const filtered = state.voices.filter((v) => {
      if (state.filter === "user" && !v.is_user) return false;
      if (state.filter === "featured" && !v.featured) return false;
      if (state.filter === "female" && classifyGender(v) !== "female") return false;
      if (state.filter === "male" && classifyGender(v) !== "male") return false;
      if (q && !`${v.name} ${v.description}`.toLowerCase().includes(q)) return false;
      return true;
    });

    $("voice-count-meta").textContent = `${filtered.length} / ${state.voices.length} giọng`;
    const active = state.voices.find((v) => v.id === state.selectedVoice);
    $("tts-active-voice-label").textContent = active ? `Giọng đang chọn: ${active.name}` : "Giọng đang chọn: Mặc định";

    if (filtered.length === 0) {
      emptyEl.hidden = false;
      wrapEl.hidden = true;
      $("voices-pager").hidden = true;
      return;
    }

    emptyEl.hidden = true;
    wrapEl.hidden = false;
    tbody.innerHTML = "";

    const totalPages = Math.max(1, Math.ceil(filtered.length / state.pageSize));
    if (state.voicePage > totalPages) state.voicePage = totalPages;
    if (state.voicePage < 1) state.voicePage = 1;
    const startIdx = (state.voicePage - 1) * state.pageSize;
    const pageItems = filtered.slice(startIdx, startIdx + state.pageSize);

    const pager = $("voices-pager");
    pager.hidden = totalPages <= 1;
    $("voices-page-info").textContent = `Trang ${state.voicePage} / ${totalPages}`;
    $("btn-page-prev").disabled = state.voicePage <= 1;
    $("btn-page-next").disabled = state.voicePage >= totalPages;

    for (const v of pageItems) {
      const tr = document.createElement("tr");
      tr.className = "voice-row";
      tr.setAttribute("aria-selected", v.id === state.selectedVoice ? "true" : "false");
      tr.tabIndex = 0;

      const tdName = document.createElement("td");
      const nameSpan = document.createElement("span");
      nameSpan.className = "voice-name";
      nameSpan.textContent = v.name;
      tdName.appendChild(nameSpan);
      if (v.description) {
        const descSpan = document.createElement("span");
        descSpan.className = "voice-desc";
        descSpan.textContent = v.description;
        tdName.appendChild(descSpan);
      }

      const tdTag = document.createElement("td");
      const tag = document.createElement("span");
      tag.className = v.is_user ? "voice-tag voice-tag-user" : "voice-tag";
      tag.textContent = v.is_user ? "Nhân bản" : (v.featured ? "Nổi bật" : "Mặc định");
      tdTag.appendChild(tag);

      const tdAct = document.createElement("td");
      const actWrap = document.createElement("div");
      actWrap.className = "row-actions";

      if (v.is_user) {
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = state.pendingDelete === v.id ? "btn btn-danger btn-sm" : "btn btn-ghost btn-sm";
        delBtn.textContent = state.pendingDelete === v.id ? "Xác nhận xóa" : "Xóa";
        delBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          if (state.pendingDelete !== v.id) {
            state.pendingDelete = v.id;
            renderVoiceDirectory();
            renderSavedVoices();
            return;
          }
          await deleteVoice(v.id);
        });
        actWrap.appendChild(delBtn);
      } else {
        const selBtn = document.createElement("button");
        selBtn.type = "button";
        selBtn.className = "btn btn-ghost btn-sm";
        selBtn.textContent = v.id === state.selectedVoice ? "Đang chọn" : "Chọn";
        selBtn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          selectVoice(v.id);
        });
        actWrap.appendChild(selBtn);
      }

      tdAct.appendChild(actWrap);
      tr.append(tdName, tdTag, tdAct);

      tr.addEventListener("click", () => selectVoice(v.id));
      tr.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectVoice(v.id);
        }
      });
      tbody.appendChild(tr);
    }
  }

  function selectVoice(id) {
    state.selectedVoice = id;
    state.pendingDelete = null;
    renderVoiceDirectory();
  }

  async function deleteVoice(name) {
    try {
      const res = await fetch(`/api/voices/${encodeURIComponent(name)}`, { method: "DELETE" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      state.voices = data.voices || [];
      if (state.selectedVoice === name) {
        state.selectedVoice = state.voices[0]?.id || null;
      }
      state.pendingDelete = null;
      renderVoiceDirectory();
      renderSavedVoices();
      renderTurns();
    } catch (err) {
      showAlert($("clone-alert"), `Không thể xóa giọng: ${err.message}`);
    }
  }

  $("voice-search").addEventListener("input", (e) => {
    state.search = e.target.value;
    state.voicePage = 1;
    renderVoiceDirectory();
  });

  $("btn-page-prev").addEventListener("click", () => {
    if (state.voicePage > 1) {
      state.voicePage -= 1;
      renderVoiceDirectory();
    }
  });

  $("btn-page-next").addEventListener("click", () => {
    state.voicePage += 1;
    renderVoiceDirectory();
  });

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.filter;
      state.voicePage = 1;
      document.querySelectorAll(".filter-btn").forEach((b) => {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      renderVoiceDirectory();
    });
  });

  // ── Bảng giọng đã nhân bản (Tab 2 bên phải) ───────────────────────────────
  function renderSavedVoices() {
    const saved = state.voices.filter((v) => v.is_user);
    $("saved-count-meta").textContent = `${saved.length} giọng`;
    $("saved-empty").hidden = saved.length > 0;
    $("saved-table-wrap").hidden = saved.length === 0;
    const tbody = $("saved-tbody");
    tbody.innerHTML = "";

    for (const v of saved) {
      const tr = document.createElement("tr");
      tr.className = "voice-row";

      const tdName = document.createElement("td");
      const n = document.createElement("span");
      n.className = "voice-name";
      n.textContent = v.name;
      tdName.appendChild(n);
      if (v.description) {
        const d = document.createElement("span");
        d.className = "voice-desc";
        d.textContent = v.description;
        tdName.appendChild(d);
      }

      const tdAct = document.createElement("td");
      const wrap = document.createElement("div");
      wrap.className = "row-actions";

      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.className = "btn btn-sm";
      useBtn.textContent = "Dùng ngay";
      useBtn.addEventListener("click", () => {
        selectVoice(v.id);
        activateTab("tts");
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = state.pendingDelete === v.id ? "btn btn-danger btn-sm" : "btn btn-ghost btn-sm";
      delBtn.textContent = state.pendingDelete === v.id ? "Xác nhận xóa" : "Xóa";
      delBtn.addEventListener("click", async () => {
        if (state.pendingDelete !== v.id) {
          state.pendingDelete = v.id;
          renderSavedVoices();
          renderVoiceDirectory();
          return;
        }
        await deleteVoice(v.id);
      });

      wrap.append(useBtn, delBtn);
      tdAct.appendChild(wrap);
      tr.append(tdName, tdAct);
      tbody.appendChild(tr);
    }
  }

  // ── Bàn soạn thảo kịch bản TTS ────────────────────────────────────────────
  function updateTextMetrics() {
    const val = $("tts-text").value;
    const chars = val.length;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;
    const estSec = Math.max(1, Math.round(words / 2.8));
    $("tts-counter").textContent = `${chars} ký tự`;
    $("tts-estimate").textContent = words ? `Ước tính ${estSec} giây` : "0 giây";
  }

  $("tts-text").addEventListener("input", updateTextMetrics);
  updateTextMetrics();

  document.querySelectorAll(".cue-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ta = $("tts-text");
      const cue = btn.dataset.cue;
      const start = ta.selectionStart ?? ta.value.length;
      const end = ta.selectionEnd ?? ta.value.length;
      const padL = start > 0 && ta.value[start - 1] !== " " ? " " : "";
      const padR = end < ta.value.length && ta.value[end] !== " " ? " " : " ";
      ta.value = ta.value.slice(0, start) + padL + cue + padR + ta.value.slice(end);
      const nextPos = start + padL.length + cue.length + padR.length;
      ta.focus();
      ta.setSelectionRange(nextPos, nextPos);
      updateTextMetrics();
    });
  });

  $("btn-tts-clear").addEventListener("click", () => {
    $("tts-text").value = "";
    $("tts-text").focus();
    updateTextMetrics();
  });

  $("btn-tts-sample").addEventListener("click", () => {
    $("tts-text").value =
      "Kiến trúc không chỉ là nghệ thuật tổ chức không gian, mà còn là sự cân bằng chính xác giữa công năng, tỷ lệ và vật liệu. Khi ứng dụng trí tuệ nhân tạo với ONNX Runtime trên hạ tầng cục bộ, hệ thống đạt độ trễ thấp và bảo toàn dữ liệu giọng nói tuyệt đối.";
    updateTextMetrics();
  });

  const bindRange = (inputId, outId, digits) => {
    const inp = $(inputId);
    const out = $(outId);
    inp.addEventListener("input", () => {
      out.textContent = digits > 0 ? Number(inp.value).toFixed(digits) : inp.value;
    });
  };
  bindRange("param-temp", "val-temp", 2);
  bindRange("param-topk", "val-topk", 0);
  bindRange("param-topp", "val-topp", 2);
  bindRange("param-rep", "val-rep", 2);

  function getSamplingParams() {
    return {
      temperature: parseFloat($("param-temp").value),
      top_k: parseInt($("param-topk").value, 10),
      top_p: parseFloat($("param-topp").value),
      repetition_penalty: parseFloat($("param-rep").value),
      math_mode: $("tts-math-mode").checked,
    };
  }

  $("btn-tts-generate").addEventListener("click", async () => {
    const text = $("tts-text").value.trim();
    if (!text) {
      showAlert($("tts-alert"), "Vui lòng nhập văn bản trước khi tổng hợp.");
      $("tts-text").focus();
      return;
    }
    showAlert($("tts-alert"), "");
    $("tts-empty").hidden = true;
    $("tts-player-shell").hidden = true;
    $("tts-loading").hidden = false;
    $("btn-tts-generate").disabled = true;

    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          voice: state.selectedVoice || null,
          ...getSamplingParams(),
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const dur = res.headers.get("X-Audio-Duration") || "0.00";
      const gen = res.headers.get("X-Gen-Time") || "0.00";
      const rtf = res.headers.get("X-RTF") || "0.00";
      const sr = Number(res.headers.get("X-Sample-Rate") || "48000");

      const blob = await res.blob();
      const filename = `echoai-${(state.selectedVoice || "voice").replace(/\s+/g, "_")}.wav`;

      $("tts-loading").hidden = true;
      $("tts-player-shell").hidden = false;
      await ttsPlayer.loadBlob(blob, filename);

      $("m-duration").textContent = `${dur} s`;
      $("m-gentime").textContent = `${gen} s`;
      $("m-rtf").textContent = rtf;
      $("m-rate").textContent = `${Math.round(sr / 1000)} kHz`;

      addHistory({
        voice: state.selectedVoice || "Mặc định",
        text,
        duration: dur,
        rtf,
        blob,
        filename,
      });
    } catch (err) {
      $("tts-loading").hidden = true;
      $("tts-empty").hidden = false;
      showAlert($("tts-alert"), `Tổng hợp thất bại: ${err.message}`);
    } finally {
      $("btn-tts-generate").disabled = state.engine.state !== "ready";
      if ($("btn-tts-stream")) $("btn-tts-stream").disabled = state.engine.state !== "ready";
    }
  });

  // ── Phát tức thì (Real-Time Streaming PCM16 48 kHz qua Web Audio API) ─────
  // Dùng bộ đệm chống giật (jitter pre-buffer 0.75s) + làm mượt biên khi mạng chập chờn để không bị rè/tách tiếng.
  let activeStreamAbort = null;
  let activeStreamCtx = null;

  function stopActiveStream() {
    if (activeStreamAbort) {
      try { activeStreamAbort.abort(); } catch {}
      activeStreamAbort = null;
    }
    if (activeStreamCtx) {
      try { activeStreamCtx.close(); } catch {}
      activeStreamCtx = null;
    }
  }

  function applyFadeIn(samples, fadeLen) {
    const n = Math.min(fadeLen, samples.length);
    for (let i = 0; i < n; i++) {
      const w = 0.5 - 0.5 * Math.cos((Math.PI * i) / n);
      samples[i] *= w;
    }
  }

  if ($("btn-tts-stream")) {
    $("btn-tts-stream").addEventListener("click", async () => {
      // Nếu đang stream mà bấm lại -> dừng ngay tức thì
      if (activeStreamAbort) {
        stopActiveStream();
        return;
      }
      const text = $("tts-text").value.trim();
      if (!text) {
        showAlert($("tts-alert"), "Vui lòng nhập văn bản trước khi phát.");
        $("tts-text").focus();
        return;
      }
      showAlert($("tts-alert"), "");
      stopActiveStream();
      ttsPlayer.stop();
      $("tts-empty").hidden = true;
      $("tts-player-shell").hidden = true;
      $("tts-loading").hidden = false;
      $("btn-tts-generate").disabled = true;
      const streamBtn = $("btn-tts-stream");
      const origStreamLabel = streamBtn.textContent;
      streamBtn.textContent = "Dừng phát";

      const abortCtrl = new AbortController();
      activeStreamAbort = abortCtrl;

      const t0 = performance.now();
      let ttfaMs = null;
      const sr = state.engine.sample_rate || 48000;
      const actx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: sr });
      activeStreamCtx = actx;
      if (actx.state === "suspended") {
        await actx.resume().catch(() => {});
      }

      // Đệm trước 0.75s âm thanh trước khi bắt đầu phát -> triệt tiêu hoàn toàn hiện tượng rè/hụt đệm trên VPS CPU
      const PREBUFFER_SAMPLES = Math.round(sr * 0.75);
      const MIN_SCHED_SAMPLES = Math.round(sr * 0.12); // Gom tối thiểu 120ms/buffer để Web Audio không tách gói
      const FADE_SAMPLES = Math.round(sr * 0.006); // 6ms cosine fade chống click khi hồi phục underrun

      let startedPlayback = false;
      let nextPlayTime = 0;
      const allChunks = [];
      let totalSamples = 0;
      let leftover = new Uint8Array(0);
      let pendingFloats = [];
      let pendingLen = 0;

      function flushPendingToAudio(isFinal) {
        if (pendingLen === 0) return;
        const merged = new Float32Array(pendingLen);
        let pos = 0;
        for (const arr of pendingFloats) {
          merged.set(arr, pos);
          pos += arr.length;
        }
        pendingFloats = [];
        pendingLen = 0;

        const now = actx.currentTime;
        let recovered = false;
        if (!startedPlayback) {
          startedPlayback = true;
          nextPlayTime = now + 0.06;
          applyFadeIn(merged, FADE_SAMPLES);
          ttfaMs = Math.round(performance.now() - t0);
          $("tts-monitor-caption").textContent = `Đang phát trực tiếp (âm thanh đầu tiên: ${ttfaMs} ms)`;
        } else if (nextPlayTime < now - 0.005) {
          // Chỉ đẩy lại mốc thời gian khi thực sự bị underrun (không chèn khoảng trống 20ms gây rè!)
          nextPlayTime = now + 0.15;
          recovered = true;
          applyFadeIn(merged, FADE_SAMPLES);
        } else if (nextPlayTime < now) {
          nextPlayTime = now + 0.01;
        }

        if (isFinal && merged.length > FADE_SAMPLES) {
          // Làm mượt nhẹ cuối câu tránh tiếng "tách" khi ngắt buffer cuối
          const start = merged.length - FADE_SAMPLES;
          for (let i = 0; i < FADE_SAMPLES; i++) {
            const w = 0.5 + 0.5 * Math.cos((Math.PI * i) / FADE_SAMPLES);
            merged[start + i] *= w;
          }
        }

        const abuf = actx.createBuffer(1, merged.length, sr);
        abuf.copyToChannel(merged, 0);
        const src = actx.createBufferSource();
        src.buffer = abuf;
        src.connect(actx.destination);
        src.start(nextPlayTime);
        nextPlayTime += abuf.duration;
        return recovered;
      }

      try {
        const res = await fetch("/api/tts/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: abortCtrl.signal,
          body: JSON.stringify({
            text,
            voice: state.selectedVoice || null,
            ...getSamplingParams(),
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || `HTTP ${res.status}`);
        }
        const reader = res.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!value || value.length === 0) continue;

          // Ghép byte lẻ (nếu có) để căn đúng khung Int16 (2 byte/mẫu)
          let bytes = value;
          if (leftover.length > 0) {
            const combined = new Uint8Array(leftover.length + value.length);
            combined.set(leftover, 0);
            combined.set(value, leftover.length);
            bytes = combined;
            leftover = new Uint8Array(0);
          }
          const evenLen = bytes.length - (bytes.length % 2);
          if (bytes.length > evenLen) {
            leftover = bytes.slice(evenLen);
          }
          if (evenLen === 0) continue;

          const nSamp = evenLen / 2;
          const view = new DataView(bytes.buffer, bytes.byteOffset, evenLen);
          const floats = new Float32Array(nSamp);
          for (let i = 0; i < nSamp; i++) {
            floats[i] = view.getInt16(i * 2, true) / 32768.0;
          }
          allChunks.push(floats);
          totalSamples += nSamp;
          pendingFloats.push(floats);
          pendingLen += nSamp;

          if (!startedPlayback) {
            if (pendingLen >= PREBUFFER_SAMPLES) {
              flushPendingToAudio(false);
            }
          } else if (pendingLen >= MIN_SCHED_SAMPLES) {
            flushPendingToAudio(false);
          }
        }

        // Xả nốt phần âm thanh còn lại (hoặc phát ngay nếu câu ngắn hơn 0.75s)
        flushPendingToAudio(true);

        const totalGenSec = (performance.now() - t0) / 1000;
        const merged = new Float32Array(totalSamples);
        let off = 0;
        for (const c of allChunks) {
          merged.set(c, off);
          off += c.length;
        }
        const wavBlob = encodeWav16(merged, sr);
        const durSec = totalSamples / sr;
        const rtf = durSec > 0 ? totalGenSec / durSec : 0;
        const filename = `echoai-${(state.selectedVoice || "voice").replace(/\s+/g, "_")}.wav`;

        $("tts-loading").hidden = true;
        $("tts-player-shell").hidden = false;
        await ttsPlayer.loadBlob(wavBlob, filename);

        $("tts-monitor-caption").textContent = ttfaMs !== null
          ? `Streaming hoàn tất (âm đầu tiên: ${ttfaMs} ms)`
          : "Định dạng WAV 16-bit PCM";
        $("m-duration").textContent = `${durSec.toFixed(2)} s`;
        $("m-gentime").textContent = `${totalGenSec.toFixed(2)} s`;
        $("m-rtf").textContent = rtf.toFixed(2);
        $("m-rate").textContent = `${Math.round(sr / 1000)} kHz`;

        addHistory({
          voice: state.selectedVoice || "Mặc định",
          text,
          duration: durSec.toFixed(2),
          rtf: rtf.toFixed(2),
          blob: wavBlob,
          filename,
        });
      } catch (err) {
        if (err && err.name === "AbortError") {
          $("tts-loading").hidden = true;
          $("tts-empty").hidden = false;
          $("tts-monitor-caption").textContent = "Đã dừng phát trực tiếp";
        } else {
          $("tts-loading").hidden = true;
          $("tts-empty").hidden = false;
          showAlert($("tts-alert"), `Phát trực tiếp thất bại: ${err.message}`);
        }
      } finally {
        if (activeStreamAbort === abortCtrl) {
          activeStreamAbort = null;
        }
        streamBtn.textContent = origStreamLabel;
        $("btn-tts-generate").disabled = state.engine.state !== "ready";
        streamBtn.disabled = state.engine.state !== "ready";
      }
    });
  }

  // ── Lịch sử bản thu trong phiên ───────────────────────────────────────────
  function addHistory(item) {
    state.history.unshift(item);
    if (state.history.length > 8) state.history.pop();
    renderHistory();
  }

  function renderHistory() {
    const block = $("history-block");
    const list = $("history-list");
    block.hidden = state.history.length === 0;
    list.innerHTML = "";
    state.history.forEach((item) => {
      const li = document.createElement("li");
      li.className = "history-item";

      const meta = document.createElement("div");
      meta.className = "history-meta";
      const t = document.createElement("div");
      t.className = "history-text";
      t.textContent = item.text;
      const sub = document.createElement("div");
      sub.className = "history-sub";
      sub.textContent = `${item.voice} (${item.duration} s, RTF ${item.rtf})`;
      meta.append(t, sub);

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-sm";
      btn.textContent = "Mở lại";
      btn.addEventListener("click", async () => {
        $("tts-empty").hidden = true;
        $("tts-player-shell").hidden = false;
        await ttsPlayer.loadBlob(item.blob, item.filename);
        $("m-duration").textContent = `${item.duration} s`;
        $("m-rtf").textContent = item.rtf;
        ttsPlayer.toggle();
      });

      li.append(meta, btn);
      list.appendChild(li);
    });
  }

  $("btn-clear-history").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // ── Tab 2: Nạp tệp mẫu & Ghi âm trực tiếp bằng Micro ──────────────────────
  async function setReferenceFile(file) {
    state.refFile = file;
    showAlert($("clone-alert"), "");
    showAlert($("ref-duration-alert"), "");
    if (!file) {
      $("ref-wave-shell").hidden = true;
      $("ref-duration-badge").textContent = "Chưa có mẫu";
      return;
    }
    $("ref-wave-shell").hidden = false;
    const dur = await refPlayer.loadBlob(file, file.name || "sample.wav");
    $("ref-duration-badge").textContent = `${file.name} (${dur.toFixed(1)} s)`;
    if (dur > 0 && dur < 2.5) {
      showAlert($("ref-duration-alert"), "Đoạn mẫu dưới 3 giây có thể giảm độ giống; nên dùng đoạn 3 đến 8 giây.", "warning");
    } else if (dur > 15) {
      showAlert($("ref-duration-alert"), "Đoạn mẫu dài hơn 15 giây; nên cắt gọn 3 đến 8 giây sạch nhất để nhân bản nhanh và chuẩn hơn.", "warning");
    }
  }

  const dropzone = $("clone-dropzone");
  const fileInput = $("clone-file-input");

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setReferenceFile(fileInput.files[0]);
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.dataset.drag = "true";
  });
  dropzone.addEventListener("dragleave", () => {
    dropzone.dataset.drag = "false";
  });
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.dataset.drag = "false";
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setReferenceFile(e.dataTransfer.files[0]);
    }
  });

  $("btn-ref-clear").addEventListener("click", () => {
    refPlayer.stop();
    fileInput.value = "";
    setReferenceFile(null);
  });

  // Ghi âm Micro thuần Web Audio API -> xuất thẳng WAV 16-bit PCM
  let recCtx = null;
  let recStream = null;
  let recProcessor = null;
  let recAnalyser = null;
  let recBuffers = [];
  let recStart = 0;
  let recRaf = null;
  let isRecording = false;

  function drawMeter() {
    const canvas = $("rec-meter");
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, rect.width, rect.height);

    if (!isRecording || !recAnalyser) return;
    const data = new Uint8Array(recAnalyser.frequencyBinCount);
    recAnalyser.getByteTimeDomainData(data);
    let peak = 0;
    for (let i = 0; i < data.length; i++) {
      const v = Math.abs((data[i] - 128) / 128);
      if (v > peak) peak = v;
    }
    const level = Math.min(1, peak * 2.2);
    ctx.fillStyle = cssVar("--color-accent");
    ctx.fillRect(0, 0, rect.width * level, rect.height);

    const sec = (performance.now() - recStart) / 1000;
    $("rec-timer").textContent = `${sec.toFixed(1)} s`;
    if (sec >= 15) {
      stopRecording();
      return;
    }
    recRaf = requestAnimationFrame(drawMeter);
  }

  async function startRecording() {
    try {
      recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recCtx = new (window.AudioContext || window.webkitAudioContext)();
      const source = recCtx.createMediaStreamSource(recStream);
      recAnalyser = recCtx.createAnalyser();
      recAnalyser.fftSize = 512;
      recProcessor = recCtx.createScriptProcessor(4096, 1, 1);
      recBuffers = [];
      recProcessor.onaudioprocess = (ev) => {
        if (!isRecording) return;
        recBuffers.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      source.connect(recAnalyser);
      recAnalyser.connect(recProcessor);
      recProcessor.connect(recCtx.destination);
      isRecording = true;
      recStart = performance.now();
      $("btn-rec-toggle").textContent = "Dừng ghi âm";
      $("btn-rec-toggle").classList.add("btn-danger");
      $("rec-hint").textContent = "Đang thu âm… (tự dừng sau 15 giây)";
      drawMeter();
    } catch (err) {
      showAlert($("clone-alert"), `Không truy cập được micro: ${err.message}`);
    }
  }

  function stopRecording() {
    if (!isRecording) return;
    isRecording = false;
    if (recRaf) cancelAnimationFrame(recRaf);
    const sampleRate = recCtx ? recCtx.sampleRate : 48000;
    if (recProcessor) recProcessor.disconnect();
    if (recStream) recStream.getTracks().forEach((t) => t.stop());
    if (recCtx) recCtx.close();

    $("btn-rec-toggle").textContent = "Bắt đầu ghi âm";
    $("btn-rec-toggle").classList.remove("btn-danger");
    $("rec-hint").textContent = "Đã lưu bản thu tạm thành WAV";

    const totalLen = recBuffers.reduce((acc, b) => acc + b.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const b of recBuffers) {
      merged.set(b, offset);
      offset += b.length;
    }
    const wavBlob = encodeWav16(merged, sampleRate);
    const wavFile = new File([wavBlob], "micro-sample.wav", { type: "audio/wav" });
    setReferenceFile(wavFile);
  }

  $("btn-rec-toggle").addEventListener("click", () => {
    if (isRecording) stopRecording();
    else startRecording();
  });

  // ── Lưu giọng nhân bản & Đọc thử không cần lưu ────────────────────────────
  $("btn-clone-save").addEventListener("click", async () => {
    const name = $("clone-name").value.trim();
    const desc = $("clone-desc").value.trim();
    if (!state.refFile) {
      showAlert($("clone-alert"), "Vui lòng chọn tệp âm thanh hoặc ghi âm mẫu trước.");
      return;
    }
    if (!name) {
      showAlert($("clone-alert"), "Vui lòng đặt tên cho giọng mới.");
      $("clone-name").focus();
      return;
    }
    showAlert($("clone-alert"), "");
    $("btn-clone-save").disabled = true;

    try {
      const fd = new FormData();
      fd.append("name", name);
      fd.append("description", desc);
      fd.append("denoise", $("clone-denoise").checked ? "true" : "false");
      fd.append("file", state.refFile);

      const res = await fetch("/api/voices/clone", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      state.voices = data.voices || [];
      state.selectedVoice = data.id;
      renderVoiceDirectory();
      renderSavedVoices();
      renderTurns();
      $("clone-name").value = "";
      $("clone-desc").value = "";
      showAlert($("clone-alert"), `Đã nhân bản và lưu giọng “${data.name}” vào thư viện.`, "success");
    } catch (err) {
      showAlert($("clone-alert"), `Lưu giọng thất bại: ${err.message}`);
    } finally {
      $("btn-clone-save").disabled = state.engine.state !== "ready";
    }
  });

  $("btn-clone-preview").addEventListener("click", async () => {
    const text = $("clone-preview-text").value.trim();
    if (!state.refFile) {
      showAlert($("clone-alert"), "Vui lòng nạp đoạn âm thanh mẫu 3 đến 8 giây trước.");
      return;
    }
    if (!text) {
      showAlert($("clone-alert"), "Vui lòng nhập văn bản đọc thử.");
      return;
    }
    showAlert($("clone-alert"), "");
    $("clone-result-empty").hidden = true;
    $("clone-player-shell").hidden = true;
    $("clone-result-loading").hidden = false;
    $("btn-clone-preview").disabled = true;

    try {
      const params = getSamplingParams();
      const fd = new FormData();
      fd.append("text", text);
      fd.append("denoise", $("clone-denoise").checked ? "true" : "false");
      fd.append("temperature", String(params.temperature));
      fd.append("top_k", String(params.top_k));
      fd.append("top_p", String(params.top_p));
      fd.append("repetition_penalty", String(params.repetition_penalty));
      fd.append("math_mode", params.math_mode ? "true" : "false");
      fd.append("file", state.refFile);

      const res = await fetch("/api/tts/clone-preview", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      $("clone-result-loading").hidden = true;
      $("clone-player-shell").hidden = false;
      await clonePlayer.loadBlob(blob, "echoai-clone-preview.wav");
    } catch (err) {
      $("clone-result-loading").hidden = true;
      $("clone-result-empty").hidden = false;
      showAlert($("clone-alert"), `Đọc thử thất bại: ${err.message}`);
    } finally {
      $("btn-clone-preview").disabled = state.engine.state !== "ready";
    }
  });

  // ── Tab 3: Hội thoại đa giọng ─────────────────────────────────────────────
  function renderTurns() {
    const list = $("turn-list");
    list.innerHTML = "";
    state.turns.forEach((turn, idx) => {
      if (!turn.voice && state.voices.length > 0) {
        turn.voice = state.voices[idx % state.voices.length].id;
      }

      const row = document.createElement("div");
      row.className = "turn-row";

      const sel = document.createElement("select");
      sel.className = "select";
      sel.setAttribute("aria-label", `Giọng lượt thoại ${idx + 1}`);
      if (state.voices.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Đang nạp giọng…";
        sel.appendChild(opt);
      } else {
        state.voices.forEach((v) => {
          const opt = document.createElement("option");
          opt.value = v.id;
          opt.textContent = v.is_user ? `[Nhân bản] ${v.name}` : v.name;
          if (v.id === turn.voice) opt.selected = true;
          sel.appendChild(opt);
        });
      }
      sel.addEventListener("change", () => {
        state.turns[idx].voice = sel.value;
      });

      const ta = document.createElement("textarea");
      ta.className = "textarea textarea-sm";
      ta.placeholder = `Nội dung lượt thoại ${idx + 1}…`;
      ta.value = turn.text;
      ta.addEventListener("input", () => {
        state.turns[idx].text = ta.value;
      });

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "btn btn-ghost btn-sm";
      rmBtn.textContent = "Xóa";
      rmBtn.disabled = state.turns.length <= 1;
      rmBtn.addEventListener("click", () => {
        state.turns.splice(idx, 1);
        renderTurns();
      });

      row.append(sel, ta, rmBtn);
      list.appendChild(row);
    });
  }

  $("btn-add-turn").addEventListener("click", () => {
    const nextVoice = state.voices.length ? state.voices[state.turns.length % state.voices.length].id : "";
    state.turns.push({ voice: nextVoice, text: "" });
    renderTurns();
  });

  $("btn-conv-generate").addEventListener("click", async () => {
    const validTurns = state.turns.filter((t) => t.voice && t.text.trim());
    if (validTurns.length === 0) {
      showAlert($("conv-alert"), "Vui lòng nhập ít nhất một lượt thoại có giọng và nội dung.");
      return;
    }
    showAlert($("conv-alert"), "");
    $("conv-empty").hidden = true;
    $("conv-player-shell").hidden = true;
    $("conv-loading").hidden = false;
    $("btn-conv-generate").disabled = true;

    try {
      const res = await fetch("/api/conversation", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          turns: validTurns,
          silence_ms: parseInt($("conv-silence").value, 10) || 350,
          ...getSamplingParams(),
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      $("conv-loading").hidden = true;
      $("conv-player-shell").hidden = false;
      await convPlayer.loadBlob(blob, "echoai-conversation.wav");
    } catch (err) {
      $("conv-loading").hidden = true;
      $("conv-empty").hidden = false;
      showAlert($("conv-alert"), `Tổng hợp hội thoại thất bại: ${err.message}`);
    } finally {
      $("btn-conv-generate").disabled = state.engine.state !== "ready";
    }
  });

  // Khởi tạo ban đầu
  renderTurns();
  refreshStatusAndVoices();
})();
