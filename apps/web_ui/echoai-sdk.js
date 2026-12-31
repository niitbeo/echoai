/**
 * EchoAI Browser SDK v1.3 (Zero-dependency, CORS-ready)
 * Usage:
 *   <script src="https://echoai.ktd.edu.vn/embed/echoai-sdk.js"></script>
 *   <script>
 *     const tts = EchoAI.create({ baseUrl: "https://echoai.ktd.edu.vn" });
 *     tts.stream("Xin chào từ hệ thống bài giảng!", { voice: "Ngọc Huyền" });
 *   </script>
 */
(function (root) {
  "use strict";

  function detectBaseUrl() {
    try {
      if (document.currentScript && document.currentScript.src) {
        return new URL(document.currentScript.src).origin;
      }
    } catch (_) {}
    return typeof location !== "undefined" && location.origin ? location.origin : "";
  }

  const DEFAULT_BASE = detectBaseUrl();

  function buildHeaders(apiKey, extra) {
    const h = Object.assign({}, extra || {});
    if (apiKey) {
      h["Authorization"] = "Bearer " + apiKey;
      h["X-API-Key"] = apiKey;
    }
    return h;
  }

  function create(options) {
    const cfg = options || {};
    const baseUrl = String(cfg.baseUrl || DEFAULT_BASE).replace(/\/+$/, "");
    const apiKey = cfg.apiKey || "";
    const defaultVoice = cfg.voice || undefined;

    function ttsUrl(text, opts) {
      const o = opts || {};
      const params = new URLSearchParams();
      params.set("text", String(text || ""));
      if (o.voice || defaultVoice) params.set("voice", o.voice || defaultVoice);
      if (o.temperature != null) params.set("temperature", String(o.temperature));
      if (o.top_k != null) params.set("top_k", String(o.top_k));
      if (o.top_p != null) params.set("top_p", String(o.top_p));
      if (o.repetition_penalty != null) params.set("repetition_penalty", String(o.repetition_penalty));
      return baseUrl + "/api/v1/tts?" + params.toString();
    }

    async function listVoices() {
      const res = await fetch(baseUrl + "/api/v1/voices", {
        headers: buildHeaders(apiKey),
      });
      if (!res.ok) throw new Error("EchoAI listVoices failed: HTTP " + res.status);
      return res.json();
    }

    async function synthesize(text, opts) {
      const o = opts || {};
      const body = {
        text: String(text || ""),
        voice: o.voice || defaultVoice || null,
        format: o.format || "wav",
      };
      if (o.temperature != null) body.temperature = o.temperature;
      if (o.top_k != null) body.top_k = o.top_k;
      if (o.top_p != null) body.top_p = o.top_p;
      if (o.repetition_penalty != null) body.repetition_penalty = o.repetition_penalty;

      const res = await fetch(baseUrl + "/api/v1/tts", {
        method: "POST",
        headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
        body: JSON.stringify(body),
        signal: o.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "HTTP " + res.status }));
        throw new Error(err.detail || "EchoAI synthesize failed");
      }
      if (body.format === "json" || body.format === "base64") {
        return res.json();
      }
      const blob = await res.blob();
      return {
        blob: blob,
        url: URL.createObjectURL(blob),
        durationSec: parseFloat(res.headers.get("X-Audio-Duration") || "0"),
        genTimeSec: parseFloat(res.headers.get("X-Gen-Time") || "0"),
        rtf: parseFloat(res.headers.get("X-RTF") || "0"),
        sampleRate: parseInt(res.headers.get("X-Sample-Rate") || "48000", 10),
      };
    }

    async function speak(text, opts) {
      const result = await synthesize(text, Object.assign({}, opts, { format: "wav" }));
      const audio = new Audio(result.url);
      audio.addEventListener("ended", () => URL.revokeObjectURL(result.url), { once: true });
      await audio.play();
      return Object.assign({ audio: audio }, result);
    }

    async function stream(text, opts) {
      const o = opts || {};
      const body = {
        text: String(text || ""),
        voice: o.voice || defaultVoice || null,
      };
      if (o.temperature != null) body.temperature = o.temperature;
      if (o.top_k != null) body.top_k = o.top_k;
      if (o.top_p != null) body.top_p = o.top_p;
      if (o.repetition_penalty != null) body.repetition_penalty = o.repetition_penalty;

      const t0 = performance.now();
      const res = await fetch(baseUrl + "/api/v1/tts/stream", {
        method: "POST",
        headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
        body: JSON.stringify(body),
        signal: o.signal,
      });
      if (!res.ok || !res.body) {
        const err = await res.json().catch(() => ({ detail: "HTTP " + res.status }));
        throw new Error(err.detail || "EchoAI stream failed");
      }

      const sr = parseInt(res.headers.get("X-Sample-Rate") || "48000", 10);
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx({ sampleRate: sr });
      if (ctx.state === "suspended") await ctx.resume();

      const reader = res.body.getReader();
      const prebufferSamples = Math.round(sr * (o.prebufferSec != null ? o.prebufferSec : 0.75));
      const minSchedSamples = Math.round(sr * 0.12);
      const fadeSamples = Math.round(sr * 0.006);
      let leftover = new Uint8Array(0);
      let pending = [];
      let pendingLen = 0;
      let started = false;
      let nextTime = 0;
      let ttfaMs = null;
      let totalSamples = 0;

      function applyFadeIn(arr, n) {
        const len = Math.min(n, arr.length);
        for (let i = 0; i < len; i++) {
          arr[i] *= 0.5 - 0.5 * Math.cos((Math.PI * i) / len);
        }
      }

      function flush(isFinal) {
        if (pendingLen === 0) return;
        const merged = new Float32Array(pendingLen);
        let pos = 0;
        for (let i = 0; i < pending.length; i++) {
          merged.set(pending[i], pos);
          pos += pending[i].length;
        }
        pending = [];
        pendingLen = 0;

        const now = ctx.currentTime;
        if (!started) {
          started = true;
          nextTime = now + 0.06;
          applyFadeIn(merged, fadeSamples);
          ttfaMs = Math.round(performance.now() - t0);
          if (typeof o.onFirstAudio === "function") o.onFirstAudio(ttfaMs);
        } else if (nextTime < now - 0.005) {
          nextTime = now + 0.15;
          applyFadeIn(merged, fadeSamples);
        } else if (nextTime < now) {
          nextTime = now + 0.01;
        }

        if (isFinal && merged.length > fadeSamples) {
          const start = merged.length - fadeSamples;
          for (let i = 0; i < fadeSamples; i++) {
            merged[start + i] *= 0.5 + 0.5 * Math.cos((Math.PI * i) / fadeSamples);
          }
        }

        const buf = ctx.createBuffer(1, merged.length, sr);
        buf.copyToChannel(merged, 0);
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(ctx.destination);
        src.start(nextTime);
        nextTime += buf.duration;
      }

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.length === 0) continue;

        const mergedBytes = new Uint8Array(leftover.length + value.length);
        mergedBytes.set(leftover, 0);
        mergedBytes.set(value, leftover.length);
        const evenLen = mergedBytes.length - (mergedBytes.length % 2);
        leftover = mergedBytes.slice(evenLen);
        if (evenLen === 0) continue;

        const count = evenLen / 2;
        totalSamples += count;
        const view = new DataView(mergedBytes.buffer, mergedBytes.byteOffset, evenLen);
        const floats = new Float32Array(count);
        for (let i = 0; i < count; i++) {
          floats[i] = view.getInt16(i * 2, true) / 32768;
        }
        pending.push(floats);
        pendingLen += count;

        if (!started) {
          if (pendingLen >= prebufferSamples) flush(false);
        } else if (pendingLen >= minSchedSamples) {
          flush(false);
        }
      }
      flush(true);

      return {
        ttfaMs: ttfaMs,
        durationSec: totalSamples / sr,
        sampleRate: sr,
        context: ctx,
      };
    }

    async function cloneVoice(file, name, description, denoise) {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", String(name || ""));
      if (description) fd.append("description", String(description));
      fd.append("denoise", denoise === false ? "false" : "true");

      const res = await fetch(baseUrl + "/api/v1/voices/clone", {
        method: "POST",
        headers: buildHeaders(apiKey),
        body: fd,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "EchoAI cloneVoice failed");
      return data;
    }

    async function deleteVoice(name) {
      const res = await fetch(baseUrl + "/api/v1/voices/" + encodeURIComponent(name), {
        method: "DELETE",
        headers: buildHeaders(apiKey),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || "EchoAI deleteVoice failed");
      return data;
    }

    async function conversation(turns, silenceMs) {
      const res = await fetch(baseUrl + "/api/v1/conversation", {
        method: "POST",
        headers: buildHeaders(apiKey, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          turns: turns,
          silence_ms: silenceMs != null ? silenceMs : 350,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "HTTP " + res.status }));
        throw new Error(err.detail || "EchoAI conversation failed");
      }
      const blob = await res.blob();
      return {
        blob: blob,
        url: URL.createObjectURL(blob),
        durationSec: parseFloat(res.headers.get("X-Audio-Duration") || "0"),
        genTimeSec: parseFloat(res.headers.get("X-Gen-Time") || "0"),
        rtf: parseFloat(res.headers.get("X-RTF") || "0"),
      };
    }

    return {
      baseUrl: baseUrl,
      ttsUrl: ttsUrl,
      listVoices: listVoices,
      synthesize: synthesize,
      speak: speak,
      stream: stream,
      cloneVoice: cloneVoice,
      deleteVoice: deleteVoice,
      conversation: conversation,
    };
  }

  const defaultClient = create({ baseUrl: DEFAULT_BASE });
  root.EchoAI = Object.assign({ create: create }, defaultClient);
})(typeof window !== "undefined" ? window : globalThis);
