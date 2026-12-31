mod assets;
mod audio;
mod engine;
mod g2p;
mod voices;

use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Multipart, Path, Query, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, Method, Request, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use base64::Engine as _;
use engine::{SamplingParams, VieNeuEngine};
use flate2::{write::GzEncoder, Compression};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::RwLock;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::{AllowOrigin, CorsLayer};
use tracing::{error, info};
use voices::{VoiceStore, VoiceSummary};

// Nhúng toàn bộ giao diện Kiến trúc, tài liệu API và Browser SDK ngay trong 1 binary Rust duy nhất
const INDEX_HTML: &str = include_str!("../../apps/web_ui/index.html");
const DOCS_HTML: &str = include_str!("../../apps/web_ui/docs.html");
const ECHOAI_SDK_JS: &str = include_str!("../../apps/web_ui/echoai-sdk.js");
const STUDIO_CSS: &str = include_str!("../../apps/web_ui/studio.css");
const TOKENS_CSS: &str = include_str!("../../apps/web_ui/tokens.css");
const BASE_CSS: &str = include_str!("../../apps/web_ui/base.css");
const APP_JS: &str = include_str!("../../apps/web_ui/app.js");

const FAVICON_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28" fill="none"><rect x="2" y="2" width="24" height="24" fill="#f5f7fa" stroke="#b3391e" stroke-width="2"/><line x1="2" y1="14" x2="26" y2="14" stroke="#b3391e" stroke-width="1"/><line x1="9" y1="8" x2="9" y2="20" stroke="#b3391e" stroke-width="2"/><line x1="14" y1="5" x2="14" y2="23" stroke="#b3391e" stroke-width="2"/><line x1="19" y1="10" x2="19" y2="18" stroke="#b3391e" stroke-width="2"/></svg>"##;

/// Tài nguyên tĩnh đã nén sẵn gzip trong RAM (0 ms CPU nén mỗi request + ETag + Cache-Control).
struct PrecompressedAsset {
    raw: Vec<u8>,
    gzip: Vec<u8>,
    content_type: &'static str,
    etag: String,
    cache_control: &'static str,
}

impl PrecompressedAsset {
    fn new(raw: Vec<u8>, content_type: &'static str, cache_control: &'static str) -> Self {
        let mut enc = GzEncoder::new(Vec::new(), Compression::best());
        let _ = enc.write_all(&raw);
        let gzip = enc.finish().unwrap_or_else(|_| raw.clone());
        // FNV-1a 64-bit hash cho ETag ổn định
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in &raw {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Self {
            raw,
            gzip,
            content_type,
            etag: format!("\"{h:016x}\""),
            cache_control,
        }
    }

    fn serve(&self, req_headers: &HeaderMap) -> Response {
        if let Some(inm) = req_headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok()) {
            if inm.trim() == self.etag {
                return (
                    StatusCode::NOT_MODIFIED,
                    [
                        (header::ETAG, self.etag.as_str()),
                        (header::CACHE_CONTROL, self.cache_control),
                    ],
                )
                    .into_response();
            }
        }
        let accepts_gzip = req_headers
            .get(header::ACCEPT_ENCODING)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.contains("gzip"))
            .unwrap_or(false);

        let mut hdrs = HeaderMap::new();
        hdrs.insert(header::CONTENT_TYPE, HeaderValue::from_static(self.content_type));
        hdrs.insert(header::CACHE_CONTROL, HeaderValue::from_static(self.cache_control));
        hdrs.insert(header::ETAG, HeaderValue::from_str(&self.etag).unwrap());
        hdrs.insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));

        if accepts_gzip {
            hdrs.insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
            (StatusCode::OK, hdrs, self.gzip.clone()).into_response()
        } else {
            (StatusCode::OK, hdrs, self.raw.clone()).into_response()
        }
    }
}

struct StaticBundle {
    index_html: PrecompressedAsset,
    docs_html: PrecompressedAsset,
    sdk_js: PrecompressedAsset,
    studio_css_bundle: PrecompressedAsset,
    tokens_css: PrecompressedAsset,
    base_css: PrecompressedAsset,
    app_js: PrecompressedAsset,
    favicon_svg: PrecompressedAsset,
}

impl StaticBundle {
    fn build() -> Self {
        // Gộp tokens.css + base.css + studio.css (bỏ 2 dòng @import) -> XÓA HOÀN TOÀN thác nước CSS!
        let stripped_studio = STUDIO_CSS
            .replace("@import url(\"./tokens.css\");", "")
            .replace("@import url(\"./base.css\");", "");
        let combined_css = format!("{TOKENS_CSS}\n{BASE_CSS}\n{stripped_studio}");
        Self {
            index_html: PrecompressedAsset::new(
                INDEX_HTML.as_bytes().to_vec(),
                "text/html; charset=utf-8",
                "public, max-age=60, must-revalidate",
            ),
            docs_html: PrecompressedAsset::new(
                DOCS_HTML.as_bytes().to_vec(),
                "text/html; charset=utf-8",
                "public, max-age=60, must-revalidate",
            ),
            sdk_js: PrecompressedAsset::new(
                ECHOAI_SDK_JS.as_bytes().to_vec(),
                "application/javascript; charset=utf-8",
                "public, max-age=3600",
            ),
            studio_css_bundle: PrecompressedAsset::new(
                combined_css.into_bytes(),
                "text/css; charset=utf-8",
                "public, max-age=86400",
            ),
            tokens_css: PrecompressedAsset::new(
                TOKENS_CSS.as_bytes().to_vec(),
                "text/css; charset=utf-8",
                "public, max-age=86400",
            ),
            base_css: PrecompressedAsset::new(
                BASE_CSS.as_bytes().to_vec(),
                "text/css; charset=utf-8",
                "public, max-age=86400",
            ),
            app_js: PrecompressedAsset::new(
                APP_JS.as_bytes().to_vec(),
                "application/javascript; charset=utf-8",
                "public, max-age=86400",
            ),
            favicon_svg: PrecompressedAsset::new(
                FAVICON_SVG.as_bytes().to_vec(),
                "image/svg+xml",
                "public, max-age=604800",
            ),
        }
    }
}

fn build_cors_layer() -> CorsLayer {
    let origins_raw = std::env::var("ECHOAI_CORS_ORIGINS").unwrap_or_else(|_| "*".to_string());
    let trimmed = origins_raw.trim();
    let allow_origin = if trimmed.is_empty() || trimmed == "*" {
        AllowOrigin::any()
    } else {
        let list: Vec<HeaderValue> = trimmed
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| HeaderValue::from_str(s).ok())
            .collect();
        if list.is_empty() {
            AllowOrigin::any()
        } else {
            AllowOrigin::list(list)
        }
    };

    CorsLayer::new()
        .allow_origin(allow_origin)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            header::ACCEPT,
            HeaderName::from_static("x-api-key"),
        ])
        .expose_headers([
            HeaderName::from_static("x-sample-rate"),
            HeaderName::from_static("x-audio-duration"),
            HeaderName::from_static("x-gen-time"),
            HeaderName::from_static("x-rtf"),
            HeaderName::from_static("x-profile"),
            header::CONTENT_DISPOSITION,
        ])
        .max_age(std::time::Duration::from_secs(86400))
}

#[derive(Clone, Serialize)]
struct EngineStatus {
    state: String,
    mode: String,
    precision: String,
    backend: String,
    sample_rate: usize,
    load_time_sec: Option<f32>,
    error: Option<String>,
    loading_message: String,
    voice_count: usize,
    user_voice_count: usize,
}

struct AppState {
    engine: Mutex<Option<VieNeuEngine>>,
    status: RwLock<EngineStatus>,
    voices: RwLock<VoiceStore>,
    bundle: StaticBundle,
    web_auth: Option<(String, String)>,
    api_key: Option<String>,
}

fn parse_web_auth() -> Option<(String, String)> {
    let raw = std::env::var("VIENEU_WEB_AUTH").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (u, p) = trimmed.split_once(':')?;
    Some((u.to_string(), p.to_string()))
}

async fn auth_middleware(
    State(st): State<Arc<AppState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    // Cho phép CORS preflight OPTIONS và các route health/docs/SDK công khai
    if req.method() == Method::OPTIONS {
        return next.run(req).await;
    }
    let path = req.uri().path();
    if path == "/health"
        || path == "/favicon.ico"
        || path == "/favicon.svg"
        || path == "/docs"
        || path == "/api/docs"
        || path == "/api/openapi.json"
        || path == "/embed/echoai-sdk.js"
    {
        return next.run(req).await;
    }
    let auth_hdr = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let x_api_key = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    if let Some(ref key) = st.api_key {
        let bearer_ok = auth_hdr
            .strip_prefix("Bearer ")
            .map(|tok| tok == key)
            .unwrap_or(false);
        if bearer_ok || (!x_api_key.is_empty() && x_api_key == key) {
            return next.run(req).await;
        }
    }

    if let Some((ref u, ref p)) = st.web_auth {
        if let Some(b64) = auth_hdr.strip_prefix("Basic ") {
            if let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(b64) {
                if let Ok(s) = String::from_utf8(raw) {
                    if let Some((iu, ip)) = s.split_once(':') {
                        if iu == u && ip == p {
                            return next.run(req).await;
                        }
                    }
                }
            }
        }
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Basic realm=\"EchoAI\"")],
            Json(serde_json::json!({"detail": "Yêu cầu đăng nhập"})),
        )
            .into_response();
    }

    if st.api_key.is_some() && (path.starts_with("/v1/") || path.starts_with("/api/v1/")) {
        return (
            StatusCode::UNAUTHORIZED,
            Json(serde_json::json!({"detail": "Invalid API key"})),
        )
            .into_response();
    }

    next.run(req).await
}

fn spawn_load_model(st: Arc<AppState>, precision: String) {
    tokio::spawn(async move {
        {
            let mut s = st.status.write().await;
            if s.state == "loading" {
                return;
            }
            s.state = "loading".into();
            s.precision = precision.clone();
            s.error = None;
            s.loading_message = format!(
                "Đang nạp động cơ EchoAI Rust ({}, 48 kHz)...",
                precision.to_uppercase()
            );
        }

        let t0 = Instant::now();
        let prec_clone = precision.clone();
        let res = tokio::task::spawn_blocking(move || VieNeuEngine::load(&prec_clone)).await;

        let voice_count = st.voices.read().await.voices.len();
        let user_voice_count = st.voices.read().await.user_count();

        match res {
            Ok(Ok(eng)) => {
                let sr = eng.sample_rate;
                let elapsed = (t0.elapsed().as_secs_f32() * 100.0).round() / 100.0;
                *st.engine.lock().unwrap() = Some(eng);
                let mut s = st.status.write().await;
                s.state = "ready".into();
                s.sample_rate = sr;
                s.load_time_sec = Some(elapsed);
                s.error = None;
                s.loading_message.clear();
                s.voice_count = voice_count;
                s.user_voice_count = user_voice_count;
            }
            Ok(Err(e)) => {
                error!("Lỗi nạp model Rust: {e:#}");
                let mut s = st.status.write().await;
                s.state = "error".into();
                s.error = Some(format!("{e:#}"));
                s.loading_message.clear();
            }
            Err(e) => {
                error!("Task nạp model bị hủy: {e}");
                let mut s = st.status.write().await;
                s.state = "error".into();
                s.error = Some(e.to_string());
                s.loading_message.clear();
            }
        }
    });
}

// ── Static Pre-Gzipped UI Routes ─────────────────────────────────────────────

async fn serve_index(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.index_html.serve(&headers)
}
async fn serve_docs(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.docs_html.serve(&headers)
}
async fn serve_sdk_js(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.sdk_js.serve(&headers)
}
async fn serve_studio_css(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.studio_css_bundle.serve(&headers)
}
async fn serve_tokens_css(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.tokens_css.serve(&headers)
}
async fn serve_base_css(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.base_css.serve(&headers)
}
async fn serve_app_js(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.app_js.serve(&headers)
}
async fn serve_favicon(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    st.bundle.favicon_svg.serve(&headers)
}

// ── API Routes ───────────────────────────────────────────────────────────────

async fn health(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let s = st.status.read().await.clone();
    let ok = if s.state != "error" { "ok" } else { "error" };
    Json(serde_json::json!({
        "status": ok,
        "runtime": "rust-native-avx2",
        "state": s.state,
        "mode": s.mode,
        "precision": s.precision,
        "backend": s.backend,
        "sample_rate": s.sample_rate,
        "load_time_sec": s.load_time_sec,
        "error": s.error,
        "voice_count": s.voice_count,
        "user_voice_count": s.user_voice_count,
    }))
}

async fn api_status(State(st): State<Arc<AppState>>) -> Json<EngineStatus> {
    Json(st.status.read().await.clone())
}

#[derive(Deserialize)]
struct LoadReq {
    #[serde(default = "default_prec")]
    precision: String,
}
fn default_prec() -> String {
    "fp32".into()
}

async fn api_load_model(
    State(st): State<Arc<AppState>>,
    Json(req): Json<LoadReq>,
) -> Json<EngineStatus> {
    let prec = if req.precision.eq_ignore_ascii_case("int8") {
        "int8".to_string()
    } else {
        "fp32".to_string()
    };
    spawn_load_model(st.clone(), prec);
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    Json(st.status.read().await.clone())
}

#[derive(Serialize)]
struct VoicesResp {
    status: EngineStatus,
    voices: Vec<VoiceSummary>,
}

async fn api_voices(State(st): State<Arc<AppState>>) -> Json<VoicesResp> {
    let status = st.status.read().await.clone();
    let voices = st.voices.read().await.list_summaries();
    Json(VoicesResp { status, voices })
}

async fn api_v1_voices(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let store = st.voices.read().await;
    let voices = store.list_summaries();
    let count = voices.len();
    let user_count = store.user_count();
    let default_voice = store.default_voice.clone();
    Json(serde_json::json!({
        "count": count,
        "user_count": user_count,
        "default_voice": default_voice,
        "voices": voices,
    }))
}

#[derive(Deserialize)]
struct TtsReq {
    text: String,
    voice: Option<String>,
    #[serde(default, alias = "response_format")]
    format: Option<String>,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_topk")]
    top_k: usize,
    #[serde(default = "default_topp")]
    top_p: f32,
    #[serde(default = "default_rep")]
    repetition_penalty: f32,
    #[serde(default = "default_maxchars")]
    max_chars: usize,
}
fn default_temp() -> f32 { 0.8 }
fn default_topk() -> usize { 25 }
fn default_topp() -> f32 { 0.95 }
fn default_rep() -> f32 { 1.2 }
fn default_maxchars() -> usize { 256 }

#[derive(Deserialize)]
struct TtsQuery {
    text: String,
    voice: Option<String>,
    format: Option<String>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repetition_penalty: Option<f32>,
    max_chars: Option<usize>,
}

fn err_resp(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(serde_json::json!({"detail": msg.to_string()}))).into_response()
}

fn wav_response(
    wav_bytes: Vec<u8>,
    sr: usize,
    dur: f32,
    gen: f32,
    profile_hdr: Option<String>,
) -> Response {
    let rtf = if dur > 0.0 { gen / dur } else { 0.0 };
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert("X-Sample-Rate", HeaderValue::from_str(&sr.to_string()).unwrap());
    headers.insert("X-Audio-Duration", HeaderValue::from_str(&format!("{dur:.2}")).unwrap());
    headers.insert("X-Gen-Time", HeaderValue::from_str(&format!("{gen:.2}")).unwrap());
    headers.insert("X-RTF", HeaderValue::from_str(&format!("{rtf:.2}")).unwrap());
    if let Some(p) = profile_hdr {
        if let Ok(v) = HeaderValue::from_str(&p) {
            headers.insert("X-Profile", v);
        }
    }
    (StatusCode::OK, headers, wav_bytes).into_response()
}

fn json_audio_response(
    voice_name: String,
    wav_bytes: Vec<u8>,
    sr: usize,
    dur: f32,
    gen: f32,
    profile_hdr: Option<String>,
) -> Response {
    let rtf = if dur > 0.0 { gen / dur } else { 0.0 };
    let b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
    let data_url = format!("data:audio/wav;base64,{b64}");
    let mut headers = HeaderMap::new();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert("X-Sample-Rate", HeaderValue::from_str(&sr.to_string()).unwrap());
    headers.insert("X-Audio-Duration", HeaderValue::from_str(&format!("{dur:.2}")).unwrap());
    headers.insert("X-Gen-Time", HeaderValue::from_str(&format!("{gen:.2}")).unwrap());
    headers.insert("X-RTF", HeaderValue::from_str(&format!("{rtf:.2}")).unwrap());
    (
        StatusCode::OK,
        headers,
        Json(serde_json::json!({
            "voice": voice_name,
            "mime_type": "audio/wav",
            "sample_rate": sr,
            "duration_sec": (dur * 100.0).round() / 100.0,
            "gen_time_sec": (gen * 100.0).round() / 100.0,
            "rtf": (rtf * 100.0).round() / 100.0,
            "profile": profile_hdr,
            "audio_base64": b64,
            "data_url": data_url,
        })),
    )
        .into_response()
}

fn pcm16_le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

async fn api_tts_get(State(st): State<Arc<AppState>>, Query(q): Query<TtsQuery>) -> Response {
    api_tts(
        State(st),
        Json(TtsReq {
            text: q.text,
            voice: q.voice,
            format: q.format,
            temperature: q.temperature.unwrap_or_else(default_temp),
            top_k: q.top_k.unwrap_or_else(default_topk),
            top_p: q.top_p.unwrap_or_else(default_topp),
            repetition_penalty: q.repetition_penalty.unwrap_or_else(default_rep),
            max_chars: q.max_chars.unwrap_or_else(default_maxchars),
        }),
    )
    .await
}

async fn api_tts(State(st): State<Arc<AppState>>, Json(req): Json<TtsReq>) -> Response {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Văn bản không được để trống.");
    }
    let want_json = req
        .format
        .as_deref()
        .map(|f| f.eq_ignore_ascii_case("json") || f.eq_ignore_ascii_case("base64"))
        .unwrap_or(false);
    let (voice_name, voice_entry) = {
        let store = st.voices.read().await;
        let resolved_name = req
            .voice
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&store.default_voice)
            .to_string();
        match store.get(req.voice.as_deref()) {
            Ok(v) => (resolved_name, v.clone()),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e),
        }
    };
    let params = SamplingParams {
        temperature: req.temperature.clamp(0.0, 2.0),
        top_k: req.top_k.clamp(1, 1024),
        top_p: req.top_p.clamp(0.05, 1.0),
        repetition_penalty: req.repetition_penalty.clamp(1.0, 2.0),
        max_chars: req.max_chars.clamp(64, 512),
    };

    let st_clone = st.clone();
    let res = tokio::task::spawn_blocking(
        move || -> anyhow::Result<(Vec<u8>, usize, f32, f32, String)> {
            let mut guard = st_clone.engine.lock().unwrap();
            let eng = guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Động cơ đang nạp model, vui lòng đợi thêm vài giây."))?;
            let (wav, elapsed, prof) = eng.synthesize_profiled(
                &text,
                &voice_entry.speaker_emb,
                voice_entry.codes.as_deref(),
                &params,
            )?;
            let sr = eng.sample_rate;
            let dur = wav.len() as f32 / sr as f32;
            let bytes = audio::encode_wav16(&wav, sr as u32)?;
            Ok((bytes, sr, dur, elapsed, prof.header_value()))
        },
    )
    .await;

    match res {
        Ok(Ok((bytes, sr, dur, elapsed, prof))) => {
            if want_json {
                json_audio_response(voice_name, bytes, sr, dur, elapsed, Some(prof))
            } else {
                wav_response(bytes, sr, dur, elapsed, Some(prof))
            }
        }
        Ok(Err(e)) => err_resp(StatusCode::BAD_REQUEST, e),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

/// Real-time streaming TTS: đẩy PCM16 48 kHz từng gói ngay khi khung âm thanh đầu tiên xong (~0.6-1s TTFA).
async fn api_tts_stream(State(st): State<Arc<AppState>>, Json(req): Json<TtsReq>) -> Response {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Văn bản không được để trống.");
    }
    let voice_entry = {
        let store = st.voices.read().await;
        match store.get(req.voice.as_deref()) {
            Ok(v) => v.clone(),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e),
        }
    };
    let params = SamplingParams {
        temperature: req.temperature.clamp(0.0, 2.0),
        top_k: req.top_k.clamp(1, 1024),
        top_p: req.top_p.clamp(0.05, 1.0),
        repetition_penalty: req.repetition_penalty.clamp(1.0, 2.0),
        max_chars: req.max_chars.clamp(64, 512),
    };

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(16);
    let st_clone = st.clone();

    tokio::task::spawn_blocking(move || {
        // Bỏ qua ngay nếu client đã ngắt kết nối khi đang chờ hàng đợi
        if tx.is_closed() {
            return;
        }
        let mut guard = st_clone.engine.lock().unwrap();
        if tx.is_closed() {
            return;
        }
        let Some(eng) = guard.as_mut() else {
            return;
        };
        let t_start = Instant::now();
        let tx_cancel = tx.clone();
        let res = eng.synthesize_stream(
            &text,
            &voice_entry.speaker_emb,
            voice_entry.codes.as_deref(),
            &params,
            |samples| {
                if tx.is_closed() {
                    return false;
                }
                let bytes = pcm16_le_bytes(samples);
                tx.blocking_send(Ok(bytes)).is_ok()
            },
            move || tx_cancel.is_closed(),
        );
        match res {
            Ok(prof) => info!(
                "Stream xong trong {:.2}s (cancelled={}) | {}",
                t_start.elapsed().as_secs_f32(),
                tx.is_closed(),
                prof.header_value()
            ),
            Err(e) => error!("Lỗi stream TTS: {e:#}"),
        }
    });

    let stream = ReceiverStream::new(rx);
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/pcm"));
    headers.insert("X-Sample-Rate", HeaderValue::from_static("48000"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert("X-Accel-Buffering", HeaderValue::from_static("no"));
    (StatusCode::OK, headers, Body::from_stream(stream)).into_response()
}

async fn api_clone_voice(State(st): State<Arc<AppState>>, mut mp: Multipart) -> Response {
    let mut name = String::new();
    let mut description = String::new();
    let mut denoise = true;
    let mut file_bytes: Vec<u8> = Vec::new();
    let mut filename = "clip.wav".to_string();

    while let Ok(Some(field)) = mp.next_field().await {
        let fname = field.name().unwrap_or("").to_string();
        match fname.as_str() {
            "name" => name = field.text().await.unwrap_or_default(),
            "description" => description = field.text().await.unwrap_or_default(),
            "denoise" => {
                let s = field.text().await.unwrap_or_default().to_lowercase();
                denoise = s != "false" && s != "0";
            }
            "file" => {
                if let Some(n) = field.file_name() {
                    filename = n.to_string();
                }
                match field.bytes().await {
                    Ok(b) => file_bytes = b.to_vec(),
                    Err(e) => return err_resp(StatusCode::BAD_REQUEST, format!("Lỗi đọc tệp: {e}")),
                }
            }
            _ => {}
        }
    }

    if file_bytes.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Tệp âm thanh mẫu trống.");
    }

    let st_clone = st.clone();
    let extract = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<f32>, Vec<Vec<i64>>)> {
        let (wav, sr) = audio::decode_audio_bytes(file_bytes, &filename)?;
        let mut guard = st_clone.engine.lock().unwrap();
        let eng = guard
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Động cơ chưa sẵn sàng."))?;
        eng.prepare_reference(&wav, sr as usize, denoise)
    })
    .await;

    let (spk_emb, ref_codes) = match extract {
        Ok(Ok(pair)) => pair,
        Ok(Err(e)) => return err_resp(StatusCode::BAD_REQUEST, e),
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    };

    let mut store = st.voices.write().await;
    match store.save_user_voice(&name, &description, spk_emb, Some(ref_codes)) {
        Ok(saved_name) => {
            let summaries = store.list_summaries();
            let vc = store.voices.len();
            let uc = store.user_count();
            drop(store);
            let mut s = st.status.write().await;
            s.voice_count = vc;
            s.user_voice_count = uc;
            Json(serde_json::json!({
                "id": saved_name,
                "name": saved_name,
                "voices": summaries,
            }))
            .into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_delete_voice(
    State(st): State<Arc<AppState>>,
    Path(voice_name): Path<String>,
) -> Response {
    let mut store = st.voices.write().await;
    match store.delete_user_voice(&voice_name) {
        Ok(()) => {
            let summaries = store.list_summaries();
            let vc = store.voices.len();
            let uc = store.user_count();
            drop(store);
            let mut s = st.status.write().await;
            s.voice_count = vc;
            s.user_voice_count = uc;
            Json(serde_json::json!({"deleted": voice_name, "voices": summaries})).into_response()
        }
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_clone_preview(State(st): State<Arc<AppState>>, mut mp: Multipart) -> Response {
    let mut text = String::new();
    let mut denoise = true;
    let mut params = SamplingParams::default();
    let mut file_bytes: Vec<u8> = Vec::new();
    let mut filename = "clip.wav".to_string();

    while let Ok(Some(field)) = mp.next_field().await {
        let fname = field.name().unwrap_or("").to_string();
        match fname.as_str() {
            "text" => text = field.text().await.unwrap_or_default(),
            "denoise" => {
                let s = field.text().await.unwrap_or_default().to_lowercase();
                denoise = s != "false" && s != "0";
            }
            "temperature" => {
                if let Ok(v) = field.text().await.unwrap_or_default().parse::<f32>() {
                    params.temperature = v.clamp(0.0, 2.0);
                }
            }
            "top_k" => {
                if let Ok(v) = field.text().await.unwrap_or_default().parse::<usize>() {
                    params.top_k = v.clamp(1, 1024);
                }
            }
            "top_p" => {
                if let Ok(v) = field.text().await.unwrap_or_default().parse::<f32>() {
                    params.top_p = v.clamp(0.05, 1.0);
                }
            }
            "repetition_penalty" => {
                if let Ok(v) = field.text().await.unwrap_or_default().parse::<f32>() {
                    params.repetition_penalty = v.clamp(1.0, 2.0);
                }
            }
            "file" => {
                if let Some(n) = field.file_name() {
                    filename = n.to_string();
                }
                match field.bytes().await {
                    Ok(b) => file_bytes = b.to_vec(),
                    Err(e) => return err_resp(StatusCode::BAD_REQUEST, format!("Lỗi đọc tệp: {e}")),
                }
            }
            _ => {}
        }
    }

    let text = text.trim().to_string();
    if text.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Vui lòng nhập văn bản đọc thử.");
    }
    if file_bytes.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Tệp âm thanh mẫu trống.");
    }

    let st_clone = st.clone();
    let res = tokio::task::spawn_blocking(
        move || -> anyhow::Result<(Vec<u8>, usize, f32, f32, String)> {
            let (wav_in, sr_in) = audio::decode_audio_bytes(file_bytes, &filename)?;
            let mut guard = st_clone.engine.lock().unwrap();
            let eng = guard
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("Động cơ chưa sẵn sàng."))?;
            let (spk_emb, ref_codes) = eng.prepare_reference(&wav_in, sr_in as usize, denoise)?;
            let (wav_out, elapsed, prof) =
                eng.synthesize_profiled(&text, &spk_emb, Some(&ref_codes), &params)?;
            let sr = eng.sample_rate;
            let dur = wav_out.len() as f32 / sr as f32;
            let bytes = audio::encode_wav16(&wav_out, sr as u32)?;
            Ok((bytes, sr, dur, elapsed, prof.header_value()))
        },
    )
    .await;

    match res {
        Ok(Ok((bytes, sr, dur, elapsed, prof))) => wav_response(bytes, sr, dur, elapsed, Some(prof)),
        Ok(Err(e)) => err_resp(StatusCode::BAD_REQUEST, e),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct ConvTurn {
    voice: String,
    text: String,
}

#[derive(Deserialize)]
struct ConvReq {
    turns: Vec<ConvTurn>,
    #[serde(default = "default_silence")]
    silence_ms: usize,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_topk")]
    top_k: usize,
    #[serde(default = "default_topp")]
    top_p: f32,
    #[serde(default = "default_rep")]
    repetition_penalty: f32,
}
fn default_silence() -> usize { 350 }

async fn api_conversation(State(st): State<Arc<AppState>>, Json(req): Json<ConvReq>) -> Response {
    if req.turns.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Cần ít nhất 1 lượt thoại.");
    }
    let resolved: Vec<(voices::VoiceEntry, String)> = {
        let store = st.voices.read().await;
        let mut out = Vec::with_capacity(req.turns.len());
        for t in &req.turns {
            match store.get(Some(&t.voice)) {
                Ok(v) => out.push((v.clone(), t.text.trim().to_string())),
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e),
            }
        }
        out
    };
    let params = SamplingParams {
        temperature: req.temperature.clamp(0.0, 2.0),
        top_k: req.top_k.clamp(1, 1024),
        top_p: req.top_p.clamp(0.05, 1.0),
        repetition_penalty: req.repetition_penalty.clamp(1.0, 2.0),
        max_chars: 256,
    };
    let silence_ms = req.silence_ms.min(2500);

    let st_clone = st.clone();
    let res = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<u8>, usize, f32, f32)> {
        let mut guard = st_clone.engine.lock().unwrap();
        let eng = guard
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Động cơ chưa sẵn sàng."))?;
        let sr = eng.sample_rate;
        let sil_len = (sr * silence_ms) / 1000;
        let mut merged = Vec::new();
        let mut total_gen = 0.0f32;
        for (idx, (v, txt)) in resolved.iter().enumerate() {
            if txt.is_empty() {
                continue;
            }
            let (wav, elapsed, _) =
                eng.synthesize_profiled(txt, &v.speaker_emb, v.codes.as_deref(), &params)?;
            total_gen += elapsed;
            merged.extend_from_slice(&wav);
            if idx + 1 < resolved.len() && sil_len > 0 {
                merged.resize(merged.len() + sil_len, 0.0);
            }
        }
        let dur = merged.len() as f32 / sr as f32;
        let bytes = audio::encode_wav16(&merged, sr as u32)?;
        Ok((bytes, sr, dur, total_gen))
    })
    .await;

    match res {
        Ok(Ok((bytes, sr, dur, elapsed))) => wav_response(bytes, sr, dur, elapsed, None),
        Ok(Err(e)) => err_resp(StatusCode::BAD_REQUEST, e),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

// ── Điểm cuối tương thích OpenAI (/v1/*) ─────────────────────────────────────

async fn openai_models(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let s = st.status.read().await;
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": "echoai-v3-turbo",
            "object": "model",
            "created": 0,
            "owned_by": "echoai-rust",
            "sample_rate": s.sample_rate,
            "backend": "onnx-rust-avx2",
        }]
    }))
}

async fn openai_voices(State(st): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let list = st.voices.read().await.list_summaries();
    Json(serde_json::json!({"object": "list", "data": list}))
}

#[derive(Deserialize)]
struct OpenAISpeechReq {
    input: String,
    voice: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default = "default_temp")]
    temperature: f32,
    #[serde(default = "default_topk")]
    top_k: usize,
    #[serde(default = "default_topp")]
    top_p: f32,
    #[serde(default = "default_rep")]
    repetition_penalty: f32,
}

async fn openai_speech(
    State(st): State<Arc<AppState>>,
    Json(req): Json<OpenAISpeechReq>,
) -> Response {
    let tts_req = TtsReq {
        text: req.input,
        voice: req.voice,
        format: req.response_format.clone(),
        temperature: req.temperature,
        top_k: req.top_k,
        top_p: req.top_p,
        repetition_penalty: req.repetition_penalty,
        max_chars: 256,
    };
    if req
        .response_format
        .as_deref()
        .map(|f| f.eq_ignore_ascii_case("pcm") || f.eq_ignore_ascii_case("stream"))
        .unwrap_or(false)
    {
        return api_tts_stream(State(st), Json(tts_req)).await;
    }
    api_tts(State(st), Json(tts_req)).await
}

async fn api_openapi_json() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "openapi": "3.1.0",
        "info": {
            "title": "EchoAI Voice Synthesis & Cloning API",
            "version": "1.3.0",
            "description": "API tổng hợp giọng nói 48 kHz, phát tức thì PCM16 Streaming và nhân bản giọng nói tiếng Việt thuần Rust (CORS sẵn sàng cho mọi web ứng dụng)."
        },
        "paths": {
            "/health": { "get": { "summary": "Kiểm tra trạng thái động cơ" } },
            "/api/v1/voices": { "get": { "summary": "Lấy danh sách 25 giọng có sẵn và giọng đã nhân bản" } },
            "/api/v1/tts": {
                "get": { "summary": "Tổng hợp WAV qua query string (?text=...&voice=...) dùng trực tiếp cho <audio src>" },
                "post": { "summary": "Tổng hợp WAV nhị phân hoặc JSON Base64 (format: 'wav' | 'json')" }
            },
            "/api/v1/tts/stream": { "post": { "summary": "Phát âm thanh tức thì PCM16 48 kHz (TTFA < 1s)" } },
            "/api/v1/tts/clone-preview": { "post": { "summary": "Nhân bản đọc thử không lưu (multipart: file, text, denoise)" } },
            "/api/v1/voices/clone": { "post": { "summary": "Nhân bản & lưu hồ sơ giọng theo tên người (multipart: file, name, description, denoise)" } },
            "/api/v1/voices/{voice_name}": { "delete": { "summary": "Xóa hồ sơ giọng đã nhân bản" } },
            "/api/v1/conversation": { "post": { "summary": "Ghép hội thoại nhiều giọng thành 1 tệp WAV 48 kHz" } },
            "/v1/models": { "get": { "summary": "OpenAI-compatible models list" } },
            "/v1/voices": { "get": { "summary": "OpenAI-compatible voices list" } },
            "/v1/audio/speech": { "post": { "summary": "OpenAI-compatible speech endpoint (response_format: wav | pcm | json)" } },
            "/embed/echoai-sdk.js": { "get": { "summary": "Browser JS SDK nhúng 3 dòng cho website khác" } }
        }
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let host = std::env::var("HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(7860);
    let precision = std::env::var("VIENEU_PRECISION").unwrap_or_else(|_| "fp32".to_string());

    let store = VoiceStore::load()?;
    let vc = store.voices.len();
    let uc = store.user_count();
    let bundle = StaticBundle::build();

    let state = Arc::new(AppState {
        engine: Mutex::new(None),
        status: RwLock::new(EngineStatus {
            state: "idle".into(),
            mode: "v3turbo".into(),
            precision: precision.clone(),
            backend: "onnx-rust".into(),
            sample_rate: 48_000,
            load_time_sec: None,
            error: None,
            loading_message: String::new(),
            voice_count: vc,
            user_voice_count: uc,
        }),
        voices: RwLock::new(store),
        bundle,
        web_auth: parse_web_auth(),
        api_key: std::env::var("ECHOAI_API_KEY")
            .or_else(|_| std::env::var("VIENEU_API_KEY"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
    });

    if std::env::var("VIENEU_AUTOLOAD").unwrap_or_else(|_| "1".into()) != "0" {
        spawn_load_model(state.clone(), precision);
    }

    let app = Router::new()
        .route("/", get(serve_index))
        .route("/docs", get(serve_docs))
        .route("/api/docs", get(serve_docs))
        .route("/api/openapi.json", get(api_openapi_json))
        .route("/embed/echoai-sdk.js", get(serve_sdk_js))
        .route("/studio.css", get(serve_studio_css))
        .route("/tokens.css", get(serve_tokens_css))
        .route("/base.css", get(serve_base_css))
        .route("/app.js", get(serve_app_js))
        .route("/favicon.ico", get(serve_favicon))
        .route("/favicon.svg", get(serve_favicon))
        .route("/static/studio.css", get(serve_studio_css))
        .route("/static/tokens.css", get(serve_tokens_css))
        .route("/static/base.css", get(serve_base_css))
        .route("/static/app.js", get(serve_app_js))
        .route("/health", get(health))
        .route("/api/status", get(api_status))
        .route("/api/model/load", post(api_load_model))
        .route("/api/voices", get(api_voices))
        .route("/api/voices/clone", post(api_clone_voice))
        .route("/api/voices/{voice_name}", delete(api_delete_voice))
        .route("/api/tts", get(api_tts_get).post(api_tts))
        .route("/api/tts/stream", post(api_tts_stream))
        .route("/api/tts/clone-preview", post(api_clone_preview))
        .route("/api/conversation", post(api_conversation))
        // Clean versioned external API (/api/v1/*) cho web & hệ thống bên ngoài
        .route("/api/v1/voices", get(api_v1_voices))
        .route("/api/v1/voices/clone", post(api_clone_voice))
        .route("/api/v1/voices/{voice_name}", delete(api_delete_voice))
        .route("/api/v1/tts", get(api_tts_get).post(api_tts))
        .route("/api/v1/tts/stream", post(api_tts_stream))
        .route("/api/v1/tts/clone-preview", post(api_clone_preview))
        .route("/api/v1/conversation", post(api_conversation))
        // OpenAI-compatible API (/v1/*)
        .route("/v1/models", get(openai_models))
        .route("/v1/voices", get(openai_voices))
        .route("/v1/audio/speech", post(openai_speech))
        .layer(DefaultBodyLimit::max(30 * 1024 * 1024))
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware))
        .layer(build_cors_layer())
        .with_state(state);

    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    info!("Khởi chạy EchoAI v1.4 (Rust AVX2 + CORS Public API + SDK + Streaming) tại http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
