use crate::assets::{
    ensure_hf_files, ensure_hf_single, ensure_sea_g2p_bin, load_heads_npz, HeadsWeights,
    CODEC_FILES, CODEC_REPO, GRAPH_FILES, V3_REPO,
};
use crate::audio::{
    denoiser_istft, denoiser_stft, extract_speaker_fbank, join_audio_chunks, pad_to_codec_frame,
    resample_mono, CODEC_SAMPLES_PER_FRAME, CODEC_SAMPLE_RATE, DENOISER_SR, SPEAKER_N_MELS,
};
use crate::g2p::VietnameseG2p;
use anyhow::{anyhow, bail, Context, Result};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};
use rand::Rng;
use serde::Deserialize;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;
use tracing::{info, warn};

const MAX_REF_SECONDS: f32 = 8.0;
const DECODE_WINDOW: usize = 25;
const DEFAULT_REP_WINDOW: usize = 64;
// 6 frames = 480ms đầu tiên (nhanh + đủ ngữ cảnh codec), sau đó tăng lên 12–16 frames để RTF < 0.85
const STREAM_LEADIN_FRAMES: usize = 6;

// Tên tensor tĩnh — loại bỏ hoàn toàn cấp phát heap `format!()` trong vòng lặp decode
const PAST_K_NAMES: [&str; 12] = [
    "past_k_0", "past_k_1", "past_k_2", "past_k_3", "past_k_4", "past_k_5",
    "past_k_6", "past_k_7", "past_k_8", "past_k_9", "past_k_10", "past_k_11",
];
const PAST_V_NAMES: [&str; 12] = [
    "past_v_0", "past_v_1", "past_v_2", "past_v_3", "past_v_4", "past_v_5",
    "past_v_6", "past_v_7", "past_v_8", "past_v_9", "past_v_10", "past_v_11",
];
const PRESENT_K_NAMES: [&str; 12] = [
    "present_k_0", "present_k_1", "present_k_2", "present_k_3", "present_k_4", "present_k_5",
    "present_k_6", "present_k_7", "present_k_8", "present_k_9", "present_k_10", "present_k_11",
];
const PRESENT_V_NAMES: [&str; 12] = [
    "present_v_0", "present_v_1", "present_v_2", "present_v_3", "present_v_4", "present_v_5",
    "present_v_6", "present_v_7", "present_v_8", "present_v_9", "present_v_10", "present_v_11",
];

#[derive(Debug, Deserialize)]
struct ModelConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    local_num_hidden_layers: usize,
    local_num_attention_heads: usize,
    n_vq: usize,
    audio_pad_token_id: i64,
    audio_ref_slot_token_id: i64,
    text_prompt_start_token_id: i64,
    text_prompt_end_token_id: i64,
    speech_generation_start_token_id: i64,
    speech_generation_end_token_id: i64,
    default_style_token_id: i64,
    audio_sample_rate: usize,
}

#[derive(Debug, Deserialize)]
struct CodecMeta {
    streaming_decode: StreamingDecodeSpec,
}

#[derive(Debug, Deserialize, Clone)]
struct StreamingDecodeSpec {
    transformer_offsets: Vec<OffsetSpec>,
    attention_caches: Vec<AttnCacheSpec>,
}

#[derive(Debug, Deserialize, Clone)]
struct OffsetSpec {
    input_name: String,
    output_name: String,
    shape: Vec<usize>,
}

#[derive(Debug, Deserialize, Clone)]
struct AttnCacheSpec {
    offset_input_name: String,
    offset_output_name: String,
    offset_shape: Vec<usize>,
    cached_keys_input_name: String,
    cached_keys_output_name: String,
    cached_values_input_name: String,
    cached_values_output_name: String,
    cache_shape: Vec<usize>,
    cached_positions_input_name: String,
    cached_positions_output_name: String,
    positions_shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub max_chars: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 25,
            top_p: 0.95,
            repetition_penalty: 1.2,
            max_chars: 256,
        }
    }
}

/// Thống kê chi tiết từng công đoạn suy luận (ms) để kiểm toán tốc độ thực tế.
#[derive(Debug, Default, Clone)]
pub struct SynthesisProfile {
    pub g2p_ms: f32,
    pub prefill_ms: f32,
    pub dec_ms: f32,
    pub ac_onnx_ms: f32,
    pub head_ms: f32,
    pub codec_ms: f32,
    pub frames: usize,
    pub chunks: usize,
}

impl SynthesisProfile {
    pub fn header_value(&self) -> String {
        format!(
            "g2p={:.0}ms pre={:.0}ms dec={:.0}ms ac={:.0}ms head={:.0}ms codec={:.0}ms frames={} chunks={}",
            self.g2p_ms,
            self.prefill_ms,
            self.dec_ms,
            self.ac_onnx_ms,
            self.head_ms,
            self.codec_ms,
            self.frames,
            self.chunks
        )
    }
}

struct RepetitionHistory {
    windows: Vec<VecDeque<usize>>,
    cap: usize,
}

impl RepetitionHistory {
    fn new(n_vq: usize, cap: usize) -> Self {
        Self {
            windows: (0..n_vq).map(|_| VecDeque::with_capacity(cap + 1)).collect(),
            cap,
        }
    }
    #[inline]
    fn add(&mut self, ch: usize, code: usize) {
        let w = &mut self.windows[ch];
        if w.len() >= self.cap {
            w.pop_front();
        }
        w.push_back(code);
    }
    #[inline]
    fn slice(&self, ch: usize) -> &VecDeque<usize> {
        &self.windows[ch]
    }
}

struct CodecDecoder {
    sess: Session,
    spec: StreamingDecodeSpec,
    n_vq: usize,
}

impl CodecDecoder {
    fn new_state(&self) -> Result<HashMap<String, DynValue>> {
        let mut state: HashMap<String, DynValue> = HashMap::new();
        for t in &self.spec.transformer_offsets {
            let n: usize = t.shape.iter().product();
            state.insert(
                t.input_name.clone(),
                Tensor::from_array((t.shape.clone(), vec![0i32; n]))?.into_dyn(),
            );
        }
        for a in &self.spec.attention_caches {
            let n_off: usize = a.offset_shape.iter().product();
            let n_c: usize = a.cache_shape.iter().product();
            let n_p: usize = a.positions_shape.iter().product();
            state.insert(
                a.offset_input_name.clone(),
                Tensor::from_array((a.offset_shape.clone(), vec![0i32; n_off]))?.into_dyn(),
            );
            state.insert(
                a.cached_keys_input_name.clone(),
                Tensor::from_array((a.cache_shape.clone(), vec![0.0f32; n_c]))?.into_dyn(),
            );
            state.insert(
                a.cached_values_input_name.clone(),
                Tensor::from_array((a.cache_shape.clone(), vec![0.0f32; n_c]))?.into_dyn(),
            );
            state.insert(
                a.cached_positions_input_name.clone(),
                Tensor::from_array((a.positions_shape.clone(), vec![-1i32; n_p]))?.into_dyn(),
            );
        }
        Ok(state)
    }

    fn decode_step_chunk(
        &mut self,
        chunk: &[Vec<i64>],
        state: &mut HashMap<String, DynValue>,
    ) -> Result<(Vec<f32>, f32)> {
        let t_c = Instant::now();
        let n_vq = self.n_vq;
        let k = chunk.len();
        let mut flat = Vec::with_capacity(k * n_vq);
        for fr in chunk {
            for &c in fr {
                flat.push(c as i32);
            }
        }
        let mut feed: Vec<(String, SessionInputValue)> = Vec::with_capacity(2 + state.len());
        feed.push((
            "audio_codes".into(),
            Tensor::from_array(([1usize, k, n_vq], flat))?.into(),
        ));
        feed.push((
            "audio_code_lengths".into(),
            Tensor::from_array(([1usize], vec![k as i32]))?.into(),
        ));
        for (name, val) in state.drain() {
            feed.push((name, val.into()));
        }

        let mut outs = self.sess.run(feed)?;
        let mut audio_out = Vec::with_capacity(k * CODEC_SAMPLES_PER_FRAME);
        {
            let (a_shape, a_data) = outs["audio"].try_extract_tensor::<f32>()?;
            let (_, len_data) = outs["audio_lengths"].try_extract_tensor::<i32>()?;
            let valid_len = (len_data[0] as usize).min(a_shape[2] as usize);
            let channels = a_shape[1] as usize;
            let stride = a_shape[2] as usize;
            if channels == 1 {
                audio_out.extend_from_slice(&a_data[..valid_len]);
            } else {
                for s in 0..valid_len {
                    let mut acc = 0.0f32;
                    for c in 0..channels {
                        acc += a_data[c * stride + s];
                    }
                    audio_out.push(acc / channels as f32);
                }
            }
        }

        for t in &self.spec.transformer_offsets {
            let v = outs
                .remove(&t.output_name)
                .with_context(|| format!("Thiếu output {}", t.output_name))?;
            state.insert(t.input_name.clone(), v);
        }
        for a in &self.spec.attention_caches {
            state.insert(
                a.offset_input_name.clone(),
                outs.remove(&a.offset_output_name).context("Thiếu offset_out")?,
            );
            state.insert(
                a.cached_keys_input_name.clone(),
                outs.remove(&a.cached_keys_output_name).context("Thiếu keys_out")?,
            );
            state.insert(
                a.cached_values_input_name.clone(),
                outs.remove(&a.cached_values_output_name).context("Thiếu values_out")?,
            );
            state.insert(
                a.cached_positions_input_name.clone(),
                outs.remove(&a.cached_positions_output_name)
                    .context("Thiếu positions_out")?,
            );
        }
        Ok((audio_out, t_c.elapsed().as_secs_f32() * 1000.0))
    }
}

pub struct VieNeuEngine {
    pub sample_rate: usize,
    env: Environment,
    threads_clone: usize,
    spin: bool,
    codec_dir: PathBuf,
    cfg: ModelConfig,
    heads: HeadsWeights,
    tokenizer: Tokenizer,
    g2p: VietnameseG2p,
    sess_pre: Session,
    sess_dec: Session,
    sess_ac: Session,
    codec: Option<CodecDecoder>,
    // Nạp lười (lazy-load) cho 3 session chỉ dùng khi clone giọng -> tiết kiệm ~350-450 MB RAM lúc rảnh
    sess_codec_enc: Option<Session>,
    sess_speaker: Option<Session>,
    sess_denoiser: Option<Session>,
    denoiser_attempted: bool,
    local_head_dim: usize,
    // Bộ đệm tái sử dụng tránh cấp phát heap trong vòng lặp nóng
    logits_buf: Vec<f32>,
    pairs_buf: Vec<(usize, f32)>,
    probs_buf: Vec<f32>,
    tok0_buf: Vec<f32>,
    slot_embed_buf: Vec<f32>,
}

fn find_ort_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        let pb = PathBuf::from(p.trim());
        if pb.is_file() {
            return Some(pb);
        }
    }
    let names: &[&str] = if cfg!(target_os = "macos") {
        &["libonnxruntime.dylib", "libonnxruntime.1.24.4.dylib"]
    } else if cfg!(target_os = "windows") {
        &["onnxruntime.dll"]
    } else {
        &["libonnxruntime.so", "libonnxruntime.so.1"]
    };

    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            dirs.push(p.to_path_buf());
        }
    }
    dirs.push(crate::assets::vieneu_home().join("lib"));
    dirs.push(PathBuf::from("/usr/local/lib"));
    dirs.push(PathBuf::from("/usr/lib"));

    for d in dirs {
        for n in names {
            let cand = d.join(n);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn init_ort_env() -> Result<Environment> {
    if let Some(lib_path) = find_ort_dylib() {
        info!("Nạp ONNX Runtime động từ {}", lib_path.display());
        let env = ort::init_from(&lib_path)
            .map_err(|e| anyhow!("Không nạp được {}: {e}", lib_path.display()))?
            .with_name("vieneu-studio-rs")
            .build()?;
        return Ok(env);
    }
    let env = ort::init().with_name("vieneu-studio-rs").build()?;
    Ok(env)
}

fn build_session(
    env: &Environment,
    path: &std::path::Path,
    threads: usize,
    spin: bool,
) -> Result<Session> {
    let sess = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_parallel_execution(false)
        .map_err(|e| anyhow!("{e}"))?
        .with_memory_pattern(true)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(threads)
        .map_err(|e| anyhow!("{e}"))?
        .with_inter_threads(1)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_op_spinning(spin)
        .map_err(|e| anyhow!("{e}"))?
        .with_config_entry("session.inter_op.allow_spinning", "0")
        .map_err(|e| anyhow!("{e}"))?
        .with_config_entry("session.set_denormal_as_zero", "1")
        .map_err(|e| anyhow!("{e}"))?
        .with_config_entry("optimization.enable_gelu_approximation", "1")
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(path)
        .with_context(|| format!("Lỗi nạp ONNX session: {}", path.display()))?;
    Ok(sess)
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

// ── Tích vô hướng tăng tốc phần cứng AVX2+FMA (4 hàng song song) ──────────────

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmul_head_avx2(vec: &[f32], table: &[f32], vocab: usize, h: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        let sums2 = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(sums2)
    }

    let vp = vec.as_ptr();
    let tp = table.as_ptr();
    let mut v = 0usize;
    while v + 4 <= vocab {
        let r0 = tp.add(v * h);
        let r1 = tp.add((v + 1) * h);
        let r2 = tp.add((v + 2) * h);
        let r3 = tp.add((v + 3) * h);
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 8 <= h {
            let xv = _mm256_loadu_ps(vp.add(j));
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(r0.add(j)), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(r1.add(j)), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(r2.add(j)), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(r3.add(j)), a3);
            j += 8;
        }
        let mut s0 = hsum256(a0);
        let mut s1 = hsum256(a1);
        let mut s2 = hsum256(a2);
        let mut s3 = hsum256(a3);
        while j < h {
            let x = *vp.add(j);
            s0 += x * *r0.add(j);
            s1 += x * *r1.add(j);
            s2 += x * *r2.add(j);
            s3 += x * *r3.add(j);
            j += 1;
        }
        *out.get_unchecked_mut(v) = s0;
        *out.get_unchecked_mut(v + 1) = s1;
        *out.get_unchecked_mut(v + 2) = s2;
        *out.get_unchecked_mut(v + 3) = s3;
        v += 4;
    }
    while v < vocab {
        let r0 = tp.add(v * h);
        let mut a0 = _mm256_setzero_ps();
        let mut j = 0usize;
        while j + 8 <= h {
            let xv = _mm256_loadu_ps(vp.add(j));
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(r0.add(j)), a0);
            j += 8;
        }
        let mut s0 = hsum256(a0);
        while j < h {
            s0 += *vp.add(j) * *r0.add(j);
            j += 1;
        }
        *out.get_unchecked_mut(v) = s0;
        v += 1;
    }
}

#[inline]
fn matmul_head_dispatch(vec: &[f32], table: &[f32], vocab: usize, h: usize, out: &mut Vec<f32>) {
    out.resize(vocab, 0.0);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                matmul_head_avx2(vec, table, vocab, h, out);
            }
            return;
        }
    }
    // Đường dự phòng tối ưu cho ARM64 NEON (auto-vectorized bởi LLVM)
    for v in 0..vocab {
        let row = &table[v * h..(v + 1) * h];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut s4 = 0.0f32;
        let mut s5 = 0.0f32;
        let mut s6 = 0.0f32;
        let mut s7 = 0.0f32;
        let mut j = 0;
        while j + 8 <= h {
            s0 += vec[j] * row[j];
            s1 += vec[j + 1] * row[j + 1];
            s2 += vec[j + 2] * row[j + 2];
            s3 += vec[j + 3] * row[j + 3];
            s4 += vec[j + 4] * row[j + 4];
            s5 += vec[j + 5] * row[j + 5];
            s6 += vec[j + 6] * row[j + 6];
            s7 += vec[j + 7] * row[j + 7];
            j += 8;
        }
        let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        while j < h {
            sum += vec[j] * row[j];
            j += 1;
        }
        out[v] = sum;
    }
}

impl VieNeuEngine {
    pub fn load(precision: &str) -> Result<Self> {
        let t0 = Instant::now();
        let prec = if precision.eq_ignore_ascii_case("int8") {
            "int8"
        } else {
            "fp32"
        };
        let subfolder = if prec == "int8" {
            "onnx_int8"
        } else {
            "onnx_update"
        };

        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let threads_backbone = env_usize("VIENEU_THREADS", avail.min(6));
        let threads_acoustic = env_usize("VIENEU_ACOUSTIC_THREADS", 2.min(threads_backbone));
        let threads_codec = env_usize("VIENEU_CODEC_THREADS", threads_backbone);
        let spin = std::env::var("VIENEU_SPIN")
            .ok()
            .map(|s| s == "1" || s.eq_ignore_ascii_case("true"))
            .unwrap_or(true);

        info!(
            "Đang khởi tạo VieNeu-TTS v3 Turbo thuần Rust (precision={}, backbone={}t, acoustic={}t, codec={}t, spin={})...",
            prec, threads_backbone, threads_acoustic, threads_codec, spin
        );

        let env = init_ort_env()?;

        let dict_path = ensure_sea_g2p_bin()?;
        let g2p = VietnameseG2p::open(&dict_path)?;

        let vd = ensure_hf_files(V3_REPO, Some(subfolder), GRAPH_FILES)?;
        let cd = ensure_hf_files(CODEC_REPO, None, CODEC_FILES)?;

        let cfg: ModelConfig = serde_json::from_str(&fs::read_to_string(vd.join("config.json"))?)?;
        let heads = load_heads_npz(&vd.join("vieneu_v3_heads.npz"))?;
        let tokenizer = Tokenizer::from_file(vd.join("tokenizer.json"))
            .map_err(|e| anyhow!("Lỗi đọc tokenizer.json: {e}"))?;
        let meta: CodecMeta = serde_json::from_str(&fs::read_to_string(
            cd.join("codec_browser_onnx_meta.json"),
        )?)?;

        let sess_pre = build_session(&env, &vd.join("vieneu_prefill.onnx"), threads_backbone, spin)?;
        let sess_dec = build_session(&env, &vd.join("vieneu_decode_step.onnx"), threads_backbone, spin)?;
        let sess_ac = build_session(&env, &vd.join("vieneu_acoustic_cached.onnx"), threads_acoustic, spin)?;
        let sess_codec_step = build_session(
            &env,
            &cd.join("moss_audio_tokenizer_decode_step.onnx"),
            threads_codec,
            spin,
        )?;

        let local_head_dim = cfg.hidden_size / cfg.local_num_attention_heads;
        let sample_rate = cfg.audio_sample_rate;
        let n_vq = cfg.n_vq;
        let max_vocab = heads.audio_vocab.max(heads.text_vocab);
        let h = heads.hidden;

        info!(
            "VieNeu-TTS v3 Turbo thuần Rust sẵn sàng trong {:.2}s ({} Hz, pipelined codec + lazy clone)",
            t0.elapsed().as_secs_f32(),
            sample_rate
        );

        Ok(Self {
            sample_rate,
            env,
            threads_clone: threads_backbone,
            spin,
            codec_dir: cd,
            cfg,
            heads,
            tokenizer,
            g2p,
            sess_pre,
            sess_dec,
            sess_ac,
            codec: Some(CodecDecoder {
                sess: sess_codec_step,
                spec: meta.streaming_decode,
                n_vq,
            }),
            sess_codec_enc: None,
            sess_speaker: None,
            sess_denoiser: None,
            denoiser_attempted: false,
            local_head_dim,
            logits_buf: Vec::with_capacity(max_vocab),
            pairs_buf: Vec::with_capacity(max_vocab),
            probs_buf: Vec::with_capacity(128),
            tok0_buf: vec![0.0f32; 2 * h],
            slot_embed_buf: vec![0.0f32; h],
        })
    }

    fn ensure_clone_sessions(&mut self) -> Result<()> {
        if self.sess_codec_enc.is_none() {
            info!("Nạp lazy session moss_audio_tokenizer_encode.onnx cho nhân bản giọng...");
            let s = build_session(
                &self.env,
                &self.codec_dir.join("moss_audio_tokenizer_encode.onnx"),
                self.threads_clone,
                self.spin,
            )?;
            self.sess_codec_enc = Some(s);
        }
        if self.sess_speaker.is_none() {
            info!("Nạp lazy session speaker_encoder.onnx cho nhân bản giọng...");
            let spk_path = ensure_hf_single(V3_REPO, "speaker_encoder.onnx")?;
            let s = build_session(&self.env, &spk_path, self.threads_clone, self.spin)?;
            self.sess_speaker = Some(s);
        }
        if !self.denoiser_attempted {
            self.denoiser_attempted = true;
            if let Ok(den_path) = ensure_hf_single(V3_REPO, "denoiser.onnx") {
                match build_session(&self.env, &den_path, self.threads_clone, self.spin) {
                    Ok(s) => self.sess_denoiser = Some(s),
                    Err(e) => warn!("Không nạp được denoiser.onnx (bỏ qua): {e}"),
                }
            }
        }
        Ok(())
    }

    // ── Toán tử embedding & chiếu x-vector ────────────────────────────────────

    fn speaker_anchor(&self, speaker_emb: &[f32]) -> Result<Vec<f32>> {
        if speaker_emb.len() != 192 {
            bail!(
                "speaker_emb phải có đúng 192 chiều, nhận được {}",
                speaker_emb.len()
            );
        }
        let h = self.heads.hidden;
        let mut v = vec![0.0f32; h];
        for row in 0..h {
            let w_off = row * 192;
            let mut acc = self.heads.xvec_b[row];
            for col in 0..192 {
                acc += speaker_emb[col] * self.heads.xvec_w[w_off + col];
            }
            v[row] = acc;
        }
        let mean: f32 = v.iter().sum::<f32>() / h as f32;
        let var: f32 = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / h as f32;
        let inv_std = 1.0 / (var + self.heads.xvec_ln_eps).sqrt();
        for i in 0..h {
            v[i] = (v[i] - mean) * inv_std * self.heads.xvec_ln_w[i] + self.heads.xvec_ln_b[i];
        }
        Ok(v)
    }

    fn embed_rows_into(&self, rows: &[i64], n_rows: usize, anchor: &[f32], out: &mut Vec<f32>) {
        let cols = self.cfg.n_vq + 1;
        let h = self.heads.hidden;
        let audio_pad = self.cfg.audio_pad_token_id;
        let av = self.heads.audio_vocab;
        out.resize(n_rows * h, 0.0);

        for r in 0..n_rows {
            let row = &rows[r * cols..(r + 1) * cols];
            let tid = (row[0] as usize).min(self.heads.text_vocab - 1);
            let dst = &mut out[r * h..(r + 1) * h];
            let t_src = &self.heads.text_emb[tid * h..(tid + 1) * h];
            for j in 0..h {
                dst[j] = t_src[j] + anchor[j];
            }
            for ch in 0..self.cfg.n_vq {
                let aid = row[ch + 1];
                if aid != audio_pad && aid >= 0 && (aid as usize) < av {
                    let off = (ch * av + aid as usize) * h;
                    let a_src = &self.heads.audio_emb[off..off + h];
                    for j in 0..h {
                        dst[j] += a_src[j];
                    }
                }
            }
        }
    }

    #[inline]
    fn sample_logits_reuse(
        logits: &mut [f32],
        params: &SamplingParams,
        prev: Option<&VecDeque<usize>>,
        pairs: &mut Vec<(usize, f32)>,
        probs: &mut Vec<f32>,
        rng: &mut impl Rng,
    ) -> usize {
        if (params.repetition_penalty - 1.0).abs() > 1e-5 {
            if let Some(hist) = prev {
                for &idx in hist {
                    if idx < logits.len() {
                        let v = logits[idx];
                        logits[idx] = if v < 0.0 {
                            v * params.repetition_penalty
                        } else {
                            v / params.repetition_penalty
                        };
                    }
                }
            }
        }

        if params.temperature <= 0.0 {
            return logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0);
        }

        let inv_t = 1.0 / params.temperature;
        pairs.clear();
        for (i, &v) in logits.iter().enumerate() {
            pairs.push((i, v * inv_t));
        }

        let k = if params.top_k > 0 && params.top_k < pairs.len() {
            params.top_k
        } else {
            pairs.len()
        };
        if k < pairs.len() {
            pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = pairs[0].1;
        probs.clear();
        let mut sum_p = 0.0f32;
        for &(_, v) in pairs.iter() {
            let e = (v - max_v).exp();
            probs.push(e);
            sum_p += e;
        }
        let inv_sum = 1.0 / sum_p;
        for p in probs.iter_mut() {
            *p *= inv_sum;
        }

        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = 0usize;
            for &p in probs.iter() {
                keep += 1;
                cum += p;
                if cum >= params.top_p {
                    break;
                }
            }
            pairs.truncate(keep);
            probs.truncate(keep);
            let s2: f32 = probs.iter().sum();
            let inv_s2 = 1.0 / s2;
            for p in probs.iter_mut() {
                *p *= inv_s2;
            }
        }

        let r: f32 = rng.random();
        let mut acc = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            acc += p;
            if r <= acc {
                return pairs[i].0;
            }
        }
        pairs.last().map(|x| x.0).unwrap_or(0)
    }

    // ── Sinh 1 frame âm học (16 kênh VQ + EOS, AVX2/FMA + Zero-Alloc) ─────────

    fn acoustic_frame(
        &mut self,
        h_cond: &[f32],
        params: &SamplingParams,
        hist: &mut Option<RepetitionHistory>,
        rng: &mut impl Rng,
        prof: &mut SynthesisProfile,
    ) -> Result<(Vec<i64>, bool)> {
        let h = self.heads.hidden;
        let av = self.heads.audio_vocab;
        let n_vq = self.cfg.n_vq;
        let sgs = self.cfg.speech_generation_start_token_id as usize;
        let l_loc = self.cfg.local_num_hidden_layers;

        self.tok0_buf[..h].copy_from_slice(h_cond);
        self.tok0_buf[h..2 * h].copy_from_slice(&self.heads.text_emb[sgs * h..(sgs + 1) * h]);

        let pos0 = [0i64, 1i64];
        let empty_kv: [f32; 0] = [];
        let empty_shape = [
            1usize,
            self.cfg.local_num_attention_heads,
            0usize,
            self.local_head_dim,
        ];

        let t_ac0 = Instant::now();
        let mut feed0: Vec<(&str, SessionInputValue)> = Vec::with_capacity(2 + 2 * l_loc);
        feed0.push((
            "token_emb",
            TensorRef::from_array_view(([1usize, 2, h], self.tok0_buf.as_slice()))?.into(),
        ));
        feed0.push((
            "position_ids",
            TensorRef::from_array_view(([1usize, 2], pos0.as_slice()))?.into(),
        ));
        for i in 0..l_loc {
            feed0.push((
                PAST_K_NAMES[i],
                TensorRef::from_array_view((empty_shape, empty_kv.as_slice()))?.into(),
            ));
            feed0.push((
                PAST_V_NAMES[i],
                TensorRef::from_array_view((empty_shape, empty_kv.as_slice()))?.into(),
            ));
        }

        let mut outs = self.sess_ac.run(feed0)?;
        prof.ac_onnx_ms += t_ac0.elapsed().as_secs_f32() * 1000.0;

        let (slot0, slot1) = {
            let (_, hidden_slice) = outs["hidden"].try_extract_tensor::<f32>()?;
            (hidden_slice[0..h].to_vec(), hidden_slice[h..2 * h].to_vec())
        };
        let mut pk: Vec<DynValue> = (0..l_loc)
            .map(|i| outs.remove(PRESENT_K_NAMES[i]).context("Thiếu present_k"))
            .collect::<Result<_>>()?;
        let mut pv: Vec<DynValue> = (0..l_loc)
            .map(|i| outs.remove(PRESENT_V_NAMES[i]).context("Thiếu present_v"))
            .collect::<Result<_>>()?;
        drop(outs);

        let mut codes = Vec::with_capacity(n_vq);

        // Kênh 0
        {
            let t_h = Instant::now();
            matmul_head_dispatch(
                &slot1,
                &self.heads.audio_emb[0..av * h],
                av,
                h,
                &mut self.logits_buf,
            );
            let prev = hist.as_ref().map(|rh| rh.slice(0));
            let c0 = Self::sample_logits_reuse(
                &mut self.logits_buf,
                params,
                prev,
                &mut self.pairs_buf,
                &mut self.probs_buf,
                rng,
            );
            if let Some(rh) = hist.as_mut() {
                rh.add(0, c0);
            }
            prof.head_ms += t_h.elapsed().as_secs_f32() * 1000.0;
            codes.push(c0 as i64);
        }

        // Kênh 1..15
        for ch in 1..n_vq {
            let prev_code = codes[ch - 1] as usize;
            let off = ((ch - 1) * av + prev_code) * h;
            let emb_slice = &self.heads.audio_emb[off..off + h];
            let pos = [(ch + 1) as i64];

            let t_ac = Instant::now();
            let mut feed: Vec<(&str, SessionInputValue)> = Vec::with_capacity(2 + 2 * l_loc);
            feed.push((
                "token_emb",
                TensorRef::from_array_view(([1usize, 1, h], emb_slice))?.into(),
            ));
            feed.push((
                "position_ids",
                TensorRef::from_array_view(([1usize, 1], pos.as_slice()))?.into(),
            ));
            for (i, (k, v)) in pk.into_iter().zip(pv.into_iter()).enumerate() {
                feed.push((PAST_K_NAMES[i], k.into()));
                feed.push((PAST_V_NAMES[i], v.into()));
            }
            let mut step_out = self.sess_ac.run(feed)?;
            prof.ac_onnx_ms += t_ac.elapsed().as_secs_f32() * 1000.0;

            let hidden_vec = {
                let (_, s) = step_out["hidden"].try_extract_tensor::<f32>()?;
                s[0..h].to_vec()
            };
            pk = (0..l_loc)
                .map(|i| step_out.remove(PRESENT_K_NAMES[i]).context("Thiếu present_k"))
                .collect::<Result<_>>()?;
            pv = (0..l_loc)
                .map(|i| step_out.remove(PRESENT_V_NAMES[i]).context("Thiếu present_v"))
                .collect::<Result<_>>()?;
            drop(step_out);

            let t_h = Instant::now();
            let ch_off = ch * av * h;
            matmul_head_dispatch(
                &hidden_vec,
                &self.heads.audio_emb[ch_off..ch_off + av * h],
                av,
                h,
                &mut self.logits_buf,
            );
            let prev = hist.as_ref().map(|rh| rh.slice(ch));
            let c = Self::sample_logits_reuse(
                &mut self.logits_buf,
                params,
                prev,
                &mut self.pairs_buf,
                &mut self.probs_buf,
                rng,
            );
            if let Some(rh) = hist.as_mut() {
                rh.add(ch, c);
            }
            prof.head_ms += t_h.elapsed().as_secs_f32() * 1000.0;
            codes.push(c as i64);
        }

        // Kiểm tra EOS trên slot0
        let t_h = Instant::now();
        matmul_head_dispatch(
            &slot0,
            &self.heads.text_emb,
            self.heads.text_vocab,
            h,
            &mut self.logits_buf,
        );
        let argmax = self
            .logits_buf
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as i64)
            .unwrap_or(0);
        prof.head_ms += t_h.elapsed().as_secs_f32() * 1000.0;

        let eos = argmax == self.cfg.speech_generation_end_token_id;
        Ok((codes, eos))
    }

    // ── Khử nhiễu + trích xuất đặc trưng nhân bản giọng (lazy-load sessions) ──

    fn denoise_wav(&mut self, wav: &[f32], sr: usize) -> Result<(Vec<f32>, usize)> {
        let Some(sess) = self.sess_denoiser.as_mut() else {
            return Ok((wav.to_vec(), sr));
        };
        let resampled = resample_mono(wav, sr, DENOISER_SR)?;
        let orig_len = resampled.len();
        let abs_max = resampled
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(1e-7);

        let mut w = Vec::with_capacity(orig_len + 441);
        for &v in &resampled {
            w.push(v / abs_max);
        }
        w.resize(orig_len + 441, 0.0);

        let x_max = w.iter().fold(0.0f32, |m, &v| m.max(v.abs())) + 1e-7;
        for v in &mut w {
            *v /= x_max;
        }

        let (n_freq, n_frames, mag, cos, sin) = denoiser_stft(&w)?;
        let feed: Vec<(&str, SessionInputValue)> = vec![
            ("mag", TensorRef::from_array_view(([1usize, n_freq, n_frames], mag.as_slice()))?.into()),
            ("cos", TensorRef::from_array_view(([1usize, n_freq, n_frames], cos.as_slice()))?.into()),
            ("sin", TensorRef::from_array_view(([1usize, n_freq, n_frames], sin.as_slice()))?.into()),
        ];
        let outs = sess.run(feed)?;
        let (_, sep_mag) = outs[0].try_extract_tensor::<f32>()?;
        let (_, sep_cos) = outs[1].try_extract_tensor::<f32>()?;
        let (_, sep_sin) = outs[2].try_extract_tensor::<f32>()?;

        let mut clean = denoiser_istft(n_freq, n_frames, sep_mag, sep_cos, sep_sin, w.len())?;
        clean.truncate(orig_len);
        for v in &mut clean {
            *v *= abs_max;
        }
        Ok((clean, DENOISER_SR))
    }

    pub fn extract_speaker_emb(&mut self, wav: &[f32], sr: usize) -> Result<Vec<f32>> {
        self.ensure_clone_sessions()?;
        let (n_frames, fbank) = extract_speaker_fbank(wav, sr)?;
        let sess = self.sess_speaker.as_mut().context("Thiếu speaker_encoder")?;
        let input_name = sess.inputs()[0].name().to_string();
        let feed: Vec<(String, SessionInputValue)> = vec![(
            input_name,
            TensorRef::from_array_view(([1usize, n_frames, SPEAKER_N_MELS], fbank.as_slice()))?.into(),
        )];
        let outs = sess.run(feed)?;
        let (_, emb) = outs[0].try_extract_tensor::<f32>()?;
        Ok(emb[..192].to_vec())
    }

    fn encode_ref_wav(&mut self, wav: &[f32], sr: usize) -> Result<Vec<Vec<i64>>> {
        let wav48 = resample_mono(wav, sr, CODEC_SAMPLE_RATE)?;
        let padded = pad_to_codec_frame(&wav48);
        let n_frames = padded.len() / CODEC_SAMPLES_PER_FRAME;
        let n = padded.len();
        let mut stereo = Vec::with_capacity(2 * n);
        stereo.extend_from_slice(&padded);
        stereo.extend_from_slice(&padded);

        let lens = [n as i32];
        let sess = self.sess_codec_enc.as_mut().context("Thiếu codec encoder")?;
        let feed: Vec<(&str, SessionInputValue)> = vec![
            ("waveform", TensorRef::from_array_view(([1usize, 2, n], stereo.as_slice()))?.into()),
            ("input_lengths", TensorRef::from_array_view(([1usize], lens.as_slice()))?.into()),
        ];
        let outs = sess.run(feed)?;
        let (shape, data) = outs[0].try_extract_tensor::<i32>()?;
        let total_t = (shape[1] as usize).min(n_frames);
        let n_vq = shape[2] as usize;
        let mut out = Vec::with_capacity(total_t);
        for t in 0..total_t {
            let off = t * n_vq;
            out.push(data[off..off + n_vq].iter().map(|&v| v as i64).collect());
        }
        Ok(out)
    }

    pub fn prepare_reference(
        &mut self,
        wav: &[f32],
        sr: usize,
        denoise: bool,
    ) -> Result<(Vec<f32>, Vec<Vec<i64>>)> {
        self.ensure_clone_sessions()?;
        let max_samples = (MAX_REF_SECONDS * sr as f32) as usize;
        let trimmed = if wav.len() > max_samples {
            &wav[..max_samples]
        } else {
            wav
        };
        let (clean_wav, clean_sr) = if denoise {
            self.denoise_wav(trimmed, sr)?
        } else {
            (trimmed.to_vec(), sr)
        };
        let spk_emb = self.extract_speaker_emb(&clean_wav, clean_sr)?;
        let ref_codes = self.encode_ref_wav(&clean_wav, clean_sr)?;
        Ok((spk_emb, ref_codes))
    }

    // ── Khởi tạo prompt & chạy prefill + decode cho 1 chunk ───────────────────

    fn build_prompt_embeds(
        &self,
        phonemes: &str,
        anchor: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
    ) -> Result<(usize, Vec<f32>)> {
        let enc = self
            .tokenizer
            .encode(phonemes, false)
            .map_err(|e| anyhow!("Lỗi tokenizer: {e}"))?;
        let phone_ids: Vec<i64> = enc.get_ids().iter().map(|&id| id as i64).collect();

        let cols = self.cfg.n_vq + 1;
        let audio_pad = self.cfg.audio_pad_token_id;
        let mut text_ids = Vec::with_capacity(phone_ids.len() + 3);
        text_ids.push(self.cfg.default_style_token_id);
        text_ids.push(self.cfg.text_prompt_start_token_id);
        text_ids.extend_from_slice(&phone_ids);
        text_ids.push(self.cfg.text_prompt_end_token_id);

        let ref_len = ref_codes.map(|rc| rc.len()).unwrap_or(0);
        let t_prompt = text_ids.len() + ref_len;
        let mut rows = vec![audio_pad; t_prompt * cols];
        for (i, &tid) in text_ids.iter().enumerate() {
            rows[i * cols] = tid;
        }
        if let Some(rc) = ref_codes {
            for (i, frame) in rc.iter().enumerate() {
                let r = (text_ids.len() + i) * cols;
                rows[r] = self.cfg.audio_ref_slot_token_id;
                for (ch, &c) in frame.iter().take(self.cfg.n_vq).enumerate() {
                    rows[r + 1 + ch] = c;
                }
            }
        }

        let mut prompt_embeds = Vec::with_capacity(t_prompt * self.heads.hidden);
        self.embed_rows_into(&rows, t_prompt, anchor, &mut prompt_embeds);
        Ok((t_prompt, prompt_embeds))
    }

    fn infer_chunk_internal(
        &mut self,
        phonemes: &str,
        anchor: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        params: &SamplingParams,
        prof: &mut SynthesisProfile,
        mut on_audio_chunk: Option<&mut dyn FnMut(&[f32]) -> bool>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        if is_cancelled() {
            return Ok(Vec::new());
        }
        let max_frames = 300usize.min(self.g2p.max_expected_frames(phonemes));
        let (t_prompt, prompt_embeds) = self.build_prompt_embeds(phonemes, anchor, ref_codes)?;
        let h_dim = self.heads.hidden;
        let n_layers = self.cfg.num_hidden_layers;
        let cols = self.cfg.n_vq + 1;
        let audio_pad = self.cfg.audio_pad_token_id;

        // Prefill
        let t_pre = Instant::now();
        let mut pre = self.sess_pre.run(vec![(
            "inputs_embeds",
            SessionInputValue::from(TensorRef::from_array_view((
                [1usize, t_prompt, h_dim],
                prompt_embeds.as_slice(),
            ))?),
        )])?;
        prof.prefill_ms += t_pre.elapsed().as_secs_f32() * 1000.0;

        let mut h = {
            let (_, hs) = pre["hidden"].try_extract_tensor::<f32>()?;
            hs[(t_prompt - 1) * h_dim..t_prompt * h_dim].to_vec()
        };
        let mut past_k: Vec<DynValue> = (0..n_layers)
            .map(|i| pre.remove(PRESENT_K_NAMES[i]).context("Thiếu present_k"))
            .collect::<Result<_>>()?;
        let mut past_v: Vec<DynValue> = (0..n_layers)
            .map(|i| pre.remove(PRESENT_V_NAMES[i]).context("Thiếu present_v"))
            .collect::<Result<_>>()?;
        drop(pre);

        let mut hist = if (params.repetition_penalty - 1.0).abs() > 1e-5 {
            Some(RepetitionHistory::new(self.cfg.n_vq, DEFAULT_REP_WINDOW))
        } else {
            None
        };
        let mut rng = rand::rng();
        let mut slot = vec![audio_pad; cols];
        slot[0] = self.cfg.speech_generation_start_token_id;

        let streaming = on_audio_chunk.is_some();
        let mut codec = self.codec.take().context("Codec chưa sẵn sàng")?;

        if streaming {
            // Chế độ Streaming: giải mã gói tối ưu (6 -> 12 -> 16 frames) và dừng ngay nếu client ngắt kết nối
            let mut codec_state = codec.new_state()?;
            let mut frame_buf: Vec<Vec<i64>> = Vec::with_capacity(20);
            let mut emitted_samples = 0usize;
            let mut first_emit: Option<Instant> = None;

            let loop_res: Result<()> = (|| {
                for t in 0..max_frames {
                    if is_cancelled() {
                        return Ok(());
                    }
                    let (codes, eos) = self.acoustic_frame(&h, params, &mut hist, &mut rng, prof)?;
                    prof.frames += 1;
                    if is_cancelled() {
                        return Ok(());
                    }

                    if !eos {
                        for (ch, &c) in codes.iter().enumerate() {
                            slot[1 + ch] = c;
                        }
                        let mut se = std::mem::take(&mut self.slot_embed_buf);
                        self.embed_rows_into(&slot, 1, anchor, &mut se);
                        let pos = [(t_prompt + t) as i64];

                        let t_dec = Instant::now();
                        let mut feed: Vec<(&str, SessionInputValue)> = Vec::with_capacity(2 + 2 * n_layers);
                        feed.push((
                            "inputs_embeds",
                            TensorRef::from_array_view(([1usize, 1, h_dim], se.as_slice()))?.into(),
                        ));
                        feed.push((
                            "position_ids",
                            TensorRef::from_array_view(([1usize, 1], pos.as_slice()))?.into(),
                        ));
                        for (i, (k, v)) in past_k.into_iter().zip(past_v.into_iter()).enumerate() {
                            feed.push((PAST_K_NAMES[i], k.into()));
                            feed.push((PAST_V_NAMES[i], v.into()));
                        }
                        let mut dec = self.sess_dec.run(feed)?;
                        prof.dec_ms += t_dec.elapsed().as_secs_f32() * 1000.0;
                        self.slot_embed_buf = se;

                        h = {
                            let (_, hs) = dec["hidden"].try_extract_tensor::<f32>()?;
                            hs[0..h_dim].to_vec()
                        };
                        past_k = (0..n_layers)
                            .map(|i| dec.remove(PRESENT_K_NAMES[i]).context("Thiếu present_k"))
                            .collect::<Result<_>>()?;
                        past_v = (0..n_layers)
                            .map(|i| dec.remove(PRESENT_V_NAMES[i]).context("Thiếu present_v"))
                            .collect::<Result<_>>()?;
                        drop(dec);
                    }

                    frame_buf.push(codes);
                    let target = match first_emit {
                        None => STREAM_LEADIN_FRAMES,
                        Some(t0) => {
                            let lead = (emitted_samples as f32 / self.sample_rate as f32)
                                - t0.elapsed().as_secs_f32();
                            if lead < 0.35 {
                                8
                            } else if lead < 0.90 {
                                12
                            } else {
                                16
                            }
                        }
                    };
                    if frame_buf.len() >= target || eos {
                        if is_cancelled() {
                            return Ok(());
                        }
                        let (wav_part, ms) = codec.decode_step_chunk(&frame_buf, &mut codec_state)?;
                        prof.codec_ms += ms;
                        frame_buf.clear();
                        if !wav_part.is_empty() {
                            if first_emit.is_none() {
                                first_emit = Some(Instant::now());
                            }
                            emitted_samples += wav_part.len();
                            if let Some(cb) = on_audio_chunk.as_deref_mut() {
                                if !cb(&wav_part) {
                                    return Ok(());
                                }
                            }
                        }
                    }
                    if eos {
                        break;
                    }
                }
                if !frame_buf.is_empty() && !is_cancelled() {
                    let (wav_part, ms) = codec.decode_step_chunk(&frame_buf, &mut codec_state)?;
                    prof.codec_ms += ms;
                    if !wav_part.is_empty() {
                        if let Some(cb) = on_audio_chunk.as_deref_mut() {
                            let _ = cb(&wav_part);
                        }
                    }
                }
                Ok(())
            })();

            self.codec = Some(codec);
            loop_res?;
            return Ok(Vec::new());
        }

        // Chế độ Batch tuần tự tối ưu (không tranh chấp luồng trên VPS chia sẻ CPU)
        let mut all_frames: Vec<Vec<i64>> = Vec::with_capacity(max_frames.min(128));
        let gen_res: Result<()> = (|| {
            for t in 0..max_frames {
                let (codes, eos) = self.acoustic_frame(&h, params, &mut hist, &mut rng, prof)?;
                prof.frames += 1;

                if !eos {
                    for (ch, &c) in codes.iter().enumerate() {
                        slot[1 + ch] = c;
                    }
                    let mut se = std::mem::take(&mut self.slot_embed_buf);
                    self.embed_rows_into(&slot, 1, anchor, &mut se);
                    let pos = [(t_prompt + t) as i64];

                    let t_dec = Instant::now();
                    let mut feed: Vec<(&str, SessionInputValue)> = Vec::with_capacity(2 + 2 * n_layers);
                    feed.push((
                        "inputs_embeds",
                        TensorRef::from_array_view(([1usize, 1, h_dim], se.as_slice()))?.into(),
                    ));
                    feed.push((
                        "position_ids",
                        TensorRef::from_array_view(([1usize, 1], pos.as_slice()))?.into(),
                    ));
                    for (i, (k, v)) in past_k.into_iter().zip(past_v.into_iter()).enumerate() {
                        feed.push((PAST_K_NAMES[i], k.into()));
                        feed.push((PAST_V_NAMES[i], v.into()));
                    }
                    let mut dec = self.sess_dec.run(feed)?;
                    prof.dec_ms += t_dec.elapsed().as_secs_f32() * 1000.0;
                    self.slot_embed_buf = se;

                    h = {
                        let (_, hs) = dec["hidden"].try_extract_tensor::<f32>()?;
                        hs[0..h_dim].to_vec()
                    };
                    past_k = (0..n_layers)
                        .map(|i| dec.remove(PRESENT_K_NAMES[i]).context("Thiếu present_k"))
                        .collect::<Result<_>>()?;
                    past_v = (0..n_layers)
                        .map(|i| dec.remove(PRESENT_V_NAMES[i]).context("Thiếu present_v"))
                        .collect::<Result<_>>()?;
                    drop(dec);
                }

                all_frames.push(codes);
                if eos {
                    break;
                }
            }
            Ok(())
        })();

        let decode_res = if gen_res.is_ok() {
            (|| -> Result<Vec<f32>> {
                if all_frames.is_empty() {
                    return Ok(Vec::new());
                }
                let mut state = codec.new_state()?;
                let mut out = Vec::with_capacity(all_frames.len() * CODEC_SAMPLES_PER_FRAME);
                for chunk in all_frames.chunks(DECODE_WINDOW) {
                    let (part, ms) = codec.decode_step_chunk(chunk, &mut state)?;
                    prof.codec_ms += ms;
                    out.extend_from_slice(&part);
                }
                Ok(out)
            })()
        } else {
            Ok(Vec::new())
        };

        self.codec = Some(codec);
        gen_res?;
        decode_res
    }

    pub fn synthesize_profiled(
        &mut self,
        text: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        params: &SamplingParams,
    ) -> Result<(Vec<f32>, f32, SynthesisProfile)> {
        let t0 = Instant::now();
        let mut prof = SynthesisProfile::default();
        let t_g2p = Instant::now();
        let (chunks, gaps) = self.g2p.split_to_chunks(text, params.max_chars);
        prof.g2p_ms += t_g2p.elapsed().as_secs_f32() * 1000.0;
        if chunks.is_empty() {
            return Ok((Vec::new(), 0.0, prof));
        }
        prof.chunks = chunks.len();
        let anchor = self.speaker_anchor(speaker_emb)?;
        let mut wav_chunks = Vec::with_capacity(chunks.len());
        let never_cancel = || false;
        for ch in &chunks {
            let t_ph = Instant::now();
            let phonemes = self.g2p.phonemize_with_emotions(ch);
            prof.g2p_ms += t_ph.elapsed().as_secs_f32() * 1000.0;
            let wav = self.infer_chunk_internal(
                &phonemes,
                &anchor,
                ref_codes,
                params,
                &mut prof,
                None,
                &never_cancel,
            )?;
            if !wav.is_empty() {
                wav_chunks.push(wav);
            }
        }
        let merged = join_audio_chunks(&wav_chunks, &gaps, self.sample_rate);
        Ok((merged, t0.elapsed().as_secs_f32(), prof))
    }

    /// Tổng hợp streaming theo thời gian thực: gọi `on_chunk` ngay khi có từng mảng mẫu 48 kHz,
    /// tự dừng tức thì khi `is_cancelled()` trả `true` (client đóng tab / hủy stream).
    pub fn synthesize_stream<F, C>(
        &mut self,
        text: &str,
        speaker_emb: &[f32],
        ref_codes: Option<&[Vec<i64>]>,
        params: &SamplingParams,
        mut on_chunk: F,
        is_cancelled: C,
    ) -> Result<SynthesisProfile>
    where
        F: FnMut(&[f32]) -> bool,
        C: Fn() -> bool,
    {
        let mut prof = SynthesisProfile::default();
        let t_g2p = Instant::now();
        let (chunks, gaps) = self.g2p.split_to_chunks(text, params.max_chars);
        prof.g2p_ms += t_g2p.elapsed().as_secs_f32() * 1000.0;
        if chunks.is_empty() || is_cancelled() {
            return Ok(prof);
        }
        prof.chunks = chunks.len();
        let anchor = self.speaker_anchor(speaker_emb)?;
        for (idx, ch) in chunks.iter().enumerate() {
            if is_cancelled() {
                break;
            }
            let t_ph = Instant::now();
            let phonemes = self.g2p.phonemize_with_emotions(ch);
            prof.g2p_ms += t_ph.elapsed().as_secs_f32() * 1000.0;
            let mut alive = true;
            let mut forward = |samples: &[f32]| -> bool {
                if is_cancelled() || !on_chunk(samples) {
                    alive = false;
                    return false;
                }
                true
            };
            self.infer_chunk_internal(
                &phonemes,
                &anchor,
                ref_codes,
                params,
                &mut prof,
                Some(&mut forward),
                &is_cancelled,
            )?;
            if !alive || is_cancelled() {
                break;
            }
            if idx + 1 < chunks.len() {
                let pause_s = gaps.get(idx).copied().unwrap_or(0.35) * 0.5;
                let pad = (pause_s * self.sample_rate as f32) as usize;
                if pad > 0 {
                    let sil = vec![0.0f32; pad];
                    if !on_chunk(&sil) {
                        break;
                    }
                }
            }
        }
        Ok(prof)
    }
}
