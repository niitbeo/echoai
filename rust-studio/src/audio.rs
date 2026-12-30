use anyhow::{bail, Context, Result};
use realfft::RealFftPlanner;
use rubato::{Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction};
use std::f64::consts::PI;
use std::io::Cursor;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub const CODEC_SAMPLE_RATE: usize = 48_000;
pub const CODEC_SAMPLES_PER_FRAME: usize = 3840;
pub const DENOISER_SR: usize = 44_100;
pub const DENOISER_N_FFT: usize = 1680;
pub const DENOISER_HOP: usize = 420;
pub const SPEAKER_SR: usize = 16_000;
pub const SPEAKER_N_MELS: usize = 80;

/// Giải mã âm thanh WAV/MP3/FLAC/OGG/M4A hoàn toàn bằng Rust (không cần ffmpeg) -> mono f32.
pub fn decode_audio_bytes(bytes: Vec<u8>, filename: &str) -> Result<(Vec<f32>, u32)> {
    let cursor = Cursor::new(bytes);
    let mss = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = std::path::Path::new(filename)
        .extension()
        .and_then(|s| s.to_str())
    {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .context("Không nhận diện được định dạng âm thanh (hỗ trợ WAV, MP3, FLAC, OGG, M4A)")?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .context("Tệp không chứa rãnh âm thanh hợp lệ")?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .context("Thiếu tần số lấy mẫu")?;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("Không khởi tạo được bộ giải mã âm thanh")?;

    let mut mono = Vec::<f32>::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphError::ResetRequired) => continue,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let mut sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let samples = sbuf.samples();
        if ch == 1 {
            mono.extend_from_slice(samples);
        } else {
            for frame in samples.chunks_exact(ch) {
                let sum: f32 = frame.iter().sum();
                mono.push(sum / ch as f32);
            }
        }
    }

    if mono.is_empty() {
        bail!("Tệp âm thanh trống sau khi giải mã");
    }
    Ok((mono, sample_rate))
}

/// Mã hóa mảng mono f32 [-1, 1] sang WAV 16-bit PCM.
pub fn encode_wav16(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let mut cursor = Cursor::new(Vec::<u8>::with_capacity(44 + samples.len() * 2));
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for &s in samples {
            let clamped = s.clamp(-1.0, 1.0);
            let q = (clamped * 32767.0) as i16;
            writer.write_sample(q)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

/// Resample mono f32 chất lượng cao (SincFixedIn) bằng thuần Rust.
pub fn resample_mono(input: &[f32], src_sr: usize, dst_sr: usize) -> Result<Vec<f32>> {
    if src_sr == dst_sr || input.is_empty() {
        return Ok(input.to_vec());
    }
    let ratio = dst_sr as f64 / src_sr as f64;
    let chunk_size = 1024;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };
    let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)?;
    let expected = (input.len() as f64 * ratio).round() as usize;
    let mut out = Vec::with_capacity(expected + chunk_size);

    let mut pos = 0;
    while pos + chunk_size <= input.len() {
        let wave_in = vec![input[pos..pos + chunk_size].to_vec()];
        let wave_out = resampler.process(&wave_in, None)?;
        out.extend_from_slice(&wave_out[0]);
        pos += chunk_size;
    }
    if pos < input.len() {
        let wave_in = vec![input[pos..].to_vec()];
        let wave_out = resampler.process_partial(Some(&wave_in), None)?;
        out.extend_from_slice(&wave_out[0]);
    } else {
        let wave_out = resampler.process_partial::<Vec<f32>>(None, None)?;
        out.extend_from_slice(&wave_out[0]);
    }
    // Bù trễ bộ lọc sinc để căn pha chính xác
    let delay = resampler.output_delay();
    if out.len() > delay {
        let start = delay;
        let end = (start + expected).min(out.len());
        Ok(out[start..end].to_vec())
    } else {
        Ok(out)
    }
}

/// Đệm zero đuôi cho tròn frame codec 3840 mẫu @ 48 kHz (issue #198).
pub fn pad_to_codec_frame(wav: &[f32]) -> Vec<f32> {
    let rem = wav.len() % CODEC_SAMPLES_PER_FRAME;
    if rem == 0 {
        return wav.to_vec();
    }
    let mut out = Vec::with_capacity(wav.len() + (CODEC_SAMPLES_PER_FRAME - rem));
    out.extend_from_slice(wav);
    out.resize(wav.len() + (CODEC_SAMPLES_PER_FRAME - rem), 0.0);
    out
}

/// Kaldi 80-mel log-fbank (16 kHz, 25 ms Povey window, 10 ms shift, preemph 0.97, mean-normed).
/// Khớp với `kaldi_native_fbank` dùng cho `speaker_encoder.onnx`.
pub fn extract_speaker_fbank(wav: &[f32], sample_rate: usize) -> Result<(usize, Vec<f32>)> {
    let wav16 = resample_mono(wav, sample_rate, SPEAKER_SR)?;
    let frame_len = 400usize; // 25 ms @ 16 kHz
    let frame_shift = 160usize; // 10 ms @ 16 kHz
    let n_fft = 512usize;
    let n_bins = n_fft / 2 + 1;

    if wav16.len() < frame_len {
        bail!("Đoạn mẫu quá ngắn (< 25 ms)");
    }
    let num_frames = 1 + (wav16.len() - frame_len) / frame_shift;

    // Cửa sổ Povey: (0.5 - 0.5*cos(2*pi*n/(N-1)))^0.85
    let window: Vec<f32> = (0..frame_len)
        .map(|n| {
            let a = 2.0 * PI * (n as f64) / ((frame_len - 1) as f64);
            (0.5 - 0.5 * a.cos()).powf(0.85) as f32
        })
        .collect();

    // Ngân hàng bộ lọc Mel kiểu Kaldi (20 Hz -> 8000 Hz, 80 bins)
    let mel_fb = build_kaldi_mel_bank(SPEAKER_N_MELS, n_fft, SPEAKER_SR as f64, 20.0, 8000.0);

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(n_fft);
    let mut scratch = r2c.make_scratch_vec();
    let mut buf = vec![0.0f32; n_fft];
    let mut spec = r2c.make_output_vec();

    let mut feats = vec![0.0f32; num_frames * SPEAKER_N_MELS];
    let eps = f32::EPSILON;

    for t in 0..num_frames {
        let start = t * frame_shift;
        let slice = &wav16[start..start + frame_len];
        let mean: f32 = slice.iter().sum::<f32>() / frame_len as f32;

        // Remove DC + pre-emphasis 0.97 + Povey window
        buf.fill(0.0);
        let mut prev = slice[0] - mean;
        buf[0] = (prev - 0.97 * prev) * window[0];
        for i in 1..frame_len {
            let cur = slice[i] - mean;
            buf[i] = (cur - 0.97 * prev) * window[i];
            prev = cur;
        }

        r2c.process_with_scratch(&mut buf, &mut spec, &mut scratch)?;

        let mut power = [0.0f32; 257];
        for k in 0..n_bins {
            let c = spec[k];
            power[k] = c.re * c.re + c.im * c.im;
        }

        let row_off = t * SPEAKER_N_MELS;
        for m in 0..SPEAKER_N_MELS {
            let mut e = 0.0f32;
            let row = &mel_fb[m];
            for k in 0..n_bins {
                e += row[k] * power[k];
            }
            feats[row_off + m] = e.max(eps).ln();
        }
    }

    // Mean normalization trên trục thời gian (mean_norm = True)
    for m in 0..SPEAKER_N_MELS {
        let mut s = 0.0f64;
        for t in 0..num_frames {
            s += feats[t * SPEAKER_N_MELS + m] as f64;
        }
        let mean = (s / num_frames as f64) as f32;
        for t in 0..num_frames {
            feats[t * SPEAKER_N_MELS + m] -= mean;
        }
    }

    Ok((num_frames, feats))
}

fn hz_to_mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

fn build_kaldi_mel_bank(
    num_bins: usize,
    n_fft: usize,
    sr: f64,
    low_freq: f64,
    high_freq: f64,
) -> Vec<Vec<f32>> {
    let n_spec = n_fft / 2 + 1;
    let fft_bin_width = sr / n_fft as f64;
    let mel_low = hz_to_mel(low_freq);
    let mel_high = hz_to_mel(high_freq);
    let mel_delta = (mel_high - mel_low) / (num_bins + 1) as f64;

    let mut bank = vec![vec![0.0f32; n_spec]; num_bins];
    for m in 0..num_bins {
        let left = mel_low + (m as f64) * mel_delta;
        let center = mel_low + ((m + 1) as f64) * mel_delta;
        let right = mel_low + ((m + 2) as f64) * mel_delta;
        for k in 0..n_spec {
            let mel = hz_to_mel(fft_bin_width * k as f64);
            let up = (mel - left) / (center - left);
            let down = (right - mel) / (right - center);
            let w = up.min(down).max(0.0);
            bank[m][k] = w as f32;
        }
    }
    bank
}

/// STFT khớp hoàn toàn `onnx_denoiser.py` (N_FFT=1680, HOP=420, reflect pad, periodic Hann).
/// Trả về (n_freq=841, n_frames, mag, cos, sin) dạng [F, T].
pub fn denoiser_stft(x: &[f32]) -> Result<(usize, usize, Vec<f32>, Vec<f32>, Vec<f32>)> {
    let pad = DENOISER_N_FFT / 2;
    let mut xp = Vec::with_capacity(x.len() + 2 * pad);
    // Reflect padding giống np.pad(..., mode="reflect")
    for i in (1..=pad).rev() {
        let idx = i.min(x.len().saturating_sub(1));
        xp.push(x[idx]);
    }
    xp.extend_from_slice(x);
    for i in 1..=pad {
        let idx = x.len().saturating_sub(1).saturating_sub(i);
        xp.push(x[idx]);
    }

    let n_total = 1 + (xp.len() - DENOISER_N_FFT) / DENOISER_HOP;
    let n_frames = n_total.saturating_sub(1).max(1); // drop last frame giống Python
    let n_freq = DENOISER_N_FFT / 2 + 1;

    let win: Vec<f32> = (0..DENOISER_N_FFT)
        .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / DENOISER_N_FFT as f64).cos()) as f32)
        .collect();

    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(DENOISER_N_FFT);
    let mut scratch = r2c.make_scratch_vec();
    let mut frame = vec![0.0f32; DENOISER_N_FFT];
    let mut spec = r2c.make_output_vec();

    let mut mag = vec![0.0f32; n_freq * n_frames];
    let mut cos = vec![0.0f32; n_freq * n_frames];
    let mut sin = vec![0.0f32; n_freq * n_frames];

    for t in 0..n_frames {
        let s = t * DENOISER_HOP;
        for i in 0..DENOISER_N_FFT {
            frame[i] = xp[s + i] * win[i];
        }
        r2c.process_with_scratch(&mut frame, &mut spec, &mut scratch)?;
        for f in 0..n_freq {
            let c = spec[f];
            let m = (c.re * c.re + c.im * c.im).sqrt();
            let phi = c.im.atan2(c.re);
            let idx = f * n_frames + t;
            mag[idx] = m;
            cos[idx] = phi.cos();
            sin[idx] = phi.sin();
        }
    }

    Ok((n_freq, n_frames, mag, cos, sin))
}

/// iSTFT khớp `onnx_denoiser.py`: replicate-pad frame cuối + WOLA chuẩn hóa window^2.
pub fn denoiser_istft(
    n_freq: usize,
    n_frames: usize,
    sep_mag: &[f32],
    sep_cos: &[f32],
    sep_sin: &[f32],
    out_len: usize,
) -> Result<Vec<f32>> {
    let t_pad = n_frames + 1;
    let win: Vec<f32> = (0..DENOISER_N_FFT)
        .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / DENOISER_N_FFT as f64).cos()) as f32)
        .collect();
    let w2: Vec<f32> = win.iter().map(|w| w * w).collect();

    let mut planner = RealFftPlanner::<f32>::new();
    let c2r = planner.plan_fft_inverse(DENOISER_N_FFT);
    let mut scratch = c2r.make_scratch_vec();
    let mut spec = c2r.make_input_vec();
    let mut frame = vec![0.0f32; DENOISER_N_FFT];

    let siglen = DENOISER_N_FFT + DENOISER_HOP * (t_pad - 1);
    let mut out = vec![0.0f64; siglen];
    let mut wsum = vec![0.0f64; siglen];
    let scale = 1.0f32 / DENOISER_N_FFT as f32;

    for t in 0..t_pad {
        let src_t = t.min(n_frames - 1);
        for f in 0..n_freq {
            let idx = f * n_frames + src_t;
            let m = sep_mag[idx];
            spec[f] = rustfft::num_complex::Complex::new(m * sep_cos[idx], m * sep_sin[idx]);
        }
        // DC và Nyquist thực
        spec[0].im = 0.0;
        spec[n_freq - 1].im = 0.0;
        c2r.process_with_scratch(&mut spec, &mut frame, &mut scratch)?;
        let s = t * DENOISER_HOP;
        for i in 0..DENOISER_N_FFT {
            out[s + i] += (frame[i] * scale * win[i]) as f64;
            wsum[s + i] += w2[i] as f64;
        }
    }

    let pad = DENOISER_N_FFT / 2;
    let valid_end = siglen.saturating_sub(pad);
    let mut trimmed = Vec::with_capacity(out_len);
    for i in pad..valid_end {
        trimmed.push((out[i] / wsum[i].max(1e-11)) as f32);
    }
    if trimmed.len() < out_len {
        trimmed.resize(out_len, 0.0);
    } else {
        trimmed.truncate(out_len);
    }
    Ok(trimmed)
}

/// Đo độ dài im lặng ở đầu và đuôi chunk (ngưỡng -45 dB, cửa sổ 10 ms).
pub fn edge_silence(wav: &[f32], sr: usize) -> (usize, usize) {
    let win = (sr / 100).max(1);
    let n_win = wav.len() / win;
    if n_win == 0 {
        return (wav.len(), 0);
    }
    let thresh = 10.0f32.powf(-45.0 / 20.0);
    let mut first_above = None;
    let mut last_above = None;
    for w in 0..n_win {
        let s = w * win;
        let mean_abs: f32 = wav[s..s + win].iter().map(|v| v.abs()).sum::<f32>() / win as f32;
        if mean_abs > thresh {
            if first_above.is_none() {
                first_above = Some(w);
            }
            last_above = Some(w);
        }
    }
    match (first_above, last_above) {
        (Some(f), Some(l)) => (f * win, wav.len() - (l + 1) * win),
        _ => (wav.len(), 0),
    }
}

/// Ghép các chunk audio v3 với khoảng nghỉ tối thiểu thông minh theo loại ranh giới.
pub fn join_audio_chunks(chunks: &[Vec<f32>], gaps: &[f32], sr: usize) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    let mut out = chunks[0].clone();
    for i in 1..chunks.len() {
        let pause_s = gaps.get(i - 1).copied().unwrap_or(0.50);
        let (lead_prev, mut tail) = edge_silence(&chunks[i - 1], sr);
        if lead_prev == chunks[i - 1].len() {
            tail = chunks[i - 1].len();
        }
        let (lead_next, _) = edge_silence(&chunks[i], sr);
        let target = (pause_s * sr as f32) as usize;
        let pad = target.saturating_sub(tail + lead_next);
        if pad > 0 {
            out.resize(out.len() + pad, 0.0);
        }
        out.extend_from_slice(&chunks[i]);
    }
    out
}
