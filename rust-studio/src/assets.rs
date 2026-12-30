use anyhow::{bail, Context, Result};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use tracing::info;

pub const V3_REPO: &str = "pnnbao-ump/VieNeu-TTS-v3-Turbo";
pub const CODEC_REPO: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX";

pub const GRAPH_FILES: &[&str] = &[
    "vieneu_prefill.onnx",
    "vieneu_decode_step.onnx",
    "vieneu_acoustic_cached.onnx",
    "vieneu_backbone_shared.data",
    "vieneu_v3_heads.npz",
    "config.json",
    "tokenizer.json",
];

pub const CODEC_FILES: &[&str] = &[
    "moss_audio_tokenizer_decode_full.onnx",
    "moss_audio_tokenizer_decode_shared.data",
    "moss_audio_tokenizer_decode_step.onnx",
    "codec_browser_onnx_meta.json",
    "moss_audio_tokenizer_encode.onnx",
    "moss_audio_tokenizer_encode.data",
];

pub fn vieneu_home() -> PathBuf {
    if let Ok(custom) = std::env::var("VIENEU_HOME") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".vieneu")
}

fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

fn hf_token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn download_file(url: &str, dest: &Path, bearer: Option<&str>) -> Result<()> {
    if dest.is_file() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(());
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    info!("Đang tải {} -> {}", url, dest.display());
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;
    let mut req = client.get(url).header("User-Agent", "vieneu-studio-rs/1.0");
    if let Some(tok) = bearer {
        req = req.bearer_auth(tok);
    }
    let mut resp = req.send().with_context(|| format!("Tải thất bại: {url}"))?;
    if !resp.status().is_success() {
        bail!("HTTP {} khi tải {}", resp.status(), url);
    }
    let tmp = dest.with_extension("part");
    let mut out = File::create(&tmp)?;
    std::io::copy(&mut resp, &mut out)?;
    out.flush()?;
    drop(out);
    fs::rename(&tmp, dest)?;
    Ok(())
}

pub fn ensure_hf_files(repo: &str, subfolder: Option<&str>, files: &[&str]) -> Result<PathBuf> {
    let safe_repo = repo.replace('/', "__");
    let safe_sub = subfolder.unwrap_or("root").replace('/', "__");
    let dir = vieneu_home().join("onnx_flat").join(safe_repo).join(safe_sub);
    fs::create_dir_all(&dir)?;

    let ep = hf_endpoint();
    let tok = hf_token();
    for fn_name in files {
        let dest = dir.join(fn_name);
        if dest.is_file() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }
        let url = match subfolder {
            Some(sub) if !sub.is_empty() => format!("{ep}/{repo}/resolve/main/{sub}/{fn_name}"),
            _ => format!("{ep}/{repo}/resolve/main/{fn_name}"),
        };
        if let Err(err) = download_file(&url, &dest, tok.as_deref()) {
            if fn_name.ends_with(".json") {
                continue;
            }
            return Err(err);
        }
    }
    Ok(dir)
}

pub fn ensure_hf_single(repo: &str, filename: &str) -> Result<PathBuf> {
    let safe_repo = repo.replace('/', "__");
    let dir = vieneu_home().join("onnx_flat").join(safe_repo).join("root");
    fs::create_dir_all(&dir)?;
    let dest = dir.join(filename);
    if dest.is_file() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
        return Ok(dest);
    }
    let ep = hf_endpoint();
    let tok = hf_token();
    let url = format!("{ep}/{repo}/resolve/main/{filename}");
    download_file(&url, &dest, tok.as_deref())?;
    Ok(dest)
}

/// Đảm bảo tệp từ điển `sea_g2p.bin` sẵn sàng (tự giải nén từ wheel PyPI trên VPS chưa có Python).
pub fn ensure_sea_g2p_bin() -> Result<PathBuf> {
    let dest = vieneu_home().join("sea_g2p.bin");
    if dest.is_file() && dest.metadata().map(|m| m.len() > 1_000_000).unwrap_or(false) {
        return Ok(dest);
    }

    // Kiểm tra đường dẫn cục bộ nếu có biến môi trường
    if let Ok(env_path) = std::env::var("SEA_G2P_BIN") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Ok(p);
        }
    }

    // Tải trực tiếp từ PyPI wheel (chỉ dùng reqwest + zip thuần Rust, không cần Python)
    info!("Không thấy sea_g2p.bin cục bộ — đang tải từ PyPI wheel...");
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()?;
    let meta: serde_json::Value = client
        .get("https://pypi.org/pypi/sea-g2p/json")
        .header("User-Agent", "vieneu-studio-rs/1.0")
        .send()?
        .json()?;
    let whl_url = meta["urls"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|u| {
                    u["filename"]
                        .as_str()
                        .map(|f| f.ends_with(".whl"))
                        .unwrap_or(false)
                })
                .and_then(|u| u["url"].as_str())
        })
        .context("Không tìm thấy wheel sea-g2p trên PyPI")?;

    let tmp_whl = vieneu_home().join("sea_g2p.whl.tmp");
    download_file(whl_url, &tmp_whl, None)?;

    let file = File::open(&tmp_whl)?;
    let mut archive = zip::ZipArchive::new(file)?;
    let mut extracted = false;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i)?;
        if entry.name().ends_with("sea_g2p.bin") {
            let tmp_bin = dest.with_extension("part");
            let mut out = File::create(&tmp_bin)?;
            std::io::copy(&mut entry, &mut out)?;
            out.flush()?;
            drop(out);
            fs::rename(&tmp_bin, &dest)?;
            extracted = true;
            break;
        }
    }
    let _ = fs::remove_file(&tmp_whl);
    if !extracted {
        bail!("Không tìm thấy sea_g2p.bin bên trong wheel");
    }
    info!("Đã trích xuất sea_g2p.bin -> {}", dest.display());
    Ok(dest)
}

/// Dữ liệu trọng số đầu ra & chiếu x-vector đọc trực tiếp từ `vieneu_v3_heads.npz`.
pub struct HeadsWeights {
    pub text_emb: Vec<f32>, // [text_vocab, hidden]
    pub text_vocab: usize,
    pub hidden: usize,
    pub audio_emb: Vec<f32>, // [n_vq, audio_vocab, hidden]
    pub n_vq: usize,
    pub audio_vocab: usize,
    pub xvec_w: Vec<f32>,    // [hidden, 192]
    pub xvec_b: Vec<f32>,    // [hidden]
    pub xvec_ln_w: Vec<f32>, // [hidden]
    pub xvec_ln_b: Vec<f32>, // [hidden]
    pub xvec_ln_eps: f32,
}

fn parse_npy_f32(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>)> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("Tệp .npy không hợp lệ");
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = if major == 1 {
        let l = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (l, 10)
    } else {
        let l = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (l, 12)
    };
    let data_start = hdr_start + hdr_len;
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])?;

    // Parse shape: 'shape': (16, 1024, 768) hoặc ()
    let shape_pos = hdr.find("'shape'").context("Thiếu shape trong header .npy")?;
    let paren_open = hdr[shape_pos..].find('(').context("Thiếu '('")? + shape_pos;
    let paren_close = hdr[paren_open..].find(')').context("Thiếu ')'")? + paren_open;
    let shape_str = hdr[paren_open + 1..paren_close].trim();
    let shape: Vec<usize> = if shape_str.is_empty() {
        vec![]
    } else {
        shape_str
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(|s| s.parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()?
    };

    let raw = &bytes[data_start..];
    if hdr.contains("<f4") || hdr.contains("|f4") {
        let n = raw.len() / 4;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((shape, out))
    } else if hdr.contains("<f8") {
        let n = raw.len() / 8;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(8) {
            out.push(f64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]) as f32);
        }
        Ok((shape, out))
    } else {
        bail!("Không hỗ trợ dtype trong header .npy: {hdr}");
    }
}

pub fn load_heads_npz(path: &Path) -> Result<HeadsWeights> {
    let file = File::open(path).with_context(|| format!("Không mở được {}", path.display()))?;
    let mut zip = zip::ZipArchive::new(file)?;

    let mut read_arr = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> {
        let mut entry = zip.by_name(name).with_context(|| format!("Thiếu {name} trong npz"))?;
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut buf)?;
        parse_npy_f32(&buf)
    };

    let (t_shape, text_emb) = read_arr("text_emb.npy")?;
    let (a_shape, audio_emb) = read_arr("audio_emb.npy")?;
    let (_, xvec_w) = read_arr("xvec_w.npy")?;
    let (_, xvec_b) = read_arr("xvec_b.npy")?;
    let (_, xvec_ln_w) = read_arr("xvec_ln_w.npy")?;
    let (_, xvec_ln_b) = read_arr("xvec_ln_b.npy")?;
    let (_, eps_vec) = read_arr("xvec_ln_eps.npy")?;

    Ok(HeadsWeights {
        text_vocab: t_shape[0],
        hidden: t_shape[1],
        text_emb,
        n_vq: a_shape[0],
        audio_vocab: a_shape[1],
        audio_emb,
        xvec_w,
        xvec_b,
        xvec_ln_w,
        xvec_ln_b,
        xvec_ln_eps: eps_vec.first().copied().unwrap_or(1e-5),
    })
}
