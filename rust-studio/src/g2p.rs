use anyhow::Result;
use regex::Regex;
use sea_g2p_rs::g2p::G2PEngine;
use sea_g2p_rs::lang::vi::Normalizer;
use sea_g2p_rs::punc::apply_punc_norm;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

const CACHE_CAP: usize = 512;

pub struct VietnameseG2p {
    normalizer: Normalizer,
    engine: G2PEngine,
    emotion_re: Regex,
    markup_re: Regex,
    cache: Mutex<HashMap<String, String>>,
}

impl VietnameseG2p {
    pub fn open(dict_path: &Path) -> Result<Self> {
        let p = dict_path.to_string_lossy();
        let engine = G2PEngine::new(&p)?;
        let normalizer = Normalizer::new("vi", Some(&p));
        let emotion_re = Regex::new(r"(\[[^\]]+\]|<\|emotion_\d+\|>)")?;
        let markup_re = Regex::new(r"<\|emotion_\d+\|>|</?en>")?;
        Ok(Self {
            normalizer,
            engine,
            emotion_re,
            markup_re,
            cache: Mutex::new(HashMap::with_capacity(64)),
        })
    }

    fn map_emotion_tag(tag: &str) -> Option<&'static str> {
        let t = tag.trim();
        if t.starts_with("<|emotion_") && t.ends_with("|>") {
            return match t {
                "<|emotion_1|>" => Some("<|emotion_1|>"),
                "<|emotion_2|>" => Some("<|emotion_2|>"),
                "<|emotion_3|>" => Some("<|emotion_3|>"),
                _ => None,
            };
        }
        let inner = t
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))?
            .trim()
            .to_lowercase();
        match inner.as_str() {
            "chuckle" | "cười" | "cuoi" => Some("<|emotion_1|>"),
            "sigh" | "thở dài" | "tho dai" => Some("<|emotion_2|>"),
            "clear throat" | "hắng giọng" | "hang giong" => Some("<|emotion_3|>"),
            _ => None,
        }
    }

    fn normalize_keep_cues(&self, text: &str) -> String {
        if !text.contains('[') && !text.contains("<|emotion_") {
            return self.normalizer.normalize(text, false);
        }
        let mut parts = Vec::new();
        let mut last = 0usize;
        for m in self.emotion_re.find_iter(text) {
            let before = text[last..m.start()].trim();
            if !before.is_empty() {
                parts.push(self.normalizer.normalize(before, false));
            }
            let raw = m.as_str();
            if let Some(tok) = Self::map_emotion_tag(raw) {
                parts.push(tok.to_string());
            } else {
                parts.push(self.normalizer.normalize(raw, false));
            }
            last = m.end();
        }
        let tail = text[last..].trim();
        if !tail.is_empty() {
            parts.push(self.normalizer.normalize(tail, false));
        }
        parts.join(" ")
    }

    /// Chuyển một chunk đã chuẩn hóa sang chuỗi phoneme, giữ nguyên `<|emotion_k|>` (có cache).
    pub fn phonemize_with_emotions(&self, chunk: &str) -> String {
        if let Ok(guard) = self.cache.lock() {
            if let Some(hit) = guard.get(chunk) {
                return hit.clone();
            }
        }

        let result = if !chunk.contains('[') && !chunk.contains("<|emotion_") {
            let norm = self.normalizer.normalize(chunk, true);
            self.engine.phonemize(&norm)
        } else {
            let mut out = String::new();
            let mut last = 0usize;
            let attach_punct = ".,!?;:…)]}\"'’”";

            let push_ph = |out: &mut String, ph: &str| {
                let ph = ph.trim();
                if ph.is_empty() {
                    return;
                }
                if out.is_empty() {
                    out.push_str(ph);
                } else if ph
                    .chars()
                    .next()
                    .map(|c| attach_punct.contains(c))
                    .unwrap_or(false)
                {
                    out.push_str(ph);
                } else {
                    out.push(' ');
                    out.push_str(ph);
                }
            };

            for m in self.emotion_re.find_iter(chunk) {
                let before = &chunk[last..m.start()];
                if !before.trim().is_empty() {
                    let norm = self.normalizer.normalize(before, false);
                    let ph = self.engine.phonemize(&norm);
                    push_ph(&mut out, &ph);
                }
                if let Some(tok) = Self::map_emotion_tag(m.as_str()) {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(tok);
                } else {
                    let norm = self.normalizer.normalize(m.as_str(), false);
                    let ph = self.engine.phonemize(&norm);
                    push_ph(&mut out, &ph);
                }
                last = m.end();
            }
            let tail = &chunk[last..];
            if !tail.trim().is_empty() {
                let norm = self.normalizer.normalize(tail, false);
                let ph = self.engine.phonemize(&norm);
                push_ph(&mut out, &ph);
            }
            apply_punc_norm(&out)
        };

        if let Ok(mut guard) = self.cache.lock() {
            if guard.len() >= CACHE_CAP {
                guard.clear();
            }
            guard.insert(chunk.to_string(), result.clone());
        }
        result
    }

    /// Chia văn bản thành các chunk <= max_chars theo đoạn & câu, trả kèm khoảng nghỉ (giây).
    pub fn split_to_chunks(&self, text: &str, max_chars: usize) -> (Vec<String>, Vec<f32>) {
        let mut chunks: Vec<String> = Vec::new();
        let mut gaps: Vec<f32> = Vec::new();

        for para in text.split(['\n', '\r']).map(str::trim).filter(|s| !s.is_empty()) {
            let sents = split_sentences(para);
            let mut norm_sents = Vec::new();
            for s in sents {
                let ns = self.normalize_keep_cues(&s);
                if !ns.trim().is_empty() {
                    norm_sents.push(ns);
                }
            }
            let para_chunks = pack_sentences(&norm_sents, max_chars);
            if para_chunks.is_empty() {
                continue;
            }
            if !chunks.is_empty() {
                gaps.push(0.70);
            }
            for (j, ch) in para_chunks.into_iter().enumerate() {
                if j > 0 {
                    let prev_end = chunks
                        .last()
                        .and_then(|s| s.trim_end().chars().last())
                        .unwrap_or('.');
                    gaps.push(if ".!?".contains(prev_end) { 0.50 } else { 0.30 });
                }
                chunks.push(apply_punc_norm(&ch));
            }
        }

        while chunks.len() > 1 {
            let eff_len = |s: &str| self.markup_re.replace_all(s, "").trim().chars().count();
            let short_idx = chunks
                .iter()
                .enumerate()
                .filter(|(_, c)| eff_len(c) < 20)
                .min_by_key(|(_, c)| eff_len(c))
                .map(|(i, _)| i);
            let Some(i) = short_idx else { break };
            if i + 1 < chunks.len() {
                let next = chunks.remove(i + 1);
                chunks[i].push(' ');
                chunks[i].push_str(&next);
                gaps.remove(i);
            } else {
                let cur = chunks.remove(i);
                chunks[i - 1].push(' ');
                chunks[i - 1].push_str(&cur);
                gaps.remove(i - 1);
            }
        }

        (chunks, gaps)
    }

    pub fn max_expected_frames(&self, phonemes: &str) -> usize {
        let stripped = self.markup_re.replace_all(phonemes, "");
        let eff_len = stripped.chars().count();
        let cap = 24 + (2.0 * eff_len as f64).ceil() as usize;
        let has_emotion = phonemes.contains("<|emotion_");
        if has_emotion && !stripped.chars().any(|c| c.is_alphabetic()) {
            return cap.min(13);
        }
        if !has_emotion {
            let words = stripped.split_whitespace().count().max(1);
            if words <= 4 && eff_len <= 24 * words {
                return cap.min(13 + 5 * (words - 1));
            }
        }
        cap
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut in_quote = false;

    while i < chars.len() {
        let (_, ch) = chars[i];
        match ch {
            '"' => in_quote = !in_quote,
            '(' | '[' | '{' | '“' | '«' => depth += 1,
            ')' | ']' | '}' | '”' | '»' if depth > 0 => depth -= 1,
            '.' | '!' | '?' | '…' if depth == 0 && !in_quote => {
                let mut j = i + 1;
                while j < chars.len() && ".!?…\"'’”)]}»".contains(chars[j].1) {
                    j += 1;
                }
                if j >= chars.len() || chars[j].1.is_whitespace() {
                    let end_byte = if j < chars.len() { chars[j].0 } else { text.len() };
                    let s = text[start..end_byte].trim();
                    if !s.is_empty() {
                        out.push(s.to_string());
                    }
                    start = end_byte;
                    i = j;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }
    if start < text.len() {
        let s = text[start..].trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
    }
    out
}

fn pack_sentences(sentences: &[String], max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let slack = 15.min(max_chars / 8);

    for sent in sentences {
        let s = sent.trim();
        if s.is_empty() {
            continue;
        }
        let s_len = s.chars().count();
        let b_len = buf.chars().count();
        if s_len > max_chars {
            if !buf.is_empty() {
                out.push(std::mem::take(&mut buf));
            }
            let mut cur = String::new();
            for w in s.split_whitespace() {
                let add = w.chars().count();
                let cur_len = cur.chars().count();
                if cur_len > 0 && cur_len + 1 + add > max_chars {
                    out.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(w);
            }
            if !cur.is_empty() {
                buf = cur;
            }
        } else if b_len > 0
            && b_len + 1 + s_len > max_chars
            && !(s_len <= slack && b_len + 1 + s_len <= max_chars + slack)
        {
            out.push(std::mem::take(&mut buf));
            buf.push_str(s);
        } else {
            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(s);
        }
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}
