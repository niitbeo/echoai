use crate::assets::vieneu_home;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

/// Nhúng sẵn 25 giọng mặc định của VieNeu v3 Turbo ngay trong binary Rust.
const BUILTIN_VOICES_JSON: &str = include_str!("../../assets/voices_v3_turbo.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceEntry {
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub gender: String,
    #[serde(default)]
    pub featured: Option<serde_json::Value>,
    pub speaker_emb: Vec<f32>,
    #[serde(default)]
    pub codes: Option<Vec<Vec<i64>>>,
    #[serde(skip)]
    pub is_user: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct VoiceSummary {
    pub id: String,
    pub name: String,
    pub description: String,
    pub gender: String,
    pub featured: bool,
    pub is_user: bool,
}

#[derive(Debug, Deserialize)]
struct VoicesFile {
    #[serde(default)]
    default_voice: Option<String>,
    #[serde(default)]
    presets: HashMap<String, VoiceEntry>,
}

#[derive(Debug, Serialize)]
struct UserVoicesWrite<'a> {
    meta: serde_json::Value,
    presets: HashMap<String, UserVoiceDisk<'a>>,
}

#[derive(Debug, Serialize)]
struct UserVoiceDisk<'a> {
    description: &'a str,
    gender: &'a str,
    speaker_emb: Vec<f32>,
    codes: &'a Option<Vec<Vec<i64>>>,
    style_name: &'static str,
}

pub struct VoiceStore {
    pub default_voice: String,
    pub builtin_names: Vec<String>,
    pub voices: HashMap<String, VoiceEntry>,
}

impl VoiceStore {
    pub fn load() -> Result<Self> {
        let parsed: VoicesFile =
            serde_json::from_str(BUILTIN_VOICES_JSON).context("Lỗi đọc voices_v3_turbo.json nhúng")?;
        let default_voice = parsed
            .default_voice
            .unwrap_or_else(|| "Hải Đăng".to_string());
        let mut voices = parsed.presets;
        let builtin_names: Vec<String> = voices.keys().cloned().collect();

        // Nạp thêm giọng người dùng đã nhân bản từ ~/.vieneu/user_voices_v3_turbo.json
        let user_path = user_voices_path();
        if user_path.is_file() {
            if let Ok(raw) = fs::read_to_string(&user_path) {
                if let Ok(user_file) = serde_json::from_str::<VoicesFile>(&raw) {
                    for (name, mut entry) in user_file.presets {
                        if !entry.speaker_emb.is_empty() {
                            entry.is_user = true;
                            if entry.description.is_empty() {
                                entry.description = "giọng đã lưu".to_string();
                            }
                            voices.insert(name, entry);
                        }
                    }
                }
            }
        }

        Ok(Self {
            default_voice,
            builtin_names,
            voices,
        })
    }

    pub fn list_summaries(&self) -> Vec<VoiceSummary> {
        let mut out: Vec<VoiceSummary> = self
            .voices
            .iter()
            .map(|(name, v)| VoiceSummary {
                id: name.clone(),
                name: name.clone(),
                description: v.description.clone(),
                gender: v.gender.clone(),
                featured: match &v.featured {
                    Some(serde_json::Value::Bool(b)) => *b,
                    Some(serde_json::Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
                    _ => false,
                },
                is_user: v.is_user,
            })
            .collect();
        out.sort_by(|a, b| {
            let rank = |x: &VoiceSummary| {
                if x.is_user {
                    0
                } else if x.featured {
                    1
                } else {
                    2
                }
            };
            rank(a)
                .cmp(&rank(b))
                .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
        });
        out
    }

    pub fn get(&self, name: Option<&str>) -> Result<&VoiceEntry> {
        let key = name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_voice);
        if let Some(v) = self.voices.get(key) {
            return Ok(v);
        }
        // Fallback tìm không phân biệt hoa thường
        let lower = key.to_lowercase();
        for (k, v) in &self.voices {
            if k.to_lowercase() == lower {
                return Ok(v);
            }
        }
        bail!("Không tìm thấy giọng '{key}'")
    }

    pub fn save_user_voice(
        &mut self,
        name: &str,
        description: &str,
        speaker_emb: Vec<f32>,
        codes: Option<Vec<Vec<i64>>>,
    ) -> Result<String> {
        let name = name.trim();
        if name.is_empty() {
            bail!("Hãy đặt tên cho giọng.");
        }
        if name.chars().count() > 40 {
            bail!("Tên giọng tối đa 40 ký tự.");
        }
        if name.contains('—') {
            bail!("Tên giọng không được chứa dấu gạch dài.");
        }
        if self.builtin_names.iter().any(|b| b == name) {
            bail!("'{name}' là giọng có sẵn của VieNeu, hãy chọn tên khác.");
        }
        let desc = if description.trim().is_empty() {
            "giọng đã lưu".to_string()
        } else {
            description.trim().to_string()
        };

        self.voices.insert(
            name.to_string(),
            VoiceEntry {
                description: desc,
                gender: String::new(),
                featured: None,
                speaker_emb,
                codes,
                is_user: true,
            },
        );
        self.persist_user_voices()?;
        Ok(name.to_string())
    }

    pub fn delete_user_voice(&mut self, name: &str) -> Result<()> {
        match self.voices.get(name) {
            Some(v) if v.is_user => {
                self.voices.remove(name);
                self.persist_user_voices()?;
                Ok(())
            }
            _ => bail!("Chỉ xóa được giọng do bạn nhân bản và lưu."),
        }
    }

    pub fn user_count(&self) -> usize {
        self.voices.values().filter(|v| v.is_user).count()
    }

    fn persist_user_voices(&self) -> Result<()> {
        let path = user_voices_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut presets = HashMap::new();
        for (name, v) in &self.voices {
            if v.is_user {
                let rounded: Vec<f32> = v
                    .speaker_emb
                    .iter()
                    .map(|x| (*x * 1_000_000.0).round() / 1_000_000.0)
                    .collect();
                presets.insert(
                    name.clone(),
                    UserVoiceDisk {
                        description: &v.description,
                        gender: &v.gender,
                        speaker_emb: rounded,
                        codes: &v.codes,
                        style_name: "tu_nhien",
                    },
                );
            }
        }
        let payload = UserVoicesWrite {
            meta: serde_json::json!({"note": "VieNeu v3 turbo voices saved from VieNeu Studio Rust"}),
            presets,
        };
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, serde_json::to_vec(&payload)?)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }
}

pub fn user_voices_path() -> PathBuf {
    vieneu_home().join("user_voices_v3_turbo.json")
}
