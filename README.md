# EchoAI — Phòng Tổng Hợp & Nhân Bản Giọng Nói Tiếng Việt Thuần Rust

[![Live Demo](https://img.shields.io/badge/Live_Demo-echoai.ktd.edu.vn-b3391e?style=flat-square)](https://echoai.ktd.edu.vn)
[![Rust](https://img.shields.io/badge/Backend-100%25_Pure_Rust-000000?style=flat-square&logo=rust)](rust-studio/Cargo.toml)
[![Audio](https://img.shields.io/badge/Audio-48_kHz_PCM16-2b6cb0?style=flat-square)](#tính-năng-nổi-bật)
[![Docker](https://img.shields.io/badge/Docker_Image-234_MB-2496ed?style=flat-square&logo=docker)](Dockerfile)
[![License](https://img.shields.io/badge/License-Apache_2.0-2f855a?style=flat-square)](LICENSE)

**EchoAI** là nền tảng tổng hợp giọng nói (TTS), phát âm thanh tức thì (Real-time Streaming), nhân bản giọng nói (Zero-shot Voice Cloning) và tạo hội thoại đa giọng tiếng Việt chuẩn **48 kHz**, được viết lại **100% bằng Rust** (`axum` + `ort` + `sea-g2p-rs` + `symphonia`), nhúng sẵn toàn bộ giao diện web và 25 giọng mẫu vào **một tệp thực thi duy nhất** — không cần Python, không cần PyTorch, không cần `ffmpeg`, chạy siêu nhẹ và nhanh ngay trên VPS Ubuntu chỉ dùng CPU.

- **Bản chạy thực tế:** [https://echoai.ktd.edu.vn](https://echoai.ktd.edu.vn)
- **Nền tảng mô hình mã nguồn mở:** Sử dụng trọng số [VieNeu-TTS v3 Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo) & bộ tách âm [sea-g2p](https://github.com/pnnbao97/sea-g2p) (Apache License 2.0).

![EchoAI — Giao diện Tổng hợp giọng nói & Bàn đo sóng âm 48 kHz](docs/images/01-tts-waveform.png)

---

## Tính năng nổi bật

- **100% Pure Rust, 1 tệp binary duy nhất (~14 MB, Docker image 234 MB):** Toàn bộ giao diện web (đã pre-gzip trong RAM + ETag `304`), bộ tách âm tiếng Việt/Anh `sea-g2p-rs`, giải mã âm thanh WAV/MP3/M4A/FLAC/OGG (`symphonia`), và động cơ ONNX Runtime (`ort`) đều nằm gọn trong một tiến trình Rust duy nhất.
- **Tối ưu phần cứng CPU x86_64 (`AVX2 + FMA + BMI2`):** Kernel nhân ma trận 4-row blocked FMA (`matmul_head_avx2`), vòng lặp giải mã không cấp phát bộ nhớ thừa (zero-alloc), cache G2P 512 mục trong RAM (`1–3 ms`), và cơ chế nạp lười (lazy-load) các mô hình nhân bản giọng giúp tiết kiệm ~700 MiB RAM khi chạy TTS thông thường.
- **Phát tức thì (Real-time Audio Streaming `< 1 giây`):** Điểm cuối `POST /api/tts/stream` truyền trực tiếp luồng PCM16 48 kHz qua Web Audio API với thời gian ra tiếng đầu tiên (**TTFA**) chỉ **574–835 ms** trên VPS CPU.
- **Nhân bản giọng nói tức thì (3–8 giây mẫu):** Hỗ trợ kéo thả tệp âm thanh hoặc thu âm trực tiếp từ micro trình duyệt, tự động khử nhiễu nền (Denoise), đọc thử nhanh hoặc lưu cố định vào thư viện giọng của máy chủ.
- **Hội thoại đa giọng (Podcast / Bài giảng):** Ghép nhiều nhân vật (bao gồm cả giọng vừa nhân bản) kèm khoảng lặng chuyển lượt tùy chỉnh thành một tệp WAV 48 kHz duy nhất.
- **Tương thích chuẩn OpenAI API:** Hỗ trợ sẵn `GET /v1/models`, `GET /v1/voices`, và `POST /v1/audio/speech` để tích hợp trực tiếp vào các công cụ AI / bài giảng điện tử.

---

## Giao diện trực quan

### 1. Tổng hợp giọng nói, Phát tức thì & Bàn đo sóng âm
Hỗ trợ 25 giọng Việt Nam 3 miền (Bắc – Trung – Nam), chèn biểu cảm (`[cười]`, `[thở dài]`, `[hắng giọng]`), tùy chỉnh thông số lấy mẫu, vẽ sóng âm trực quan, đo hệ số tốc độ **RTF** và lưu lịch sử bản thu trong phiên.

![Tab 1 — Tổng hợp giọng nói EchoAI](docs/images/01-tts-waveform.png)

### 2. Nhân bản giọng nói (Zero-shot Voice Cloning)
Nạp đoạn mẫu 3–8 giây (WAV/MP3/M4A/FLAC/OGG) hoặc thu âm trực tiếp trên web, bật khử nhiễu nền tự động, đọc thử trước khi lưu vào thư viện giọng cá nhân trên VPS.

![Tab 2 — Nhân bản giọng nói EchoAI](docs/images/02-voice-cloning.png)

### 3. Hội thoại đa giọng (Multi-Speaker Conversation)
Xây dựng kịch bản đối thoại nhiều nhân vật với thời gian nghỉ tùy chỉnh giữa các lượt thoại và xuất tệp WAV hoàn chỉnh.

![Tab 3 — Hội thoại đa giọng EchoAI](docs/images/03-conversation.png)

### 4. Giao diện tối ưu cho Điện thoại (Mobile Web App & API Docs)
Thanh tiêu đề gọn 1 dòng (`56px`), thanh điều hướng cố định dưới đáy màn hình (hỗ trợ safe-area iOS/Android), chống auto-zoom iOS (`16px`), vùng bấm `>= 44px`, dải trượt ngang thẻ lọc và trang `/docs` dạng thẻ dọc không tràn ngang.

<p align="center">
  <img src="docs/images/04-mobile-tts.png" alt="EchoAI Mobile — Tổng hợp giọng nói" width="30%" />
  &nbsp;&nbsp;
  <img src="docs/images/05-mobile-clone.png" alt="EchoAI Mobile — Nhân bản giọng nói" width="30%" />
  &nbsp;&nbsp;
  <img src="docs/images/06-mobile-docs.png" alt="EchoAI Mobile — Tài liệu API /docs" width="30%" />
</p>

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    Browser["Trình duyệt Web<br/>(Web Audio API + Waveform)"] -->|HTTPS / HTTP2| Nginx["Nginx Reverse Proxy<br/>(gzip + proxy_buffering off)"]
    Nginx --> Axum["EchoAI Rust Server (axum)<br/>Pre-Gzip UI + ETag + REST/OpenAI API"]
    Axum --> G2P["sea-g2p-rs<br/>(Cache 512 mục, 1-3 ms)"]
    G2P --> Backbone["ONNX Backbone & Acoustic<br/>(AVX2 + FMA, fp32)"]
    Backbone --> Codec["MOSS Audio Codec Decoder<br/>(48 kHz PCM16 Stream / WAV)"]
    Axum -.->|Lazy-load khi clone| Clone["Clone Pipeline<br/>(Denoiser + Speaker + Codec Enc)"]
```

---

## Kết quả đo kiểm hiệu năng trên VPS thực tế

Đo trực tiếp qua HTTPS trên VPS dùng chung **Ubuntu 22.04 · 10 vCPU Intel Xeon E5-2690 v4 @ 2.60 GHz (CPU-only, không GPU)** tại [https://echoai.ktd.edu.vn](https://echoai.ktd.edu.vn):

### Tốc độ tải trang Web

| Chỉ số | Trước tối ưu (`v1.0`) | Sau tối ưu (`v1.3`) | Mức cải thiện |
|---|---:|---:|---|
| Tổng dung lượng tải trang lần đầu | `79.2 KB` | **`23.3 KB`** | **Giảm 70.5%** |
| `/studio.css` (đã gộp bỏ `@import`) | `26.5 KB` | **`5.1 KB`** (`gzip`) | **Giảm 81%** |
| `/app.js` | `41.3 KB` | **`11.3 KB`** (`gzip`) | **Giảm 73%** |
| `/api/voices` | `3.9 KB` | **`0.74 KB`** (`gzip`) | **Giảm 81%** |
| Tải lại có `ETag` (`If-None-Match`) | `200 OK` (`no-cache`) | **`304 Not Modified` (`0 B`)** | Tức thì |
| TTFB trang chủ `/` (kết nối ấm) | — | **`63.7 ms`** | Siêu nhanh |

### Tốc độ suy luận AI & Tài nguyên VPS

| Kịch bản đo | Trước tối ưu (`v1.0`) | Sau tối ưu (`v1.3` AVX2+FMA) | Mức cải thiện |
|---|---|---|---|
| Câu ngắn (`~1.8s` audio) | `1.70s` (`RTF 0.97`) | **`1.51s–1.60s`** (`RTF 0.82–0.91`) | Nhanh hơn **6–15%** |
| Câu trung bình (`~5.6s` audio) | `5.47s` (`RTF 1.01`) | **`4.06s`** (**`RTF 0.71`**) | Nhanh hơn **26–30%** |
| Câu dài (`~13.0s` audio) | `10.68s` (`RTF 0.85`) | **`9.55s`** (**`RTF 0.74`**) | Nhanh hơn **11–13%** |
| **Streaming TTFA** (câu trung bình) | Chờ hết `5,470 ms` | **`574 ms`** (`RTF 0.78`) | **Nhanh hơn 9.5×** tới tiếng đầu |
| **Streaming TTFA** (câu dài) | Chờ hết `10,680 ms` | **`835 ms`** (`RTF 0.87`) | **Nhanh hơn 12.8×** tới tiếng đầu |
| Clone giọng (`clone-preview`) | Eager nặng RAM | **`RTF 0.67–0.70`** (48 kHz WAV) | Lazy-load mượt mà |
| Khởi động sẵn sàng (`/health`) | Nạp toàn bộ 7 model | **`3.78–4.70 giây`** | Nhanh & ổn định |
| RAM lúc rỗi (chỉ TTS) | `1.675 GiB` | **`992 MiB`** | **Tiết kiệm ~700 MiB** |
| Dung lượng Docker Image | — | **`234 MB`** | Nhỏ gọn cho VPS |

---

## Cài đặt & Triển khai nhanh

### Cách 1: Chạy bằng Docker Compose (Khuyên dùng cho VPS Ubuntu)

```bash
git clone https://github.com/niitbeo/echoai.git
cd echoai
mkdir -p data
docker compose up -d --build
```

Sau khi khởi động (~4 giây sau lần tải trọng số ONNX đầu tiên từ Hugging Face), truy cập:
- Giao diện web: `http://127.0.0.1:7860`
- Kiểm tra trạng thái: `curl http://127.0.0.1:7860/health`

> **Lưu ý CPU không có AVX2:** Nếu máy chủ dùng CPU đời rất cũ không hỗ trợ AVX2, build với tham số:
> ```bash
> docker build --build-arg RUST_TARGET_CPU=x86-64 -t echoai:latest .
> ```

### Cách 2: Cấu hình Nginx Reverse Proxy (HTTPS + Streaming)

Tham khảo tệp cấu hình mẫu tại [nginx/echoai.conf](nginx/echoai.conf). Hai thiết lập quan trọng nhất:
- Bật `gzip on;` cho `application/json` (giảm ~80% dung lượng `/api/voices`).
- Bắt buộc tắt `proxy_buffering off;` và `proxy_request_buffering off;` để `/api/tts/stream` phát âm thanh ngay trong `< 1 giây`.

### Cách 3: Chạy trực tiếp từ mã nguồn Rust (macOS / Linux)

Yêu cầu: Rust toolchain (`rustup`) và thư viện `libonnxruntime` (v1.24.4).

```bash
cd rust-studio
RUSTFLAGS="-C target-cpu=native" cargo build --release
ORT_DYLIB_PATH=/path/to/libonnxruntime.so HOST=127.0.0.1 PORT=7860 ./target/release/echoai
```

---

## Biến môi trường cấu hình

| Biến môi trường | Mặc định | Mô tả |
|---|---|---|
| `HOST` | `127.0.0.1` | Địa chỉ lắng nghe (đặt `0.0.0.0` trong Docker) |
| `PORT` | `7860` | Cổng HTTP của máy chủ |
| `VIENEU_HOME` | `~/.vieneu` | Thư mục lưu cache trọng số ONNX, `sea_g2p.bin` và giọng đã nhân bản |
| `VIENEU_AUTOLOAD` | `1` | Tự động nạp động cơ ngay khi khởi chạy |
| `VIENEU_THREADS` | `6` | Số luồng CPU cho mô hình backbone ONNX |
| `VIENEU_ACOUSTIC_THREADS` | `2` | Số luồng CPU cho mô hình acoustic decoder |
| `VIENEU_CODEC_THREADS` | `6` | Số luồng CPU cho bộ giải mã codec 48 kHz |
| `VIENEU_SPIN` | `1` | `1` bật intra-op spinning (nhanh hơn trên Xeon); đặt `0` nếu muốn tiết kiệm CPU khi rỗi |
| `ECHOAI_CORS_ORIGINS` | `*` | Domain web khác được phép gọi API (`*` cho mọi web, hoặc danh sách cách nhau bằng dấu phẩy) |
| `VIENEU_WEB_AUTH` | *(trống)* | Bật Basic Auth cho web UI theo định dạng `user:password` |
| `ECHOAI_API_KEY` | *(trống)* | Bảo vệ `/api/v1/*` và `/v1/*` bằng `Authorization: Bearer <key>` hoặc `X-API-Key: <key>` |

---

## Tích hợp API cho Website khác (CORS sẵn sàng)

- **Trang tài liệu & thử API trực tuyến:** [https://echoai.ktd.edu.vn/docs](https://echoai.ktd.edu.vn/docs)
- **OpenAPI 3.1 Spec:** [https://echoai.ktd.edu.vn/api/openapi.json](https://echoai.ktd.edu.vn/api/openapi.json)
- **Browser JS SDK (nhúng 3 dòng):** [https://echoai.ktd.edu.vn/embed/echoai-sdk.js](https://echoai.ktd.edu.vn/embed/echoai-sdk.js)

### Cách 1: Nhúng SDK 3 dòng vào bất kỳ website nào

```html
<script src="https://echoai.ktd.edu.vn/embed/echoai-sdk.js"></script>
<script>
  const echo = EchoAI.create({ baseUrl: "https://echoai.ktd.edu.vn" });
  // Phát tức thì dưới 1 giây (Stream PCM16 48 kHz)
  echo.stream("Xin chào các bạn sinh viên Đại học Kiến trúc!", { voice: "Ngọc Huyền" });
</script>
```

### Cách 2: Trả về JSON + Base64 (`data_url` phát thẳng trên React / Vue / Next.js)

```js
const resp = await fetch("https://echoai.ktd.edu.vn/api/v1/tts", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "Xin chào từ hệ thống bài giảng trực tuyến!",
    voice: "Ngọc Huyền",
    format: "json",
  }),
});
const data = await resp.json();
new Audio(data.data_url).play();
```

### Cách 3: Nhúng trực tiếp bằng thẻ HTML `<audio>` không cần JS

```html
<audio controls src="https://echoai.ktd.edu.vn/api/v1/tts?voice=Ng%E1%BB%8Dc%20Huy%E1%BB%81n&text=Xin%20ch%C3%A0o"></audio>
```

### Cách 4: Gọi từ Backend (`cURL` / Python / OpenAI SDK)

```bash
# 1) Lấy danh sách giọng (gồm cả giọng đã nhân bản)
curl https://echoai.ktd.edu.vn/api/v1/voices

# 2) Tổng hợp WAV 48 kHz
curl -X POST https://echoai.ktd.edu.vn/api/v1/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "Xin chào các bạn sinh viên Đại học Kiến trúc!", "voice": "Ngọc Huyền"}' \
  --output output.wav

# 3) Nhân bản & lưu hồ sơ giọng mới theo tên người
curl -X POST https://echoai.ktd.edu.vn/api/v1/voices/clone \
  -F "file=@sample_5s.wav" \
  -F "name=Thầy Hùng" \
  -F "denoise=true"

# 4) Chuẩn OpenAI SDK (response_format: wav | pcm | json)
curl -X POST https://echoai.ktd.edu.vn/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "echoai-v3-turbo", "input": "Xin chào từ EchoAI!", "voice": "Hải Đăng"}' \
  --output speech.wav
```

---

## Cấu trúc thư mục

```text
echoai/
├── Dockerfile                # Multi-stage Docker build (Rust builder -> Ubuntu 24.04 + ORT)
├── docker-compose.yml        # Triển khai 1 lệnh cho VPS
├── LICENSE                   # Giấy phép Apache License 2.0
├── NOTICE                    # Ghi nhận bản quyền các thành phần mã nguồn mở
├── nginx/echoai.conf         # Cấu hình Nginx HTTPS + gzip + zero-buffer streaming
├── assets/
│   └── voices_v3_turbo.json  # 25 giọng Việt Nam cài sẵn (nhúng thẳng vào binary)
├── apps/web_ui/              # Giao diện Web Kiến trúc (HTML/CSS/JS thuần, không framework nặng)
├── docs/images/              # Ảnh chụp giao diện thực tế
└── rust-studio/              # Toàn bộ mã nguồn Backend Rust (axum + ort + sea-g2p-rs)
    ├── Cargo.toml
    └── src/
        ├── main.rs           # HTTP server, pre-gzip bundle, ETag, REST/Streaming/OpenAI API
        ├── engine.rs         # Suy luận ONNX, kernel AVX2+FMA, lazy-load clone, streaming
        ├── g2p.rs            # Tích hợp sea-g2p-rs + cache 512 mục
        ├── audio.rs          # Giải mã audio (symphonia), resample (rubato), FFT, WAV encoder
        ├── assets.rs         # Tự tải & quản lý trọng số ONNX + sea_g2p.bin
        └── voices.rs         # Quản lý 25 giọng mặc định và giọng nhân bản của người dùng
```

---

## Bản quyền & Ghi nhận nguồn mở (License & Attribution)

Dự án **EchoAI** được phát hành theo giấy phép **Apache License 2.0** — xem chi tiết tại [LICENSE](LICENSE) và [NOTICE](NOTICE).

EchoAI trân trọng ghi nhận và tuân thủ đầy đủ điều khoản bản quyền của các dự án mã nguồn mở cốt lõi:

- **[VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS)** & **[VieNeu-TTS-v3-Turbo](https://huggingface.co/pnnbao-ump/VieNeu-TTS-v3-Turbo)** của tác giả **Phạm Nguyễn Ngọc Bảo (`pnnbao97`)** — kiến trúc mô hình TTS 48 kHz, trọng số ONNX và 25 giọng mẫu (Apache-2.0).
- **[sea-g2p](https://github.com/pnnbao97/sea-g2p)** của **Phạm Nguyễn Ngọc Bảo (`pnnbao97`)** — bộ chuẩn hóa văn bản và tách âm vị tiếng Việt/Anh viết bằng Rust (Apache-2.0).
- **[MOSS-Audio-Tokenizer-Nano](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano)** của **OpenMOSS-Team** — bộ mã hóa/giải mã âm thanh 48 kHz (Apache-2.0).
- **[ONNX Runtime](https://github.com/microsoft/onnxruntime)** của **Microsoft** (MIT License).

> **Lưu ý sử dụng có trách nhiệm:** Khi sử dụng tính năng nhân bản giọng nói từ tệp mẫu tải lên, người dùng cần có sự đồng ý rõ ràng của chủ sở hữu giọng nói và không sử dụng cho mục đích giả mạo danh tính.
