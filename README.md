# Video Localization Pipeline

> Pipeline Việt hoá video giáo dục bằng **dịch phụ đề** và **lồng tiếng tự động**.  
> Hệ thống nhận video local hoặc YouTube URL, tạo transcript, dịch sang tiếng Việt, cho phép chỉnh sửa segment, tạo giọng đọc tiếng Việt và render video đầu ra.

---

## 1. Mục tiêu project

Project này được xây dựng để tự động hoá quy trình Việt hoá video, đặc biệt phù hợp với video giáo dục, video hướng dẫn, video tin tức ngắn hoặc video thuyết trình.

Thay vì làm thủ công các bước:

1. nghe video,
2. chép lời,
3. dịch phụ đề,
4. chỉnh câu dịch,
5. tạo giọng đọc,
6. ghép audio vào video,
7. xuất video và báo cáo,

hệ thống gom toàn bộ thành một pipeline có giao diện Streamlit dễ demo:

```text
Video gốc
→ Trích audio
→ ASR nhận dạng giọng nói
→ Tạo transcript theo timestamp
→ Merge segment
→ Dịch sang tiếng Việt bằng Gemini
→ Hậu xử lý tiếng Việt bằng glossary/domain
→ Người dùng kiểm tra, sửa bản dịch, gán speaker/voice
→ Tạo TTS tiếng Việt bằng Edge TTS hoặc FPT.AI
→ Căn chỉnh audio theo timestamp
→ Render video Việt hoá
→ Xuất video, SRT, JSON, audio, HTML/JSON report
```

---

## 2. Tính năng chính

### 2.1. Nhập video

- Upload video local: `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`.
- Tải video từ YouTube URL bằng `yt-dlp`.
- Hỗ trợ chạy một video hoặc nhiều video theo batch.

### 2.2. Nhận dạng giọng nói

- Dùng `faster-whisper` để chuyển audio thành transcript.
- Tự chọn CPU/GPU theo môi trường.
- Có cơ chế fallback CPU nếu CUDA lỗi.
- Kết quả ASR gồm `start`, `end`, `text` cho từng segment.

### 2.3. Dịch phụ đề sang tiếng Việt

- Dùng Gemini API để dịch transcript tiếng Anh sang tiếng Việt.
- Có cache dịch để tránh gọi API lại khi demo.
- Có context-aware translation để dịch tự nhiên hơn theo ngữ cảnh.
- Có glossary theo lĩnh vực:
  - Chung
  - Nấu ăn
  - Giáo dục
  - Tin tức
  - Công nghệ / AI
- Có quick replacement để người dùng thêm từ thay thế nhanh cho từng video.

### 2.4. Human-in-the-loop editor

Sau khi tạo transcript và bản dịch, người dùng có thể kiểm tra và chỉnh sửa trước khi render:

- Xem bảng song ngữ: source text, raw Vietnamese, final Vietnamese.
- Sửa câu dịch cuối cùng dùng cho TTS.
- Gộp segment bị cắt cụt.
- Tách segment quá dài.
- Gán speaker role: Speaker A, Speaker B, Speaker C.
- Chọn voice cho từng speaker hoặc từng segment.
- Chọn tốc độ đọc cho từng segment.
- Nghe thử audio TTS của một segment.
- Kiểm tra cảnh báo chất lượng trước khi xuất video.

### 2.5. TTS tiếng Việt

Hệ thống hỗ trợ nhiều provider TTS:

| Provider | Vai trò |
|---|---|
| Edge TTS | Mặc định, miễn phí, phù hợp chạy demo nhanh |
| FPT.AI TTS | Giọng Việt tự nhiên hơn, cần API key và có thể tốn quota |

Các giọng phổ biến:

- Edge - Nữ Việt Nam - Hoài My
- Edge - Nam Việt Nam - Nam Minh
- FPT - Nữ Bắc - Ban Mai
- FPT - Nam Bắc - Lê Minh
- FPT - Nữ Bắc - Thu Minh
- FPT - Nữ Nam - Linh San
- FPT - Nam Trung - Gia Huy

### 2.6. Render video

Có 3 chế độ audio:

| Chế độ | Mô tả |
|---|---|
| `replace` | Thay audio gốc bằng giọng Việt |
| `mix_low_original` | Giữ audio gốc nhỏ và chèn giọng Việt |
| `subtitle_only` | Giữ nguyên audio gốc, chỉ chèn phụ đề tiếng Việt |

Có thể chọn:

- burn subtitle trực tiếp vào video,
- xuất file `.srt` riêng,
- chỉnh font, cỡ chữ, outline, margin phụ đề,
- giới hạn số ký tự mỗi dòng phụ đề.

### 2.7. Kiểm tra chất lượng

Hệ thống có quality checker để phát hiện:

- segment quá dài,
- câu dịch quá dài so với thời lượng segment,
- TTS risk cao,
- thiếu dấu kết thúc câu,
- câu có vẻ bị cắt cụt,
- số bị tách sai định dạng,
- source text có thể bị cắt giữa câu.

### 2.8. Alignment report

Sau khi tạo TTS, hệ thống đo độ lệch giữa:

- thời lượng subtitle segment,
- thời lượng audio TTS thực tế.

Kết quả được xuất ra:

- `*_tts_alignment_report.json`
- `*_tts_alignment_report.csv`

Nếu bật auto-fix alignment, hệ thống có thể tự tăng rate cho segment có TTS dài hơn subtitle rồi render lại video cuối.

### 2.9. Batch processing

Tab Batch hỗ trợ chạy nhiều video theo các chế độ:

| Mode | Mô tả |
|---|---|
| Prepare only | Tạo transcript + dịch, chưa render |
| Prepare + Preview | Tạo transcript + dịch + auto split/fit + xem preview, chưa render |
| Full-auto Edge | Tự động render bằng Edge TTS |
| Full-auto FPT | Tự động render bằng FPT.AI, có cảnh báo tốn quota |

### 2.10. Phase 3 diarization

Phase 3 là phần thử nghiệm gán speaker thật/local:

- Nếu có `pyannote.audio` và `HF_TOKEN`, hệ thống thử dùng pyannote.
- Nếu không đủ điều kiện, hệ thống fallback sang acoustic demo.
- Chức năng này không bắt buộc để chạy demo cơ bản.

---

## 3. Kiến trúc project

```text
video-localization-pipeline/
├── app/
│   └── streamlit_app.py              # UI Streamlit chính
├── configs/
│   ├── config.yaml                   # Cấu hình pipeline
│   └── glossaries/                   # Glossary theo lĩnh vực
│       ├── common_vi.yaml
│       ├── cooking_vi.yaml
│       ├── education_vi.yaml
│       ├── news_vi.yaml
│       └── technology_vi.yaml
├── data/
│   ├── input/                        # Video đầu vào
│   ├── audio/                        # Audio trích xuất từ video
│   ├── transcripts/                  # Transcript JSON song ngữ
│   ├── subtitles/                    # File phụ đề SRT
│   ├── tts_segments/                 # Audio TTS từng segment
│   └── output/                       # Video, report, audio đầu ra
├── scripts/
│   └── batch_process.py              # Script batch CLI
├── src/
│   ├── alignment/                    # Căn chỉnh TTS/audio và report lệch
│   ├── asr/                          # Faster-Whisper ASR
│   ├── audio/                        # Trích audio bằng FFmpeg
│   ├── batch/                        # Batch processor
│   ├── ingest/                       # Local video, YouTube downloader
│   ├── speaker/                      # Gợi ý speaker và diarization
│   ├── subtitle/                     # Tạo và xử lý subtitle
│   ├── translation/                  # Gemini translator, glossary, postprocess
│   ├── tts/                          # Edge TTS, FPT.AI TTS, voice profiles
│   ├── utils/                        # Config, IO, media helpers
│   └── video_render/                 # Render video bằng FFmpeg
├── main_pipeline.py                  # Orchestrator chính
├── requirements.txt                  # Dependencies chính
├── requirements-diarization.txt      # Dependencies tùy chọn cho pyannote
├── .env.example                      # Mẫu biến môi trường
├── README.md
└── RUN_DEMO.md
```

---

## 4. Công nghệ sử dụng

| Nhóm | Công nghệ |
|---|---|
| UI | Streamlit |
| ASR | faster-whisper, PyTorch |
| Dịch | Gemini API, google-genai, google-generativeai |
| TTS | edge-tts, FPT.AI Text to Speech |
| Diarization tùy chọn | pyannote.audio, Hugging Face token |
| Video/audio | FFmpeg, FFprobe, pydub |
| Subtitle | srt |
| Data | JSON, CSV, YAML |
| Batch | Python CLI + Streamlit batch tab |

---

## 5. Yêu cầu hệ thống

### 5.1. Phần mềm bắt buộc

- Python từ 3.10 trở lên.
- FFmpeg và FFprobe đã được thêm vào PATH.
- Git, nếu clone repo từ GitHub.
- Trình duyệt web để mở Streamlit.

Kiểm tra FFmpeg:

```bash
ffmpeg -version
ffprobe -version
```

Nếu một trong hai lệnh không chạy được, cần cài FFmpeg và thêm vào PATH trước khi chạy app.

### 5.2. Phần cứng khuyến nghị

- CPU vẫn chạy được demo cơ bản.
- GPU NVIDIA giúp ASR nhanh hơn.
- RAM nên từ 8GB trở lên.
- Với video dài, nên cắt video demo còn 1-3 phút để tránh chờ lâu.

---

## 6. API key cần chuẩn bị

Project có 3 loại key/token. Không phải cái nào cũng bắt buộc trong mọi trường hợp.

| Key/token | Bắt buộc? | Dùng để làm gì |
|---|---:|---|
| `GEMINI_API_KEY` | Có | Dịch transcript sang tiếng Việt bằng Gemini |
| `FPT_AI_API_KEY` | Không bắt buộc | Dùng giọng FPT.AI TTS. Nếu thiếu, vẫn có thể dùng Edge TTS |
| `HF_TOKEN` | Không bắt buộc | Dùng cho Phase 3 diarization với pyannote/Hugging Face |

Tạo file `.env` ở thư mục gốc project:

```env
# Gemini: bắt buộc để dịch bằng Gemini
GEMINI_API_KEY=your_gemini_api_key_here

# FPT.AI: tùy chọn, chỉ cần nếu muốn dùng giọng FPT.AI
FPT_AI_API_KEY=your_fpt_ai_api_key_here

# Hugging Face: tùy chọn, chỉ cần nếu chạy Phase 3 pyannote diarization
HF_TOKEN=your_hugging_face_token_here

# Cấu hình FPT/Edge fallback
FPT_MAX_WAIT_SEC=45
FPT_MAX_RETRIES=1
FPT_CHUNK_CHARS=90
FPT_MIN_CHUNK_CHARS=35
FPT_FALLBACK_TO_EDGE=1
FPT_FALLBACK_EDGE_VOICE=vi-VN-HoaiMyNeural
EDGE_MAX_RETRIES=8

# Kiểm tra TTS audio
TTS_VALIDATE_TARGET_DURATION=1
TTS_MIN_TARGET_RATIO=0.25
TTS_MIN_AUDIO_MS=450
TTS_MIN_NONSILENT_MS=250
TTS_SILENCE_THRESH_DB=-45

# Căn chỉnh audio
AUDIO_ALIGN_STRICT_TIMELINE=1
AUDIO_ALIGN_MAX_SPEEDUP=1.65
AUDIO_ALIGN_PADDING_MS=30
AUDIO_ALIGN_MIN_GAP_MS=20
AUDIO_ALIGN_TRIM_SILENCE=1
```

Không commit file `.env` lên GitHub.

---

## 7. Cách lấy Gemini API key

1. Truy cập Google AI Studio: `https://aistudio.google.com/`.
2. Đăng nhập bằng tài khoản Google.
3. Vào trang API keys: `https://aistudio.google.com/api-keys`.
4. Chọn **Create API key**.
5. Nếu được yêu cầu chọn project, tạo project mới hoặc import Google Cloud project có sẵn.
6. Copy key vừa tạo.
7. Dán vào `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Lưu ý:

- Chỉ nên dùng một biến `GEMINI_API_KEY` hoặc `GOOGLE_API_KEY`; project này dùng `GEMINI_API_KEY`.
- Không hard-code key vào code.
- Nên giới hạn API key trong Google Cloud Console nếu dùng lâu dài.
- Theo dõi quota/billing khi chạy nhiều video.

---

## 8. Cách lấy FPT.AI API key

FPT.AI key chỉ cần khi muốn dùng giọng FPT.AI. Nếu không có, project vẫn chạy được bằng Edge TTS.

1. Truy cập FPT.AI Console: `https://console.fpt.ai/`.
2. Tạo hoặc đăng nhập tài khoản FPT ID.
3. Tạo một project mới nếu chưa có.
4. Kích hoạt dịch vụ **Text to Speech**.
5. Tạo API key cho project.
6. Copy API key.
7. Dán vào `.env`:

```env
FPT_AI_API_KEY=your_fpt_ai_api_key_here
```

Lưu ý:

- FPT.AI có thể mất vài giây đến vài phút để tạo file audio tùy độ dài text.
- Chế độ Full-auto FPT trong batch có thể tốn quota nhanh.
- Khi demo, nên ưu tiên Edge TTS để chạy nhanh, chỉ dùng FPT.AI cho đoạn/video ngắn nếu cần so sánh chất lượng giọng.

---

## 9. Cách lấy Hugging Face token và accept model pyannote

Token Hugging Face chỉ cần khi dùng Phase 3 diarization thật bằng pyannote.

### 9.1. Tạo Hugging Face token

1. Truy cập: `https://huggingface.co/`.
2. Đăng nhập hoặc tạo tài khoản.
3. Vào Settings → Access Tokens: `https://huggingface.co/settings/tokens`.
4. Chọn **New token**.
5. Chọn role `read` hoặc fine-grained token có quyền đọc model cần dùng.
6. Copy token.
7. Dán vào `.env`:

```env
HF_TOKEN=your_hugging_face_token_here
```

### 9.2. Accept model pyannote

pyannote là gated model, nên chỉ có token thôi chưa đủ. Bạn cần mở trang model và chấp nhận điều kiện sử dụng.

Có thể dùng một trong các model sau, tùy code/config của bạn:

- `https://huggingface.co/pyannote/speaker-diarization-3.1`
- hoặc model community mới hơn nếu bạn chuyển config: `https://huggingface.co/pyannote/speaker-diarization-community-1`

Các bước:

1. Mở link model trên Hugging Face.
2. Đăng nhập đúng tài khoản đã tạo token.
3. Bấm **Agree and access repository** hoặc nút chấp nhận điều kiện tương tự.
4. Chờ quyền truy cập được cấp.
5. Chạy lại app.

Nếu chưa accept model, Phase 3 thường báo lỗi kiểu:

```text
403 Client Error
Access to model pyannote/... is restricted
```

---

## 10. Cài đặt project

### 10.1. Clone repo

```bash
git clone https://github.com/Hungnguyencode/video-localization-pipeline.git
cd video-localization-pipeline
```

Nếu bạn nhận code qua file zip thì giải nén rồi mở terminal ở thư mục gốc project.

### 10.2. Tạo virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 10.3. Cài dependencies chính

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 10.4. Cài PyTorch

Nếu máy chưa có PyTorch hoặc muốn dùng GPU, cài theo hướng dẫn chính thức tại:

```text
https://pytorch.org/get-started/locally/
```

Ví dụ CUDA 12.1:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

CPU-only:

```bash
pip install torch torchvision torchaudio
```

### 10.5. Cài dependencies diarization tùy chọn

Chỉ cần nếu dùng Phase 3 pyannote:

```bash
pip install -r requirements-diarization.txt
```

---

## 11. Chạy ứng dụng

```bash
streamlit run app/streamlit_app.py
```

Sau đó mở trình duyệt tại:

```text
http://localhost:8501
```

---

## 12. Quy trình sử dụng nhanh

### Render một video

1. Mở tab **Render 1 video**.
2. Chọn domain/glossary.
3. Upload video hoặc nhập YouTube URL.
4. Bấm **Bước 1: Tạo transcript + dịch**.
5. Kiểm tra bảng dịch.
6. Sửa segment nếu cần.
7. Gán speaker/voice/rate nếu cần.
8. Mở tab **Kiểm tra chất lượng**.
9. Sửa các cảnh báo nặng.
10. Mở tab **Tạo lồng tiếng/video**.
11. Chọn voice, rate, audio mode, subtitle mode.
12. Bấm **Bước 2: Tạo video từ bản đã chỉnh**.
13. Tải video, SRT, JSON, report.

### Render nhiều video

1. Mở tab **Render nhiều video (Batch)**.
2. Chọn nguồn batch: Upload local, YouTube URL hoặc cả hai.
3. Chọn batch mode.
4. Với demo, nên dùng **Prepare + Preview** trước.
5. Kiểm tra preview từng video.
6. Render từng video hoặc render tất cả.
7. Tải summary JSON/CSV và file đầu ra.

---

## 13. Output của hệ thống

Các file thường nằm trong `data/output`, `data/transcripts`, `data/subtitles`, `data/tts_segments`.

| Output | Mô tả |
|---|---|
| `*_vi_dubbed.mp4` | Video đã Việt hoá |
| `*_vi.srt` | Phụ đề tiếng Việt |
| `*_bilingual*.json` | Transcript song ngữ có timestamp |
| `*_demo_report.json` | Báo cáo demo dạng JSON |
| `*_demo_report.html` | Báo cáo demo dạng HTML |
| `*_tts_alignment_report.json` | Báo cáo lệch audio/phụ đề |
| `*_tts_alignment_report.csv` | Bảng lệch audio/phụ đề |
| `data/tts_segments/...` | Audio TTS từng segment |
| `*_vi_dubbed.wav` | Audio tiếng Việt tổng đã căn timeline |

---

## 14. Lưu ý bảo mật

- Không push `.env` lên GitHub.
- Không chụp màn hình để lộ API key khi demo.
- Nếu lỡ public key, hãy revoke/reset key ngay.
- Không đưa video/audio nặng lên GitHub.
- Dữ liệu trong `data/` nên được gitignore, chỉ giữ `.gitkeep` nếu cần giữ cấu trúc thư mục.

---

## 15. Troubleshooting

### Lỗi thiếu `GEMINI_API_KEY`

```text
RuntimeError: Thiếu GEMINI_API_KEY trong file .env
```

Cách xử lý:

1. Kiểm tra file `.env` nằm đúng thư mục gốc project.
2. Kiểm tra có dòng:

```env
GEMINI_API_KEY=your_real_key
```

3. Tắt Streamlit rồi chạy lại.

### Lỗi FFmpeg/FFprobe not found

Cách xử lý:

1. Cài FFmpeg.
2. Thêm thư mục chứa `ffmpeg.exe` và `ffprobe.exe` vào PATH.
3. Mở terminal mới.
4. Kiểm tra:

```bash
ffmpeg -version
ffprobe -version
```

### FPT.AI không tạo audio hoặc chờ quá lâu

Cách xử lý:

- Dùng Edge TTS khi demo nhanh.
- Kiểm tra `FPT_AI_API_KEY`.
- Giảm độ dài video demo.
- Không bật Full-auto FPT cho nhiều video nếu chưa kiểm tra quota.
- Bật fallback Edge bằng:

```env
FPT_FALLBACK_TO_EDGE=1
```

### pyannote báo lỗi 403/gated model

Cách xử lý:

1. Kiểm tra `HF_TOKEN` trong `.env`.
2. Kiểm tra token có quyền đọc.
3. Vào trang model pyannote trên Hugging Face.
4. Bấm accept/agree điều kiện sử dụng.
5. Chạy lại app.

### TTS bị dài, audio đè nhau

Cách xử lý:

- Bật auto rate.
- Bật auto-fix alignment.
- Tách segment quá dài.
- Rút gọn câu tiếng Việt.
- Kiểm tra file alignment CSV.

### Streamlit vẫn dùng config/key cũ

Cách xử lý:

- Tắt terminal đang chạy Streamlit.
- Mở terminal mới.
- Kích hoạt lại venv.
- Chạy lại:

```bash
streamlit run app/streamlit_app.py
```

---

## 16. Gợi ý demo nhanh

Để demo ổn định trước lớp:

- Dùng video ngắn 30 giây đến 2 phút.
- Dùng Edge TTS trước để tránh chờ FPT.AI.
- Chạy thử bước transcript + dịch trước giờ demo để cache sẵn.
- Chuẩn bị sẵn một video đã render để dự phòng.
- Không bật Phase 3 pyannote nếu máy chưa tải model hoặc mạng yếu.
- Luôn kiểm tra tab Quality trước khi render.

---

## 17. License

MIT License.
