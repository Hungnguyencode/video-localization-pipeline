# RUN_DEMO.md

# Hướng dẫn chạy demo Video Localization Pipeline

Tài liệu này hướng dẫn từng bước để người mới có thể tự chạy demo project **Video Localization Pipeline**: từ chuẩn bị môi trường, lấy API key, chạy Streamlit, xử lý một video, chạy batch, dùng FPT.AI/Gemini/Hugging Face và xử lý lỗi thường gặp.

---

## 1. Mục tiêu buổi demo

Khi demo, cần cho người xem thấy hệ thống có thể:

1. nhận video local hoặc YouTube URL,
2. trích audio từ video,
3. nhận dạng giọng nói thành transcript có timestamp,
4. dịch transcript sang tiếng Việt,
5. dùng glossary/domain để bản dịch tự nhiên hơn,
6. cho người dùng chỉnh sửa segment trước khi render,
7. gán speaker/voice/rate,
8. tạo giọng đọc tiếng Việt,
9. căn chỉnh audio theo timeline,
10. render video Việt hoá,
11. xuất video, SRT, transcript JSON và report đánh giá.

---

## 2. Checklist trước khi demo

Trước khi vào lớp hoặc trình bày chính thức, nên kiểm tra các mục sau:

- [ ] Đã cài Python 3.10+.
- [ ] Đã cài FFmpeg và FFprobe.
- [ ] `ffmpeg -version` chạy được.
- [ ] `ffprobe -version` chạy được.
- [ ] Đã tạo virtual environment.
- [ ] Đã cài `requirements.txt`.
- [ ] Đã tạo file `.env`.
- [ ] Đã có `GEMINI_API_KEY`.
- [ ] Nếu dùng FPT.AI: đã có `FPT_AI_API_KEY`.
- [ ] Nếu dùng Phase 3 diarization: đã có `HF_TOKEN` và đã accept model pyannote.
- [ ] Đã chuẩn bị video demo ngắn.
- [ ] Đã chạy thử ít nhất một lần để cache model/API.
- [ ] Đã có video output dự phòng trong `data/output`.

---

## 3. Chuẩn bị API key

Project có 3 loại key/token:

| Key/token | Bắt buộc khi nào? | Ghi chú |
|---|---|---|
| `GEMINI_API_KEY` | Bắt buộc để dịch bằng Gemini | Cần cho bước transcript + dịch |
| `FPT_AI_API_KEY` | Chỉ cần nếu dùng FPT.AI TTS | Không có vẫn dùng được Edge TTS |
| `HF_TOKEN` | Chỉ cần nếu dùng pyannote diarization | Cần accept model trên Hugging Face |

---

## 4. Cách lấy Gemini API key

### 4.1. Tạo key

1. Mở trình duyệt và truy cập:

```text
https://aistudio.google.com/
```

2. Đăng nhập bằng tài khoản Google.
3. Vào trang API keys:

```text
https://aistudio.google.com/api-keys
```

4. Chọn **Create API key**.
5. Chọn project có sẵn hoặc tạo/import project mới.
6. Copy API key.

### 4.2. Thêm key vào project

Tạo file `.env` ở thư mục gốc project, sau đó thêm:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4.3. Lưu ý khi dùng Gemini

- Không commit `.env`.
- Không gửi API key cho người khác.
- Không hard-code API key trong file Python.
- Nếu chạy batch nhiều video, cần chú ý quota và giới hạn request.
- Nếu lỗi API key, tắt Streamlit rồi chạy lại sau khi sửa `.env`.

---

## 5. Cách lấy FPT.AI API key

FPT.AI dùng để tạo giọng đọc tiếng Việt tự nhiên hơn. Đây là phần tùy chọn. Nếu không có FPT.AI key, demo vẫn chạy bằng Edge TTS.

### 5.1. Tạo tài khoản và project

1. Truy cập:

```text
https://console.fpt.ai/
```

2. Đăng ký hoặc đăng nhập bằng FPT ID.
3. Tạo project mới nếu chưa có.
4. Trong danh sách API, bật **Text to Speech**.
5. Tạo API key cho project.
6. Copy API key.

### 5.2. Thêm key vào `.env`

```env
FPT_AI_API_KEY=your_fpt_ai_api_key_here
```

### 5.3. Lưu ý khi demo với FPT.AI

- FPT.AI tạo audio không luôn có ngay lập tức, có thể cần chờ.
- Không nên dùng Full-auto FPT cho video dài nếu cần demo nhanh.
- Nếu muốn demo ổn định, hãy dùng Edge TTS để render nhanh trước.
- Nếu muốn so sánh chất lượng giọng, dùng FPT.AI cho video ngắn.
- Nên bật fallback sang Edge:

```env
FPT_FALLBACK_TO_EDGE=1
FPT_FALLBACK_EDGE_VOICE=vi-VN-HoaiMyNeural
```

---

## 6. Cách lấy Hugging Face token và accept model pyannote

Hugging Face token chỉ cần khi chạy **Phase 3 diarization** để tự nhận diện speaker bằng pyannote.

### 6.1. Tạo Hugging Face token

1. Truy cập:

```text
https://huggingface.co/
```

2. Đăng nhập hoặc tạo tài khoản.
3. Vào:

```text
https://huggingface.co/settings/tokens
```

4. Chọn **New token**.
5. Chọn role `read`, hoặc fine-grained token có quyền đọc model pyannote.
6. Copy token.
7. Thêm vào `.env`:

```env
HF_TOKEN=your_hugging_face_token_here
```

### 6.2. Accept model pyannote

pyannote là gated model. Bạn cần tự bấm chấp nhận điều kiện sử dụng trên Hugging Face.

Mở một trong các link sau:

```text
https://huggingface.co/pyannote/speaker-diarization-3.1
```

hoặc:

```text
https://huggingface.co/pyannote/speaker-diarization-community-1
```

Sau đó:

1. Đăng nhập đúng tài khoản Hugging Face đã tạo token.
2. Bấm nút **Agree and access repository** hoặc nút chấp nhận điều kiện tương tự.
3. Chờ hệ thống cấp quyền.
4. Quay lại project và chạy lại app.

### 6.3. Cài thêm dependency cho diarization

```bash
pip install -r requirements-diarization.txt
```

### 6.4. Khi nào không cần Hugging Face?

Không cần `HF_TOKEN` nếu bạn:

- chỉ chạy transcript + dịch,
- chỉ dùng Edge/FPT TTS,
- không chạy Phase 3 diarization,
- chỉ gán speaker thủ công bằng UI.

---

## 7. Tạo file `.env` hoàn chỉnh

Ở thư mục gốc project, tạo file `.env`:

```env
# Bắt buộc cho dịch Gemini
GEMINI_API_KEY=your_gemini_api_key_here

# Tùy chọn cho FPT.AI TTS
FPT_AI_API_KEY=your_fpt_ai_api_key_here

# Tùy chọn cho Phase 3 pyannote diarization
HF_TOKEN=your_hugging_face_token_here

# FPT/Edge fallback
FPT_MAX_WAIT_SEC=45
FPT_MAX_RETRIES=1
FPT_CHUNK_CHARS=90
FPT_MIN_CHUNK_CHARS=35
FPT_FALLBACK_TO_EDGE=1
FPT_FALLBACK_EDGE_VOICE=vi-VN-HoaiMyNeural
EDGE_MAX_RETRIES=8

# Kiểm tra chất lượng TTS segment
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

Nếu không dùng FPT.AI hoặc Hugging Face, có thể để trống hoặc xoá 2 dòng đó. Tuy nhiên `GEMINI_API_KEY` nên có để demo đúng pipeline dịch Gemini.

---

## 8. Cài đặt môi trường

### 8.1. Clone hoặc mở project

Nếu clone từ GitHub:

```bash
git clone https://github.com/Hungnguyencode/video-localization-pipeline.git
cd video-localization-pipeline
```

Nếu nhận file zip:

1. Giải nén project.
2. Mở terminal tại thư mục gốc project.

### 8.2. Tạo virtual environment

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

### 8.3. Cài dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu dùng Phase 3 pyannote:

```bash
pip install -r requirements-diarization.txt
```

### 8.4. Cài PyTorch

Nếu máy chưa có PyTorch:

CPU-only:

```bash
pip install torch torchvision torchaudio
```

CUDA 12.1 ví dụ:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Nên kiểm tra lệnh cài mới nhất tại:

```text
https://pytorch.org/get-started/locally/
```

### 8.5. Cài FFmpeg và FFprobe

Kiểm tra trước:

```bash
ffmpeg -version
ffprobe -version
```

Nếu báo không tìm thấy:

- Windows: tải FFmpeg, giải nén, thêm thư mục `bin` vào PATH.
- macOS: có thể dùng `brew install ffmpeg`.
- Ubuntu/Debian: có thể dùng `sudo apt install ffmpeg`.

Sau khi cài, mở terminal mới và kiểm tra lại.

---

## 9. Chạy Streamlit app

Tại thư mục gốc project, chạy:

```bash
streamlit run app/streamlit_app.py
```

Mở trình duyệt:

```text
http://localhost:8501
```

Nếu app mở được, bạn sẽ thấy giao diện **Video Localization Pipeline**.

---

## 10. Quy trình demo một video

### Bước 1: Chọn glossary/domain

Ở phần **0. Cấu hình dịch và glossary**:

1. Chọn lĩnh vực video:
   - Chung
   - Nấu ăn
   - Giáo dục
   - Tin tức
   - Công nghệ / AI
2. Kiểm tra glossary files đang dùng.
3. Nếu cần, nhập quick replacements.

Ví dụ quick replacements:

```text
13.000 => mười ba nghìn
Middle East => Trung Đông
airlines => các hãng hàng không
```

### Bước 2: Chọn nguồn video

Mở tab **Render 1 video**.

Có 2 cách:

#### Cách A: Upload video local

1. Chọn **Upload file local**.
2. Upload video ngắn.
3. Kiểm tra app hiển thị video preview.

#### Cách B: YouTube URL

1. Chọn **YouTube URL**.
2. Dán link YouTube.
3. Bấm tải video.
4. Chờ app tải video xong.

### Bước 3: Tạo transcript + bản dịch

Bấm:

```text
Bước 1: Tạo transcript + dịch
```

Hệ thống sẽ chạy:

```text
Video → audio → Faster-Whisper ASR → merge segment → Gemini translation → bilingual JSON
```

Sau khi xong, app sẽ hiển thị bảng chỉnh sửa.

### Bước 4: Kiểm tra bảng dịch

Mở tab **Bảng dịch**.

Kiểm tra các cột quan trọng:

| Cột | Ý nghĩa |
|---|---|
| `segment_id` | ID segment |
| `start`, `end` | Timestamp |
| `duration` | Thời lượng segment |
| `tts_risk` | Mức rủi ro TTS dài/quá nhanh |
| `speaker_role` | Vai trò speaker |
| `voice_label` | Giọng đọc |
| `rate_label` | Tốc độ đọc |
| `source_text` | Câu gốc |
| `raw_vi_text` | Bản dịch thô |
| `vi_text` | Bản cuối dùng để TTS |

Có thể sửa trực tiếp `vi_text`, `speaker_role`, `voice_label`, `rate_label`.

### Bước 5: Sửa/tách/gộp/phân vai

Mở tab **Sửa / tách / phân vai**.

Các thao tác thường dùng:

- Áp dụng gợi ý Speaker A/B.
- Nhập range Speaker B, ví dụ:

```text
2,4,8-10
```

- Gán voice hàng loạt.
- Gộp các segment bị cắt cụt.
- Tách segment quá dài.
- Nghe thử TTS cho một segment.

### Bước 6: Kiểm tra chất lượng

Mở tab **Kiểm tra chất lượng**.

Nếu có cảnh báo:

- Segment quá dài → tách segment.
- TTS quá dài → rút gọn câu hoặc tăng rate.
- Thiếu dấu câu → thêm dấu chấm, hỏi, chấm than.
- Câu cắt cụt → gộp với segment sau.

Có thể bấm:

```text
Tự động tách các segment quá dài
```

Sau đó kiểm tra lại bảng editor.

### Bước 7: Tạo lồng tiếng/video

Mở tab **Tạo lồng tiếng/video**.

Chọn:

1. Giọng mặc định.
2. Cách dùng giọng khi render.
3. Tốc độ mặc định.
4. Bật/tắt auto rate.
5. Bật/tắt auto-fix alignment.
6. Chọn audio mode:
   - Thay audio gốc bằng giọng Việt.
   - Giữ âm gốc nhỏ + chèn giọng Việt.
   - Giữ nguyên audio gốc + chỉ chèn phụ đề tiếng Việt.
7. Chọn có burn subtitle vào video hay không.

Nếu còn cảnh báo, tick:

```text
Vẫn render dù còn lỗi/cảnh báo
```

chỉ khi bạn chấp nhận render thử.

### Bước 8: Render video

Bấm:

```text
Bước 2: Tạo video từ bản đã chỉnh
```

Hệ thống sẽ:

1. lưu bilingual JSON đã chỉnh,
2. tạo TTS từng segment,
3. build dubbed audio,
4. render video,
5. tạo alignment report,
6. tạo demo report HTML/JSON.

### Bước 9: Tải output

Sau khi render xong, phần **Kết quả đầu ra** sẽ hiển thị:

- video đầu ra,
- nút tải video,
- nút tải `.srt`,
- nút tải transcript JSON,
- nút tải report JSON,
- nút tải report HTML,
- nút tải alignment JSON/CSV.

---

## 11. Quy trình demo Batch

Mở tab:

```text
Render nhiều video (Batch)
```

### 11.1. Chọn nguồn batch

Có 3 lựa chọn:

| Nguồn | Mô tả |
|---|---|
| Upload local | Upload nhiều video local |
| YouTube URL | Dán nhiều link YouTube, mỗi dòng một link |
| Local + YouTube | Kết hợp cả hai |

### 11.2. Chọn chế độ batch

| Mode | Khi nào dùng? |
|---|---|
| Prepare only | Muốn tạo transcript + bản dịch trước |
| Prepare + Preview | Khuyến nghị cho demo, vì có thể kiểm tra trước khi render |
| Full-auto Edge | Muốn render nhanh nhiều video bằng Edge |
| Full-auto FPT | Chỉ dùng khi đã kiểm tra quota FPT.AI |

Khuyến nghị demo:

```text
Prepare + Preview → kiểm tra segment → Render từng video
```

Cách này an toàn hơn Full-auto, vì vẫn có bước kiểm tra thủ công.

### 11.3. Render từng video trong batch

Sau khi prepare xong:

1. Mở từng video trong phần preview.
2. Kiểm tra speaker/voice/rate.
3. Nếu cần, sửa range Speaker B.
4. Bấm **Render video này**.

Hoặc bấm:

```text
Render tất cả video đã chuẩn bị
```

nếu đã kiểm tra xong.

---

## 12. Demo Phase 3 diarization

Phase 3 dùng để thử tự phân biệt speaker bằng audio.

### 12.1. Điều kiện

- Đã cài `requirements-diarization.txt`.
- Đã có `HF_TOKEN`.
- Đã accept model pyannote trên Hugging Face.
- Máy có đủ tài nguyên để tải/chạy model.

### 12.2. Cách chạy trong UI

Trong tab **Sửa / tách / phân vai**, mở:

```text
Phase 3 — Diarization thật/local experiment
```

Chọn:

- Engine: Auto hoặc Pyannote only.
- Max speaker: 2 hoặc 3.
- Device: auto/cpu/cuda.
- Bật/tắt tách segment nếu dính 2 người.

Bấm:

```text
Chạy Phase 3 diarization và áp vào bảng
```

Nếu lỗi pyannote, thử engine `Acoustic fallback demo` để vẫn minh hoạ được flow.

---

## 13. File output cần chỉ cho người xem

Sau khi render xong, có thể mở các file sau để trình bày:

| File | Ý nghĩa |
|---|---|
| `data/output/*_vi_dubbed.mp4` | Video Việt hoá cuối cùng |
| `data/output/*_vi.srt` | Phụ đề tiếng Việt |
| `data/transcripts/*_bilingual*.json` | Transcript song ngữ |
| `data/output/*_demo_report.html` | Báo cáo HTML dễ mở bằng trình duyệt |
| `data/output/*_demo_report.json` | Báo cáo JSON |
| `data/output/*_tts_alignment_report.csv` | Bảng đo lệch audio/phụ đề |
| `data/output/*_tts_alignment_report.json` | Report alignment dạng JSON |

---

## 14. Kịch bản thuyết trình demo gợi ý

Có thể nói theo flow sau:

1. “Đây là hệ thống Việt hoá video giáo dục bằng pipeline dữ liệu.”
2. “Đầu vào là video local hoặc YouTube URL.”
3. “Hệ thống trích audio bằng FFmpeg.”
4. “Sau đó dùng Faster-Whisper để nhận dạng giọng nói và tạo timestamp.”
5. “Transcript được dịch sang tiếng Việt bằng Gemini, có glossary theo lĩnh vực.”
6. “Người dùng có thể chỉnh sửa bản dịch, tách/gộp segment, gán speaker và chọn voice.”
7. “Hệ thống dùng Edge TTS hoặc FPT.AI để tạo giọng đọc tiếng Việt.”
8. “Audio được căn theo timestamp để không lệch timeline.”
9. “Cuối cùng hệ thống xuất video Việt hoá, phụ đề SRT, transcript JSON và report.”
10. “Report giúp đánh giá số segment, cảnh báo chất lượng và độ lệch audio/phụ đề.”

---

## 15. Cách chạy nhanh cho buổi demo

Nếu chỉ có ít thời gian, làm theo thứ tự này:

```bash
venv\Scripts\activate
streamlit run app/streamlit_app.py
```

Trong UI:

1. Chọn domain **Giáo dục** hoặc **Chung**.
2. Upload video demo ngắn.
3. Bấm **Bước 1: Tạo transcript + dịch**.
4. Sửa 1-2 segment để chứng minh human-in-the-loop.
5. Chọn Edge Hoài My hoặc Nam Minh.
6. Bật auto rate và auto-fix alignment.
7. Render video.
8. Tải video + SRT + report HTML.

---

## 16. Troubleshooting nhanh

### 16.1. Streamlit không chạy

Thử:

```bash
pip install streamlit
streamlit run app/streamlit_app.py
```

Kiểm tra đang ở thư mục gốc project chưa.

### 16.2. Lỗi thiếu Gemini key

Thông báo thường gặp:

```text
Thiếu GEMINI_API_KEY trong file .env
```

Cách sửa:

1. Mở `.env`.
2. Thêm:

```env
GEMINI_API_KEY=your_real_key
```

3. Tắt app và chạy lại.

### 16.3. Lỗi FFmpeg not found

Kiểm tra:

```bash
ffmpeg -version
ffprobe -version
```

Nếu lỗi, cài FFmpeg và thêm vào PATH.

### 16.4. YouTube download lỗi

Có thể do:

- link private,
- link bị giới hạn khu vực,
- mạng yếu,
- `yt-dlp` cũ.

Thử cập nhật:

```bash
pip install -U yt-dlp
```

Hoặc dùng upload file local để demo ổn định hơn.

### 16.5. FPT.AI chậm hoặc lỗi

Cách xử lý:

- Chuyển sang Edge TTS.
- Kiểm tra `FPT_AI_API_KEY`.
- Không dùng Full-auto FPT với video dài.
- Bật fallback:

```env
FPT_FALLBACK_TO_EDGE=1
```

### 16.6. Hugging Face/pyannote lỗi 403

Nguyên nhân thường là:

- chưa có `HF_TOKEN`,
- token không có quyền đọc,
- chưa accept model pyannote,
- đăng nhập sai tài khoản khi accept model.

Cách sửa:

1. Kiểm tra token ở `.env`.
2. Vào `https://huggingface.co/settings/tokens` kiểm tra token.
3. Vào trang model pyannote và accept điều kiện.
4. Chạy lại Streamlit.

### 16.7. TTS bị đè audio hoặc nói quá nhanh

Cách xử lý:

- Tách segment dài.
- Rút gọn câu tiếng Việt.
- Bật auto rate.
- Bật auto-fix alignment.
- Kiểm tra alignment CSV.

### 16.8. Video output không thấy phụ đề

Kiểm tra:

- Có bật burn subtitle không?
- Nếu không burn, hãy tải file `.srt` riêng.
- Kiểm tra mode `subtitle_only` nếu chỉ muốn giữ audio gốc.

### 16.9. App vẫn dùng key/config cũ

Do Streamlit đang cache session. Cách xử lý:

1. Dừng app bằng `Ctrl + C`.
2. Đóng terminal cũ.
3. Mở terminal mới.
4. Activate venv.
5. Chạy lại app.

---

## 17. Gợi ý chuẩn bị trước ngày nộp/demo

Nên chuẩn bị trước:

- Một video gốc ngắn.
- Một video đã render thành công.
- Một file SRT output.
- Một file transcript JSON.
- Một file report HTML.
- Một screenshot giao diện Streamlit.
- Một bảng alignment CSV để minh hoạ đánh giá chất lượng.

Nếu mạng yếu hoặc API lỗi trong lúc demo, có thể mở output đã render sẵn để trình bày pipeline và kết quả.

---

## 18. Tóm tắt lệnh thường dùng

```bash
# 1. Tạo venv
python -m venv venv

# 2. Kích hoạt venv trên Windows
venv\Scripts\activate

# 3. Kích hoạt venv trên macOS/Linux
source venv/bin/activate

# 4. Cài dependency
pip install -r requirements.txt

# 5. Cài dependency diarization tùy chọn
pip install -r requirements-diarization.txt

# 6. Chạy app
streamlit run app/streamlit_app.py

# 7. Kiểm tra ffmpeg
ffmpeg -version
ffprobe -version

# 8. Cập nhật yt-dlp nếu tải YouTube lỗi
pip install -U yt-dlp
```

---

## 19. Ghi chú bảo mật

- Không public `.env`.
- Không đưa API key vào slide/report/code.
- Không commit video/audio output nặng.
- Nếu key bị lộ, revoke hoặc tạo key mới.
- Khi nộp project, chỉ nộp `.env.example`, không nộp `.env` thật.

---

## 20. Kết quả demo kỳ vọng

Sau khi chạy thành công, người dùng nhận được:

1. video Việt hoá,
2. phụ đề `.srt`,
3. transcript song ngữ JSON,
4. audio TTS từng segment,
5. audio dub tổng,
6. alignment report JSON/CSV,
7. demo report HTML/JSON.

Đây là đủ để trình bày phần **Chương 3: Thử nghiệm, đánh giá và nhận xét** trong báo cáo môn học.
