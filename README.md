# Ứng dụng phân tích cảm xúc phản hồi sinh viên (React + Flask)

Phiên bản có giao diện của `Sentiment_analyst_refactored.ipynb`: PhoBERT fine-tune (checkpoint `model/best.pt`) chạy trong Flask, giao diện React (Vite).

```
A/
├── run.bat                 ← chạy cái này: mở backend + frontend + trình duyệt
├── model/best.pt           ← checkpoint đã train
├── backend/
│   ├── app.py              ← Flask API (cổng 5055)
│   ├── sentiment_service.py← pipeline suy luận giống notebook
│   ├── requirements.txt
│   └── resources/          ← VnCoreNLP, cache tokenizer PhoBERT (tự tải)
└── frontend/               ← React + Vite (cổng 5173, proxy /api → Flask)
```

## Chạy

Nhấp đúp **`run.bat`**. Script sẽ:

1. Dùng Python trong `backend\.venv`, nếu chưa có thì dùng `sentiment_web\.venv` (đã cài sẵn torch/transformers/py_vncorenlp); không có cả hai thì tự tạo `backend\.venv` và cài `requirements.txt`.
2. Chạy `npm install` lần đầu cho frontend.
3. Mở 2 cửa sổ: **Backend - Flask** và **Frontend - Vite**, rồi mở http://127.0.0.1:5173.

Đóng 2 cửa sổ đó để dừng. Đổi cổng bằng `BACKEND_PORT` / `FRONTEND_PORT` ở đầu `run.bat`.

Yêu cầu: Python 3.10–3.12 64-bit, Node.js 18+, **Java 64-bit** (đã có `C:\Program Files\Java\jre1.8.0_491`, backend tự tìm JAVA_HOME).

## Lần đầu: tokenizer PhoBERT (bắt buộc một lần)

`best.pt` chứa đủ trọng số, nhưng **không** kèm tokenizer (`vocab.txt`, `bpe.codes`). Repo `vinai/phobert-base` trên Hugging Face yêu cầu đăng nhập, nên cần một trong các cách:

- **Trong giao diện**: bấm vào huy hiệu trạng thái → dán Hugging Face token (`hf_...`, quyền Read) → *Lưu & nạp*. Trước đó vào https://huggingface.co/vinai/phobert-base bấm đồng ý điều khoản.
- **Dòng lệnh**: `sentiment_web\.venv\Scripts\hf.exe auth login` rồi chạy lại `run.bat`.
- **Thủ công**: chép `vocab.txt`, `bpe.codes` (và `config.json` nếu có) vào `backend\resources\phobert\`.

Sau khi tải, tokenizer được lưu ở `backend\resources\phobert_cache` nên lần sau chạy offline được.

## Tính năng

- **Văn bản**: phân tích một nhận xét (Tiêu cực / Trung tính / Tích cực), xác suất 3 lớp, xem từng bước tiền xử lý (làm sạch → tách từ VnCoreNLP → số token).
- **Video / Phụ đề**: tải video (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.m4v`), âm thanh (`.mp3`, `.m4a`, `.wav`, `.flac`, `.ogg`) hoặc `.srt`/`.vtt`/`.txt`; tự động lấy phụ đề nhúng (FFmpeg) hoặc nhận dạng giọng nói tiếng Việt (Whisper `base`/`small`), xem video trực tiếp, bấm vào dòng kết quả để tua tới đúng đoạn, xuất CSV.
- **Hàng loạt**: dán nhiều dòng hoặc tải `.txt` / `.csv` (chọn cột văn bản), thống kê tỷ lệ, lọc theo nhãn, xuất CSV.
- **Lịch sử**: lưu trên trình duyệt.

## API

| Phương thức | Đường dẫn | Mô tả |
| --- | --- | --- |
| GET | `/api/status` | Trạng thái nạp mô hình, thông tin checkpoint |
| POST | `/api/predict` | `{"text": "..."}` → 1 kết quả; `{"texts": [...]}` → danh sách + thống kê |
| POST | `/api/subtitles` | Upload `file` + `method=auto\|asr` + `size=base\|small` → trích xuất SRT/TXT |
| POST | `/api/analyze` | `{"text": "...", "format": "srt"\|"txt"}` → phân tích theo từng đoạn + CSV |
| POST | `/api/reload` | Nạp lại mô hình |
| POST | `/api/hf-login` | `{"token": "hf_..."}` lưu token HF rồi nạp lại |

Nếu đã `npm run build` trong `frontend`, Flask phục vụ luôn giao diện tại http://127.0.0.1:5055.
