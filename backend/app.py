"""Flask API cho giao diện React phân tích cảm xúc phản hồi sinh viên (UIT-VSFC, PhoBERT)."""

import argparse
import csv
from io import StringIO
import socket
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from sentiment_service import DEFAULT_CHECKPOINT, SentimentService
from video_service import MEDIA_EXTENSIONS, VideoSubtitleExtractor, parse_subtitles, to_srt

MAX_BATCH = 1000
MAX_CHARS = 5000
DIST_DIR = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def create_app(service: SentimentService) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024**3
    app.json.ensure_ascii = False
    extractor = VideoSubtitleExtractor()

    @app.errorhandler(Exception)
    def handle_error(error):
        if isinstance(error, HTTPException):
            return jsonify(error=error.description), error.code
        if isinstance(error, (ValueError, RuntimeError)):
            return jsonify(error=str(error)), 400
        app.logger.exception("Lỗi xử lý")
        return jsonify(error=f"Lỗi máy chủ: {error}"), 500

    @app.get("/api/status")
    def status():
        return jsonify(service.status())

    @app.post("/api/reload")
    def reload_model():
        if service.state == "error":
            service.state = "idle"
        service.start_loading()
        return jsonify(service.status())

    @app.post("/api/hf-login")
    def hf_login():
        """Lưu Hugging Face token của người dùng (repo PhoBERT bị gated) rồi nạp lại mô hình."""
        token = str((request.get_json(silent=True) or {}).get("token", "")).strip()
        if not token.startswith("hf_"):
            raise ValueError("Token Hugging Face phải bắt đầu bằng 'hf_'.")
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)
        if service.state != "loading":
            service.state = "idle"
        service.start_loading()
        return jsonify(service.status())

    def read_texts():
        body = request.get_json(silent=True) or {}
        if isinstance(body.get("text"), str):
            texts = [body["text"]]
        elif isinstance(body.get("texts"), list) and all(isinstance(t, str) for t in body["texts"]):
            texts = body["texts"]
        else:
            raise ValueError("Gửi JSON có trường 'text' (chuỗi) hoặc 'texts' (danh sách chuỗi).")
        if not texts:
            raise ValueError("Danh sách câu rỗng.")
        if len(texts) > MAX_BATCH:
            raise ValueError(f"Tối đa {MAX_BATCH} câu mỗi lần.")
        if any(len(t) > MAX_CHARS for t in texts):
            raise ValueError(f"Mỗi câu tối đa {MAX_CHARS} ký tự.")
        return texts

    @app.post("/api/predict")
    def predict():
        texts = read_texts()
        if service.state != "ready":
            return jsonify(error="Mô hình chưa sẵn sàng: " + service.message), 503
        results = service.predict(texts)
        if len(texts) == 1 and "text" in (request.get_json(silent=True) or {}):
            result = results[0]
            if result.get("error"):
                return jsonify(error=result["error"]), 400
            return jsonify(result)
        counts = {"negative": 0, "neutral": 0, "positive": 0}
        errors = 0
        for r in results:
            if r.get("error"):
                errors += 1
            else:
                counts[r["sentiment_key"]] += 1
        return jsonify(results=results, counts=counts, errors=errors)

    @app.post("/api/subtitles")
    def extract_subtitles():
        method = request.form.get("method", "auto")
        size = request.form.get("size", "base")
        if method not in {"auto", "asr"} or size not in {"base", "small"}:
            raise ValueError("Chế độ lấy phụ đề không hợp lệ.")
        uploaded = request.files.get("file")
        if uploaded is None or not uploaded.filename:
            raise ValueError("Hãy chọn tệp video, audio hoặc phụ đề trước khi gửi.")
        ext = Path(uploaded.filename).suffix.lower()
        if ext not in MEDIA_EXTENSIONS:
            raise ValueError("Định dạng chưa hỗ trợ. Chọn video (.mp4/.mkv/.mov/...), audio (.mp3/.wav/...) hoặc .srt/.vtt/.txt.")
        with TemporaryDirectory(prefix="sentiment_media_") as folder:
            media_path = Path(folder) / ("media" + ext)
            uploaded.save(media_path)
            if not media_path.stat().st_size:
                raise ValueError("Tệp đã chọn không có nội dung.")
            dev = "cuda" if service.device.type == "cuda" else "cpu"
            cues, message = extractor.extract(str(media_path), method=method, size=size, device=dev)
        timed = cues[0].start is not None
        return jsonify(
            text=to_srt(cues) if timed else "\n".join(c.text for c in cues),
            format="srt" if timed else "txt",
            count=len(cues),
            message=message,
        )

    @app.post("/api/analyze")
    def analyze_cues():
        body = request.get_json(silent=True) or {}
        raw_text = body.get("text")
        fmt = body.get("format", "txt")
        if not isinstance(raw_text, str):
            raise ValueError("Thiếu nội dung lời thoại trong trường 'text'.")
        if fmt not in {"srt", "txt"}:
            raise ValueError("Định dạng phải là 'srt' hoặc 'txt'.")
        if service.state != "ready":
            return jsonify(error="Mô hình chưa sẵn sàng: " + service.message), 503

        cues = parse_subtitles(raw_text, plain_text=(fmt == "txt"))
        preds = service.predict([c.text for c in cues])
        results = []
        counts = {"negative": 0, "neutral": 0, "positive": 0}
        errors = 0
        for idx, (cue, pred) in enumerate(zip(cues, preds), 1):
            row = {
                **pred,
                "index": idx,
                "start": cue.start,
                "end": cue.end,
            }
            results.append(row)
            if row.get("error"):
                errors += 1
            else:
                counts[row["sentiment_key"]] += 1

        out = StringIO()
        fields = ["stt", "start", "end", "sentence_raw", "sentiment", "confidence",
                  "prob_negative", "prob_neutral", "prob_positive", "error"]
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        for r in results:
            probs = r.get("probabilities") or {}
            text_val = r.get("sentence_raw") or ""
            err_val = r.get("error") or ""
            if text_val.lstrip().startswith(("=", "+", "-", "@")):
                text_val = "'" + text_val
            if err_val.lstrip().startswith(("=", "+", "-", "@")):
                err_val = "'" + err_val
            writer.writerow({
                "stt": r["index"],
                "start": r.get("start") or "",
                "end": r.get("end") or "",
                "sentence_raw": text_val,
                "sentiment": r.get("sentiment") or "",
                "confidence": f"{r['confidence']:.4f}" if r.get("confidence") is not None else "",
                "prob_negative": f"{probs['negative']:.4f}" if "negative" in probs else "",
                "prob_neutral": f"{probs['neutral']:.4f}" if "neutral" in probs else "",
                "prob_positive": f"{probs['positive']:.4f}" if "positive" in probs else "",
                "error": err_val,
            })
        return jsonify(results=results, counts=counts, errors=errors, csv="\ufeff" + out.getvalue())

    # Phục vụ bản build của React (npm run build) nếu có — dùng được mà không cần Vite dev server.
    @app.get("/")
    @app.get("/<path:path>")
    def frontend(path=""):
        if not DIST_DIR.is_dir():
            return ("Backend đang chạy. Mở giao diện React tại http://localhost:5173 "
                    "(hoặc chạy 'npm run build' trong frontend để Flask phục vụ trực tiếp)."), 200
        target = DIST_DIR / path
        if path and target.is_file():
            return send_from_directory(DIST_DIR, path)
        return send_from_directory(DIST_DIR, "index.html")

    return app


def port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if port_in_use(args.host, args.port):
        raise SystemExit(f"[loi] Cong {args.port} dang bi ung dung khac dung. "
                         f"Doi BACKEND_PORT trong run.bat (hoac --port).")
    service = SentimentService(args.checkpoint)
    service.start_loading()  # Nạp nền; API /api/status báo tiến trình cho giao diện.
    app = create_app(service)
    print(f" * Backend: http://{args.host}:{args.port}", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
