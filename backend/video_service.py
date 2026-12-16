"""Trích xuất phụ đề nhúng (FFmpeg/FFprobe), nhận dạng giọng nói (faster-whisper) và đọc SRT/VTT/TXT."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MEDIA_EXTENSIONS = {
    ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
    ".mp3", ".m4a", ".wav", ".flac", ".ogg",
    ".srt", ".vtt", ".txt",
}
VIDEO_ONLY_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
AUDIO_ONLY_EXTENSIONS = {".mp3", ".m4a", ".wav", ".flac", ".ogg"}
TEXT_EXTENSIONS = {".srt", ".vtt", ".txt"}

BITMAP_SUB_CODECS = {"hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub", "pgssub"}
_SRT_TIME_RE = re.compile(
    r"(\d{1,2}:)?\d{2}:\d{2}[,.]\d{3}\s*-->\s*(\d{1,2}:)?\d{2}:\d{2}[,.]\d{3}"
)


@dataclass
class Cue:
    text: str
    start: str | None = None
    end: str | None = None


def _fmt_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _norm_ts(raw: str) -> str:
    raw = raw.strip().replace(".", ",")
    if raw.count(":") == 1:
        raw = "00:" + raw
    return raw


def parse_subtitles(content: str, plain_text: bool = False) -> list[Cue]:
    content = content.lstrip("\ufeff").strip()
    if not content:
        raise ValueError("Nội dung lời thoại đang trống.")
    if plain_text:
        cues = [Cue(text=line.strip()) for line in content.splitlines() if line.strip()]
        if not cues:
            raise ValueError("Không có dòng văn bản hợp lệ.")
        return cues

    lines = content.splitlines()
    cues: list[Cue] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.upper().startswith("WEBVTT") or line.startswith("NOTE"):
            i += 1
            continue
        if line.isdigit() and i + 1 < len(lines) and _SRT_TIME_RE.search(lines[i + 1]):
            i += 1
            line = lines[i].strip()
        m = _SRT_TIME_RE.search(line)
        if m:
            parts = line.split("-->")
            start = _norm_ts(parts[0])
            end = _norm_ts(parts[1].strip().split()[0])
            i += 1
            buf = []
            while i < len(lines) and lines[i].strip():
                cleaned_line = re.sub(r"<[^>]+>", "", lines[i]).strip()
                if cleaned_line:
                    buf.append(cleaned_line)
                i += 1
            text = " ".join(buf).strip()
            if text:
                cues.append(Cue(text=text, start=start, end=end))
        else:
            i += 1

    if not cues:
        raise ValueError("Không đọc được mốc thời gian SRT/VTT hợp lệ. Hãy thử chuyển sang chế độ TXT.")
    return cues


def to_srt(cues: list[Cue]) -> str:
    blocks = []
    for idx, cue in enumerate(cues, 1):
        start = cue.start or "00:00:00,000"
        end = cue.end or "00:00:00,000"
        blocks.append(f"{idx}\n{start} --> {end}\n{cue.text}")
    return "\n\n".join(blocks)


def _require_bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(f"Không tìm thấy '{name}'. Hãy cài FFmpeg và thêm vào PATH.")
    return path


def _probe_subtitle_stream(media_path: Path) -> int | None:
    ffprobe = _require_bin("ffprobe")
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "s",
        "-show_entries", "stream=index,codec_name:stream_tags=language",
        "-of", "csv=p=0", str(media_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not res.stdout.strip():
        return None
    candidates: list[tuple[int, str]] = []
    for line in res.stdout.strip().splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 2 or not cols[0].isdigit():
            continue
        idx = int(cols[0])
        codec = cols[1].lower()
        lang = cols[2].lower() if len(cols) > 2 else ""
        if codec in BITMAP_SUB_CODECS:
            continue
        candidates.append((idx, lang))
    if not candidates:
        return None
    for idx, lang in candidates:
        if lang in {"vi", "vie", "vietnamese"}:
            return idx
    return candidates[0][0]


def _extract_embedded_srt(media_path: Path, stream_index: int) -> str:
    ffmpeg = _require_bin("ffmpeg")
    cmd = [
        ffmpeg, "-v", "error", "-i", str(media_path),
        "-map", f"0:{stream_index}", "-f", "srt", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError("Không trích xuất được phụ đề nhúng từ video.")
    return res.stdout


class VideoSubtitleExtractor:
    """Quản lý trích xuất phụ đề nhúng và model faster-whisper (cache theo size)."""

    def __init__(self):
        self._whisper_models: dict[str, object] = {}

    def _get_whisper(self, size: str, device: str = "cpu"):
        key = f"{size}:{device}"
        if key not in self._whisper_models:
            from faster_whisper import WhisperModel
            compute_type = "float16" if device == "cuda" else "int8"
            self._whisper_models[key] = WhisperModel(size, device=device, compute_type=compute_type)
        return self._whisper_models[key]

    def extract(self, file_path: str, method: str = "auto", size: str = "base", device: str = "cpu") -> tuple[list[Cue], str]:
        path = Path(file_path)
        ext = path.suffix.lower()

        if ext in TEXT_EXTENSIONS:
            raw = path.read_text(encoding="utf-8", errors="replace")
            cues = parse_subtitles(raw, plain_text=(ext == ".txt"))
            return cues, f"Đã đọc {len(cues)} đoạn từ tệp {ext.upper()}."

        if method == "auto" and ext in VIDEO_ONLY_EXTENSIONS:
            stream_idx = _probe_subtitle_stream(path)
            if stream_idx is not None:
                srt_text = _extract_embedded_srt(path, stream_idx)
                cues = parse_subtitles(srt_text, plain_text=False)
                return cues, f"Đã lấy {len(cues)} câu phụ đề chữ nhúng (stream #{stream_idx})."

        if ext not in VIDEO_ONLY_EXTENSIONS | AUDIO_ONLY_EXTENSIONS:
            raise ValueError("Định dạng tệp không được hỗ trợ.")

        _require_bin("ffmpeg")
        model = self._get_whisper(size, device=device)
        segments, _info = model.transcribe(str(path), language="vi", vad_filter=True)
        cues = [
            Cue(text=seg.text.strip(), start=_fmt_ts(seg.start), end=_fmt_ts(seg.end))
            for seg in segments if seg.text.strip()
        ]
        if not cues:
            raise ValueError("Không nhận dạng được lời nói nào trong tệp media.")
        return cues, f"Đã nhận dạng giọng nói bằng Whisper ({size}): {len(cues)} đoạn."
