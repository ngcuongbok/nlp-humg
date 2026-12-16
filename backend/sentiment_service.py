"""Suy luận cảm xúc tiếng Việt theo đúng pipeline trong Sentiment_analyst_refactored.ipynb.

NFC -> bỏ mã tên -> khôi phục mã dấu câu -> gộp khoảng trắng -> VnCoreNLP (giữ emoji)
-> PhoBERT tokenizer -> PhoBertSentiment (cls/mean pooling) -> softmax 3 lớp.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
RESOURCES_DIR = BASE_DIR / "resources"
DEFAULT_CHECKPOINT = PROJECT_DIR / "model" / "best.pt"
VNCORE_DIR = RESOURCES_DIR / "vncorenlp"
PHOBERT_LOCAL_DIR = RESOURCES_DIR / "phobert"          # Đặt thủ công config.json, vocab.txt, bpe.codes ở đây nếu muốn.
PHOBERT_CACHE_DIR = RESOURCES_DIR / "phobert_cache"
PHOBERT_REPO = "vinai/phobert-base"

LABEL_KEYS = ["negative", "neutral", "positive"]
LABEL_VI = {0: "Tiêu cực", 1: "Trung tính", 2: "Tích cực"}

EMOJI_PATTERN = r"\b(?:colon[a-z]+|t_t)\b"
PUNCT_MAP = {"doubledot": ":", "dotdotdot": "...", "vdotv": "vân vân"}

VNCORE_FILES = ["VnCoreNLP-1.2.jar", "models/wordsegmenter/vi-vocab", "models/wordsegmenter/wordsegmenter.rdr"]
VNCORE_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
TOKENIZER_REQUIRED = ("vocab.txt", "bpe.codes")
TOKENIZER_OPTIONAL = ("config.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.json")

# Kiến trúc chuẩn của PhoBERT-base, dùng khi không có config.json (trọng số đã nằm đủ trong best.pt).
PHOBERT_BASE_CONFIG = dict(
    vocab_size=64001, hidden_size=768, num_hidden_layers=12, num_attention_heads=12,
    intermediate_size=3072, hidden_act="gelu", hidden_dropout_prob=0.1,
    attention_probs_dropout_prob=0.1, max_position_embeddings=258, type_vocab_size=1,
    initializer_range=0.02, layer_norm_eps=1e-05, pad_token_id=1, bos_token_id=0,
    eos_token_id=2, tokenizer_class="PhobertTokenizer",
)


# --------------------------------------------------------------------------- tiền xử lý
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Nhận xét phải là chuỗi văn bản.")
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = re.sub(r"\bw+zjwz\d+\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"\b(?:doubledot|dotdotdot|vdotv)\b",
                     lambda m: PUNCT_MAP[m.group().lower()], cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("Câu nhận xét rỗng sau làm sạch; hãy nhập câu có nội dung.")
    if re.search(r"\b\w*wzj\w*\b", cleaned, flags=re.I):
        raise ValueError("Câu còn mã tên chưa nhận diện (chứa 'wzj'); hãy rà lại trước khi suy luận.")
    return cleaned


# --------------------------------------------------------------------------- mô hình
class PhoBertSentiment(nn.Module):
    def __init__(self, pooling, encoder, dropout=0.1, cls_id=0, sep_id=2):
        super().__init__()
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling phải là cls hoặc mean")
        self.pooling = pooling
        self.encoder = encoder
        self.cls_id, self.sep_id = cls_id, sep_id
        hidden = encoder.config.hidden_size
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.Tanh(),
                                        nn.Dropout(dropout), nn.Linear(hidden, 3))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, input_ids, attention_mask, special_tokens_mask=None, token_type_ids=None):
        inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            inputs["token_type_ids"] = token_type_ids
        hidden = self.encoder(**inputs).last_hidden_state
        if self.pooling == "cls":
            pooled = hidden[:, 0, :]
        else:
            mask = attention_mask.bool()
            if special_tokens_mask is not None:
                mask = mask & ~special_tokens_mask.bool()
            else:
                mask = mask & input_ids.ne(self.cls_id) & input_ids.ne(self.sep_id)
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
        logits = self.classifier(pooled)
        return {"logits": logits, "probabilities": self.softmax(logits)}


# --------------------------------------------------------------------------- tiện ích môi trường
def find_java_home() -> str | None:
    """Tìm JVM 64-bit (jvm.dll/libjvm) để pyjnius khởi động VnCoreNLP."""
    def has_jvm(home: Path) -> bool:
        return any((home / sub).is_file() for sub in (
            "bin/server/jvm.dll", "jre/bin/server/jvm.dll", "lib/server/libjvm.so",
            "jre/lib/amd64/server/libjvm.so", "lib/server/libjvm.dylib"))

    env = os.environ.get("JAVA_HOME")
    if env and has_jvm(Path(env)):
        return env
    java = shutil.which("java")
    if java:
        home = Path(java).resolve().parents[1]
        if has_jvm(home):
            return str(home)
    roots = [Path(p) for p in (r"C:\Program Files\Java", r"C:\Program Files\Eclipse Adoptium",
                               r"C:\Program Files\Microsoft", r"C:\Program Files\Zulu",
                               r"C:\Program Files\Amazon Corretto", r"C:\Program Files\BellSoft")]
    for root in roots:
        if root.is_dir():
            for child in sorted(root.iterdir(), reverse=True):
                if has_jvm(child):
                    return str(child)
    for extra in (Path(r"C:\Program Files\Android\Android Studio\jbr"),):
        if has_jvm(extra):
            return str(extra)
    return None


def ensure_vncorenlp(log) -> Path:
    missing = [f for f in VNCORE_FILES if not (VNCORE_DIR / f).is_file() or not (VNCORE_DIR / f).stat().st_size]
    for name in missing:
        target = VNCORE_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        log(f"Đang tải VnCoreNLP: {name}")
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(VNCORE_URL + name, tmp)
        tmp.replace(target)
    return VNCORE_DIR


def resolve_tokenizer_dir(config: dict, log) -> Path:
    """Tìm thư mục tokenizer PhoBERT: thư mục local -> cache HF -> tải (cần đăng nhập HF vì repo bị gated)."""
    if all((PHOBERT_LOCAL_DIR / f).is_file() for f in TOKENIZER_REQUIRED):
        return PHOBERT_LOCAL_DIR
    from huggingface_hub import snapshot_download
    revision = config.get("resolved_snapshot")
    repo = config.get("checkpoint", PHOBERT_REPO)
    patterns = list(TOKENIZER_REQUIRED + TOKENIZER_OPTIONAL)
    for local_only in (True, False):
        try:
            if not local_only:
                log("Đang tải tokenizer PhoBERT từ Hugging Face...")
            path = Path(snapshot_download(repo_id=repo, revision=revision, cache_dir=str(PHOBERT_CACHE_DIR),
                                          allow_patterns=patterns, local_files_only=local_only))
            if all((path / f).is_file() for f in TOKENIZER_REQUIRED):
                return path
        except Exception as error:  # noqa: BLE001
            if not local_only:
                raise RuntimeError(
                    "Không lấy được tokenizer PhoBERT (repo vinai/phobert-base yêu cầu đăng nhập). "
                    "Cách xử lý: (1) vào https://huggingface.co/vinai/phobert-base bấm đồng ý điều khoản, "
                    "(2) chạy 'hf auth login' (hoặc đặt biến HF_TOKEN) rồi khởi động lại; hoặc chép "
                    f"vocab.txt, bpe.codes, config.json vào {PHOBERT_LOCAL_DIR}. Chi tiết: {type(error).__name__}"
                ) from error
    raise RuntimeError("Snapshot PhoBERT thiếu vocab.txt hoặc bpe.codes.")


# --------------------------------------------------------------------------- dịch vụ
class SentimentService:
    """Mọi thao tác JVM/torch chạy trên một luồng worker duy nhất để an toàn với pyjnius."""

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT):
        self.checkpoint = Path(checkpoint)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sentiment")
        self.lock = threading.Lock()
        self.state = "idle"
        self.message = "Chưa nạp mô hình."
        self.logs: list[str] = []
        self.info: dict = {}
        self.segmenter = None
        self.tokenizer = None
        self.model = None
        self.ov_model = None
        self.ov_output = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = 256

    # ---- trạng thái
    def _log(self, text: str):
        print("[sentiment]", text, flush=True)
        with self.lock:
            self.message = text
            self.logs = (self.logs + [time.strftime("%H:%M:%S ") + text])[-30:]

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "ready": self.state == "ready", "message": self.message,
                    "logs": list(self.logs), "info": dict(self.info)}

    # ---- nạp
    def start_loading(self):
        with self.lock:
            if self.state in {"loading", "ready"}:
                return
            self.state = "loading"
        self.worker.submit(self._load_safe)

    def _load_safe(self):
        try:
            self._load()
            with self.lock:
                self.state = "ready"
            self._log("Mô hình sẵn sàng.")
        except Exception as error:  # noqa: BLE001
            with self.lock:
                self.state = "error"
            self._log(f"Lỗi nạp mô hình: {error}")

    def _load(self):
        import json
        from transformers import AutoConfig, AutoModel, AutoTokenizer, RobertaConfig

        ov_xml = self.checkpoint.with_name("best_ov.xml")
        ov_meta_path = ov_xml.with_suffix(".json")
        use_openvino = False
        if self.device.type == "cpu" and ov_xml.is_file() and ov_meta_path.is_file():
            try:
                import openvino as ov
                use_openvino = True
            except ImportError:
                ov = None

        if use_openvino:
            self._log(f"Đang đọc cấu hình OpenVINO ({ov_xml.name})...")
            meta = json.loads(ov_meta_path.read_text(encoding="utf-8"))
            config = {
                "pooling": meta["pooling"],
                "dropout": meta.get("dropout"),
                "learning_rate": meta.get("learning_rate"),
                "batch_size": meta.get("batch_size"),
                "max_length": meta.get("max_length", 256),
                "resolved_snapshot": meta.get("resolved_snapshot"),
                "checkpoint": meta.get("checkpoint_repo", PHOBERT_REPO),
            }
            payload = {"best_epoch": meta.get("best_epoch"), "best_val_macro_f1": meta.get("best_val_macro_f1")}
        else:
            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"Không thấy checkpoint {self.checkpoint}")
            self._log(f"Đang đọc checkpoint {self.checkpoint.name}...")
            payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            config = payload["config"]

            # Nếu best.pt có kèm inference_assets (bản notebook mới) thì giải nén ra thư mục local.
            assets = payload.get("inference_assets") or {}
            if assets and not all((PHOBERT_LOCAL_DIR / f).is_file() for f in TOKENIZER_REQUIRED):
                PHOBERT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)
                for name, data in assets.items():
                    (PHOBERT_LOCAL_DIR / name).write_bytes(data)

        self.max_length = int(config.get("max_length", 256))

        if self.segmenter is None:
            self._log("Đang chuẩn bị VnCoreNLP (tách từ)...")
            ensure_vncorenlp(self._log)
            java_home = find_java_home()
            if not java_home:
                raise RuntimeError("Không tìm thấy Java 64-bit. Cài JDK/JRE 64-bit và đặt JAVA_HOME.")
            os.environ["JAVA_HOME"] = java_home
            import py_vncorenlp
            cwd = os.getcwd()
            try:
                self.segmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORE_DIR))
            finally:
                os.chdir(cwd)

        self._log("Đang nạp tokenizer PhoBERT...")
        tok_dir = resolve_tokenizer_dir(config, self._log)
        self.tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=False, local_files_only=True)
        self.tokenizer.padding_side = "right"

        if use_openvino:
            self._log("Đang biên dịch mô hình OpenVINO (CPU)...")
            compiled = ov.Core().compile_model(str(ov_xml), "CPU")
            self.ov_model = compiled
            self.ov_output = compiled.output(0)
            self.model = None
            runtime_label = f"OpenVINO {ov.__version__.split('-')[0]}"
        else:
            self._log("Đang dựng PhoBERT và nạp trọng số fine-tune...")
            if (tok_dir / "config.json").is_file():
                enc_config = AutoConfig.from_pretrained(str(tok_dir), local_files_only=True)
            else:
                enc_config = RobertaConfig(**PHOBERT_BASE_CONFIG)
            encoder = AutoModel.from_config(enc_config, add_pooling_layer=False)
            model = PhoBertSentiment(config["pooling"], encoder, dropout=config.get("dropout", 0.1),
                                     cls_id=self.tokenizer.cls_token_id, sep_id=self.tokenizer.sep_token_id)
            state = payload["model_state"]
            state = {k: v for k, v in state.items() if not k.endswith("position_ids")}
            missing, unexpected = model.load_state_dict(state, strict=False)
            missing = [k for k in missing if not k.endswith("position_ids")]
            if missing or unexpected:
                raise RuntimeError(f"Trọng số không khớp kiến trúc. Thiếu: {missing[:5]} Thừa: {unexpected[:5]}")
            self.model = model.to(self.device).eval()
            self.ov_model = None
            self.ov_output = None
            runtime_label = "PyTorch"
            del state

        with self.lock:
            self.info = {
                "checkpoint": str(ov_xml if use_openvino else self.checkpoint),
                "runtime": runtime_label,
                "pooling": config["pooling"],
                "dropout": config.get("dropout"), "learning_rate": config.get("learning_rate"),
                "batch_size": config.get("batch_size"), "max_length": self.max_length,
                "best_epoch": payload.get("best_epoch"),
                "best_val_macro_f1": payload.get("best_val_macro_f1"),
                "device": str(self.device), "labels": LABEL_VI,
            }
        del payload

    # ---- suy luận
    def _segment(self, text: str) -> str:
        parts = []
        for part in re.split(f"({EMOJI_PATTERN})", text, flags=re.I):
            if not part.strip():
                continue
            parts.append(part if re.fullmatch(EMOJI_PATTERN, part, flags=re.I)
                         else " ".join(self.segmenter.word_segment(part)))
        return " ".join(parts)

    def _predict_many(self, texts: list[str]) -> list[dict]:
        results: list[dict | None] = [None] * len(texts)
        prepared = []
        for i, raw in enumerate(texts):
            try:
                cleaned = clean_text(raw)
                segmented = self._segment(cleaned)
                if not segmented.strip():
                    raise ValueError("Không còn nội dung sau nối từ.")
                prepared.append((i, raw, cleaned, segmented))
            except ValueError as error:
                results[i] = {"index": i, "sentence_raw": raw, "error": str(error)}

        batch_size = 16
        for start in range(0, len(prepared), batch_size):
            chunk = prepared[start:start + batch_size]
            segs = [c[3] for c in chunk]
            full_lens = [len(ids) for ids in self.tokenizer(segs, truncation=False, padding=False)["input_ids"]]
            enc = self.tokenizer(segs, truncation=True, max_length=self.max_length, padding=True,
                                 return_attention_mask=True, return_special_tokens_mask=True,
                                 return_token_type_ids=False, return_tensors="pt")
            if self.ov_model is not None:
                ov_inputs = {k: v.numpy() for k, v in enc.items()}
                probs = self.ov_model(ov_inputs)[self.ov_output].astype(np.float64)
            else:
                enc = enc.to(self.device)
                with torch.inference_mode():
                    probs = self.model(**enc)["probabilities"].float().cpu().numpy().astype(np.float64)
            for (i, raw, cleaned, segmented), p, n_tok in zip(chunk, probs, full_lens):
                p = p / p.sum()
                pid = int(p.argmax())
                results[i] = {
                    "index": i, "sentence_raw": raw, "sentence_clean": cleaned,
                    "sentence_segmented": segmented, "sentiment_id": pid,
                    "sentiment_key": LABEL_KEYS[pid], "sentiment": LABEL_VI[pid],
                    "probabilities": {k: float(p[j]) for j, k in enumerate(LABEL_KEYS)},
                    "confidence": float(p[pid]),
                    "emoji_tokens": re.findall(EMOJI_PATTERN, cleaned, flags=re.I),
                    "review_punctuation": bool(re.search(r"\b(?:dot|fraction)\b", cleaned, flags=re.I)),
                    "tokens_before_truncation": n_tok, "was_truncated": n_tok > self.max_length,
                    "error": None,
                }
        return results  # type: ignore[return-value]

    def predict(self, texts: list[str]) -> list[dict]:
        if self.state != "ready":
            raise RuntimeError("Mô hình chưa sẵn sàng: " + self.message)
        return self.worker.submit(self._predict_many, texts).result()
