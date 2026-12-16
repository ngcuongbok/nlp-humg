"""Chuyển đổi checkpoint best.pt (PyTorch) sang OpenVINO IR (best_ov.xml + best_ov.bin)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openvino as ov
import torch
from transformers import AutoModel, RobertaConfig

from sentiment_service import DEFAULT_CHECKPOINT, PHOBERT_BASE_CONFIG, PhoBertSentiment


def export_to_openvino(checkpoint: Path = DEFAULT_CHECKPOINT, out_xml: Path | None = None, compress_fp16: bool = True) -> Path:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Không thấy checkpoint {checkpoint}")
    if out_xml is None:
        out_xml = checkpoint.with_name("best_ov.xml")

    print(f"Đang đọc {checkpoint}...", flush=True)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]

    enc_config = RobertaConfig(**PHOBERT_BASE_CONFIG)
    encoder = AutoModel.from_config(enc_config, add_pooling_layer=False)
    model = PhoBertSentiment(
        config["pooling"],
        encoder,
        dropout=config.get("dropout", 0.1),
        cls_id=enc_config.bos_token_id,
        sep_id=enc_config.eos_token_id,
    )
    state = {k: v for k, v in payload["model_state"].items() if not k.endswith("position_ids")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("position_ids")]
    if missing or unexpected:
        raise RuntimeError(f"Trọng số không khớp: missing={missing[:5]}, unexpected={unexpected[:5]}")
    model.eval()

    # Wrapper chỉ trả probabilities tensor để OpenVINO graph gọn, không cần dict output.
    class ProbWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask, special_tokens_mask):
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                special_tokens_mask=special_tokens_mask,
            )["probabilities"]

    wrapper = ProbWrapper(model).eval()
    dummy = {
        "input_ids": torch.tensor([[0, 12, 34, 56, 2, 1]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.long),
        "special_tokens_mask": torch.tensor([[1, 0, 0, 0, 1, 1]], dtype=torch.long),
    }

    print("Đang convert sang OpenVINO IR...", flush=True)
    ov_model = ov.convert_model(wrapper, example_input=dummy)
    # Đặt shape động cho batch và seq_len để nhận mọi kích thước lô/câu.
    for inp in ov_model.inputs:
        inp.get_node().set_partial_shape(ov.PartialShape([-1, -1]))
    ov_model.validate_nodes_and_infer_types()

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(ov_model, str(out_xml), compress_to_fp16=compress_fp16)

    meta = {
        "checkpoint": str(checkpoint.name),
        "pooling": config["pooling"],
        "dropout": config.get("dropout"),
        "learning_rate": config.get("learning_rate"),
        "batch_size": config.get("batch_size"),
        "max_length": int(config.get("max_length", 256)),
        "best_epoch": payload.get("best_epoch"),
        "best_val_macro_f1": payload.get("best_val_macro_f1"),
        "resolved_snapshot": config.get("resolved_snapshot"),
        "checkpoint_repo": config.get("checkpoint", "vinai/phobert-base"),
        "compress_fp16": compress_fp16,
        "openvino_version": ov.__version__,
    }
    out_xml.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Kiểm tra sai số giữa PyTorch và OpenVINO
    compiled = ov.Core().compile_model(str(out_xml), "CPU")
    with torch.inference_mode():
        pt_out = wrapper(**dummy).numpy()
    ov_out = compiled({k: v.numpy() for k, v in dummy.items()})[compiled.output(0)]
    max_diff = float(np.max(np.abs(pt_out - ov_out)))
    print(f"Đã lưu: {out_xml} ({out_xml.with_suffix('.bin').stat().st_size / (1024**2):.1f} MB)")
    print(f"Sai số tối đa PyTorch vs OpenVINO: {max_diff:.6f}")
    return out_xml


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fp32", action="store_true", help="Không nén FP16")
    args = parser.parse_args()
    export_to_openvino(args.checkpoint, args.out, compress_fp16=not args.fp32)
