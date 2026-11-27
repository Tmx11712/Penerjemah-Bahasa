"""JawaNMT Prototype Web Studio & Flask REST API (Indonesia -> Jawa)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from flask import Flask, jsonify, render_template, request
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_DIR = Path(os.environ.get("JAWANMT_MODEL_DIR", "model/jawanmt-mt5-small"))
METRICS_PATH = MODEL_DIR.parent / "metrics.json"
PROMPT_PREFIX = "translate id to jv: "
MAX_INPUT_CHARS = 500


class Translator:
    def __init__(self, model_dir: Path):
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model directory '{model_dir}' not found. Run `python train.py` first."
            )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(self.device)
        self.model.eval()

    def translate(self, text: str, decoding: str = "beam", num_beams: int = 3) -> str:
        enc = self.tokenizer(
            PROMPT_PREFIX + text.strip(),
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        gen_kwargs = (
            {"num_beams": 1, "do_sample": False, "max_new_tokens": 64}
            if decoding == "greedy"
            else {
                "num_beams": max(2, min(int(num_beams), 5)),
                "repetition_penalty": 1.3,
                "no_repeat_ngram_size": 2,
                "max_new_tokens": 64,
            }
        )
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                out_ids = self.model.generate(**enc, **gen_kwargs)
        return self.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()


def create_app(translator: Translator | None = None) -> Flask:
    app = Flask(__name__)
    _state: dict[str, Translator | None] = {"translator": translator}

    def get_translator() -> Translator:
        if _state["translator"] is None:
            _state["translator"] = Translator(MODEL_DIR)
        return _state["translator"]

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/metrics")
    def api_metrics():
        if METRICS_PATH.exists():
            data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        else:
            data = {"status": "metrics_not_found"}
        data["model_loaded"] = _state["translator"] is not None
        data["model_ready"] = MODEL_DIR.exists() or _state["translator"] is not None
        data["checkpoint"] = str(MODEL_DIR)
        return jsonify(data)

    @app.post("/api/translate")
    def api_translate():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", "")).strip()
        decoding = str(payload.get("decoding", "beam")).lower()
        if decoding not in ("beam", "greedy"):
            decoding = "beam"
        try:
            num_beams = int(payload.get("num_beams", 3))
        except (TypeError, ValueError):
            num_beams = 3

        if not text:
            return jsonify({"error": "Teks Bahasa Indonesia tidak boleh kosong."}), 400
        if len(text) > MAX_INPUT_CHARS:
            return (
                jsonify(
                    {"error": f"Panjang teks maksimal {MAX_INPUT_CHARS} karakter."}
                ),
                400,
            )

        t0 = time.perf_counter()
        tr = get_translator()
        translation = tr.translate(text, decoding=decoding, num_beams=num_beams)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        return jsonify(
            {
                "source": text,
                "translation": translation,
                "direction": "id -> jv",
                "decoding": decoding,
                "latency_ms": latency_ms,
                "device": getattr(tr, "device_name", str(tr.device)),
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
