"""Minimal verification tests for data pipeline and Flask API."""

from __future__ import annotations

import pandas as pd

from app import create_app
from prepare_data import clean_and_split


class _StubTranslator:
    device = "stub"
    device_name = "stub"

    def translate(self, text: str, decoding: str = "beam", num_beams: int = 3) -> str:
        return f"jv:{decoding}:{text}"


def test_clean_and_split_ratio_and_dedup() -> None:
    rows = [{"source_id": f"kalimat {i}", "target_jv": f"ukara {i}"} for i in range(20)]
    rows.append({"source_id": "kalimat 0", "target_jv": "ukara 0"})  # duplicate
    rows.append({"source_id": "   ", "target_jv": "kosong"})  # blank
    df = pd.DataFrame(rows)

    train_df, val_df, test_df = clean_and_split(df, seed=1)
    assert len(train_df) == 16
    assert len(val_df) == 2
    assert len(test_df) == 2
    assert train_df["input_text"].str.startswith("translate id to jv: ").all()


def test_api_translate_validation_and_success() -> None:
    app = create_app(translator=_StubTranslator())
    client = app.test_client()

    r_empty = client.post("/api/translate", json={"text": "   "})
    assert r_empty.status_code == 400

    r_long = client.post("/api/translate", json={"text": "a" * 501})
    assert r_long.status_code == 400

    r_ok = client.post("/api/translate", json={"text": "Apa kabar?", "decoding": "greedy"})
    assert r_ok.status_code == 200
    body = r_ok.get_json()
    assert body["translation"] == "jv:greedy:Apa kabar?"
    assert body["direction"] == "id -> jv"


if __name__ == "__main__":
    test_clean_and_split_ratio_and_dedup()
    test_api_translate_validation_and_success()
    print("All self-checks passed.")
