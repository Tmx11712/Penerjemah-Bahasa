"""Prepare parallel Indonesian -> Javanese dataset from local javanese/ CSVs.

Pairs the user's local NusaX Javanese files (javanese/{train,valid,test}.csv)
by `id` with the matching NusaX Indonesian sentences, cleans duplicates/nulls,
adds the mT5 prompt prefix, and writes an 80:10:10 train/val/test split.
"""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

NUSAX_ID_BASE = (
    "https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment/indonesian"
)
PROMPT_PREFIX = "translate id to jv: "


def load_local_javanese(javanese_dir: Path) -> pd.DataFrame:
    frames = []
    for split in ("train", "valid", "test"):
        path = javanese_dir / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        df = pd.read_csv(path)
        if not {"id", "text"}.issubset(df.columns):
            raise ValueError(f"{path} must contain 'id' and 'text' columns")
        frames.append(df[["id", "text"]].rename(columns={"text": "target_jv"}))
    return pd.concat(frames, ignore_index=True)


def fetch_nusax_indonesian(cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for split in ("train", "valid", "test"):
        cached = cache_dir / f"{split}.csv"
        if cached.exists():
            df = pd.read_csv(cached)
        else:
            url = f"{NUSAX_ID_BASE}/{split}.csv"
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            cached.write_text(resp.text, encoding="utf-8")
            df = pd.read_csv(StringIO(resp.text))
        frames.append(df[["id", "text"]].rename(columns={"text": "source_id"}))
    return pd.concat(frames, ignore_index=True)


def clean_and_split(
    df: pd.DataFrame, seed: int = 42, prefix: str = PROMPT_PREFIX
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cleaned = df[["source_id", "target_jv"]].copy()
    cleaned["source_id"] = cleaned["source_id"].astype(str).str.strip()
    cleaned["target_jv"] = cleaned["target_jv"].astype(str).str.strip()
    cleaned = cleaned[
        (cleaned["source_id"] != "")
        & (cleaned["target_jv"] != "")
        & (cleaned["source_id"].str.lower() != "nan")
        & (cleaned["target_jv"].str.lower() != "nan")
    ]
    cleaned = cleaned.drop_duplicates(subset=["source_id", "target_jv"]).reset_index(
        drop=True
    )
    cleaned["input_text"] = prefix + cleaned["source_id"]
    cleaned = cleaned.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n = len(cleaned)
    n_train = int(n * 0.8)
    n_val = int(n * 0.1)
    train_df = cleaned.iloc[:n_train].reset_index(drop=True)
    val_df = cleaned.iloc[n_train : n_train + n_val].reset_index(drop=True)
    test_df = cleaned.iloc[n_train + n_val :].reset_index(drop=True)
    return train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 80:10:10 ID->JV parallel CSVs")
    parser.add_argument("--javanese-dir", type=Path, default=Path("javanese"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    jv_df = load_local_javanese(args.javanese_dir)
    id_df = fetch_nusax_indonesian(args.output_dir / "indonesian_nusax")

    merged = pd.merge(id_df, jv_df, on="id", how="inner")
    train_df, val_df, test_df = clean_and_split(merged, seed=args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.output_dir / "train.csv", index=False)
    val_df.to_csv(args.output_dir / "val.csv", index=False)
    test_df.to_csv(args.output_dir / "test.csv", index=False)

    print(
        f"Prepared {len(train_df) + len(val_df) + len(test_df)} pairs "
        f"(train={len(train_df)}, val={len(val_df)}, test={len(test_df)})"
    )
    print("Sample pair:")
    print("  ID:", train_df.loc[0, "source_id"])
    print("  JV:", train_df.loc[0, "target_jv"])


if __name__ == "__main__":
    main()
