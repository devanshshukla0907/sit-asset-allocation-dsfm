import os
import sys
import argparse
import random
import numpy as np
import pandas as pd
from datetime import datetime

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
    _HAS_TRANSFORMERS = True
except Exception:
    _HAS_TRANSFORMERS = False

FINBERT_MODEL = "ProsusAI/finbert"
ASSET_DATA = "asset_data/full_dataset.csv"
DEF_OUTPUT = "asset_data/sentiment_signals.csv"

def load_headlines(path: str):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    # Flexible column handling
    date_col = None
    for c in df.columns:
        if c.lower() in ["date", "timestamp"]:
            date_col = c
            break
    text_col = None
    for c in df.columns:
        if c.lower() in ["headline", "text", "news", "title"]:
            text_col = c
            break
    if date_col is None or text_col is None:
        return None
    df[date_col] = pd.to_datetime(df[date_col])
    return df[[date_col, text_col]].rename(columns={date_col: "Date", text_col: "Headline"})

def finbert_sentiment(df: pd.DataFrame):
    if not _HAS_TRANSFORMERS:
        print("[WARN] transformers not installed; falling back to synthetic sentiment.")
        return None
    print("[INFO] Loading FinBERT model ...")
    tok = AutoTokenizer.from_pretrained(FINBERT_MODEL)
    mod = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)
    nlp = pipeline("sentiment-analysis", model=mod, tokenizer=tok)
    scores = []
    for _, row in df.iterrows():
        text = str(row.Headline)[:512]
        out = nlp(text)[0]
        label = out["label"].lower()
        s = out["score"]
        if label == "positive":
            val = s
        elif label == "negative":
            val = -s
        else:
            val = 0.0
        scores.append(val)
    df_out = pd.DataFrame({"Date": df.Date, "Sentiment": scores})
    return df_out.groupby("Date", as_index=False)["Sentiment"].mean()

def synthetic_sentiment(dates: pd.DatetimeIndex, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    base = np.cumsum(np.random.normal(0, 0.02, size=len(dates)))
    base = np.clip(base, -1, 1)
    return pd.DataFrame({"Date": dates, "Sentiment": base})

def expand_to_assets(sent_df: pd.DataFrame, max_assets: int):
    # Repeat sentiment value with small per-asset jitter
    cols = {"Date": sent_df.Date}
    for i in range(max_assets):
        noise = np.random.normal(0, 0.01, size=len(sent_df))
        cols[f"Sentiment_Asset_{i}"] = np.clip(sent_df.Sentiment + noise, -1, 1)
    return pd.DataFrame(cols)

def align_with_prices(sent_asset_df: pd.DataFrame, price_path: str, max_assets: int):
    prices = pd.read_csv(price_path, parse_dates=["Date"]).set_index("Date")
    # Restrict to available date range
    sent_asset_df = sent_asset_df.set_index("Date")
    # Forward fill to ensure coverage
    merged = sent_asset_df.reindex(prices.index).fillna(method="ffill").fillna(0)
    merged.reset_index(inplace=True)
    return merged

def main():
    ap = argparse.ArgumentParser(description="Generate sentiment_signals.csv using FinBERT or synthetic fallback.")
    ap.add_argument("--headlines_path", type=str, default="asset_data/headlines.csv", help="Path to raw headlines CSV")
    ap.add_argument("--output_path", type=str, default=DEF_OUTPUT, help="Output sentiment CSV path")
    ap.add_argument("--max_assets", type=int, default=50, help="Number of asset sentiment columns to generate")
    ap.add_argument("--synthetic", action="store_true", help="Force synthetic sentiment even if headlines exist")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    headlines_df = load_headlines(args.headlines_path)
    if headlines_df is not None and not args.synthetic:
        print(f"[INFO] Loaded {len(headlines_df)} headlines.")
        finbert_df = finbert_sentiment(headlines_df)
    else:
        print("[INFO] Using synthetic sentiment generation.")
        # Use price dataset to derive date range
        prices = pd.read_csv(ASSET_DATA, parse_dates=["Date"]).set_index("Date")
        date_index = prices.index
        finbert_df = synthetic_sentiment(date_index)

    expanded = expand_to_assets(finbert_df, args.max_assets)
    aligned = align_with_prices(expanded, ASSET_DATA, args.max_assets)

    aligned.to_csv(args.output_path, index=False)
    print(f"[DONE] Sentiment file written: {args.output_path}")
    print(f"Columns: Date + {args.max_assets} sentiment asset columns")

if __name__ == "__main__":
    main()
