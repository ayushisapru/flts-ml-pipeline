import pandas as pd
import json
from pathlib import Path
from utils.config_loader import load_config
from utils.hashing import get_config_hash
from sklearn.preprocessing import StandardScaler, MinMaxScaler

RAW_DATA = "dataset/full_dataset.csv"
OUTPUT_DIR = Path("processed")

def preprocess(cfg):
    # Load raw data
    df = pd.read_csv(RAW_DATA)

    if cfg["outlier"] == "drop":
        df = df[(df < df.quantile(0.99)).all(axis=1)]
    elif cfg["outlier"] == "clip":
        df = df.clip(upper=df.quantile(0.99))

    # Scaling
    if cfg["scaler"] == "standard":
        scaler = StandardScaler()
        df[df.columns] = scaler.fit_transform(df)
    elif cfg["scaler"] == "minmax":
        scaler = MinMaxScaler()
        df[df.columns] = scaler.fit_transform(df)

    # Add lag features
    for lag in range(1, cfg["lags"] + 1):
        for col in df.columns:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    df = df.dropna()

    return df

if __name__ == "__main__":
    cfg = load_config("config/xgboost.yaml")
    cfg_hash = get_config_hash(cfg)

    df = preprocess(cfg)

    # Train/test split
    split_idx = int(len(df) * cfg["train_test_split"])
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]

    # Save parquet
    OUTPUT_DIR.mkdir(exist_ok=True)
    train.to_parquet(OUTPUT_DIR / f"train_{cfg_hash}.parquet")
    test.to_parquet(OUTPUT_DIR / f"test_{cfg_hash}.parquet")

    # Save meta file
    meta = {
        "config_hash": cfg_hash,
        "rows": len(df),
        "features": list(df.columns),
    }
    with open(OUTPUT_DIR / f"meta_{cfg_hash}.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Saved train/test + meta with hash {cfg_hash}")