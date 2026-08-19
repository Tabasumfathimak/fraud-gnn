"""
Preprocessing and feature engineering for the fraud dataset.

Produces a cleaned dataframe with engineered numeric features used by
both the traditional ML baselines and as node features for the GNN.
"""

import pandas as pd
import numpy as np
from pathlib import Path


CATEGORICAL_COLS = ["transaction_type", "location", "payment_method"]


def load_raw(path: str = "data/raw/transactions.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["transaction_time"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    before = len(df)
    df = df.drop_duplicates(subset="transaction_id")
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} duplicate transaction_id rows")

    # basic sanity checks
    df = df[df["amount"] > 0]
    df["merchant_id"] = df["merchant_id"].fillna("")
    df["counterpart_customer_id"] = df["counterpart_customer_id"].fillna("")

    return df.reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["hour"] = df["transaction_time"].dt.hour
    df["day_of_week"] = df["transaction_time"].dt.dayofweek
    df["is_night"] = df["hour"].apply(lambda h: 1 if (h < 6 or h >= 22) else 0)

    df["log_amount"] = np.log1p(df["amount"])

    # per-customer rolling stats (computed causally: only using history up
    # to and including the current transaction, avoiding leakage from the
    # future when features are later used for train/val/test splits)
    df = df.sort_values(["customer_id", "transaction_time"]).reset_index(drop=True)
    grp = df.groupby("customer_id")

    df["customer_txn_count_so_far"] = grp.cumcount() + 1
    df["customer_avg_amount_so_far"] = (
        grp["amount"].apply(lambda s: s.expanding().mean()).reset_index(drop=True)
    )
    df["amount_vs_customer_avg"] = df["amount"] / df["customer_avg_amount_so_far"].replace(0, np.nan)
    df["amount_vs_customer_avg"] = df["amount_vs_customer_avg"].fillna(1.0)

    # is-round-amount / just-under-threshold flags (common fraud heuristics)
    df["is_round_amount"] = (df["amount"] % 1000 == 0).astype(int)
    df["is_near_threshold"] = df["amount"].apply(lambda a: 1 if 9000 <= a < 10000 else 0)

    # one-hot encode low-cardinality categoricals
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, prefix=CATEGORICAL_COLS)

    df = df.sort_values("transaction_time").reset_index(drop=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    exclude = {
        "transaction_id", "customer_id", "counterpart_customer_id", "merchant_id",
        "transaction_time", "device_id", "is_fraud",
    }
    return [c for c in df.columns if c not in exclude]


def run(raw_path: str = "data/raw/transactions.csv", out_path: str = "data/processed/transactions_processed.csv"):
    df = load_raw(raw_path)
    df = clean(df)
    df = engineer_features(df)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Processed {len(df):,} rows -> {out_path}")
    print(f"Feature columns ({len(get_feature_columns(df))}): {get_feature_columns(df)}")
    return df


if __name__ == "__main__":
    run()
