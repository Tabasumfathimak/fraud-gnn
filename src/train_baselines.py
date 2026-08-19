"""
Trains and evaluates the traditional (non-graph) baselines on
transaction-level tabular features: Logistic Regression, Random Forest,
XGBoost. These give the numbers the GNN needs to beat in order for the
"why GNN instead of Random Forest" story to actually hold up.
"""

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import sys
sys.path.append(str(Path(__file__).parent))
from preprocessing import run as run_preprocessing, get_feature_columns
from evaluate import print_report, results_table


def load_processed(path="data/processed/transactions_processed.csv") -> pd.DataFrame:
    if not Path(path).exists():
        return run_preprocessing()
    return pd.read_csv(path, parse_dates=["transaction_time"])


def split_data(df: pd.DataFrame, test_size=0.15, val_size=0.15, seed=42):
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values.astype(np.float32)
    y = df["is_fraud"].values.astype(np.int64)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(test_size + val_size), random_state=seed, stratify=y
    )
    rel_test = test_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, random_state=seed, stratify=y_temp
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols


def main():
    df = load_processed()
    (X_train, y_train), (X_val, y_val), (X_test, y_test), feature_cols = split_data(df)

    print(f"Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
    print(f"Fraud rate -> train: {y_train.mean():.4f}, val: {y_val.mean():.4f}, test: {y_test.mean():.4f}")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    results = {}
    models = {}

    # 1. Logistic Regression (class_weight balanced because of the ~1:250 imbalance)
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train_s, y_train)
    y_pred = lr.predict(X_test_s)
    y_proba = lr.predict_proba(X_test_s)[:, 1]
    results["Logistic Regression"] = print_report("Logistic Regression", y_test, y_pred, y_proba)
    models["logistic_regression"] = lr

    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, class_weight="balanced_subsample",
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]
    results["Random Forest"] = print_report("Random Forest", y_test, y_pred, y_proba)
    models["random_forest"] = rf

    # 3. XGBoost
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    xgb = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.1,
        scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
        random_state=42, n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    y_proba = xgb.predict_proba(X_test)[:, 1]
    results["XGBoost"] = print_report("XGBoost", y_test, y_pred, y_proba)
    models["xgboost"] = xgb

    # persist
    Path("models").mkdir(exist_ok=True)
    joblib.dump(scaler, "models/scaler.joblib")
    joblib.dump(feature_cols, "models/baseline_feature_cols.joblib")
    for name, model in models.items():
        joblib.dump(model, f"models/{name}.joblib")

    with open("models/baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + results_table(results))
    print("\nSaved models to models/")


if __name__ == "__main__":
    main()
