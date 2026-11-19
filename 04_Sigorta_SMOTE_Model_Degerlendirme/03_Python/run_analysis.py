"""Reproducible insurance high-cost classification and SMOTE leakage demo."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "insurance.csv"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
THRESHOLD = 20_000.0
SEED = 42
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]
FEATURES = NUMERIC + CATEGORICAL


def make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)


def model_set(seed: int = SEED):
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight=None,
            random_state=seed, n_jobs=-1,
        ),
    }


def metric_row(model_name, method, y_true, pred, probability, n_train, n_test, train_class_counts):
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "model": model_name,
        "approach": method,
        "accuracy": accuracy_score(y_true, pred),
        "precision_high_cost": precision_score(y_true, pred, zero_division=0),
        "recall_high_cost": recall_score(y_true, pred, zero_division=0),
        "f1_high_cost": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probability),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "train_rows_used": int(n_train), "test_rows_evaluated": int(n_test),
        "train_low_count": int(train_class_counts.get(0, 0)),
        "train_high_count": int(train_class_counts.get(1, 0)),
    }


def main():
    df = pd.read_csv(DATA)
    if df.isna().any().any():
        raise ValueError("Source contains missing values; inspect before proceeding.")
    source_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    # Remove exact duplicate records before splitting to keep the same row from
    # appearing in both train and holdout partitions.
    df = df.drop_duplicates().copy()
    df["source_row_id"] = df.index
    df = df.reset_index(drop=True)
    df["high_cost"] = (df["charges"] > THRESHOLD).astype(int)
    X, y = df[FEATURES], df["high_cost"]
    row_ids = pd.Series(range(len(df)), name="model_row_id")
    train_ids, test_ids = train_test_split(
        row_ids, test_size=0.30, random_state=SEED, stratify=y
    )
    X_train, X_test = X.iloc[train_ids], X.iloc[test_ids]
    y_train, y_test = y.iloc[train_ids], y.iloc[test_ids]

    results = []
    correct_predictions = None
    correct_rf_model = None
    train_counts = y_train.value_counts().to_dict()

    # Baseline: no resampling. Preprocessing is learned from training data only.
    prep = make_preprocessor()
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    for name, model in model_set().items():
        model.fit(X_train_t, y_train)
        prob = model.predict_proba(X_test_t)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results.append(metric_row(name, "No SMOTE baseline", y_test, pred, prob,
                                  len(y_train), len(y_test), train_counts))

    # Correct workflow: split first; resample mixed numeric/categorical data on training only.
    prep = make_preprocessor()
    smote = SMOTENC(categorical_features=CATEGORICAL, random_state=SEED, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    X_res_t = prep.fit_transform(X_res)
    X_test_t = prep.transform(X_test)
    res_counts = pd.Series(y_res).value_counts().to_dict()
    for name, model in model_set().items():
        model.fit(X_res_t, y_res)
        prob = model.predict_proba(X_test_t)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results.append(metric_row(name, "SMOTENC: train only (correct)", y_test, pred, prob,
                                  len(y_res), len(y_test), res_counts))
        if name == "Random Forest":
            correct_rf_model = model
            correct_predictions = (prob, pred)

    # Deliberately invalid demonstration: resample the full dataset, including
    # held-out test records, then train and evaluate on the original split.
    # This is included solely to demonstrate leakage; these scores are not valid.
    prep_leaky = make_preprocessor()
    X_all_res, y_all_res = SMOTENC(
        categorical_features=CATEGORICAL, random_state=SEED, k_neighbors=5
    ).fit_resample(X, y)
    X_all_res_t = prep_leaky.fit_transform(X_all_res)
    all_counts = pd.Series(y_all_res).value_counts().to_dict()
    X_test_leaky = prep_leaky.transform(X_test)
    for name, model in model_set().items():
        model.fit(X_all_res_t, y_all_res)
        prob = model.predict_proba(X_test_leaky)[:, 1]
        pred = (prob >= 0.5).astype(int)
        results.append(metric_row(name, "SMOTENC: before split (INVALID leakage demo)",
                                  y_test, pred, prob, len(y_all_res), len(y_test), all_counts))

    metrics = pd.DataFrame(results)
    metrics.to_csv(REPORTS / "model_metrics.csv", index=False, encoding="utf-8-sig")

    # Evaluation examples from the valid Random Forest + training-only SMOTE model.
    prob, pred = correct_predictions
    prediction_rows = df.iloc[test_ids].copy().reset_index(drop=True)
    prediction_rows["predicted_high_cost"] = pred
    prediction_rows["probability_high_cost"] = prob
    prediction_rows["review_flag"] = (prob >= 0.5).astype(int)
    prediction_rows.to_csv(REPORTS / "heldout_predictions.csv", index=False, encoding="utf-8-sig")

    # Compact supporting group summaries for SQL and Excel.
    group_summaries = []
    for col in ["sex", "smoker", "region"]:
        g = df.groupby(col, observed=True).agg(
            record_count=("high_cost", "size"),
            high_cost_count=("high_cost", "sum"),
            mean_charges_usd=("charges", "mean"),
        ).reset_index().rename(columns={col: "group_field"})
        g.insert(0, "group_name", col)
        g["high_cost_rate"] = g["high_cost_count"] / g["record_count"]
        group_summaries.append(g)
    pd.concat(group_summaries, ignore_index=True).to_csv(
        REPORTS / "group_summary.csv", index=False, encoding="utf-8-sig")

    class_counts = y.value_counts().sort_index()
    summary = {
        "source_rows": int(source_rows), "modeling_rows": int(len(df)),
        "duplicate_rows_removed": duplicate_rows, "source_columns": 7,
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "threshold_usd_exclusive": THRESHOLD,
        "high_cost_count": int(class_counts.get(1, 0)),
        "low_cost_count": int(class_counts.get(0, 0)),
        "high_cost_rate": float(class_counts.get(1, 0) / len(df)),
        "train_rows_original": int(len(train_ids)),
        "test_rows_original": int(len(test_ids)),
        "random_seed": SEED,
        "smotenc_correct_rule": "Only the training partition is resampled; holdout remains untouched.",
        "leakage_warning": "Invalid demo uses all records, including held-out test records, for preprocessing and SMOTENC before fitting. Its scores are contaminated and must not be reported as valid model performance.",
        "best_valid_by_f1": metrics[metrics["approach"] != "SMOTENC: before split (INVALID leakage demo)"]
            .sort_values(["f1_high_cost", "recall_high_cost"], ascending=False)
            .iloc[0][["model", "approach", "f1_high_cost", "recall_high_cost", "roc_auc"]].to_dict(),
    }
    (REPORTS / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Kayıt: {len(df)} | Özellik: {len(FEATURES)} | Eksik hücre: {summary['missing_cells']}")
    print(f"Yüksek maliyet (> {THRESHOLD:,.0f} USD): {summary['high_cost_count']} ({summary['high_cost_rate']:.1%})")
    print(f"Eğitim/test: {len(train_ids)}/{len(test_ids)} (stratified, seed={SEED})")
    print("\nModel sonuçları (leaky satırları geçerli performans değildir):")
    print(metrics[["model", "approach", "accuracy", "precision_high_cost", "recall_high_cost", "f1_high_cost", "roc_auc"]].to_string(index=False, float_format=lambda n: f"{n:.3f}"))
    print(f"\nRaporlar: {REPORTS}")


if __name__ == "__main__":
    main()
