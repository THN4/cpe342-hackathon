"""Reproduce Train-only Task 1 imputation and nested-threshold comparisons.

Run from the repository root. This script never reads Test or writes a team CSV.
The initial broad exploratory screen is recorded separately in the README/report.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
from pathlib import Path
import argparse
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from threadpoolctl import threadpool_limits
from task1_pipeline import (
    fit_pipeline, predict_probability, best_f2_threshold, threshold_choices,
    PROCEDURES, THRESHOLD_METHODS,
)


def fit_prediction_group(X, y, validation, unlabeled_train):
    with threadpool_limits(limits=4):
        reference = fit_pipeline("raw_blend", X, y, unlabeled_train)
        component = np.column_stack([m.predict_proba(validation)[:, 1] for m in reference["models"]])
        candidate = fit_pipeline("imputed_lgb", X, y, unlabeled_train)
        predicted = predict_probability(candidate, validation)
    return {"raw_blend": component.mean(axis=1), "raw_lgb": component[:, 0], "imputed_lgb": predicted}


def development_confirmation(X, y, unlabeled_train, output):
    development, holdout = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=20261121,
    )
    fitting, target = X.iloc[development].reset_index(drop=True), y[development]
    names = ["raw_blend", "imputed_lgb"]
    oof = {name: np.full(len(target), np.nan) for name in names}
    for train_rows, valid_rows in StratifiedKFold(3, shuffle=True, random_state=42).split(fitting, target):
        predictions = fit_prediction_group(fitting.iloc[train_rows], target[train_rows],
                                           fitting.iloc[valid_rows], unlabeled_train)
        for name in names:
            oof[name][valid_rows] = predictions[name]
    thresholds = {name: best_f2_threshold(target, oof[name])[0] for name in names}
    # Candidate and all thresholds are fixed before reading holdout outcomes.
    prediction = fit_prediction_group(fitting, target, X.iloc[holdout], unlabeled_train)
    rows = [{"model": name, "threshold": thresholds[name],
             "development_oof_f2": best_f2_threshold(target, oof[name])[1],
             "holdout_f2": float(fbeta_score(y[holdout], prediction[name] >= thresholds[name], beta=2))}
            for name in names]
    result = {"development_rows": len(development), "holdout_rows": len(holdout), "split_seed": 20261121,
              "models": rows, "f2_delta": rows[1]["holdout_f2"] - rows[0]["holdout_f2"],
              "warning": "Replaying an already-used split does not create a new independent holdout."}
    (output / "confirmation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def nested_comparison(X, y, unlabeled_train, output):
    decisions = {f"{name}:{method}": np.zeros(len(y), dtype=int)
                 for name in PROCEDURES for method in THRESHOLD_METHODS}
    records, coverage = [], np.zeros(len(y), dtype=int)
    for fold, (train_rows, valid_rows) in enumerate(
            StratifiedKFold(5, shuffle=True, random_state=342).split(X, y), 1):
        fitting, target = X.iloc[train_rows].reset_index(drop=True), y[train_rows]
        inner = {name: np.full(len(target), np.nan) for name in PROCEDURES}
        inner_ids = np.zeros(len(target), dtype=int)
        for inner_fold, (a, b) in enumerate(
                StratifiedKFold(3, shuffle=True, random_state=7).split(fitting, target), 1):
            predictions = fit_prediction_group(fitting.iloc[a], target[a], fitting.iloc[b], unlabeled_train)
            for name in PROCEDURES:
                inner[name][b] = predictions[name]
            inner_ids[b] = inner_fold
        thresholds = {name: threshold_choices(target, inner[name], inner_ids) for name in PROCEDURES}
        predictions = fit_prediction_group(fitting, target, X.iloc[valid_rows], unlabeled_train)
        coverage[valid_rows] += 1
        for name in PROCEDURES:
            for method, threshold in thresholds[name].items():
                label = predictions[name] >= threshold
                decisions[f"{name}:{method}"][valid_rows] = label
                records.append({"fold": fold, "model": name, "method": method, "threshold": threshold,
                                "outer_f2": float(fbeta_score(y[valid_rows], label, beta=2)),
                                "precision": float(precision_score(y[valid_rows], label)),
                                "recall": float(recall_score(y[valid_rows], label))})
        print(f"Completed outer fold {fold}/5", flush=True)
        pd.DataFrame(records).to_csv(output / "outer_fold_metrics.csv", index=False)
    assert np.all(coverage == 1)
    folds = pd.DataFrame(records)
    baseline = float(fbeta_score(y, decisions["raw_blend:pooled_f2"], beta=2))
    reference = folds[folds.model.eq("raw_blend") & folds.method.eq("pooled_f2")].set_index("fold").outer_f2
    rows = []
    for tag, labels in decisions.items():
        name, method = tag.split(":")
        group = folds[folds.model.eq(name) & folds.method.eq(method)].set_index("fold")
        score = float(fbeta_score(y, labels, beta=2))
        wins = int((group.outer_f2 > reference).sum())
        rows.append({"procedure": tag, "pooled_outer_f2": score, "gain_vs_reference": score - baseline,
                     "winning_folds": wins, "eligible": score - baseline >= 0.001 and wins >= 4})
    result = pd.DataFrame(rows).sort_values("pooled_outer_f2", ascending=False)
    result.to_csv(output / "nested_summary.csv", index=False)
    print(result.to_string(index=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["confirmation", "nested", "all"], default="all")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    train = pd.read_csv(root / "data/task1/data/raw/train.csv")
    names = [c for c in train if c not in ["player_id", "is_cheater"]]
    labeled = train[train.is_cheater.notna()].reset_index(drop=True)
    X, y = labeled[names], labeled.is_cheater.astype(int).to_numpy()
    unlabeled = train.loc[train.is_cheater.isna(), names]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    output = root / "data/task1/outputs/improvement_runs" / stamp
    output.mkdir(parents=True, exist_ok=False)
    print("Outputs:", output, flush=True)
    if args.mode in ["confirmation", "all"]:
        print(development_confirmation(X, y, unlabeled, output), flush=True)
    if args.mode in ["nested", "all"]:
        nested_comparison(X, y, unlabeled, output)
    print("Completed. No Test data read; no submission CSV created or changed.", flush=True)


if __name__ == "__main__":
    main()
