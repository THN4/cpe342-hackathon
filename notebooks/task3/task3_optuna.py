"""Refit the validated weighted-quantile blend and export Task 3 predictions."""

import argparse
import ast
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
THREADS = 4
REFERENCE = "reconstruct_triangle"
CATEGORIES = ["primary_game", "platform", "segment"]


def task3_helpers(train):
    """Reuse only the feature and baseline definitions from the existing notebook."""
    path = ROOT / "notebooks/task3/task3.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    scope = {
        "np": np, "pd": pd, "SEED": 42,
        "BASE_FEATURES": [c for c in train if c not in ("player_id", "spending_30d")],
        "CATEGORICAL": CATEGORIES,
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor,
    }
    for index in (16, 25):
        tree = ast.parse("".join(cells[index]["source"]))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) or (
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in
            {"POSITIVE_PARAMS", "QUANTILE_LEVELS", "EXTRA_CATEGORICAL"} for t in node.targets))]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def task3_features(train, fit, scope):
    columns = ["historical_spending", "avg_transaction_value", "total_transactions"]
    known = train.iloc[fit][columns].dropna()
    if known.empty or not np.allclose(
        known.historical_spending, known.avg_transaction_value * known.total_transactions.clip(lower=1),
        rtol=1e-10, atol=1e-8,
    ):
        raise ValueError("The reconstruction identity failed on fitting rows.")
    return scope["make_features"](train, REFERENCE)


def fit_lgb_mixture(fit_x, fit_y, scale, params, levels):
    X = fit_x.copy()
    categories = {column: sorted(X[column].dropna().unique()) for column in CATEGORIES}
    for column, values in categories.items():
        X[column] = X[column].astype(pd.CategoricalDtype(values))
    positive = fit_y > 0
    settings = {**params, "random_state": 42, "n_jobs": THREADS, "verbosity": -1,
                "subsample": .8, "subsample_freq": 1, "deterministic": True, "force_col_wise": True}
    classifier = lgb.LGBMClassifier(**settings).fit(X, positive)
    models = []
    for q in levels:
        loss = {"objective": "regression_l1"} if q == .5 else {"objective": "quantile", "alpha": q}
        model = lgb.LGBMRegressor(**settings, **loss)
        model.fit(X.iloc[positive], fit_y[positive] / scale[positive], sample_weight=scale[positive])
        models.append(model)
    return {"classifier": classifier, "amounts": models, "levels": levels,
            "categories": categories, "features": fit_x.columns.tolist()}


def predict_lgb_mixture(bundle, eval_x, eval_scale):
    X = eval_x[bundle["features"]].copy()
    for column, values in bundle["categories"].items():
        X[column] = X[column].astype(pd.CategoricalDtype(values))
    p = bundle["classifier"].predict_proba(X)[:, 1]
    columns = [np.zeros(len(X)), *(np.maximum(0., m.predict(X)) for m in bundle["amounts"])]
    values = np.sort(np.column_stack(columns), axis=1)
    grid = np.r_[0., bundle["levels"]]
    alpha = np.clip(1 - .5 / np.maximum(p, 1e-12), 0., .5)
    lower = np.clip(np.searchsorted(grid, alpha, side="right") - 1, 0, len(grid) - 2)
    weight = (alpha - grid[lower]) / (grid[lower + 1] - grid[lower])
    row = np.arange(len(X))
    return np.where(p <= .5, 0.,
                    ((1-weight)*values[row, lower] + weight*values[row, lower+1]) * eval_scale)


def task3_components(train, y, fit, evaluate):
    scope = task3_helpers(train)
    X = task3_features(train, fit, scope)
    fit_x, eval_x = X.iloc[fit], X.iloc[evaluate]
    scope["GROUP_COLUMNS"] = {REFERENCE: X.columns.tolist()}
    bundle = scope["build_candidate"](REFERENCE, fit_x, pd.Series(y[fit], index=fit_x.index), {})
    reference = scope["predict_candidate"](bundle, eval_x)
    scale, eval_scale = (scope["spending_scale"](frame) for frame in [fit_x, eval_x])

    def candidate(params):
        params = params.copy()
        weight = params.pop("histogram_weight")
        model = fit_lgb_mixture(fit_x, y[fit], scale, params, scope["QUANTILE_LEVELS"])
        prediction = predict_lgb_mixture(model, eval_x, eval_scale)
        return weight * reference + (1 - weight) * prediction
    return {"current_reconstruct_triangle": reference}, candidate


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Update the team Task 3 CSV after verification.")
    args = parser.parse_args()
    source = ROOT / "data/task3/data/raw"
    report_path = Path(__file__).with_name("optuna_validation_20261123.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    train_path = source / "train.csv"
    if (report.get("decision") != "refit_confirmed_blend"
            or report["paired_fixed_holdout_gain_interval_95pct"][0] <= 0
            or sha256(train_path) != report["train_sha256"]):
        raise ValueError("The supplied Train data and confirmation result do not authorize this refit.")
    train = pd.read_csv(train_path)
    target = train.spending_30d
    if not np.isfinite(target).all() or (target < 0).any() or not train.player_id.is_unique:
        raise ValueError("Invalid Train targets or IDs.")
    scope = task3_helpers(train)
    X = task3_features(train, np.arange(len(train)), scope)
    scope["GROUP_COLUMNS"] = {REFERENCE: X.columns.tolist()}
    params = report["best_params"].copy()
    weight = params.pop("histogram_weight")
    print("Refitting the reference and weighted LightGBM quantiles on Train", flush=True)
    with threadpool_limits(limits=THREADS):
        histogram = scope["build_candidate"](REFERENCE, X, target, {},
                                             report["reference_full_train_iterations"])
        lightgbm = fit_lgb_mixture(X, target.to_numpy(), scope["spending_scale"](X),
                                  params, scope["QUANTILE_LEVELS"])

    # Test is first opened after the final refit.
    test_path = source / "test.csv"
    test = pd.read_csv(test_path)
    ids = pd.read_csv(ROOT / "submissions/sample_submission.csv", usecols=["id"])
    if (set(test) != set(scope["BASE_FEATURES"]) | {"player_id"} or not ids.id.is_unique
            or not test.player_id.is_unique or len(test) != len(ids)
            or not set(train.player_id).isdisjoint(test.player_id)):
        raise ValueError("Unexpected Test schema, length or IDs.")
    U = scope["make_features"](test, REFERENCE)
    with threadpool_limits(limits=THREADS):
        raw = scope["predict_candidate"](histogram, U)
        candidate = predict_lgb_mixture(lightgbm, U, scope["spending_scale"](U))
    values = weight * raw + (1 - weight) * candidate
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid final THB predictions.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = ROOT / "data/task3/outputs" / f"optuna_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    csv = output / "task3.csv"
    ids.assign(task3=values).to_csv(csv, index=False, float_format="%.8f")
    reloaded = pd.read_csv(csv)
    assert reloaded.id.equals(ids.id)
    np.testing.assert_allclose(reloaded.task3, values, atol=1e-7, rtol=0)
    joblib.dump({"reference": histogram, "lightgbm": lightgbm, "histogram_weight": weight},
                output / "optuna_mixture.joblib")
    pd.DataFrame({"id": ids.id, "player_id": test.player_id, "reference_thb": raw,
                  "lgb_thb": candidate, "task3": values}).to_csv(output / "test_trace.csv", index=False)
    team_csv = ROOT / "submissions/predictions/task3.csv"
    previous_sha = sha256(team_csv) if team_csv.exists() else None
    if args.publish:
        if team_csv.exists():
            (output / "task3.previous.csv").write_bytes(team_csv.read_bytes())
        pending_csv = team_csv.with_suffix(".csv.tmp")
        pending_csv.write_bytes(csv.read_bytes())
        pending_csv.replace(team_csv)
    result = {"rows": len(values), "train_sha256": report["train_sha256"], "test_sha256": sha256(test_path),
              "csv_sha256": sha256(csv), "previous_team_csv_sha256": previous_sha,
              "validation_sha256": sha256(report_path), "published_team_csv": args.publish}
    (output / "run_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Verified Task 3 CSV:", team_csv if args.publish else csv)
    print("Run artifacts:", output)


if __name__ == "__main__":
    main()
