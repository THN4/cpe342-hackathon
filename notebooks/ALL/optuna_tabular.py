"""Tune one tabular task on Train and compare with the team model on a reserved split."""

import argparse
import ast
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, fbeta_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
SEED = 342
THREADS = 4
TARGETS = {"task1": "is_cheater", "task2": "segment", "task3": "spending_30d"}
TASK1_DEFAULT = {"learning_rate": .02, "n_estimators": 600, "num_leaves": 31,
                 "min_child_samples": 40, "reg_lambda": .01, "colsample_bytree": .8}
TASK2_DEFAULT = {"learning_rate": .03, "n_estimators": 1000, "num_leaves": 31,
                 "min_child_samples": 50, "reg_lambda": 1., "colsample_bytree": .6}
TASK3_DEFAULT = {"learning_rate": .05, "n_estimators": 500, "num_leaves": 31,
                 "min_child_samples": 100, "reg_lambda": 3., "colsample_bytree": .85,
                 "histogram_weight": .5}
DEFAULTS = {"task1": TASK1_DEFAULT, "task2": TASK2_DEFAULT, "task3": TASK3_DEFAULT}


def macro_f2(y, prediction):
    return float(fbeta_score(y, prediction, beta=2, average="macro", labels=[0, 1],
                             zero_division=0))


def splits_for(y, task):
    strata = y.copy()
    if task == "task3":
        strata = np.zeros(len(y), dtype=int)
        strata[y > 0] = 1 + pd.qcut(y[y > 0], 4, labels=False)
    development, confirmation = train_test_split(
        np.arange(len(y)), test_size=.20, stratify=strata, random_state=SEED)
    fitting, selection = train_test_split(
        development, test_size=.25, stratify=strata[development], random_state=SEED + 1)
    if task != "task1":
        return fitting, np.array([], dtype=int), selection, development, confirmation
    fitting, calibration = train_test_split(
        fitting, test_size=.20, stratify=strata[fitting], random_state=SEED + 2)
    return fitting, calibration, selection, development, confirmation


def trial_params(trial, task):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", .02, .09, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 300, 1200, step=100),
        "num_leaves": trial.suggest_categorical("num_leaves", [15, 31, 63]),
        "min_child_samples": trial.suggest_int("min_child_samples", 30, 150, step=10),
        "reg_lambda": trial.suggest_float("reg_lambda", .01, 15., log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", .6, 1.),
    }
    if task == "task3":
        params["histogram_weight"] = trial.suggest_categorical("histogram_weight", [0., .25, .5, .75])
    return params


def lgb_settings(params):
    return {**params, "random_state": 42, "n_jobs": THREADS, "verbosity": -1,
            "subsample": .8, "subsample_freq": 1, "deterministic": True, "force_col_wise": True}


def task1_components(train, y, fit, calibration, evaluate):
    sys.path.insert(0, str(ROOT / "notebooks/task1"))
    from task1_pipeline import (
        best_f2_threshold, best_macro_f2_threshold, fit_pipeline, predict_probability, reference_models,
    )

    features = train.drop(columns=["player_id", "is_cheater"])
    labeled = train.is_cheater.notna().to_numpy()
    X, unlabelled = features.loc[labeled].reset_index(drop=True), features.loc[~labeled]
    rows = np.r_[calibration, evaluate]
    fit_x, eval_x = X.iloc[fit], X.iloc[rows]
    calibration_size = len(calibration)

    def classify(p):
        cutoff = best_macro_f2_threshold(y[calibration], p[:calibration_size])
        return p[calibration_size:] >= cutoff

    models = reference_models()
    probability = np.column_stack([m.fit(fit_x, y[fit]).predict_proba(eval_x)[:, 1] for m in models])
    raw_blend = probability.mean(axis=1)
    imputed = fit_pipeline("imputed_lgb", fit_x, y[fit], unlabelled)
    imputed_p = predict_probability(imputed, eval_x)
    binary_cutoff = float(np.median([
        best_f2_threshold(y[calibration][half], imputed_p[:calibration_size][half])[0]
        for half in np.array_split(np.arange(calibration_size), 3)
    ]))
    references = {
        "current_imputed_binary_policy": imputed_p[calibration_size:] >= binary_cutoff,
        "imputed_macro_policy": classify(imputed_p),
        "raw_equal_blend_macro_policy": classify(raw_blend),
    }

    def candidate(params):
        model = lgb.LGBMClassifier(**lgb_settings(params)).fit(fit_x, y[fit])
        p = (model.predict_proba(eval_x)[:, 1] + probability[:, 1] + probability[:, 2]) / 3
        return classify(p)

    return references, candidate


def task2_components(train, y, fit, evaluate):
    sys.path.insert(0, str(ROOT / "notebooks/task2"))
    from task2_pipeline import AxisFeatures, align_categories, build_tree_features, fit_cat, fit_lgb, predict_cat

    # Team early stopping uses an internal subset of fitting rows. Both policies
    # use an identical feature view and the same fixed CatBoost contribution.
    a, b = train_test_split(fit, test_size=.12, stratify=y[fit], random_state=SEED + 3)
    X = train.drop(columns=["segment"])
    axis = AxisFeatures().fit(X.iloc[a], y[a])
    fit_x = build_tree_features(X.iloc[a], axis)
    valid_x = build_tree_features(X.iloc[b], axis)
    eval_x = build_tree_features(X.iloc[evaluate], axis)
    fit_x, valid_x = align_categories(fit_x, valid_x)
    fit_x, eval_x = align_categories(fit_x, eval_x)
    cat, _ = fit_cat(fit_x, y[a], valid_x, y[b])
    baseline, _ = fit_lgb(fit_x, y[a], valid_x, y[b])
    cat_probability = predict_cat(cat, eval_x)
    reference = (.7 * baseline.predict_proba(eval_x) + .3 * cat_probability).argmax(axis=1)

    def candidate(params):
        model = lgb.LGBMClassifier(**lgb_settings(params)).fit(fit_x, y[a])
        return (.7 * model.predict_proba(eval_x) + .3 * cat_probability).argmax(axis=1)

    return {"current_axis_blend": reference}, candidate


def task3_helpers(train):
    """Reuse definitions from the existing notebook without executing its workflow."""
    path = ROOT / "notebooks/task3/task3.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    scope = {
        "np": np, "pd": pd, "SEED": 42,
        "BASE_FEATURES": [c for c in train if c not in ("player_id", "spending_30d")],
        "CATEGORICAL": ["primary_game", "platform", "segment"],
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
    return scope["make_features"](train, "reconstruct_triangle")


def task3_lgb_prediction(fit_x, fit_y, eval_x, scale, eval_scale, params, levels, categories):
    Xa, Xb = fit_x.copy(), eval_x.copy()
    for col in categories:
        dtype = pd.CategoricalDtype(sorted(Xa[col].dropna().unique()))
        Xa[col], Xb[col] = Xa[col].astype(dtype), Xb[col].astype(dtype)
    positive = fit_y > 0
    settings = lgb_settings(params)
    clf = lgb.LGBMClassifier(**settings).fit(Xa, positive)
    p = clf.predict_proba(Xb)[:, 1]
    columns = [np.zeros(len(Xb))]
    for q in levels:
        loss = {"objective": "regression_l1"} if q == .5 else {"objective": "quantile", "alpha": q}
        model = lgb.LGBMRegressor(**settings, **loss)
        model.fit(Xa.iloc[positive], fit_y[positive] / scale[positive], sample_weight=scale[positive])
        columns.append(np.maximum(0., model.predict(Xb)))
    values = np.sort(np.column_stack(columns), axis=1)
    grid = np.r_[0., levels]
    alpha = np.clip(1 - .5 / np.maximum(p, 1e-12), 0., .5)
    lower = np.clip(np.searchsorted(grid, alpha, side="right") - 1, 0, len(grid) - 2)
    weight = (alpha - grid[lower]) / (grid[lower + 1] - grid[lower])
    row = np.arange(len(Xb))
    return np.where(p <= .5, 0., ((1-weight)*values[row, lower] + weight*values[row, lower+1]) * eval_scale)


def task3_components(train, y, fit, evaluate):
    scope = task3_helpers(train)
    X = task3_features(train, fit, scope)
    fit_x, eval_x = X.iloc[fit], X.iloc[evaluate]
    scope["GROUP_COLUMNS"] = {"reconstruct_triangle": X.columns.tolist()}
    bundle = scope["build_candidate"]("reconstruct_triangle", fit_x, pd.Series(y[fit], index=fit_x.index), {})
    reference = scope["predict_candidate"](bundle, eval_x)
    scale, eval_scale = (scope["spending_scale"](frame) for frame in [fit_x, eval_x])

    def candidate(params):
        params = params.copy()
        weight = params.pop("histogram_weight")
        prediction = task3_lgb_prediction(fit_x, y[fit], eval_x, scale, eval_scale, params,
                                          scope["QUANTILE_LEVELS"], scope["CATEGORICAL"])
        return weight * reference + (1 - weight) * prediction

    return {"current_reconstruct_triangle": reference}, candidate


def aligned_scores(task, y, predictions):
    if task == "task1":
        return macro_f2(y, predictions)
    if task == "task2":
        return float(f1_score(y, predictions, average="macro", labels=[0, 1, 2, 3], zero_division=0))
    return float(1 / (1 + mean_absolute_error(y, predictions) / y.mean()))


def run(task, n_trials, source, output):
    train_path = source / "train.csv"
    train = pd.read_csv(train_path)
    y = train[TARGETS[task]].dropna().to_numpy(dtype=float if task == "task3" else int)
    if task != "task1" and len(y) != len(train):
        raise ValueError(f"{task} has missing training labels.")
    fitting, calibration, selection, development, confirmation = splits_for(y, task)
    components = {"task1": task1_components, "task2": task2_components, "task3": task3_components}[task]
    output.mkdir(parents=True, exist_ok=False)
    print(f"{task}: fitting references and {n_trials} Optuna trials", flush=True)
    with threadpool_limits(limits=THREADS):
        if task == "task1":
            references, candidate = components(train, y, fitting, calibration, selection)
        else:
            references, candidate = components(train, y, fitting, selection)
        reference_selection = {key: aligned_scores(task, y[selection], p) for key, p in references.items()}
        study = optuna.create_study(direction="maximize",
                                    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=5))
        study.enqueue_trial(DEFAULTS[task])
        study.optimize(lambda trial: aligned_scores(task, y[selection], candidate(trial_params(trial, task))),
                       n_trials=n_trials)
        winner = study.best_params
        study.trials_dataframe().to_csv(output / "trials.csv", index=False)
        (output / "selection.json").write_text(json.dumps({
            "best_params": winner, "candidate_score": study.best_value, "references": reference_selection,
        }, indent=2), encoding="utf-8")
        print(f"{task}: selection locked, fitting confirmation models", flush=True)
        if task == "task1":
            a, b = train_test_split(development, test_size=.2, stratify=y[development],
                                    random_state=SEED + 2)
            references, candidate = components(train, y, a, b, confirmation)
        else:
            references, candidate = components(train, y, development, confirmation)
        prediction = candidate(winner)
    scores = {key: aligned_scores(task, y[confirmation], p) for key, p in references.items()}
    score = aligned_scores(task, y[confirmation], prediction)
    report = {
        "task": task, "metric": {"task1": "Macro F2", "task2": "Macro F1", "task3": "NMAE score"}[task],
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "optuna_version": optuna.__version__, "seed": SEED, "trials": n_trials, "best_params": winner,
        "rows": {"fit": len(fitting), "threshold_calibration": len(calibration),
                 "selection": len(selection), "confirmation": len(confirmation)},
        "selection_score": study.best_value, "selection_references": reference_selection,
        "confirmation_score": score, "confirmation_references": scores,
        "gain_vs_best_confirmation_reference": score - max(scores.values()),
        "note": "Reserved within this study. Earlier experiments used overlapping Train rows; no Kaggle score measured.",
    }
    if task == "task3":
        report["confirmation_mae_thb"] = float(mean_absolute_error(y[confirmation], prediction))
        report["reference_mae_thb"] = {key: float(mean_absolute_error(y[confirmation], p))
                                       for key, p in references.items()}
    np.savez_compressed(output / "confirmation.npz", rows=confirmation, y=y[confirmation],
                        candidate=prediction, **references)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TARGETS)
    parser.add_argument("--trials", type=int, default=16)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    source = args.data_dir or ROOT / "data" / args.task / "data/raw"
    run(args.task, args.trials, source, ROOT / "notebooks/ALL/runs" / f"optuna_{args.task}_{stamp}")
