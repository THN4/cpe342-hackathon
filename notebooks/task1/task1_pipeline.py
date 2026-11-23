"""Train-only Task 1 feature imputation and threshold experiments.

All learned preprocessing belongs to a fitting fold. Test data is accepted only
by the prediction functions; no function downloads data or exports submissions.
"""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

SEED = 42
IMPUTE_COLUMNS = ["account_age_days", "friend_network_size"]
PROCEDURES = ["raw_blend", "raw_lgb", "imputed_lgb"]
THRESHOLD_METHODS = ["pooled_f2", "median_inner", "expected_f2"]


def validate_features(frame):
    if {"player_id", "is_cheater"}.intersection(frame.columns):
        raise ValueError("Exclude identifiers and targets from model features.")
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame):
        raise ValueError("Task 1 expects numeric predictors.")


def fit_feature_imputers(fitting_features, unlabeled_train_features):
    """Learn continuous-feature reconstruction from permitted Train rows only.

    The caller must exclude its outer/inner validation rows. Additional rows may
    only be the competition's unlabeled TRAIN rows, never Test rows.
    """
    validate_features(fitting_features)
    validate_features(unlabeled_train_features)
    if fitting_features.columns.tolist() != unlabeled_train_features.columns.tolist():
        raise ValueError("Labeled and unlabeled Train feature schemas differ.")
    pool = pd.concat([fitting_features, unlabeled_train_features], ignore_index=True)
    result = {}
    for name in IMPUTE_COLUMNS:
        predictors = [c for c in pool if c != name]
        observed = pool[name].notna()
        model = LGBMRegressor(
            n_estimators=200, learning_rate=0.05, num_leaves=31,
            min_child_samples=50, reg_lambda=5.0,
            random_state=SEED, n_jobs=4, verbosity=-1,
        )
        model.fit(pool.loc[observed, predictors], pool.loc[observed, name])
        result[name] = {"columns": predictors, "model": model}
    return result


def build_feature_view(frame, imputers):
    """Keep original NaN inputs and append filled copies of two features."""
    validate_features(frame)
    result = frame.copy()
    for name, item in imputers.items():
        filled = frame[name].copy()
        missing = filled.isna()
        if missing.any():
            filled.loc[missing] = item["model"].predict(frame.loc[missing, item["columns"]])
        result[name + "_filled"] = filled
    return result


def reference_models():
    """Same algorithms and statistical parameters as the peer's production run."""
    return [
        LGBMClassifier(
            n_estimators=600, learning_rate=0.02, num_leaves=31,
            min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=SEED, n_jobs=4, verbosity=-1,
        ),
        XGBClassifier(
            n_estimators=500, learning_rate=0.03, max_depth=6,
            min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", random_state=SEED, n_jobs=4, eval_metric="logloss",
        ),
        CatBoostClassifier(
            iterations=800, learning_rate=0.05, depth=6,
            random_seed=SEED, verbose=False, thread_count=4, allow_writing_files=False,
        ),
    ]


def fit_pipeline(name, fitting_features, y, unlabeled_train_features):
    if name not in PROCEDURES:
        raise ValueError(name)
    validate_features(fitting_features)
    imputers = (fit_feature_imputers(fitting_features, unlabeled_train_features)
                if name == "imputed_lgb" else {})
    view = build_feature_view(fitting_features, imputers)
    models = reference_models()
    if name != "raw_blend":
        models = models[:1]
    return {
        "name": name, "raw_features": fitting_features.columns.tolist(),
        "features": view.columns.tolist(), "imputers": imputers,
        "models": [model.fit(view, y) for model in models],
    }


def predict_probability(bundle, frame):
    view = build_feature_view(frame[bundle["raw_features"]], bundle["imputers"])
    if view.columns.tolist() != bundle["features"]:
        raise ValueError("Prediction feature order differs from training.")
    p = np.mean([m.predict_proba(view)[:, 1] for m in bundle["models"]], axis=0)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities.")
    return p


def best_f2_threshold(y, probability):
    y, p = np.asarray(y), np.asarray(probability, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or not len(y):
        raise ValueError("Expected nonempty equal-length one-dimensional arrays.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Threshold training requires both binary classes.")
    precision, recall, thresholds = precision_recall_curve(y, p)
    scores = 5 * precision[:-1] * recall[:-1] / np.maximum(4 * precision[:-1] + recall[:-1], 1e-12)
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def best_macro_f2_threshold(y, probability):
    """Maximize mean F2 over classes 0 and 1, keeping tied probabilities together."""
    y, p = np.asarray(y), np.asarray(probability, dtype=float)
    if y.ndim != 1 or y.shape != p.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Macro F2 calibration requires matching vectors and both binary classes.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities.")
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order].astype(int)
    cuts = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    tp = np.r_[0, np.cumsum(y)[cuts]]
    fp = np.r_[0, cuts + 1] - tp
    fn, tn = y.sum() - tp, (y == 0).sum() - fp
    positive = 5 * tp / (5 * tp + 4 * fn + fp)
    negative = 5 * tn / (5 * tn + 4 * fp + fn)
    thresholds = np.r_[np.nextafter(p[0], np.inf), p[cuts]]
    return float(thresholds[np.argmax(positive + negative)])


def expected_f2_threshold(raw_probability, calibrated_probability):
    """Maximize expected F2, keeping equal-probability observations together."""
    p = np.asarray(raw_probability, dtype=float)
    calibrated = np.asarray(calibrated_probability, dtype=float)
    if p.shape != calibrated.shape or p.ndim != 1 or not len(p):
        raise ValueError("Invalid probability arrays.")
    if not np.isfinite(p).all() or not np.isfinite(calibrated).all():
        raise ValueError("Non-finite probabilities.")
    if ((p < 0) | (p > 1) | (calibrated < 0) | (calibrated > 1)).any() or calibrated.sum() <= 0:
        raise ValueError("Invalid probability range or total.")
    order = np.argsort(-p, kind="stable")
    sorted_raw = p[order]
    expected_tp = np.cumsum(calibrated[order])
    scores = 5 * expected_tp / (4 * calibrated.sum() + np.arange(1, len(p) + 1))
    last_in_tie = np.r_[sorted_raw[:-1] != sorted_raw[1:], True]
    choices = np.flatnonzero(last_in_tie)
    best = choices[np.argmax(scores[choices])]
    return float(sorted_raw[best])


def threshold_choices(y, probability, inner_fold_ids):
    p = np.asarray(probability, dtype=float)
    y, ids = np.asarray(y), np.asarray(inner_fold_ids)
    pooled, _ = best_f2_threshold(y, p)
    median = float(np.median([
        best_f2_threshold(y[ids == k], p[ids == k])[0] for k in np.unique(ids)
    ]))
    logits = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    calibration = LogisticRegression(C=100.0, max_iter=200).fit(logits, y)
    if calibration.coef_[0, 0] <= 0:
        raise ValueError("Expected a monotone-increasing probability calibration.")
    calibrated = calibration.predict_proba(logits)[:, 1]
    return {
        "pooled_f2": pooled, "median_inner": median,
        "expected_f2": expected_f2_threshold(p, calibrated),
    }
