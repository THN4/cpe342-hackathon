"""Task 2 - Player Segment Classification: shared feature pipeline and models.

Imported by task2.ipynb. Run from the repository root.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

RAW = Path("data/task2/data/raw")
OUT = Path("data/task2/outputs")
SEED = 42
N_CLASSES = 4

CATS = ["region", "platform", "device_type", "payment_method", "language",
        "account_status", "player_type_tag", "engagement_level", "loyalty_tier", "skill_tier"]
NOISE = ["random_metric_1", "random_metric_2", "random_metric_3"]
ORDINAL = {
    "loyalty_tier": {"Bronze": 0, "Silver": 1, "Gold": 2, "Platinum": 3, "Diamond": 4},
    "engagement_level": {"Low": 0, "Mid": 1, "High": 2, "Veteran": 3},
}


def load():
    train = pd.read_csv(RAW / "train.csv")
    test = pd.read_csv(RAW / "test.csv")
    y = train.pop("segment").astype(int).values
    return train, test, y


def numeric_cols(df):
    return [c for c in df.select_dtypes("number").columns if c not in NOISE]


class AxisFeatures:
    """Fit on training rows only.

    Segments form a 2x2 grid: engagement (Grinder/Whale high) x spending (Social/Whale high).
    Each numeric feature is rank-gaussianised against the training fold, then combined into
    two weighted scores. Weights = mean difference between the two sides of each axis.
    Missing values are skipped and the score is rescaled by the weights that are present.
    """

    def fit(self, df, y):
        self.cols = numeric_cols(df)
        self.ref = {c: np.sort(df[c].dropna().values) for c in self.cols}
        z = self._gauss(df)
        eng, spd = np.isin(y, [1, 3]), np.isin(y, [2, 3])
        self.w_eng = (z[eng].mean() - z[~eng].mean()).values
        self.w_spd = (z[spd].mean() - z[~spd].mean()).values
        return self

    def _gauss(self, df):
        out = {}
        for c in self.cols:
            r, v = self.ref[c], df[c].values
            q = (np.searchsorted(r, v, "left") + np.searchsorted(r, v, "right")) / 2 / len(r)
            out[c] = np.where(np.isnan(v), np.nan, norm.ppf(np.clip(q, 1e-4, 1 - 1e-4)))
        return pd.DataFrame(out, index=df.index)

    @staticmethod
    def _score(z, w):
        present = (~z.isna()).values
        num = (z.fillna(0).values * w).sum(1)
        den = np.sqrt(np.maximum((present * w ** 2).sum(1), 1e-9))
        return num / den

    def transform(self, df):
        z = self._gauss(df)
        return pd.DataFrame({"eng_score": self._score(z, self.w_eng),
                             "spd_score": self._score(z, self.w_spd)}, index=df.index), z


def build_tree_features(df, axis):
    X = df.drop(columns=["player_id"] + NOISE).copy()
    for c in CATS:
        X[c] = X[c].astype("category")
    scores, _ = axis.transform(df)
    X = pd.concat([X, scores], axis=1)
    X["n_missing"] = df[numeric_cols(df)].isna().sum(1)
    for c, m in ORDINAL.items():
        X[c + "_ord"] = df[c].map(m)
    return X


def align_categories(Xa, Xb):
    """Category levels come from the training frame `Xa` only.

    Levels in `Xb` (validation/test) that were not seen in training become NaN (unknown),
    so no information from `Xb` shapes the preprocessing.
    """
    for c in CATS:
        cats = sorted(set(Xa[c].dropna()))
        Xa[c] = pd.Categorical(Xa[c], categories=cats)
        Xb[c] = pd.Categorical(Xb[c], categories=cats)
    return Xa, Xb


def build_linear_features(df, axis, columns=None):
    scores, z = axis.transform(df)
    X = pd.concat([z.fillna(0), z.isna().astype(float).add_suffix("_na"), scores], axis=1)
    oh = pd.get_dummies(df[CATS].fillna("NA"), dtype=float)
    X = pd.concat([X, oh], axis=1)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


# ---------------------------------------------------------------- models
def fit_lgb(Xa, ya, Xb, yb):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=4000, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                           random_state=SEED, verbose=-1)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=[lgb.early_stopping(150, verbose=False)])
    return m, m.best_iteration_


def refit_lgb(X, y, n_iter):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=n_iter, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
                           random_state=SEED, verbose=-1)
    return m.fit(X, y)


def _xgb(n, es=None):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=n, learning_rate=0.03, max_depth=6, min_child_weight=5,
                             subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0, tree_method="hist",
                             enable_categorical=True, max_cat_to_onehot=8, objective="multi:softprob",
                             eval_metric="mlogloss", early_stopping_rounds=es, random_state=SEED, n_jobs=-1)


def fit_xgb(Xa, ya, Xb, yb):
    m = _xgb(4000, 150).fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m, m.best_iteration + 1


def refit_xgb(X, y, n_iter):
    return _xgb(n_iter).fit(X, y, verbose=False)


def _cat_frame(X):
    X = X.copy()
    for c in CATS:
        X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(object).map(str)
    return X


def _cat(n):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=n, learning_rate=0.06, depth=6, l2_leaf_reg=3,
                              loss_function="MultiClass", random_seed=SEED, verbose=0, thread_count=-1)


def fit_cat(Xa, ya, Xb, yb):
    m = _cat(4000)
    m.fit(_cat_frame(Xa), ya, cat_features=CATS, eval_set=(_cat_frame(Xb), yb),
          early_stopping_rounds=150, use_best_model=True)
    return m, m.get_best_iteration() + 1


def refit_cat(X, y, n_iter):
    return _cat(n_iter).fit(_cat_frame(X), y, cat_features=CATS)


def predict_cat(m, X):
    return m.predict_proba(_cat_frame(X))


def fit_lr(Xa, ya):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=0.5, max_iter=2000).fit(Xa, ya)
