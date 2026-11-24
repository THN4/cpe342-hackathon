"""Validate Optuna class offsets using saved Task 4 Train OOF predictions."""

import argparse
import hashlib
import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CLASSES = np.arange(5)
LABEL_MAPPING = {"7-11k": 0, "fiven": 1, "freefried": 2, "pube": 3, "roblock": 4}


def load_train_artifacts(folder):
    metadata = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
    mapping = metadata.get("label_mapping") or metadata.get("training_config", {}).get(
        "common", {}).get("label_mapping")
    if mapping != LABEL_MAPPING:
        raise ValueError("Unexpected Task 4 class mapping.")
    oof = pd.read_csv(folder / "oof_predictions.csv")
    assignments = pd.read_csv(folder / "fold_assignments.csv")
    image = metadata.get("image_column")
    if image not in oof or image not in assignments:
        choices = set(oof) & set(assignments) & {"file_name", "_image_filename", "image_filename", "filename"}
        if len(choices) != 1:
            raise ValueError("Need a unique image key in both Train artifacts.")
        image = choices.pop()
    label = metadata.get("label_column")
    if label not in oof or label not in assignments:
        choices = set(oof) & set(assignments) & {"class", "label"}
        if len(choices) != 1:
            raise ValueError("Need a unique label column in both Train artifacts.")
        label = choices.pop()
    for frame in [oof, assignments]:
        if frame[image].isna().any() or not frame[image].is_unique:
            raise ValueError("Train image keys must be present and unique.")
    if set(oof[image]) != set(assignments[image]):
        raise ValueError("Train image keys differ across artifacts.")
    assignments = assignments.set_index(image).loc[oof[image]]
    y = oof[label].to_numpy()
    folds = assignments["_fold"].to_numpy()
    group_column = "_group" if "_group" in assignments else "_hash"
    groups = assignments[group_column].to_numpy()
    if set(y) != set(CLASSES) or not np.array_equal(y, assignments[label]):
        raise ValueError("Train labels or their order differ across artifacts.")
    if not np.array_equal(oof["_fold"], folds) or len(np.unique(folds)) < 3:
        raise ValueError("Expected at least three consistent OOF folds.")
    for col in {"_hash", group_column}:
        if assignments[col].isna().any() or assignments.groupby(col)["_fold"].nunique().max() != 1:
            raise ValueError("An image group is missing or crosses OOF folds.")
    probability = np.load(folder / "oof_probabilities.npy", allow_pickle=False)
    if (probability.shape != (len(y), 5) or not np.isfinite(probability).all()
            or (probability < 0).any() or not np.allclose(probability.sum(1), 1., atol=1e-5)
            or not np.array_equal(probability.argmax(1), oof["prediction"])):
        raise ValueError("Saved probabilities do not match Train OOF labels/order.")
    return y.astype(int), probability, folds, groups


def macro_f1(y, prediction):
    confusion = np.bincount(5 * y + prediction, minlength=25).reshape(5, 5)
    denominator = confusion.sum(0) + confusion.sum(1)
    return float(np.divide(2 * np.diag(confusion), denominator,
                           out=np.zeros(5), where=denominator > 0).mean())


def fit_offsets(y, logits, trials, seed):
    def objective(trial):
        offsets = np.array([0., *(trial.suggest_float(f"class_{i}", -.3, .3) for i in range(1, 5))])
        return macro_f1(y, (logits + offsets).argmax(1))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({f"class_{i}": 0. for i in range(1, 5)})
    study.optimize(objective, n_trials=trials)
    return np.array([0., *(study.best_params[f"class_{i}"] for i in range(1, 5))])


def cross_validate(y, probability, folds, groups, trials, seed=342):
    """Calibrate offsets on one half of each held-out image fold, score the other."""
    logits = np.log(np.clip(probability, 1e-12, 1.))
    adjusted = np.full(len(y), -1, dtype=int)
    per_fold = []
    for fold in np.unique(folds):
        rows = np.flatnonzero(folds == fold)
        cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
        for a, b in cv.split(logits[rows], y[rows], groups[rows]):
            calibration, validation = rows[a], rows[b]
            if set(y[calibration]) != set(CLASSES) or set(y[validation]) != set(CLASSES):
                raise ValueError("Each calibration and scoring subset needs all five classes.")
            offsets = fit_offsets(y[calibration], logits[calibration], trials, seed)
            adjusted[validation] = (logits[validation] + offsets).argmax(1)
        before = macro_f1(y[rows], probability[rows].argmax(1))
        after = macro_f1(y[rows], adjusted[rows])
        per_fold.append({"fold": int(fold), "reference": before, "adjusted": after, "gain": after - before})
    assert np.all(adjusted >= 0)
    baseline = macro_f1(y, probability.argmax(1))
    score = macro_f1(y, adjusted)
    return {
        "reference_macro_f1": baseline, "adjusted_macro_f1": score,
        "gain": score - baseline, "folds": per_fold, "trials_per_calibration": trials, "seed": seed,
        "note": "Train OOF postprocessing validation. Base checkpoint selection may use its OOF fold.",
    }


def frozen_train_embeddings(archive):
    """Use the permitted pretrained encoder, with only Train images as input."""
    import torch
    from PIL import Image
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    from torchvision.transforms import Compose, Normalize, Resize, ToTensor

    if not torch.cuda.is_available():
        raise RuntimeError("The frozen-feature extraction experiment requires a CUDA GPU.")
    device = torch.device("cuda")
    # Full-frame resize retains HUD elements around the screenshot border.
    transform = Compose([Resize((128, 256)), ToTensor(),
                         Normalize([.485, .456, .406], [.229, .224, .225])])
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1
    model = efficientnet_b0(weights=weights).to(device).eval()
    groups, embeddings = [], []
    with ZipFile(archive) as images:
        csv_bytes = images.read("train.csv")
        train = pd.read_csv(io.BytesIO(csv_bytes))
        if (not {"id", "file_name", "label"} <= set(train)
                or not train.file_name.is_unique or train.file_name.isna().any()
                or set(train.label.unique()) != set(CLASSES)):
            raise ValueError("Unexpected Task 4 Train image IDs or labels.")
        names = train.file_name.tolist()
        if any(Path(name).name != name or "/" in name or "\\" in name for name in names):
            raise ValueError("Train image names must be plain filenames.")
        for begin in range(0, len(names), 64):
            batch = []
            for name in names[begin:begin + 64]:
                payload = images.read("train/" + name)
                with Image.open(io.BytesIO(payload)) as source:
                    image = source.convert("RGB")
                digest = hashlib.sha256(repr(image.size).encode())
                digest.update(image.tobytes())
                groups.append(digest.hexdigest())
                batch.append(transform(image))
            tensor = torch.stack(batch).to(device)
            with torch.inference_mode(), torch.autocast(device_type="cuda"):
                value = model.avgpool(model.features(tensor)).flatten(1)
            embeddings.append(value.float().cpu().numpy())
            if begin % 4096 == 0:
                print(f"Encoded {min(begin + 64, len(names)):,}/{len(names):,} Train images", flush=True)
    return np.concatenate(embeddings), train.label.to_numpy(dtype=int), np.array(groups), {
        "train_csv_sha256": hashlib.sha256(csv_bytes).hexdigest(), "encoder_weights": str(weights),
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(device),
    }


def tune_frozen_head(X, y, groups, trials):
    """Compare tuned and fixed logistic heads with a reserved group split."""
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=342)
    fit_all, confirmation = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=343)
    aa, bb = next(inner.split(X[fit_all], y[fit_all], groups[fit_all]))
    fitting, selection = fit_all[aa], fit_all[bb]
    baseline = {"C": 1., "weight_exponent": 0.}

    def model_fit(fit, evaluate):
        scaler = StandardScaler().fit(X[fit])
        a, b = scaler.transform(X[fit]), scaler.transform(X[evaluate])
        counts = np.bincount(y[fit], minlength=5)
        if (counts == 0).any() or set(y[evaluate]) != set(CLASSES):
            raise ValueError("All five classes are required on both sides of the grouped split.")

        def predict(params):
            row_weights = (len(fit) / (len(CLASSES) * counts[y[fit]])) ** params["weight_exponent"]
            model = LogisticRegression(C=params["C"], max_iter=250)
            return model.fit(a, y[fit], sample_weight=row_weights).predict(b)
        return predict

    with threadpool_limits(limits=4):
        predict = model_fit(fitting, selection)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=342))
        study.enqueue_trial(baseline)

        def objective(trial):
            params = {"C": trial.suggest_float("C", 1e-4, 2., log=True),
                      "weight_exponent": trial.suggest_float("weight_exponent", 0., 1.)}
            return macro_f1(y[selection], predict(params))

        study.optimize(objective, n_trials=trials)
        print("Best head parameters locked:", study.best_params, flush=True)
        confirm = model_fit(fit_all, confirmation)
        before = macro_f1(y[confirmation], confirm(baseline))
        after = macro_f1(y[confirmation], confirm(study.best_params))
    return {
        "metric": "Macro F1", "mode": "frozen_efficientnet_head", "trials": trials,
        "train_rows": len(y), "image_groups": len(np.unique(groups)),
        "fitting_rows": len(fitting), "selection_rows": len(selection), "confirmation_rows": len(confirmation),
        "best_params": study.best_params, "selection_macro_f1": study.best_value,
        "fixed_frozen_head_confirmation_macro_f1": before, "tuned_frozen_head_confirmation_macro_f1": after,
        "gain_vs_frozen_head": after - before,
        "note": "Fixed frozen head is this study's reference. The team's fine-tuned model has no paired score on this split.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-artifact-dir", type=Path)
    source.add_argument("--image-zip", type=Path)
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.train_artifact_dir:
        report = cross_validate(*load_train_artifacts(args.train_artifact_dir), args.trials)
    else:
        X, y, groups, provenance = frozen_train_embeddings(args.image_zip)
        report = {**tune_frozen_head(X, y, groups, args.trials), **provenance}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = Path(__file__).resolve().parents[2] / "notebooks/ALL/runs" / f"optuna_task4_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    encoded = json.dumps(report, indent=2)
    (output / "validation.json").write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
