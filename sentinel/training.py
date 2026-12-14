import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTENC
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import NUMERIC, WATCHED_FEATURES, Transaction, compact, encode
from .synthetic import generate

JOBS = 2


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            label = int(row.pop("is_fraud"))
            if label not in (0, 1):
                raise ValueError("is_fraud must be 0 or 1")
            yield Transaction.model_validate(row), label


def choose_threshold(y, scores, missed_cost, review_cost):
    y = np.asarray(y)
    fpr, recall, thresholds = roc_curve(y, scores, drop_intermediate=False)
    positives, negatives = np.count_nonzero(y), np.count_nonzero(y == 0)
    costs = (1 - recall) * positives * missed_cost + fpr * negatives * review_cost
    feasible = (recall > 0.80) & (fpr < 0.05)
    candidates = np.flatnonzero(feasible if feasible.any() else np.ones_like(feasible))
    winner = candidates[np.argmin(costs[candidates])]
    threshold = thresholds[winner]
    return float(threshold if np.isfinite(threshold) else np.nextafter(1.0, 2.0)), bool(feasible.any())


def evaluate(y, scores, threshold, missed_cost, review_cost):
    predicted = scores >= threshold
    tp = int(np.count_nonzero(predicted & (y == 1)))
    fp = int(np.count_nonzero(predicted & (y == 0)))
    fn = int(np.count_nonzero(~predicted & (y == 1)))
    tn = int(np.count_nonzero(~predicted & (y == 0)))
    return {
        "rows": len(y), "fraud_count": tp + fn, "recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn), "precision": tp / max(1, tp + fp),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)), "brier_score": float(brier_score_loss(y, scores)),
        "estimated_cost": fn * missed_cost + fp * review_cost,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def baselines(raw_train, y_train, x_threshold, y_threshold, x_test, y_test, costs):
    resampled, labels = SMOTENC(
        categorical_features=list(range(len(NUMERIC), raw_train.shape[1])),
        sampling_strategy=max(0.10, (y_train.sum() + 1) / (len(y_train) - y_train.sum())),
        k_neighbors=min(5, int(y_train.sum()) - 1), random_state=42,
    ).fit_resample(raw_train, y_train)
    resampled = encode(resampled)
    models = {
        "Logistic regression + SMOTENC": make_pipeline(StandardScaler(), LogisticRegression(max_iter=400)),
        "Random forest + SMOTENC": RandomForestClassifier(
            n_estimators=70, max_depth=10, min_samples_leaf=4, n_jobs=JOBS, random_state=42,
        ),
    }
    report = {}
    for name, model in models.items():
        model.fit(resampled, labels)
        threshold, _ = choose_threshold(y_threshold, model.predict_proba(x_threshold)[:, 1], *costs)
        report[name] = evaluate(y_test, model.predict_proba(x_test)[:, 1], threshold, *costs)
    return report


def drift_reference(raw_train):
    reference = {}
    for name, column in WATCHED_FEATURES.items():
        values = raw_train[:, column]
        cuts = np.unique(np.quantile(values, np.arange(1, 10) / 10))
        counts = np.bincount(np.searchsorted(cuts, values, side="right"), minlength=len(cuts) + 1)
        reference[name] = {"cuts": cuts.tolist(), "proportions": (counts / len(values)).tolist()}
    return reference


def train(rows, output, costs, source):
    ordered = sorted(rows, key=lambda pair: pair[0].timestamp)
    raw = np.array([compact(row) for row, _ in ordered], dtype=np.float32)
    y = np.array([label for _, label in ordered], dtype=np.int32)
    x = encode(raw)
    boundaries = [int(len(y) * share) for share in (0.60, 0.70, 0.85)]
    x_train, x_cal, x_threshold, x_test = np.split(x, boundaries)
    y_train, y_cal, y_threshold, y_test = np.split(y, boundaries)
    splits = tuple(TimeSeriesSplit(n_splits=3).split(x_train))
    label_sets = [y_train, y_cal, y_threshold, y_test]
    label_sets.extend(y_train[indices] for fold in splits for indices in fold)
    if any(np.count_nonzero(labels == value) < 2 for labels in label_sets for value in (0, 1)):
        raise ValueError("Each chronological split and tuning fold requires at least two examples of each class.")
    if y_train.mean() >= 0.5:
        raise ValueError("Training expects fraud to be the minority class.")

    ratio = int(np.count_nonzero(y_train == 0)) / int(np.count_nonzero(y_train))
    search = GridSearchCV(
        XGBClassifier(
            tree_method="hist", n_estimators=100, learning_rate=0.10, subsample=0.85,
            colsample_bytree=0.9, eval_metric="logloss", random_state=42, n_jobs=JOBS,
        ),
        {"max_depth": [2, 4], "scale_pos_weight": [np.sqrt(ratio), ratio]},
        scoring="average_precision", cv=splits, error_score="raise",
    ).fit(x_train, y_train)
    model = search.best_estimator_
    calibration = LogisticRegression().fit(model.predict(x_cal, output_margin=True)[:, None], y_cal)

    def probabilities(matrix):
        return calibration.predict_proba(model.predict(matrix, output_margin=True)[:, None])[:, 1]

    threshold, feasible = choose_threshold(y_threshold, probabilities(x_threshold), *costs)
    report = evaluate(y_test, probabilities(x_test), threshold, *costs)
    train_data = raw[:boundaries[0]]
    baseline_report = baselines(train_data, y_train, x_threshold, y_threshold, x_test, y_test, costs)
    isolation = IsolationForest(n_estimators=60, contamination="auto", random_state=42, n_jobs=JOBS)
    isolation.fit(train_data[y_train == 0, :len(NUMERIC)])
    anomaly = -isolation.score_samples(raw[boundaries[-1]:, :len(NUMERIC)])
    output.mkdir(parents=True, exist_ok=True)
    booster = model.get_booster().save_raw(raw_format="ubj")
    model_file = output / "model.ubj"
    model_file.write_bytes(booster)
    metadata = {
        "model_version": hashlib.sha256(booster).hexdigest()[:12],
        "source": source, "rows": len(y), "fraud_rate": float(y.mean()),
        "threshold": threshold, "targets_met_on_threshold_split": feasible,
        "calibration": {"slope": float(calibration.coef_[0][0]), "intercept": float(calibration.intercept_[0])},
        "costs": {"missed_fraud": costs[0], "false_alert": costs[1]},
        "best_params": {name: float(value) for name, value in search.best_params_.items()},
        "threshold_validation": evaluate(y_threshold, probabilities(x_threshold), threshold, *costs),
        "test": report, "baselines": baseline_report,
        "isolation_forest_test_average_precision": float(average_precision_score(y_test, anomaly)),
        "reference": drift_reference(train_data),
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate SentinelGuard using chronological splits.")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--count", type=int, default=80_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--missed-cost", type=float, default=50)
    parser.add_argument("--review-cost", type=float, default=1)
    args = parser.parse_args()
    costs = args.missed_cost, args.review_cost
    if args.count < 1 or any(not np.isfinite(cost) or cost <= 0 for cost in costs):
        parser.error("Count and costs must be positive and finite.")
    source = f"synthetic (seed {args.seed})" if args.csv is None else "user-supplied labeled CSV"
    rows = generate(args.count, args.seed) if args.csv is None else csv_rows(args.csv)
    train(rows, args.output, costs, source)


if __name__ == "__main__":
    main()
