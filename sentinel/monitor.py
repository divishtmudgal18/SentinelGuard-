from collections import OrderedDict
from threading import Lock

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from .features import WATCHED_FEATURES


class Monitor:
    def __init__(self, reference, capacity=2000, minimum=200):
        self.reference = reference
        self.capacity = capacity
        self.minimum = minimum
        self.rows = OrderedDict()
        self.lock = Lock()
        self.registry = CollectorRegistry()
        self.decisions = Counter("sentinelguard_decisions", "Scored decisions", ["decision"], registry=self.registry)
        self.latency = Histogram(
            "sentinelguard_inference_seconds", "Inference latency including explanations", ["explain"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
            registry=self.registry,
        )
        self.psi = Gauge("sentinelguard_feature_psi", "Rolling population stability index", ["feature"], registry=self.registry)
        self.labels = Gauge("sentinelguard_labeled_class", "Labeled transactions in the window", ["class"], registry=self.registry)
        self.performance = Gauge("sentinelguard_model_performance", "Rolling labeled performance", ["metric"], registry=self.registry)

    def record(self, scoring_id, values, result, duration, explain):
        self.decisions.labels(result["decision"]).inc()
        self.latency.labels(str(explain).lower()).observe(duration)
        with self.lock:
            self.rows[scoring_id] = (values, result, None)
            if len(self.rows) > self.capacity:
                self.rows.popitem(last=False)

    def label(self, scoring_id, fraud):
        with self.lock:
            if scoring_id not in self.rows:
                return False
            values, result, _ = self.rows[scoring_id]
            self.rows[scoring_id] = (values, result, fraud)
        return True

    def snapshot(self):
        with self.lock:
            rows = tuple(self.rows.values())
        drift = {}
        if len(rows) >= self.minimum:
            features = np.array([values for values, _, _ in rows])
            for name, column in WATCHED_FEATURES.items():
                reference = self.reference[name]
                expected = np.asarray(reference["proportions"]) + 1e-6
                bins = np.searchsorted(reference["cuts"], features[:, column], side="right")
                observed = np.bincount(bins, minlength=len(expected)) / len(rows) + 1e-6
                drift[name] = float(np.sum((observed - expected) * np.log(observed / expected)))
                self.psi.labels(name).set(drift[name])

        positives = [decision for _, decision, fraud in rows if fraud is True]
        negatives = [decision for _, decision, fraud in rows if fraud is False]
        recall = sum(decision["decision"] == "review" for decision in positives) / len(positives) if positives else None
        fpr = sum(decision["decision"] == "review" for decision in negatives) / len(negatives) if negatives else None
        self.labels.labels("fraud").set(len(positives))
        self.labels.labels("legitimate").set(len(negatives))
        for name, value in {"recall": recall, "false_positive_rate": fpr}.items():
            self.performance.labels(name).set(float("nan") if value is None else value)
        return {
            "window_size": len(rows), "window_capacity": self.capacity, "minimum_drift_sample": self.minimum,
            "drift_psi": drift, "drift_alerts": [name for name, value in drift.items() if value >= 0.25],
            "labeled_fraud": len(positives), "labeled_legitimate": len(negatives),
            "recall": recall, "false_positive_rate": fpr,
            "recent_alerts": [
                {"scoring_id": decision["scoring_id"], "scored_at": decision["scored_at"],
                 "risk_score": decision["risk_score"], "confirmed_fraud": fraud}
                for _, decision, fraud in reversed(rows) if decision["decision"] == "review"
            ][:20],
        }
