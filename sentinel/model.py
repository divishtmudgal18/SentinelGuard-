import hashlib
import json
import os
from pathlib import Path

import xgboost as xgb
from scipy.special import expit

from .features import CATEGORIES, FEATURES, compact, encode

GROUPS = {
    "amount": [0],
    "time_of_day": [1, 2],
    "device_risk": [3],
    "ip_risk": [4],
    **{name: [FEATURES.index(f"{name}={value}") for value in values] for name, values in CATEGORIES},
}


def artifact_dir():
    bucket = os.getenv("MODEL_BUCKET")
    if bucket:
        import boto3

        directory = Path("/tmp/sentinelguard-model")
        directory.mkdir(exist_ok=True)
        prefix = os.environ["MODEL_PREFIX"].strip("/")
        s3 = boto3.client("s3")
        for filename in ("model.ubj", "metadata.json"):
            s3.download_file(bucket, f"{prefix}/{filename}", str(directory / filename))
        return directory
    return Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parents[1] / "artifacts"))


class Scorer:
    def __init__(self, directory):
        self.metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        raw_model = (directory / "model.ubj").read_bytes()
        if hashlib.sha256(raw_model).hexdigest()[:12] != self.metadata["model_version"]:
            raise ValueError("Model and metadata versions do not match")
        self.booster = xgb.Booster(params={"nthread": 1}, model_file=bytearray(raw_model))
        self.booster.set_param({"nthread": 1})
        self.calibration = self.metadata["calibration"]
        self.threshold = self.metadata["threshold"]

    def score(self, transaction, explain=True):
        values = compact(transaction)
        matrix = xgb.DMatrix(encode([values]), nthread=1)
        margin = float(self.booster.predict(matrix, output_margin=True)[0])
        probability = float(expit(margin * self.calibration["slope"] + self.calibration["intercept"]))
        result = {
            "risk_score": probability,
            "decision": "review" if probability >= self.threshold else "clear",
            "threshold": self.threshold,
            "model_version": self.metadata["model_version"],
            "explanation": None,
        }
        if explain:
            contributions = self.booster.predict(matrix, pred_contribs=True)[0]
            grouped = [(name, float(contributions[indices].sum())) for name, indices in GROUPS.items()]
            grouped.sort(key=lambda entry: abs(entry[1]), reverse=True)
            result["explanation"] = {
                "scale": "raw_log_odds",
                "base_value": float(contributions[-1]),
                "raw_margin": margin,
                "features": [{"feature": name, "contribution": contribution} for name, contribution in grouped],
            }
        return result, values
