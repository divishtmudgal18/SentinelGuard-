import argparse
import json
from time import perf_counter

import numpy as np
import requests

from .synthetic import generate


def replay(session, url, count):
    inference, elapsed = [], []
    warmup = 10
    session.get(f"{url}/health", timeout=10).raise_for_status()
    for i, (row, fraud) in enumerate(generate(warmup + count, seed=51)):
        payload = row.model_dump(mode="json")
        # Keep scoring and labeling independent so label time is excluded from latency.
        started = perf_counter()
        response = session.post(f"{url}/score", json=payload, timeout=10)
        elapsed_ms = (perf_counter() - started) * 1000
        response.raise_for_status()
        result = response.json()
        outcome = session.put(
            f"{url}/outcomes/{result['scoring_id']}", json={"is_fraud": bool(fraud)}, timeout=10,
        )
        outcome.raise_for_status()
        if i >= warmup:
            inference.append(result["inference_ms"])
            elapsed.append(elapsed_ms)
    return {
        "measured_requests": len(elapsed), "warmup_requests": warmup,
        "inference_includes_explanations": True,
        "inference_p50_ms": round(float(np.median(inference)), 3),
        "inference_p95_ms": round(float(np.percentile(inference, 95)), 3),
        "inference_max_ms": round(float(max(inference)), 3),
        "http_p95_ms": round(float(np.percentile(elapsed, 95)), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Send labeled synthetic traffic and measure warm request latency.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=240)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    with requests.Session() as session:
        print(json.dumps(replay(session, args.url.rstrip("/"), args.count), indent=2))


if __name__ == "__main__":
    main()
