import math
import unittest

from fastapi.testclient import TestClient

from sentinel.api import create_app
from sentinel.monitor import Monitor
from sentinel.training import choose_threshold


TRANSACTION = {
    "amount": 24000, "timestamp": "2025-01-01T13:30:00+05:30", "transaction_type": "transfer",
    "merchant_category": "digital", "country": "GB", "device_risk": 0.92, "ip_risk": 0.89,
}


class ProjectTests(unittest.TestCase):
    def test_api_scores_and_explains_then_records_outcome(self):
        with TestClient(create_app()) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            response = client.post("/score", json=TRANSACTION)
            self.assertEqual(response.status_code, 200)
            score = response.json()
            self.assertEqual(score["decision"], "review")
            explanation = score["explanation"]
            contributions = sum(entry["contribution"] for entry in explanation["features"])
            self.assertTrue(math.isclose(
                explanation["base_value"] + contributions, explanation["raw_margin"], abs_tol=2e-5,
            ))
            self.assertEqual(client.put(
                f"/outcomes/{score['scoring_id']}", json={"is_fraud": True},
            ).status_code, 200)
            monitor = client.get("/monitor").json()
            self.assertEqual(monitor["recall"], 1)
            self.assertEqual(monitor["recent_alerts"][0]["confirmed_fraud"], True)
            self.assertIn("sentinelguard_decisions_total", client.get("/metrics").text)
            self.assertIsNone(client.post("/score?explain=false", json=TRANSACTION).json()["explanation"])
            self.assertEqual(client.put("/outcomes/unknown", json={"is_fraud": True}).status_code, 404)

    def test_api_rejects_invalid_inputs(self):
        with TestClient(create_app()) as client:
            response = client.post("/score", json={**TRANSACTION, "timestamp": "2025-01-01T13:30:00"})
            self.assertEqual(response.status_code, 422)
            response = client.post("/score", json={**TRANSACTION, "device_risk": 1.2})
            self.assertEqual(response.status_code, 422)

    def test_threshold_equal_score_ties_preserve_targets(self):
        threshold, feasible = choose_threshold([0, 0, 1, 1], [0.1, 0.1, 0.8, 0.8], 50, 1)
        self.assertTrue(feasible)
        self.assertAlmostEqual(threshold, 0.8)

    def test_window_evicts_and_identifies_drift(self):
        reference = {
            name: {"cuts": [0.5], "proportions": [0.5, 0.5]} for name in ["amount", "device_risk", "ip_risk"]
        }
        monitor = Monitor(reference, capacity=2, minimum=2)
        score = {"decision": "clear"}
        monitor.record("a", [1, 0, 0, 1, 1], score, 0.001, True)
        self.assertEqual(monitor.snapshot()["drift_psi"], {})
        monitor.record("b", [1, 0, 0, 1, 1], score, 0.001, True)
        monitor.record("c", [1, 0, 0, 1, 1], score, 0.001, True)
        self.assertFalse(monitor.label("a", True))
        self.assertEqual(set(monitor.snapshot()["drift_alerts"]), set(reference))


if __name__ == "__main__":
    unittest.main()
