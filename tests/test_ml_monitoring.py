import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml_monitoring import (  # noqa: E402
    accuracy,
    accuracy_by_window,
    build_dashboard_html,
    detect_drift,
    evaluate_alerts,
    generate_prediction_log,
    mean_shift,
    population_stability_index,
    summarize_monitoring,
)


class TestDriftMetrics(unittest.TestCase):
    def test_psi_near_zero_for_identical_distribution(self):
        rng = np.random.default_rng(1)
        sample = rng.normal(0, 1, 2000)
        self.assertLess(population_stability_index(sample, sample.copy()), 0.01)

    def test_psi_large_for_shifted_distribution(self):
        rng = np.random.default_rng(1)
        reference = rng.normal(0, 1, 2000)
        shifted = rng.normal(2.5, 1, 2000)
        self.assertGreater(population_stability_index(reference, shifted), 0.25)

    def test_mean_shift_sign_and_size(self):
        reference = np.array([0.0, 10.0] * 50)  # mean 5, std 5
        self.assertAlmostEqual(mean_shift(reference, reference + 5), 1.0)
        self.assertAlmostEqual(mean_shift(reference, reference), 0.0)

    def test_detect_drift_flags_shifted_features(self):
        reference = generate_prediction_log(seed=3, drift=0.0)
        current = generate_prediction_log(seed=4, drift=1.5)
        report = detect_drift(reference, current)
        self.assertEqual(set(report), {"age", "income_k", "session_minutes", "clicks"})
        self.assertTrue(any(stats["drifted"] for stats in report.values()))


class TestAccuracyAndAlerts(unittest.TestCase):
    def test_accuracy_and_windows(self):
        records = generate_prediction_log(n=300, seed=5)
        self.assertTrue(0.0 <= accuracy(records) <= 1.0)
        windows = accuracy_by_window(records, window_days=10)
        self.assertEqual(sum(w["n"] for w in windows), 300)
        self.assertTrue(all(0.0 <= w["accuracy"] <= 1.0 for w in windows))

    def test_healthy_summary_has_no_alerts(self):
        reference = generate_prediction_log(seed=3, drift=0.0)
        current = generate_prediction_log(seed=6, drift=0.0)
        summary = summarize_monitoring(reference, current)
        self.assertTrue(summary["healthy"])
        self.assertEqual(summary["alerts"], [])

    def test_drift_and_decay_trigger_alerts(self):
        reference = generate_prediction_log(seed=3, drift=0.0)
        current = generate_prediction_log(seed=4, drift=1.5, accuracy_drop=0.3)
        summary = summarize_monitoring(reference, current)
        self.assertFalse(summary["healthy"])
        rules = {alert["rule"] for alert in summary["alerts"]}
        self.assertIn("feature_drift", rules)
        self.assertIn("accuracy_decay", rules)

    def test_custom_thresholds_change_alerts(self):
        summary = {
            "drift": {"age": {"psi": 0.3}},
            "accuracy_decay": 0.0,
            "current_accuracy": 0.95,
        }
        self.assertEqual(len(evaluate_alerts(summary)), 1)
        self.assertEqual(evaluate_alerts(summary, {"psi": 0.5}), [])


class TestDashboard(unittest.TestCase):
    def test_html_dashboard_contains_key_sections(self):
        reference = generate_prediction_log(seed=3)
        current = generate_prediction_log(seed=4, drift=1.0, accuracy_drop=0.2)
        summary = summarize_monitoring(reference, current)
        page = build_dashboard_html(summary)
        self.assertIn("ML Monitoring Dashboard", page)
        self.assertIn("Feature drift (PSI)", page)
        self.assertIn("Accuracy by time window", page)
        self.assertIn("Alerts", page)
        for feature in ("age", "income_k", "session_minutes", "clicks"):
            self.assertIn(feature, page)

    def test_summary_dict_shape(self):
        summary = summarize_monitoring(
            generate_prediction_log(seed=3), generate_prediction_log(seed=4))
        for key in ("n_reference", "n_current", "reference_accuracy",
                    "current_accuracy", "accuracy_decay", "drift",
                    "accuracy_windows", "alerts", "healthy"):
            self.assertIn(key, summary)


if __name__ == "__main__":
    unittest.main()
