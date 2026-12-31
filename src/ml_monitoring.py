"""A beginner ML monitoring dashboard: drift, decay and alerts.

Training a model is only half the job. In production the world changes:
customers behave differently, inputs drift, and accuracy quietly decays.
This project analyses a prediction log, measures drift with PSI (Population
Stability Index) and mean shift, tracks accuracy over time windows, applies
simple alert rules, and renders a small HTML dashboard string.

Only the Python standard library and NumPy are used.
"""

from __future__ import annotations

import html
import math
from collections import defaultdict

import numpy as np

FEATURES = ["age", "income_k", "session_minutes", "clicks"]


# --------------------------------------------------------------------------
# Synthetic prediction log
# --------------------------------------------------------------------------
def generate_prediction_log(n: int = 600, seed: int = 3, drift: float = 0.0,
                            accuracy_drop: float = 0.0) -> list[dict]:
    """Create a deterministic prediction log.

    Each record has a day, feature values, the model's predicted label, the
    predicted probability and the true label (known later, in real life,
    once the outcome happens). ``drift`` shifts feature distributions and
    ``accuracy_drop`` makes predictions worse, so monitoring has something
    real to detect.
    """
    rng = np.random.default_rng(seed)
    records = []
    for i in range(n):
        age = float(np.clip(rng.normal(38 + 8 * drift, 10), 18, 90))
        income_k = float(max(5.0, rng.normal(55 + 20 * drift, 18)))
        session = float(max(0.5, rng.normal(12 + 6 * drift, 5)))
        clicks = float(max(0.0, rng.normal(9 + 5 * drift, 4)))
        score = -2.0 + 0.03 * session + 0.08 * clicks + 0.01 * income_k
        probability = 1.0 / (1.0 + math.exp(-score))
        true_label = int(rng.random() < probability)
        flip_probability = 0.05 + accuracy_drop
        predicted = true_label if rng.random() > flip_probability else 1 - true_label
        records.append({
            "day": int(i * 30 / max(n, 1)),  # spread over 30 days
            "age": round(age, 2),
            "income_k": round(income_k, 2),
            "session_minutes": round(session, 2),
            "clicks": round(clicks, 2),
            "predicted_label": int(predicted),
            "probability": round(float(probability), 4),
            "true_label": int(true_label),
        })
    return records


def feature_column(records: list[dict], feature: str) -> np.ndarray:
    return np.array([float(r[feature]) for r in records], dtype=float)


# --------------------------------------------------------------------------
# Drift metrics
# --------------------------------------------------------------------------
def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI between a reference (expected) and current (actual) sample.

    Both samples are bucketed using the reference sample's quantile edges.
    Rule of thumb used in industry: PSI < 0.1 means stable, 0.1-0.25 means
    moderate shift worth watching, above 0.25 means significant drift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        raise ValueError("PSI needs non-empty samples")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # nearly constant feature: no meaningful drift
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected_counts, _ = np.histogram(expected, bins=edges)
    actual_counts, _ = np.histogram(actual, bins=edges)
    # Smooth with a small epsilon so empty buckets do not explode the log.
    expected_pct = np.maximum(expected_counts / len(expected), 1e-4)
    actual_pct = np.maximum(actual_counts / len(actual), 1e-4)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def mean_shift(reference, current) -> float:
    """Standardised mean shift: difference of means in reference std devs."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    scale = reference.std() or 1.0
    return float((current.mean() - reference.mean()) / scale)


def detect_drift(reference: list[dict], current: list[dict],
                 psi_threshold: float = 0.25) -> dict:
    """Per-feature drift report comparing current data to a reference."""
    report = {}
    for feature in FEATURES:
        ref = feature_column(reference, feature)
        cur = feature_column(current, feature)
        psi = population_stability_index(ref, cur)
        report[feature] = {
            "psi": round(psi, 4),
            "mean_shift": round(mean_shift(ref, cur), 4),
            "reference_mean": round(float(ref.mean()), 3),
            "current_mean": round(float(cur.mean()), 3),
            "drifted": bool(psi >= psi_threshold),
        }
    return report


# --------------------------------------------------------------------------
# Accuracy over time
# --------------------------------------------------------------------------
def accuracy(records: list[dict]) -> float:
    if not records:
        raise ValueError("accuracy needs at least one record")
    correct = sum(1 for r in records if r["predicted_label"] == r["true_label"])
    return correct / len(records)


def accuracy_by_window(records: list[dict], window_days: int = 10) -> list[dict]:
    """Accuracy in consecutive day windows, oldest first."""
    buckets: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        buckets[int(record["day"]) // window_days].append(record)
    return [
        {
            "window_start_day": int(window * window_days),
            "n": len(rows),
            "accuracy": round(accuracy(rows), 4),
        }
        for window, rows in sorted(buckets.items())
    ]


def accuracy_decay(reference: list[dict], current: list[dict]) -> float:
    """How much accuracy dropped from reference to current (positive = worse)."""
    return round(accuracy(reference) - accuracy(current), 4)


# --------------------------------------------------------------------------
# Alerts and summary
# --------------------------------------------------------------------------
DEFAULT_THRESHOLDS = {"psi": 0.25, "accuracy_decay": 0.05, "min_accuracy": 0.80}


def evaluate_alerts(summary: dict, thresholds: dict | None = None) -> list[dict]:
    """Apply simple, explainable alert rules to a monitoring summary."""
    limits = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    alerts = []
    for feature, stats in summary["drift"].items():
        if stats["psi"] >= limits["psi"]:
            alerts.append({
                "level": "critical",
                "rule": "feature_drift",
                "message": f"Feature '{feature}' drifted (PSI={stats['psi']:.3f} "
                           f">= {limits['psi']}); consider retraining.",
            })
    if summary["accuracy_decay"] >= limits["accuracy_decay"]:
        alerts.append({
            "level": "warning",
            "rule": "accuracy_decay",
            "message": f"Accuracy decayed by {summary['accuracy_decay']:.3f} "
                       f"(>= {limits['accuracy_decay']}).",
        })
    if summary["current_accuracy"] < limits["min_accuracy"]:
        alerts.append({
            "level": "critical",
            "rule": "low_accuracy",
            "message": f"Current accuracy {summary['current_accuracy']:.3f} is "
                       f"below the minimum {limits['min_accuracy']}.",
        })
    return alerts


def summarize_monitoring(reference: list[dict], current: list[dict]) -> dict:
    """Build the full monitoring summary dict used by alerts and the HTML."""
    summary = {
        "n_reference": len(reference),
        "n_current": len(current),
        "reference_accuracy": round(accuracy(reference), 4),
        "current_accuracy": round(accuracy(current), 4),
        "accuracy_decay": accuracy_decay(reference, current),
        "drift": detect_drift(reference, current),
        "accuracy_windows": accuracy_by_window(current),
    }
    summary["alerts"] = evaluate_alerts(summary)
    summary["healthy"] = len(summary["alerts"]) == 0
    return summary


# --------------------------------------------------------------------------
# HTML dashboard (a string you can save or serve)
# --------------------------------------------------------------------------
def build_dashboard_html(summary: dict) -> str:
    """Render the summary as a small, self-contained HTML dashboard."""
    status = "HEALTHY" if summary["healthy"] else "ATTENTION NEEDED"
    status_colour = "#1a7f37" if summary["healthy"] else "#b42318"
    drift_rows = "\n".join(
        "<tr><td>{}</td><td>{:.3f}</td><td>{:+.3f}</td><td>{}</td><td>{}</td>"
        "<td>{}</td></tr>".format(
            html.escape(feature), stats["psi"], stats["mean_shift"],
            stats["reference_mean"], stats["current_mean"],
            "DRIFT" if stats["drifted"] else "stable",
        )
        for feature, stats in summary["drift"].items()
    )
    window_rows = "\n".join(
        f"<tr><td>day {w['window_start_day']}</td><td>{w['n']}</td>"
        f"<td>{w['accuracy']:.3f}</td></tr>"
        for w in summary["accuracy_windows"]
    )
    if summary["alerts"]:
        alert_items = "\n".join(
            f"<li><strong>{html.escape(a['level'].upper())}</strong> "
            f"[{html.escape(a['rule'])}] {html.escape(a['message'])}</li>"
            for a in summary["alerts"]
        )
    else:
        alert_items = "<li>No alerts. The model looks stable.</li>"
    return f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>ML Monitoring Dashboard</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 2rem; color: #1f2328; }}
table {{ border-collapse: collapse; margin: 1rem 0; }}
th, td {{ border: 1px solid #d0d7de; padding: 6px 12px; text-align: left; }}
.status {{ color: {status_colour}; font-weight: bold; font-size: 1.2rem; }}
</style></head>
<body>
<h1>ML Monitoring Dashboard</h1>
<p class="status">Status: {status}</p>
<p>Reference records: {summary['n_reference']} | Current records: {summary['n_current']}</p>
<p>Reference accuracy: {summary['reference_accuracy']:.3f} |
   Current accuracy: {summary['current_accuracy']:.3f} |
   Accuracy decay: {summary['accuracy_decay']:.3f}</p>
<h2>Feature drift (PSI)</h2>
<table>
<tr><th>Feature</th><th>PSI</th><th>Mean shift</th><th>Reference mean</th>
<th>Current mean</th><th>Verdict</th></tr>
{drift_rows}
</table>
<h2>Accuracy by time window</h2>
<table>
<tr><th>Window</th><th>Records</th><th>Accuracy</th></tr>
{window_rows}
</table>
<h2>Alerts</h2>
<ul>
{alert_items}
</ul>
</body>
</html>"""


if __name__ == "__main__":
    reference = generate_prediction_log(seed=3, drift=0.0)
    current = generate_prediction_log(seed=4, drift=1.0, accuracy_drop=0.15)
    result = summarize_monitoring(reference, current)
    print("Healthy:", result["healthy"])
    print("Current accuracy:", result["current_accuracy"],
          "| decay:", result["accuracy_decay"])
    for alert in result["alerts"]:
        print("-", alert["level"], alert["message"])
