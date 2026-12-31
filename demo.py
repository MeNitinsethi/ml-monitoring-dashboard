"""Run the monitoring demo and save an HTML dashboard."""
from pathlib import Path
from src.ml_monitoring import (build_dashboard_html, generate_prediction_log,
                               summarize_monitoring)

if __name__ == "__main__":
    reference = generate_prediction_log(seed=3, drift=0.0)
    current = generate_prediction_log(seed=4, drift=1.0, accuracy_drop=0.15)
    summary = summarize_monitoring(reference, current)
    Path("dashboard.html").write_text(build_dashboard_html(summary), encoding="utf-8")
    print("Healthy:", summary["healthy"])
    print("Reference accuracy:", summary["reference_accuracy"])
    print("Current accuracy:", summary["current_accuracy"],
          "| decay:", summary["accuracy_decay"])
    for alert in summary["alerts"]:
        print("-", alert["level"].upper(), alert["message"])
    print("Dashboard saved to dashboard.html")
