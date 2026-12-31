# ML Monitoring Dashboard

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MeNitinsethi/ml-monitoring-dashboard/blob/main/notebook.ipynb)

A beginner-friendly model monitoring project in pure Python (standard
library + NumPy only). It analyses a prediction log, detects data drift
with PSI (Population Stability Index) and mean shift, tracks accuracy
decay over time windows, applies clear alert rules, and renders a small
HTML dashboard.

## The layman story

Training a model is like hiring a guard dog and teaching it what normal
visitors look like. Monitoring is checking, every week, whether the dog is
still doing its job. Maybe the neighbourhood changed (new kinds of
visitors: that is **data drift**), or the dog got lazy (accuracy quietly
falling: that is **accuracy decay**). Nobody notices either problem until
something goes wrong, unless someone keeps a simple health chart and an
alarm bell. This project is that health chart plus alarm bell: compare
today's data against the reference period the model was trained on, measure
how far each input has moved, watch accuracy window by window, and raise an
alert before users feel the damage.

## Why this is used

- Models do not stay good forever. Customer behaviour, prices, seasons and
  products change, and accuracy decays silently.
- PSI is an industry-standard drift measure: below 0.1 is stable, 0.1-0.25
  is worth watching, above 0.25 is significant drift.
- Mean shift explains drift in plain units ("income moved up by 1.2
  standard deviations"), which non-technical stakeholders understand.
- Alert rules turn measurements into decisions: watch, investigate, or
  retrain.

## Where else this is usable

- Credit scoring, fraud detection, churn models, recommendation systems,
  demand forecasting: any model running in production.
- The same summary dict can feed email alerts, Slack messages, or a real
  dashboard tool later; the HTML string here is the simplest possible
  front end.
- Drift checks also guard data pipelines even without a model.

## How to explain this project (interview story)

"I built a monitoring layer for a production model. It takes a reference
prediction log and a current one, computes PSI and standardised mean shift
per feature, measures accuracy in time windows to see decay, and applies
threshold alert rules for drift, decay and minimum accuracy. The output is
a summary dictionary plus a self-contained HTML dashboard, so it can run
anywhere with only NumPy. In the demo, shifted current data triggers drift
alerts on every feature and an accuracy-decay warning, exactly as a real
on-call engineer would want to see."

Good follow-ups to be ready for: why PSI instead of just comparing means,
how you chose thresholds, what you would do after an alert (investigate,
retrain, roll back), and label delay (true labels often arrive late).

## Roadmap of the code

1. `generate_prediction_log` - deterministic log with optional drift and
   accuracy drop, so monitoring has something real to detect.
2. `population_stability_index`, `mean_shift`, `detect_drift` - drift.
3. `accuracy`, `accuracy_by_window`, `accuracy_decay` - performance decay.
4. `evaluate_alerts` - explainable threshold rules.
5. `summarize_monitoring` - one summary dict for everything.
6. `build_dashboard_html` - the dashboard as an HTML string.

## Run it

```bash
pip install -r requirements.txt
python demo.py            # prints alerts, saves dashboard.html
python -m pytest tests/   # or: python -m unittest discover tests
```

Or open `notebook.ipynb` - it contains the full standalone code, a live
demo and saved outputs, and runs top to bottom in Google Colab.

## Project structure

```
ml-monitoring-dashboard/
├── README.md
├── notebook.ipynb        # full standalone code + executed demo
├── demo.py
├── requirements.txt      # numpy only
├── src/
│   ├── __init__.py
│   └── ml_monitoring.py
└── tests/
    └── test_ml_monitoring.py
```

Original code written for learning. No paid APIs, no copied code.
