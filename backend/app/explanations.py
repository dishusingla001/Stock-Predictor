"""Exact single-reference Shapley values for the active probability function.

No training or model-family assumptions. Each coalition substitutes the latest
value or a historical median in original feature units, then applies the saved
preprocessor. All 2**n coalitions are evaluated in one batch.
"""
from math import comb
import numpy as np
import pandas as pd

from src.model_features import up_probability

FEATURES = {
    "RSI": ("Relative Strength Index", "points",
            "Compares smoothed gains with losses over 14 trading sessions on a 0-100 scale. It measures momentum; a high or low reading alone does not establish the forecast."),
    "EMA20": ("20-session exponential moving average", "INR",
              "An average of closing prices that gives more weight to recent sessions, using a 20-session span."),
    "EMA50": ("50-session exponential moving average", "INR",
              "An average of closing prices that gives more weight to recent sessions, using a 50-session span."),
    "MACD": ("Moving Average Convergence Divergence", "INR",
             "The 12-session exponential moving average minus the 26-session average. This is the MACD line, not its signal line or histogram."),
    "ROC": ("12-session rate of change", "percent",
            "The percentage change in closing price over 12 trading sessions. A value of 2 means a 2% increase over those sessions."),
    "ATR": ("14-session Average True Range", "INR",
            "Measures the size of daily price ranges, including gaps from the previous close, smoothed over 14 sessions. It measures movement size, not UP or DOWN direction."),
    "Volume": ("Trading volume", "shares",
               "The number of shares traded in the latest available session. More volume describes trading activity, not an automatic UP signal."),
}


def exact_shapley(probability, latest, reference):
    """Return base probability, final probability and feature contributions."""
    latest, reference = np.asarray(latest, dtype=float), np.asarray(reference, dtype=float)
    if latest.ndim != 1 or reference.shape != latest.shape or not 1 <= len(latest) <= 10:
        raise ValueError("Exact explanations require 1-10 matching feature values.")
    if not np.isfinite(latest).all() or not np.isfinite(reference).all():
        raise ValueError("Explanation inputs must be finite.")
    count = len(latest)
    ids = np.arange(1 << count)
    mask = (ids[:, None] & (1 << np.arange(count))) != 0
    inputs = np.where(mask, latest, reference)
    values = np.asarray(probability(inputs), dtype=float)
    if values.shape != (len(ids),) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("The model returned invalid explanation probabilities.")
    contributions = np.zeros(count)
    for feature in range(count):
        for coalition in ids:
            if coalition & (1 << feature):
                continue
            size = int(coalition).bit_count()
            weight = 1 / (count * comb(count - 1, size))
            contributions[feature] += weight * (values[coalition | (1 << feature)] - values[coalition])
    if not np.isclose(values[0] + contributions.sum(), values[-1], atol=1e-10, rtol=0):
        raise ValueError("Explanation contributions did not reconstruct the forecast.")
    return float(values[0]), float(values[-1]), contributions


def build_explanation(model, scaler, fields, latest, history, cutoff):
    if len(fields) != len(set(fields)) or not 1 <= len(fields) <= 10:
        raise ValueError("This feature set is not supported by exact explanations.")
    past = history.loc[history["Date"] <= pd.Timestamp(cutoff)].copy()
    past = past.loc[np.isfinite(past[fields].to_numpy(dtype=float)).all(axis=1)]
    if past.empty:
        raise ValueError("There is no complete reference history through the saved training cutoff.")
    reference = past[fields].median().to_numpy(dtype=float)
    current = latest[fields].iloc[0].to_numpy(dtype=float)

    def probability(values):
        frame = pd.DataFrame(values, columns=fields)
        inputs = scaler.transform(frame) if scaler is not None else frame
        return up_probability(model, inputs)

    base, result, contributions = exact_shapley(probability, current, reference)
    rows = []
    for index, feature in enumerate(fields):
        title, unit, description = FEATURES.get(feature, (
            feature, "number", "A numeric input used by this saved model; no indicator glossary entry is available."
        ))
        value = float(contributions[index])
        rows.append({
            "feature": feature, "title": title, "unit": unit, "description": description,
            "value": float(current[index]), "reference_value": float(reference[index]),
            "contribution_to_up_probability": value,
            "effect": "toward_up" if value > 1e-12 else "toward_down" if value < -1e-12 else "unchanged",
        })
    rows.sort(key=lambda row: abs(row["contribution_to_up_probability"]), reverse=True)
    return {
        "reference_probability": base, "up_probability": result,
        "contribution_sum": float(contributions.sum()),
        "reconstruction_error": float(abs(base + contributions.sum() - result)),
        "coalitions_evaluated": 1 << len(fields), "features": rows,
        "reference_start": past["Date"].min().date(), "reference_end": past["Date"].max().date(),
        "reference_rows": len(past),
    }
