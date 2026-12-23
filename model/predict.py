from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from model.preprocess import (
    clean_input_dataframe,
    compute_estimated_charges,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
PIPELINE_PATH = ARTIFACTS_DIR / "churn_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, dict[str, Any]]:
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at '{PIPELINE_PATH}'. "
            "Execute 'notebook/customer_churn_prediction.ipynb' first to export artifacts."
        )

    pipeline = joblib.load(PIPELINE_PATH)

    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        with METADATA_PATH.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    return pipeline, metadata


def clear_artifact_cache() -> None:
    load_artifacts.cache_clear()


def _classify_risk_tier(probability: float, threshold: float) -> str:
    low_cutoff = min(0.20, threshold * 0.5)
    high_cutoff = max(0.65, min(0.80, threshold + 0.25))
    if probability < low_cutoff:
        return "Low risk"
    if probability < threshold:
        return "Moderate risk"
    if probability < high_cutoff:
        return "High risk"
    return "Critical risk"


def _safe_int(val: Any, default: int = 0) -> int:
    return int(round(float(val))) if pd.notna(val) else default


def _safe_float(val: Any, default: float = 0.0) -> float:
    return float(val) if pd.notna(val) else default


def _safe_str(val: Any, default: str = "No") -> str:
    return str(val) if pd.notna(val) else default


def _validate_threshold(threshold: float) -> float:
    val = float(threshold)
    if not (0.0 < val < 1.0):
        raise ValueError(f"Decision threshold must be strictly between 0.0 and 1.0; received {val}.")
    return val


def _explain_record(row: pd.Series) -> dict[str, list[str]]:
    risk_factors: list[str] = []
    protective_factors: list[str] = []
    actions: list[str] = []

    service_calls = _safe_int(row["Customer service calls"], 0)
    intl_plan = _safe_str(row["International plan"], "No")
    vmail_plan = _safe_str(row["Voice mail plan"], "No")
    vmail_msgs = _safe_int(row["Number vmail messages"], 0)
    day_mins = _safe_float(row["Total day minutes"], 0.0)
    eve_mins = _safe_float(row["Total eve minutes"], 0.0)
    intl_mins = _safe_float(row["Total intl minutes"], 0.0)
    intl_calls = _safe_int(row["Total intl calls"], 0)

    if service_calls >= 4:
        risk_factors.append(
            f"Frequent support contact ({service_calls} customer service calls; churn rate exceeds 50% at 4+ calls)"
        )
        actions.append(
            "Escalate immediately to a senior retention specialist to resolve open service issues."
        )
    elif service_calls == 3:
        risk_factors.append(
            "Approaching critical support threshold (3 customer service calls)"
        )
        actions.append(
            "Schedule proactive quality-of-service follow-up before a 4th support call occurs."
        )
    elif service_calls <= 1:
        protective_factors.append(
            f"Low support friction ({service_calls} customer service call{'s' if service_calls != 1 else ''})"
        )

    if intl_plan == "Yes":
        risk_factors.append(
            f"Active International plan ({intl_mins:.1f} intl mins across {intl_calls} calls; 43.7% historical segment churn)"
        )
        actions.append(
            "Offer bundled international rate discount or competitive global calling add-on."
        )
    else:
        protective_factors.append("Standard domestic plan (no high-churn international add-on)")

    if day_mins >= 240 and vmail_plan == "No":
        risk_factors.append(
            f"Heavy daytime usage ({day_mins:.1f} mins) without a Voice mail bundle drives bill shock"
        )
        actions.append(
            "Recommend an unlimited daytime tier with complimentary Voice mail plan."
        )
    elif day_mins >= 220:
        risk_factors.append(
            f"Elevated daytime usage ({day_mins:.1f} mins vs. 179.5 min subscriber average)"
        )
        actions.append(
            "Review daytime tariff tier to prevent monthly bill dissatisfaction."
        )
    else:
        protective_factors.append(
            f"Moderate daytime usage ({day_mins:.1f} mins within comfortable billing range)"
        )

    if eve_mins >= 250:
        risk_factors.append(
            f"High evening usage ({eve_mins:.1f} mins vs. 200.4 min average)"
        )

    if vmail_plan == "Yes" and vmail_msgs > 0:
        protective_factors.append(
            f"Engaged Voice mail plan subscriber ({vmail_msgs} active messages; ~8.9% segment churn)"
        )

    if not actions:
        actions.append(
            "Maintain standard loyalty engagement; no immediate retention intervention required."
        )

    return {
        "risk_factors": risk_factors,
        "protective_factors": protective_factors,
        "recommended_actions": actions,
    }


def predict_batch(
    df: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    pipeline, metadata = load_artifacts()
    active_threshold = _validate_threshold(
        threshold if threshold is not None else metadata.get("decision_threshold", 0.5)
    )
    include_state = bool(metadata.get("include_state", False))

    cleaned = clean_input_dataframe(df, require_state=include_state)
    probabilities = pipeline.predict_proba(cleaned)[:, 1]
    predictions = (probabilities >= active_threshold).astype(int)
    charges = compute_estimated_charges(cleaned)

    top_drivers: list[str] = []
    for idx in range(len(cleaned)):
        exp = _explain_record(cleaned.iloc[idx])
        if exp["risk_factors"]:
            top_drivers.append(exp["risk_factors"][0])
        else:
            top_drivers.append("Stable usage & low support friction")

    result = df.copy()
    result["churn_probability"] = np.round(probabilities.astype(float), 4)
    result["prediction"] = predictions.astype(int)
    result["predicted_label"] = np.where(predictions == 1, "Churn", "Non-Churn")
    result["confidence"] = np.round(
        np.where(predictions == 1, probabilities, 1.0 - probabilities).astype(float),
        4,
    )
    result["risk_tier"] = [
        _classify_risk_tier(float(p), active_threshold) for p in probabilities
    ]
    result["estimated_monthly_charge"] = charges["estimated_total_charge"].values
    result["top_risk_driver"] = top_drivers
    return result


def predict_single(
    record: dict[str, Any] | pd.Series,
    threshold: float | None = None,
) -> dict[str, Any]:
    pipeline, metadata = load_artifacts()
    active_threshold = _validate_threshold(
        threshold if threshold is not None else metadata.get("decision_threshold", 0.5)
    )
    include_state = bool(metadata.get("include_state", False))

    row_dict = record.to_dict() if isinstance(record, pd.Series) else dict(record)
    single_df = pd.DataFrame([row_dict])
    cleaned = clean_input_dataframe(single_df, require_state=include_state)

    prob = float(pipeline.predict_proba(cleaned)[0, 1])
    pred = int(prob >= active_threshold)
    confidence = float(prob if pred == 1 else 1.0 - prob)

    charges_df = compute_estimated_charges(cleaned)
    charge_row = charges_df.iloc[0]
    explanations = _explain_record(cleaned.iloc[0])

    return {
        "prediction": pred,
        "churn": bool(pred == 1),
        "label": "Churn" if pred == 1 else "Non-Churn",
        "churn_probability": round(prob, 4),
        "retention_probability": round(1.0 - prob, 4),
        "confidence": round(confidence, 4),
        "threshold": round(active_threshold, 4),
        "risk_tier": _classify_risk_tier(prob, active_threshold),
        "estimated_monthly_charge": float(charge_row["estimated_total_charge"]),
        "charge_breakdown": {
            "day": float(charge_row["estimated_day_charge"]),
            "evening": float(charge_row["estimated_eve_charge"]),
            "night": float(charge_row["estimated_night_charge"]),
            "international": float(charge_row["estimated_intl_charge"]),
            "total": float(charge_row["estimated_total_charge"]),
        },
        "risk_factors": explanations["risk_factors"],
        "protective_factors": explanations["protective_factors"],
        "recommended_actions": explanations["recommended_actions"],
        "model_name": str(metadata.get("model_name", "XGBoost Classifier")),
    }


def inference(
    data: dict[str, Any] | pd.Series | pd.DataFrame,
    threshold: float | None = None,
) -> dict[str, Any] | pd.DataFrame:
    """Primary inference entrypoint required by Section 2.2.

    Args:
        data: Single customer mapping (`dict` or `pd.Series`) or batch `pd.DataFrame`.
        threshold: Optional decision threshold override in (0, 1). Defaults to the
            out-of-fold F1-optimal threshold exported in `model_metadata.json`.

    Returns:
        A rich prediction `dict` for single-customer inputs, or an enriched
        `pd.DataFrame` with predictions, probabilities, risk tiers, and drivers
        for DataFrame inputs.
    """
    if isinstance(data, (dict, pd.Series)):
        return predict_single(data, threshold=threshold)
    if isinstance(data, pd.DataFrame):
        return predict_batch(data, threshold=threshold)
    raise TypeError(
        f"Unsupported input type '{type(data).__name__}'. "
        "Pass a dict, pandas Series, or pandas DataFrame."
    )
