"""SHAP explanation engine for InsightAlert XGBoost predictions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import MODELS_DIR
from src.context import EntityGraphBuilder, aggregate_alert_context, extract_ml_feature_row
from src.modeling.features import FEATURE_COLUMNS, FEATURE_LABELS
from src.modeling.train import MODEL_VERSION


def _risk_band(score: float) -> str:
    if score >= 0.80:
        return "critical"
    if score >= 0.55:
        return "high"
    if score >= 0.25:
        return "medium"
    return "low"


def _format_value(feature: str, value: float) -> str:
    if feature.startswith("is_") or feature.endswith("_flag") or feature == "has_external_beneficiary":
        return "Yes (1)" if value >= 0.5 else "No (0)"
    if "amount" in feature and "ratio" not in feature and "zscore" not in feature:
        return f"${value:,.2f}"
    if "ratio" in feature or "score" in feature:
        return f"{value:.2f}"
    if "km" in feature:
        return f"{value:,.1f}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


class RiskExplainer:
    """Loads persisted XGBoost model and produces exact SHAP feature attributions."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        base = Path(models_dir) if models_dir else MODELS_DIR
        model_path = base / "xgb_fraud_model.joblib"
        schema_path = base / "feature_schema.json"
        meta_path = base / "model_metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python -m src.modeling.train` first."
            )

        self.model = joblib.load(model_path)
        self.explainer = shap.TreeExplainer(self.model)

        if schema_path.exists():
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            self.feature_columns: list[str] = schema["features"]
            self.feature_labels: dict[str, str] = schema["labels"]
        else:
            self.feature_columns = list(FEATURE_COLUMNS)
            self.feature_labels = dict(FEATURE_LABELS)

        if meta_path.exists():
            self.model_version: str = json.loads(meta_path.read_text(encoding="utf-8")).get(
                "model_version", MODEL_VERSION
            )
        else:
            self.model_version = MODEL_VERSION

    def explain_features(self, feature_row: dict[str, float], top_k: int = 8) -> dict[str, Any]:
        """Score a single 47-feature dict and return exact SHAP attributions."""
        ordered = {col: float(feature_row.get(col, 0.0)) for col in self.feature_columns}
        frame = pd.DataFrame([ordered], columns=self.feature_columns)

        risk_score = float(self.model.predict_proba(frame)[0, 1])
        shap_raw = self.explainer.shap_values(frame)
        if isinstance(shap_raw, list):
            shap_vals = np.asarray(shap_raw[1][0], dtype=float)
        else:
            arr = np.asarray(shap_raw, dtype=float)
            shap_vals = arr[0] if arr.ndim == 2 else arr

        base_raw = self.explainer.expected_value
        if isinstance(base_raw, (list, np.ndarray)):
            base_val = float(np.asarray(base_raw).ravel()[-1])
        else:
            base_val = float(base_raw)

        # Verify numerical additivity in log-odds space
        logit_sum = base_val + float(shap_vals.sum())
        reconstructed_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_sum))))

        contributions: list[dict[str, Any]] = []
        for col, sval in zip(self.feature_columns, shap_vals):
            val = ordered[col]
            lbl = self.feature_labels.get(col, col)
            direction = "increases_risk" if sval > 0 else ("decreases_risk" if sval < 0 else "neutral")
            contributions.append({
                "feature": col,
                "label": lbl,
                "value": round(val, 4),
                "display_value": _format_value(col, val),
                "shap_value": round(float(sval), 4),
                "abs_shap": round(abs(float(sval)), 4),
                "impact_direction": direction,
                "explanation": (
                    f"{lbl} = {_format_value(col, val)} "
                    f"({sval:+.3f} log-odds, {'raises' if sval > 0 else 'lowers'} risk)"
                ),
            })

        positive = sorted(
            [c for c in contributions if c["shap_value"] > 0],
            key=lambda x: x["shap_value"],
            reverse=True,
        )[:top_k]
        negative = sorted(
            [c for c in contributions if c["shap_value"] < 0],
            key=lambda x: x["shap_value"],
        )[:top_k]
        top_overall = sorted(contributions, key=lambda x: x["abs_shap"], reverse=True)[:12]

        return {
            "model_version": self.model_version,
            "risk_score": round(risk_score, 4),
            "risk_band": _risk_band(risk_score),
            "base_value_log_odds": round(base_val, 4),
            "reconstructed_prob_check": round(reconstructed_prob, 4),
            "top_risk_factors": positive,
            "top_protective_factors": negative,
            "top_contributions": top_overall,
        }

    def explain_alert(
        self,
        alert_id: str,
        *,
        db_path: Path | str | None = None,
        graph_builder: EntityGraphBuilder | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Aggregate alert context, score risk, and compute SHAP explanation."""
        ctx = aggregate_alert_context(alert_id, db_path=db_path, graph_builder=graph_builder)
        feats = extract_ml_feature_row(ctx)
        explanation = self.explain_features(feats, top_k=top_k)
        return {
            "alert_id": alert_id,
            "context": ctx,
            "shap_explanation": explanation,
        }
