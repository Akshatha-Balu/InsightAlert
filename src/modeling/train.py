"""Train and evaluate the InsightAlert XGBoost fraud risk model.

Uses StratifiedGroupKFold (grouped by customer_id) for honest, customer-disjoint
cross-validation before fitting the final artifact persisted to models/.

Usage:
    python -m src.modeling.train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from src.config import MODELS_DIR
from src.data.db import get_connection, utc_now_iso
from src.modeling.features import FEATURE_COLUMNS, FEATURE_LABELS, build_training_dataframe

MODEL_VERSION = "xgb-v1.0"
DEFAULT_MODEL_PATH = MODELS_DIR / "xgb_fraud_model.joblib"
DEFAULT_META_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_SCHEMA_PATH = MODELS_DIR / "feature_schema.json"


def _make_model(scale_pos_weight: float, random_state: int = 42) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=2.0,
        reg_alpha=0.2,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=2,
    )


def train_and_save(
    *,
    db_path: Path | str | None = None,
    models_dir: Path | str | None = None,
    n_splits: int = 4,
    threshold: float = 0.50,
) -> dict[str, Any]:
    out_dir = Path(models_dir) if models_dir else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    df = build_training_dataframe(db_path=db_path)
    X = df[FEATURE_COLUMNS].astype(float)
    y = df["is_fraud"].astype(int).to_numpy()
    groups = df["customer_id"].to_numpy()

    pos = int(y.sum())
    neg = int(len(y) - pos)
    # Dampened class weight keeps probabilities well-calibrated across alerts
    spw = round(min(25.0, max(1.0, (neg / max(1, pos)) ** 0.5 * 2.0)), 2)

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof_probs = np.zeros(len(df), dtype=float)
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        clf = _make_model(scale_pos_weight=spw, random_state=42 + fold)
        clf.fit(X.iloc[tr_idx], y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X.iloc[va_idx])[:, 1]

    oof_preds = (oof_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, oof_preds).ravel()

    oof_metrics = {
        "roc_auc": round(float(roc_auc_score(y, oof_probs)), 4),
        "pr_auc": round(float(average_precision_score(y, oof_probs)), 4),
        "precision": round(float(precision_score(y, oof_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, oof_preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y, oof_preds, zero_division=0)), 4),
        "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    # Evaluate OOF performance specifically on the alerted subset (the analyst triage queue!)
    conn = get_connection(db_path)
    try:
        alert_tx_ids = {
            r["transaction_id"]
            for r in conn.execute("SELECT transaction_id FROM alerts").fetchall()
        }
    finally:
        conn.close()

    alert_mask = df["transaction_id"].isin(alert_tx_ids).to_numpy()
    alert_eval: dict[str, Any] = {}
    if alert_mask.sum() > 0:
        ay = y[alert_mask]
        ap = oof_probs[alert_mask]
        apred = (ap >= threshold).astype(int)
        alert_eval = {
            "alert_count": int(alert_mask.sum()),
            "alert_roc_auc": round(float(roc_auc_score(ay, ap)), 4),
            "alert_pr_auc": round(float(average_precision_score(ay, ap)), 4),
            "alert_precision": round(float(precision_score(ay, apred, zero_division=0)), 4),
            "alert_recall": round(float(recall_score(ay, apred, zero_division=0)), 4),
            "mean_score_fraud_alerts": round(float(ap[ay == 1].mean()), 4),
            "mean_score_benign_alerts": round(float(ap[ay == 0].mean()), 4),
        }

    # Fit final production model on all transactions
    final_model = _make_model(scale_pos_weight=spw, random_state=42)
    final_model.fit(X, y)

    importances = sorted(
        [
            {"feature": col, "label": FEATURE_LABELS.get(col, col), "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURE_COLUMNS, final_model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    model_path = out_dir / "xgb_fraud_model.joblib"
    meta_path = out_dir / "model_metadata.json"
    schema_path = out_dir / "feature_schema.json"

    joblib.dump(final_model, model_path)
    schema_path.write_text(
        json.dumps({"features": FEATURE_COLUMNS, "labels": FEATURE_LABELS}, indent=2),
        encoding="utf-8",
    )
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": utc_now_iso(),
        "total_transactions": int(len(df)),
        "fraud_transactions": pos,
        "normal_transactions": neg,
        "fraud_rate": round(pos / max(1, len(df)), 5),
        "feature_count": len(FEATURE_COLUMNS),
        "scale_pos_weight": spw,
        "cv_strategy": f"StratifiedGroupKFold(n_splits={n_splits}, group=customer_id)",
        "oof_metrics": oof_metrics,
        "alert_queue_oof_metrics": alert_eval,
        "top_global_features": importances[:15],
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train InsightAlert XGBoost risk model.")
    parser.add_argument("--db-path", default=None, help="Optional override SQLite DB path")
    parser.add_argument("--models-dir", default=None, help="Output directory for model artifacts")
    args = parser.parse_args()

    meta = train_and_save(db_path=args.db_path, models_dir=args.models_dir)
    print(f"Trained {meta['model_version']} on {meta['total_transactions']:,} transactions ({meta['fraud_transactions']} fraud).")
    print("\n=== Out-of-Fold CV Metrics (Customer-Disjoint) ===")
    for k, v in meta["oof_metrics"].items():
        print(f"  {k:<20} {v}")
    print("\n=== Alert Queue OOF Separation ===")
    for k, v in meta["alert_queue_oof_metrics"].items():
        print(f"  {k:<26} {v}")
    print("\n=== Top 10 Global Features ===")
    for item in meta["top_global_features"][:10]:
        print(f"  {item['feature']:<36} {item['importance']:.4f}")


if __name__ == "__main__":
    main()
