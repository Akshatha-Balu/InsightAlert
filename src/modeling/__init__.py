"""Phase 3: Point-in-time feature builder, XGBoost training, and SHAP explanations."""

from src.modeling.explain import RiskExplainer
from src.modeling.features import FEATURE_COLUMNS, FEATURE_LABELS, build_training_dataframe
from src.modeling.score_alerts import score_all_alerts
from src.modeling.train import MODEL_VERSION, train_and_save

__all__ = [
    "FEATURE_COLUMNS",
    "FEATURE_LABELS",
    "MODEL_VERSION",
    "RiskExplainer",
    "build_training_dataframe",
    "score_all_alerts",
    "train_and_save",
]
