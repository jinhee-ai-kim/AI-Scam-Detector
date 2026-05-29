import shap
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.models.classifier import ScamClassifier


def get_top_shap_features(classifier: "ScamClassifier", result: dict, top_n: int = 12) -> list[dict]:
    explainer = shap.TreeExplainer(classifier.model)
    shap_values = explainer.shap_values(result["X"])

    # shap_values shape: (1, n_features) for binary XGBoost
    if isinstance(shap_values, list):
        sv = shap_values[1][0]  # class 1 (spam) shap values
    else:
        sv = shap_values[0]

    feature_names = classifier.feature_names
    n = min(len(sv), len(feature_names))
    sv = sv[:n]
    names = feature_names[:n]

    paired = sorted(zip(names, sv.tolist()), key=lambda x: abs(x[1]), reverse=True)
    top = paired[:top_n]

    return [
        {
            "feature": name,
            "shap_value": value,
            "direction": "scam" if value > 0 else "ham",
        }
        for name, value in top
        if abs(value) > 1e-6
    ]
