import os
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

from src.data.preprocess import clean_text, build_feature_matrix, extract_urls

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")


class ScamClassifier:
    def __init__(self):
        self.tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf.pkl"))
        self.model = joblib.load(os.path.join(MODELS_DIR, "xgb_model.pkl"))
        self.scaler = joblib.load(os.path.join(MODELS_DIR, "numeric_scaler.pkl"))
        self.feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))

    def predict(self, text: str) -> dict:
        clean = clean_text(text)
        tfidf_vec = self.tfidf.transform([clean])
        num_df = build_feature_matrix(pd.Series([text]))
        num_scaled = self.scaler.transform(num_df.values)
        X = hstack([tfidf_vec, num_scaled])

        proba = self.model.predict_proba(X)[0]
        scam_prob = float(proba[1])
        # threshold 0.35: favour recall over precision for fraud detection
        label = "SCAM" if scam_prob >= 0.35 else "HAM"

        return {
            "scam_probability": scam_prob,
            "label": label,
            "clean_text": clean,
            "tfidf_vec": tfidf_vec,
            "num_vec": num_scaled,
            "X": X,
        }

    def is_ready(self) -> bool:
        required = ["tfidf.pkl", "xgb_model.pkl", "numeric_scaler.pkl", "feature_names.pkl"]
        return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required)


_instance: ScamClassifier | None = None


def get_classifier() -> ScamClassifier:
    global _instance
    if _instance is None:
        _instance = ScamClassifier()
    return _instance


def model_exists() -> bool:
    required = ["tfidf.pkl", "xgb_model.pkl", "numeric_scaler.pkl", "feature_names.pkl"]
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in required)
