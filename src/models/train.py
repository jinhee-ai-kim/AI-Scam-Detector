"""
Run this script once to train and save the model:
    python src/models/train.py
Outputs: models/tfidf.pkl, models/xgb_model.pkl, models/numeric_scaler.pkl
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import xgboost as xgb

from src.data.loader import load_all
from src.data.preprocess import clean_text, build_feature_matrix

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")


def train():
    os.makedirs(MODELS_DIR, exist_ok=True)
    print("Loading data...")
    df = load_all()
    print(f"  {len(df)} samples loaded.")

    df["clean"] = df["text"].apply(clean_text)
    numeric_df = build_feature_matrix(df["text"])

    X_text = df["clean"]
    X_num = numeric_df.values
    y = df["label"].values

    X_tr_text, X_te_text, X_tr_num, X_te_num, y_tr, y_te = train_test_split(
        X_text, X_num, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Fitting TF-IDF...")
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
    X_tr_tfidf = tfidf.fit_transform(X_tr_text)
    X_te_tfidf = tfidf.transform(X_te_text)

    print("Scaling numeric features...")
    scaler = StandardScaler()
    X_tr_num_s = scaler.fit_transform(X_tr_num)
    X_te_num_s = scaler.transform(X_te_num)

    X_tr = hstack([X_tr_tfidf, X_tr_num_s])
    X_te = hstack([X_te_tfidf, X_te_num_s])

    spam_ratio = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    spam_count = (y_tr == 1).sum()
    ham_count = (y_tr == 0).sum()
    print(f"  Class distribution - ham: {ham_count}, spam: {spam_count} (ratio {spam_ratio:.1f}:1)")

    print("Training XGBoost...")
    xgb_model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.08,
        scale_pos_weight=spam_ratio,
        eval_metric="logloss",
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=1,
        random_state=42,
        n_jobs=-1,
    )
    xgb_model.fit(X_tr, y_tr)

    # evaluate at both default and low-threshold
    from sklearn.metrics import classification_report
    proba_te = xgb_model.predict_proba(X_te)[:, 1]
    for thresh in [0.5, 0.35, 0.2]:
        y_pred = (proba_te >= thresh).astype(int)
        print(f"\nClassification Report (threshold={thresh}):")
        print(classification_report(y_te, y_pred, target_names=["ham", "spam"]))

    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf.pkl"))
    joblib.dump(xgb_model, os.path.join(MODELS_DIR, "xgb_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "numeric_scaler.pkl"))

    feature_names = tfidf.get_feature_names_out().tolist() + list(build_feature_matrix(pd.Series([""])).columns)
    joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.pkl"))

    print(f"\nModels saved to {MODELS_DIR}/")


if __name__ == "__main__":
    train()
