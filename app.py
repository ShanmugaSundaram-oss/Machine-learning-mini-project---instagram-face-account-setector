import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)
from xgboost import XGBClassifier

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# ── Synthetic Dataset Generator ──────────────────────────────
def generate_synthetic_data(n_each: int = 50, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)

    # --- Real accounts (fake=0) ---
    real = pd.DataFrame({
        "profile_pic":          rng.choice([1], size=n_each, p=[1.0]),
        "nums_in_username":     np.round(rng.uniform(0.0, 0.2, n_each), 3),
        "fullname_words":       rng.choice([2, 3, 1], size=n_each, p=[0.55, 0.25, 0.20]),
        "name_equals_username": rng.choice([0, 1], size=n_each, p=[0.85, 0.15]),
        "description_length":   rng.randint(30, 200, n_each),
        "external_url":         rng.choice([0, 1], size=n_each, p=[0.45, 0.55]),
        "private":              rng.choice([0, 1], size=n_each, p=[0.55, 0.45]),
        "num_posts":            rng.randint(10, 800, n_each),
        "num_followers":        rng.randint(100, 50000, n_each),
        "num_following":        rng.randint(50, 3000, n_each),
        "fake":                 0,
    })

    # --- Fake accounts (fake=1) ---
    fake = pd.DataFrame({
        "profile_pic":          rng.choice([0, 1], size=n_each, p=[0.65, 0.35]),
        "nums_in_username":     np.round(rng.uniform(0.3, 1.0, n_each), 3),
        "fullname_words":       rng.choice([1, 0, 2], size=n_each, p=[0.50, 0.35, 0.15]),
        "name_equals_username": rng.choice([1, 0], size=n_each, p=[0.70, 0.30]),
        "description_length":   rng.randint(0, 30, n_each),
        "external_url":         rng.choice([0, 1], size=n_each, p=[0.90, 0.10]),
        "private":              rng.choice([0, 1], size=n_each, p=[0.75, 0.25]),
        "num_posts":            rng.randint(0, 15, n_each),
        "num_followers":        rng.randint(0, 200, n_each),
        "num_following":        rng.randint(500, 7500, n_each),
        "fake":                 1,
    })

    df = pd.concat([real, fake], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df

# ── Train Models ───────────────────────────────────
def train_models():
    print("Training models...", flush=True)
    df = generate_synthetic_data()
    feature_cols = [
        "profile_pic", "nums_in_username", "fullname_words",
        "name_equals_username", "description_length", "external_url",
        "private", "num_posts", "num_followers", "num_following",
    ]
    X = df[feature_cols]
    y = df["fake"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # 1. Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train)

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_sc, y_train)

    # 3. XGBoost
    xgb = XGBClassifier(
        n_estimators=100, eval_metric="logloss",
        use_label_encoder=False, random_state=42, verbosity=0
    )
    xgb.fit(X_train_sc, y_train)

    models = {
        "Logistic Regression": lr,
        "Random Forest": rf,
        "XGBoost": xgb,
    }

    # Metrics
    metrics = {}
    cm_data = {}
    for name, model in models.items():
        preds = model.predict(X_test_sc)
        metrics[name] = {
            "Accuracy":  round(float(accuracy_score(y_test, preds)), 4),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "Recall":    round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "F1 Score":  round(float(f1_score(y_test, preds, zero_division=0)), 4),
        }
        cm_data[name] = confusion_matrix(y_test, preds).tolist()

    feat_imp = {k: float(v) for k, v in zip(feature_cols, rf.feature_importances_)}
    
    return models, scaler, feature_cols, metrics, cm_data, feat_imp, df

models, scaler, feature_cols, metrics, cm_data, feat_imp, dataset = train_models()
features_list = [{"Feature": k, "Importance": v} for k, v in sorted(feat_imp.items(), key=lambda item: item[1], reverse=True)]

# ── API Endpoints ──────────────────────────────────────────

@app.route('/')
def serve_index():
    return app.send_static_file('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    model_choice = data.get('model', 'XGBoost')
    features = data.get('features', {})
    
    input_arr = np.array([[
        float(features.get('profile_pic', 0)), 
        float(features.get('nums_in_username', 0)), 
        float(features.get('fullname_words', 0)), 
        float(features.get('name_equals_username', 0)),
        float(features.get('description_length', 0)), 
        float(features.get('external_url', 0)), 
        float(features.get('private', 0)), 
        float(features.get('num_posts', 0)), 
        float(features.get('num_followers', 0)), 
        float(features.get('num_following', 0))
    ]])
    
    input_sc = scaler.transform(input_arr)
    model = models.get(model_choice, models['XGBoost'])
    
    prediction = int(model.predict(input_sc)[0])
    proba = model.predict_proba(input_sc)[0]
    confidence = float(proba[prediction])
    
    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": [float(proba[0]), float(proba[1])]
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify({
        "metrics": metrics,
        "confusion_matrices": cm_data,
        "feature_importances": features_list,
        "dataset_size": len(dataset),
        "class_distribution": {
            "Real": int(len(dataset[dataset["fake"] == 0])),
            "Fake": int(len(dataset[dataset["fake"] == 1]))
        }
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
