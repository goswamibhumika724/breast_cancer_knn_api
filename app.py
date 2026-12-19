import io
import base64
import matplotlib
matplotlib.use("Agg")  # Headless server mate backend
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, jsonify, request
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score,
)

app = Flask(__name__)
from flask_cors import CORS
CORS(app)

# 1. Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Create & Fit KNN Model
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# 5. Prediction & Medical Target Conversion (1 = malignant, 0 = benign)
y_pred = knn.predict(X_test_scaled)
y_test_medical = (y_test == 0).astype(int)
y_pred_medical = (y_pred == 0).astype(int)

# 6. Metrics
cm = confusion_matrix(y_test_medical, y_pred_medical)
TN, FP, FN, TP = cm.ravel()
specificity = TN / (TN + FP)

y_probability = knn.predict_proba(X_test_scaled)[:, 0]
fpr, tpr, _ = roc_curve(y_test_medical, y_probability)
auc = roc_auc_score(y_test_medical, y_probability)


@app.route("/")
def home():
    return jsonify({
        "message": "Breast Cancer KNN Model is live",
        "dataset_shape": list(X.shape),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test_medical, y_pred_medical)), 4),
        "recall": round(float(recall_score(y_test_medical, y_pred_medical)), 4),
        "f1_score": round(float(f1_score(y_test_medical, y_pred_medical)), 4),
        "specificity": round(float(specificity), 4),
        "auc": round(float(auc), 4),
        "confusion_matrix": {"TN": int(TN), "FP": int(FP), "FN": int(FN), "TP": int(TP)},
    })

@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)
    features = payload.get("features")
    if not features or len(features) != X.shape[1]:
        return jsonify({"error": f"Expected {X.shape[1]} features"}), 400
    scaled_input = scaler.transform([features])
    pred_class = int(knn.predict(scaled_input)[0])
    malignant_prob = float(knn.predict_proba(scaled_input)[0][0])
    return jsonify({
        "prediction": pred_class,
        "diagnosis": "malignant" if pred_class == 0 else "benign",
        "malignant_probability": round(malignant_prob, 4),
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)