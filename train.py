"""Train a heart disease classifier and save it to model/heart_model.joblib.

Usage: python train.py [path/to/heart.csv]
Dataset: https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset
"""
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

path = sys.argv[1] if len(sys.argv) > 1 else "data/heart.csv"
df = pd.read_csv(path).drop_duplicates()
X, y = df[FEATURES], 1 - df["target"]  # in this file target=0 means disease

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred))

joblib.dump({"model": model, "features": FEATURES}, "model/heart_model.joblib")
print("Saved model/heart_model.joblib")
