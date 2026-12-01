"""Train and evaluate a Random Forest classifier."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "cricket_matches.csv"
MODEL = ROOT / "models" / "cricket_model.joblib"
REPORTS = ROOT / "reports"

df = pd.read_csv(DATA)
X, y = df.drop(columns="win"), df["win"]
cat_cols = ["format", "venue_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipe = Pipeline([
    ("prep", ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
        remainder="passthrough")),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
])
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, target_names=["loss", "win"]))

REPORTS.mkdir(exist_ok=True)
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["loss", "win"])
plt.title("Confusion Matrix")
plt.savefig(REPORTS / "confusion_matrix.png", dpi=150, bbox_inches="tight")

MODEL.parent.mkdir(exist_ok=True)
joblib.dump(pipe, MODEL)
print("Model saved ->", MODEL)

# Feature importance
import numpy as np
names = pipe.named_steps["prep"].get_feature_names_out()
importances = pipe.named_steps["clf"].feature_importances_
order = np.argsort(importances)

plt.figure(figsize=(8, 5))
plt.barh(names[order], importances[order])
plt.title("Feature Importance")
plt.savefig(REPORTS / "feature_importance.png", dpi=150, bbox_inches="tight")