import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("data/processed/test.csv")
test = np.load("data/processed/test.npz")
saved = joblib.load("models/classifier.joblib")
model = saved["model"]
assert np.array_equal(df.id, test["ids"])
assert set(df.id).isdisjoint(saved["ids"])  # Ни один тестовый ID не использовался при обучении.

df["prediction"] = model.predict(test["x"])
df["confidence"] = model.predict_proba(test["x"]).max(axis=1)
labels = model.classes_
matrix = confusion_matrix(df.scientific_name, df.prediction, labels=labels)
metrics = {"accuracy": accuracy_score(df.scientific_name, df.prediction),
           "n_train": len(saved["ids"]), "n_test": len(df)}
print(metrics)
out = Path("reports/current")
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "predictions.csv", index=False)
pd.DataFrame(matrix, index=labels, columns=labels).to_csv(out / "confusion.csv")
with open(out / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=2)
