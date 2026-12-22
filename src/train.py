from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

with open("params.yaml") as file:
    params = yaml.safe_load(file)["train"]

df = pd.read_csv("data/processed/train.csv")
features = np.load("data/processed/train.npz")
assert np.array_equal(df.id, features["ids"])

parts = []
for name, group in df.groupby("scientific_name"):
    # Порядок уже случайный. Меньшая выборка целиком входит в большую.
    n = round(len(group) * params["fraction"])
    parts.append(group.head(n))
selected = pd.concat(parts)
x = features["x"][selected.index]  # Индексы выбирают строки признаков тех же фото.
y = selected.scientific_name

model = LogisticRegression(C=params["C"], max_iter=2000)
model.fit(x, y)
Path("models").mkdir(exist_ok=True)
joblib.dump({"model": model, "ids": selected.id.tolist()}, "models/classifier.joblib")
