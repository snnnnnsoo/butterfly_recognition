from pathlib import Path
import pandas as pd
import yaml

with open("params.yaml") as file:
    params = yaml.safe_load(file)["split"]

df = pd.read_csv("data/raw/downloads.csv")
df = df[df.status == "ok"].copy()
review = pd.read_csv("data/annotations/quality.csv")
# Соединяем по ID, порядок строк в файле разметки не важен.
df = df.merge(review, on="id", how="left", validate="one_to_one")
if not df.keep.isin([0, 1]).all():
    raise ValueError("Есть новые фото без решения. Открой review.html и обнови quality.csv.")

df = df[df.keep == 1].copy()
df["filepath"] = "data/raw/images/" + df.id.astype(str) + ".jpg"
assert df.id.is_unique and df.image_url.is_unique

train, test = [], []
for name, group in df.groupby("scientific_name"):
    # Перемешиваем каждый вид один раз. В опытах с долями берём начало этого списка.
    group = group.sample(frac=1, random_state=params["seed"])
    n = round(len(group) * params["test_fraction"])
    print(name, "train", len(group) - n, "test", n)
    test.append(group.iloc[:n])
    train.append(group.iloc[n:])

for part, groups in [("train", train), ("test", test)]:
    result = pd.concat(groups)
    result[["id", "scientific_name", "observation_url", "filepath"]].to_csv(
        Path("data/processed") / f"{part}.csv", index=False)
