"""Создаёт локальную галерею. Не меняет исходные фотографии."""
import json
from pathlib import Path
import pandas as pd

df = pd.read_csv("data/raw/downloads.csv")
df = df[df.status == "ok"][["id", "scientific_name"]]
file = Path("data/annotations/quality.csv")
if file.exists():
    df = df.merge(pd.read_csv(file), how="left", on="id")
else:
    df["keep"] = 1
    df["reason"] = ""
df = df.fillna({"keep": 1, "reason": ""})
records = json.dumps(df.to_dict("records"), ensure_ascii=False)
page = Path("src/gallery.html").read_text().replace("/*DATA*/", records)
Path("review.html").write_text(page)
