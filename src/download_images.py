import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
import yaml
from PIL import Image
from tqdm import tqdm

with open("params.yaml") as file:
    params = yaml.safe_load(file)["download_images"]

df = pd.read_csv("data/processed/metadata.csv")
subset = df.head(params["limit"])
output_dir = Path("data/raw/images")
output_dir.mkdir(parents=True, exist_ok=True)


def download(row):
    for attempt in range(3):
        try:
            time.sleep(params["delay"])
            response = requests.get(row.image_url, timeout=params["timeout"])
            response.raise_for_status()
            # Проверяем, что получили фотографию и что она полностью декодируется.
            with Image.open(BytesIO(response.content)) as image:
                image.load()
            (output_dir / f"{row.id}.jpg").write_bytes(response.content)
            return "ok"
        except OSError as error:  # Включает ошибки requests и чтения изображения.
            reason = str(error)
            time.sleep(2 ** attempt)
    return reason


# Пока один запрос ждёт ответа, другие потоки скачивают следующие снимки.
with ThreadPoolExecutor(max_workers=6) as pool:
    results = pool.map(download, subset.itertuples())
    subset = subset.copy()
    subset["status"] = list(tqdm(results, total=len(subset)))

subset.to_csv("data/raw/downloads.csv", index=False)
print(subset["status"].value_counts())
