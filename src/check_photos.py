"""Ищем кадры для проверки до разбиения. Похожесть сама по себе не доказывает дубль."""
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

df = pd.read_csv("data/raw/downloads.csv")
seen = {}
similar = []
for row in df[df.status == "ok"].itertuples():
    path = Path(f"data/raw/images/{row.id}.jpg")
    with Image.open(path) as image:
        # Для миниатюры 9 x 8 сравниваем яркость соседних пикселей по горизонтали.
        gray = np.array(image.convert("L").resize((9, 8)))
    bits = gray[:, 1:] > gray[:, :-1]
    code = int.from_bytes(np.packbits(bits).tobytes(), "big")
    for previous, other in seen.items():
        distance = (code ^ other).bit_count()  # Сколько из 64 сравнений различаются.
        if distance <= 5:
            similar.append((previous, row.id, distance))
    seen[row.id] = code

pairs = pd.DataFrame(similar, columns=["first", "second", "distance"])
print(pairs)
pairs.to_csv("reports/similar.csv", index=False)
