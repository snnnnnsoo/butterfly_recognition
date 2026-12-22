"""Запуск из корня проекта. Для новой серии укажи уникальный префикс."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
import pandas as pd
import yaml

prefix = sys.argv[1] if len(sys.argv) > 1 else "butterfly"
folder = Path("reports") / prefix
folder.mkdir(parents=True, exist_ok=True)
runs = [
    # Имя, насыщенность, сторона, доля train
    ("base", 1.0, 224, 1.0),
    ("color50", 0.5, 224, 1.0),
    ("gray", 0.0, 224, 1.0),
    ("res160", 1.0, 160, 1.0),
    ("res128", 1.0, 128, 1.0),
    ("res96", 1.0, 96, 1.0),
    ("res64", 1.0, 64, 1.0),
    ("train25", 1.0, 224, 0.25),
    ("train50", 1.0, 224, 0.5),
    ("train75", 1.0, 224, 0.75),
]

results = []
for name, color, size, fraction in runs:
    # DVC оставляет предыдущие параметры в рабочей папке. Задаём все три явно.
    command = ["dvc", "exp", "run", "--name", f"{prefix}-{name}",
               "-S", f"test_images.saturation={color}",
               "-S", f"test_images.resolution={size}",
               "-S", f"train.fraction={fraction}"]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)  # При ошибке останавливаем серию.

    out = folder / name
    out.mkdir(exist_ok=True)
    for filename in ["metrics.json", "predictions.csv", "confusion.csv"]:
        shutil.copyfile(Path("reports/current") / filename, out / filename)
    with open(out / "metrics.json") as file:
        metrics = json.load(file)
    with open("dvc.lock") as file:
        stages = yaml.safe_load(file)["stages"]
    model_hash = stages["train"]["outs"][0]["md5"]
    test_hash = next(item["md5"] for item in stages["split"]["outs"] if item["path"].endswith("test.csv"))
    results.append(dict(run=name, saturation=color, resolution=size, fraction=fraction,
                        model_hash=model_hash, split_hash=test_hash, **metrics))
    table = pd.DataFrame(results)
    table["drop_pp"] = 100 * (table.accuracy.iloc[0] - table.accuracy)
    table.to_csv(folder / "results.csv", index=False)

# Возвращаем базовую модель и исходные настройки. Эксперименты сохраняются.
subprocess.run(["dvc", "exp", "apply", f"{prefix}-base"], check=True)
print(table[["run", "accuracy", "drop_pp"]])
