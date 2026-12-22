import sys
import numpy as np
import pandas as pd
import torch
import yaml
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from images import prepare

part = sys.argv[1]  # train или test передаётся в команде DVC
df = pd.read_csv(f"data/processed/{part}.csv")
settings = {}
if part == "test":
    with open("params.yaml") as file:
        settings = yaml.safe_load(file)["test_images"]

torch.set_num_threads(4)
weights = ResNet18_Weights.IMAGENET1K_V1
network = resnet18(weights=weights)
network.fc = torch.nn.Identity()  # Убираем классификатор ImageNet, остаются 512 признаков.
network.eval()  # Фиксируем статистику слоёв BatchNorm.
normalize = transforms.Normalize(weights.transforms().mean, weights.transforms().std)
to_tensor = transforms.ToTensor()  # RGB от 0 до 255 -> три канала с числами от 0 до 1

features = []
with torch.inference_mode():  # Не считаем градиенты, веса ResNet не меняются.
    for start in range(0, len(df), 32):
        paths = df.filepath.iloc[start:start + 32]
        images = [to_tensor(prepare(path, **settings)) for path in paths]
        batch = torch.stack(images)  # Объединяем фото в пакет размера N x 3 x 224 x 224.
        features.append(network(normalize(batch)).numpy())

# В каждой строке вектора сохраняем связь с ID фотографии.
np.savez(f"data/processed/{part}.npz", ids=df.id.to_numpy(), x=np.vstack(features))
