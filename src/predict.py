"""Пример вызова из корня проекта: python src/predict.py путь/к/фото.jpg"""
import sys
import joblib
import torch
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from images import prepare

weights = ResNet18_Weights.IMAGENET1K_V1
network = resnet18(weights=weights)
network.fc = torch.nn.Identity()
network.eval()

photo = prepare(sys.argv[1])
tensor = transforms.ToTensor()(photo)
normalize = transforms.Normalize(weights.transforms().mean, weights.transforms().std)
with torch.inference_mode():
    batch = normalize(tensor).unsqueeze(0)  # Добавляем размер пакета, в нём одно фото.
    features = network(batch).numpy()

model = joblib.load("models/classifier.joblib")["model"]
print("Предсказанный вид", model.predict(features)[0])
