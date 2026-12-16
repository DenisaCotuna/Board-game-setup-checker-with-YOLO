from ultralytics import YOLO
import torch

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO("yolo26s.pt")
results = model.train(
    data="dataset/data.yaml",
    epochs=100,
    imgsz=960,
    batch=2,
    device=device,
    workers=0,
    mosaic=0.0,
    scale=0.1,
    translate=0.05,
    fliplr=0.0,
    erasing=0.0,
    project="runs/all-components",
    name="experiment-4",
    pretrained=True,
    plots=True
)