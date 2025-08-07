from ultralytics import YOLO
import torch

# Use GPU if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load pre-trained segmentation model
model = YOLO('yolov8m-seg.pt')  # you can also try yolov8n-seg.pt

model.train(
    data='data.yaml',
    epochs=60,
    imgsz=640,
    batch=8,
    patience=10,
    device=device,
    name="yolov8_parking_seg",
    save=True,
    save_period=1
)