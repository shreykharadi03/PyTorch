from ultralytics import YOLO
from ultralytics.engine.results import Results
import gradio as gr

model = YOLO('yolov8n.pt')

results = model.train(data=r'C:\Users\shrey\Desktop\Pytorch\dataset\data.yaml', epochs = 100, imgsz=640)

# Rename or copy the model manually
import shutil
shutil.copy('runs/train/custom_model/weights/best.pt', 'yolov8_best.pt')
