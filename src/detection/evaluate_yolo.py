from ultralytics import YOLO

model = YOLO(r"d:\PlateVision\runs\detect\plate_yolov8n\weights\best.pt")

# Cham diem tren tap Test
model.val(data = r"d:\PlateVision\data\raw\data.yaml", split="test", device=0, workers=0)