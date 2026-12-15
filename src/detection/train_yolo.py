from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data=r"d:\PlateVision\data\raw\data.yaml",
    epochs=50, 
    patience=15,            # Neu sau 15 vong lien tiep khong tien bo them thi dừng học
    device=0, 
    workers=0,
    name="plate_yolov8n",   # Gán cho 1 tên nhằm tránh mỗi lần chạy lại sinh ra nhiều train2, train3,..
    exist_ok=True           # Cho phép ghi đè lên thư mục nếu train lại
)