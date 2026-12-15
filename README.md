# PlateVision — Nhận diện Biển số xe Việt Nam theo Thời gian thực

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11%20(CUDA%2012.8)-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-Ultralytics-00FFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)

---

## 1. Giới thiệu bài toán

Dự án xây dựng hệ thống nhận diện biển số xe Việt Nam theo thời gian thực (hỗ trợ cả biển dài 1 dòng của ô tô và biển vuông 2 dòng của xe máy/ô tô) theo hướng tiếp cận **2 giai đoạn (Two-stage Pipeline)**, hướng tới bài toán quản lý xe ra/vào bãi đỗ xe:

```text
Ảnh / Video đầu vào
   └─► [1] YOLOv8n (Detection)       : Tìm tọa độ khung bao biển số (x1, y1, x2, y2)
          └─► [2] Tiền xử lý ảnh     : Cắt biển số (+4% padding); tách & nối ngang biển 2 dòng -> 1 dòng
                 └─► [3] CRNN + CTC  : Nhận diện chuỗi ký tự (tự cài đặt bằng PyTorch)
                        └─► [4] Demo : Giao diện quản lý bãi đỗ xe (Streamlit + SQLite)
```

---

## 2. Cấu trúc mã nguồn hiện tại

```text
PlateVision/
├── src/
│   ├── detection/
│   │   ├── train_yolo.py      # Fine-tune YOLOv8n trên tập biển số xe Việt Nam
│   │   └── eval_yolo.py       # Đánh giá trọng số best.pt trên tập Test
│   └── utils/
│       └── cut_plate.py       # Cắt vùng biển số (padding 4%) & ghép biển 2 dòng -> 1 dòng
├── .gitignore
└── README.md
```

---

## 3. Tiến độ triển khai

- [x] Khởi tạo môi trường Conda, cấu hình PyTorch CUDA 12.8 cho RTX 5060.
- [x] Khảo sát dữ liệu, huấn luyện và đánh giá mô hình phát hiện biển số YOLOv8n.
- [x] Xây dựng module cắt biển số có nới viền và tự động chuyển biển vuông 2 dòng thành 1 dòng (`src/utils/cut_plate.py`).
- [ ] Chuẩn bị bộ dữ liệu OCR có nhãn chuỗi ký tự và tự cài đặt kiến trúc CRNN bằng PyTorch.
- [ ] Huấn luyện, đánh giá CRNN và tích hợp End-to-End.
- [ ] Xây dựng Web Demo quản lý bãi đỗ xe và phân tích lỗi.

---

## 4. Hướng dẫn cài đặt & chạy thử

```bash
# 1. Tạo và kích hoạt môi trường Conda (Python 3.11)
conda create -n platevision python=3.11 -y
conda activate platevision

# 2. Cài PyTorch hỗ trợ CUDA 12.8 và các thư viện cần thiết
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics opencv-python

# 3. Huấn luyện và đánh giá YOLOv8n (yêu cầu dữ liệu đặt tại data/raw/)
python src/detection/train_yolo.py
python src/detection/eval_yolo.py
```
