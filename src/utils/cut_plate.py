import cv2
def plate_cutting(img, box):  # Hàm xử lí biển số xe 2 dòng -> 1 dòng
    img_h = img.shape[0]
    img_w = img.shape[1]
    x1, y1, x2, y2 = box

    # Nới viền để tránh cắt xén ăn vào chữ
    pad_x = int((x2 - x1) * 0.04)
    pad_y = int((y2 - y1) * 0.04)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(img_w, x2 + pad_x)
    y2 = min(img_h, y2 + pad_y)

    crop = img[y1:y2, x1:x2]

    h, w = crop.shape[:2]
    if w/h < 2.2:    # Nếu 2 dòng -> cắt
        mid = h//2
        top = crop[0:mid, :]
        bottom = crop[mid:h, :]
        bottom = cv2.resize(bottom, (w, top.shape[0]))
        return cv2.hconcat([top, bottom])
    
    # Nếu 1 dòng -> dữ nguyên
    return crop
