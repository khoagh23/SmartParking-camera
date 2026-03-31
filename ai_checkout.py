import cv2
import easyocr
import requests
import re
import time
import threading
import base64
import os

# --- CẤU HÌNH API BACKEND ---
API_BASE_URL = "http://localhost:5000/api/parking"
# Dùng API treo scan chờ duyệt (Web Dashboard sẽ chộp lấy cái này)
API_PENDING = f"{API_BASE_URL}/pending-scan"

# --- BỘ CHỈNH SỬA BIỂN SỐ ---
license_plate_corrections = {
    '43S-123.45': '43C-123.45', # Ví dụ AI đọc sai S thành C
}

# --- CẤU HÌNH CAMERA ---
CAMERA_SOURCE = "http://10.12.2.126:8080/video"
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
FPS_TARGET = 30

# 👇 👇 BƯỚC 1: DẠY AI TỰ TÌM KHUNG BIỂN SỐ 👇 👇
# Tải file model có sẵn của OpenCV. File này OpenCV tự tải về nên không lo thiếu.
haar_cascade_path = cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml'
if not os.path.exists(haar_cascade_path):
    print("❌ Không tìm thấy file model Haar Cascade. Vui lòng kiểm tra OpenCV.")
    exit()
plate_cascade = cv2.CascadeClassifier(haar_cascade_path)
# 👆 ------------------------------------------- 👆

# Cấu hình OCR (EasyOCR - Tải model tiếng Anh)
print("🚀 Đang tải model AI OCR (lần đầu có thể mất 1-2 phút)...")
reader = easyocr.Reader(['en'], gpu=False) # Demo dùng CPU cho ổn định
print("✅ OCR đã sẵn sàng!")

# --- LUỒNG XỬ LÝ CAMERA (GIỮ NGUYÊN) ---
latest_frame = None
latest_plate_base64 = None
lock = threading.Lock()
# Thêm biến lưu bức ảnh ống ngắm AI tự cắt được
latest_roi_frame = None 

def camera_thread():
    global latest_frame
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        print("❌ Không thể mở Camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)
    print(f"✅ Camera {CAMERA_SOURCE} đã kết nối.")
    while True:
        ret, frame = cap.read()
        if not ret: break
        with lock: latest_frame = frame.copy()
    cap.release()

# Bắt đầu luồng camera
threading.Thread(target=camera_thread, daemon=True).start()
time.sleep(2) # Chờ camera ổn định

# --- CÁC BIẾN LOGIC THUẬT TOÁN (GIỮ NGUYÊN) ---
current_plate = None 
plate_stability_count = 0
last_sent_plate = None
last_sent_time = 0
STABILITY_THRESHOLD = 1
COOLDOWN_TIME = 10 

print("🎯 Hệ thống bắt đầu quét biển số tự động CỔNG VÀO...")

# --- LUỒNG XỬ LÝ CHÍNH ---
while True:
    if latest_frame is None:
        time.sleep(0.1)
        continue

    with lock:
        processing_frame = latest_frame.copy()
    
    display_frame = processing_frame.copy()
    
    # Chuyển ảnh sang thang độ xám (Gray) để AI tìm biển số chuẩn hơn
    gray = cv2.cvtColor(processing_frame, cv2.COLOR_BGR2GRAY)
    
    # 👇 👇 BƯỚC 2: AI TỰ ĐI TÌM VỊ TRÍ BIỂN SỐ TRÊN TOÀN KHUNG HÌNH 👇 👇
    # Nó sẽ trả về tọa độ (x, y) và kích thước (w, h) của cái biển số nó tìm được
    plates = plate_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.2, # Tăng tốc độ tìm kiếm
        minNeighbors=5,   # Chống nhiễu (tìm được ít nhất 5 khung tương tự mới chốt)
        minSize=(100, 30) # Kích thước biển số tối thiểu
    )
    # 👆 ------------------------------------------------------------- 👆

    detected_plate_text = None
    roi_frame_to_send = None

    # Vòng lặp duyệt qua các biển số AI tìm được (thường chỉ có 1 xe)
    for (x, y, w, h) in plates:
        # 🟢 Vẽ khung xanh "Động" xung quanh cái biển số AI vừa tìm được để Demo nhìn cho "pro"
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(display_frame, "LICENSE PLATE", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # ✂️ CẮT ĐÚNG CÁI HÌNH BIỂN SỐ ĐÓ RA ĐỂ OCR ĐỌC
        # Lấy kích thước THỰC TẾ của Camera điện thoại đang truyền về
        real_h, real_w = processing_frame.shape[:2]
        
        # Tăng thêm 5 pixel lề để ảnh OCR không bị sát quá
        y1 = max(0, y - 5)
        y2 = min(real_h, y + h + 5)
        x1 = max(0, x - 5)
        x2 = min(real_w, x + w + 5)
        
        roi_frame_to_send = processing_frame[y1:y2, x1:x2].copy()
        
        # CHỐT CHẶN AN TOÀN: Nếu ảnh lỡ bị rỗng, bỏ qua luôn không cho AI đọc để chống crash!
        if roi_frame_to_send.size == 0:
            continue
        
        # 👇 👇 BƯỚC 3: ĐƯA CÁI ẢNH ĐÃ CẮT SÁT NÀY CHO AI ĐỌC CHỮ 👇 👇
        try:
            # Chỉ đọc chữ trong cái hình bé tí này, nhanh và chuẩn hơn nhiều
            results = reader.readtext(roi_frame_to_send, detail=1, paragraph=False)
            
            # --- GHÉP CHỮ (GIỮ NGUYÊN LOGIC CŨ) ---
            potential_full_plate = ""
            for (bbox, text, prob) in results:
                if prob > 0.1:
                    clean_text = "".join(e for e in text if e.isalnum())
                    potential_full_plate += clean_text.upper()
            
            # --- LỌC BỚT CHỮ RÁC (GIỮ NGUYÊN LOGIC CŨ) ---
            valid_parts = re.findall(r'[A-Z0-9]+', potential_full_plate)
            full_plate = "".join(valid_parts)
            full_plate = license_plate_corrections.get(full_plate, full_plate)
            
            # Gán kết quả đọc được để xử lý logic ổn định phía dưới
            detected_plate_text = full_plate
            
            if len(full_plate) >= 6:
                print(f"👀 AI tự dọn và đọc được: {full_plate}")
                # Hiện biển số lên màn hình display_frame để Demo
                cv2.putText(display_frame, f"READ: {full_plate}", (x, y + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

        except Exception as e:
            print(f"Lỗi OCR:", e)
        # 👆 -------------------------------------------------------- 👆

    # 🔄 --- THUẬT TOÁN ỔN ĐỊNH BIỂN SỐ (BẢN CHUẨN) --- 🔄
    if detected_plate_text and len(detected_plate_text) >= 6:
        if detected_plate_text == current_plate:
            plate_stability_count += 1
        else:
            current_plate = detected_plate_text
            plate_stability_count = 1
            
    # 🛑 ĐÃ XÓA BỎ ĐOẠN "else: current_plate = None" Ở ĐÂY ĐỂ AI KHÔNG BỊ MẤT TRÍ NHỚ NỮA 🛑

    # 🚀 --- KHI BIỂN SỐ ỔN ĐỊNH: GỬI LÊN WEB CHO BẢO VỆ DUYỆT --- 🚀
    # (Phần này bạn giữ nguyên)
    if plate_stability_count >= STABILITY_THRESHOLD:
        current_time = time.time()
        # Chống gửi lặp lại (Cooldown)
        if current_plate != last_sent_plate or (current_time - last_sent_time) > COOLDOWN_TIME:
            print(f"✅ BIỂN SỐ ỔN ĐỊNH: {current_plate}")
            
            # 📦 --- ĐÓNG GÓI ẢNH VÙNG BIỂN SỐ & BIỂN SỐ GỬI LÊN WEB --- 📦
            try:
                # Dùng ảnh ROI mà AI tự cắt được ở trên
                if roi_frame_to_send is not None:
                    _, buffer = cv2.imencode('.jpg', roi_frame_to_send)
                    img_base64 = base64.b64encode(buffer).decode('utf-8')
                    image_url = f"data:image/jpeg;base64,{img_base64}"
                else:
                    image_url = "" # Phòng trường hợp AI đọc được chữ mà không có ảnh

                print("🚀 Đang đẩy dữ liệu lên Web cho Bảo vệ duyệt...")
                
                # Gửi lên API "Chờ Duyệt" của Backend (Mình sẽ tạo ở bước sau)
                res = requests.post(API_PENDING, json={
                    "license_plate": current_plate,
                    "gate": "RA", # Đánh dấu là xe ở cổng VÀO
                    "image": image_url # Gửi cái ảnh cắt sát vùng biển số
                })
                print(f"📩 Đã đẩy lên màn hình bảo vệ!")
                
                last_sent_plate = current_plate
                last_sent_time = current_time
            except Exception as e:
                print("Lỗi API (gửi pending scan):", e)

        # Reset bộ đếm ổn định
        current_plate = None
        plate_stability_count = 0

    # --- HIỂN THỊ MÀN HÌNH DEMO ---
    # Vẽ thêm một cái khung nhỏ thể hiện biển số cuối cùng AI đọc được ở góc màn hình
    if detected_plate_text:
        cv2.putText(display_frame, f"Latest: {detected_plate_text}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow('SmartPark AI Scanner - CỔNG VÀO (Tự động tìm biển số)', display_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cv2.destroyAllWindows()