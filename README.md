# 🚦 Hệ Thống Tự Động Phát Hiện Phương Tiện Vi Phạm Hiệu Lệnh Đèn Tín Hiệu Giao Thông

> **Đồ án Niên luận ngành Công nghệ Thông tin (CT466E)** – Trường Công nghệ Thông tin & Truyền thông, Đại học Cần Thơ  
> **Sinh viên thực hiện:** Nguyễn Thanh Bình (MSSV: B2306518)  
> **Giảng viên hướng dẫn:** TS. Lâm Nhựt Khang  

---

## 📌 Giới Thiệu Dự Án

Hệ thống ứng dụng **Thị giác máy tính (Computer Vision)** và **Học sâu (Deep Learning)** để tự động giám sát, phát hiện phương tiện vượt đèn đỏ theo thời gian thực từ luồng video hoặc camera giao thông, đồng thời trích xuất bộ hồ sơ chứng cứ đa phương tiện có niêm phong toàn vẹn số.

### ✨ Tính năng nổi bật
- **Nhận diện & Bám vết đa đối tượng thời gian thực:** Phát hiện 5 lớp (`car`, `motorcycle`, `bus`, `truck`, `traffic_light`) bằng **YOLOv8s** (fine-tuned) kết hợp **ByteTrack** duy trì `Track ID` ổn định.
- **Tự động nhận diện trạng thái đèn tín hiệu:** Phân tích hình thái học 3 khoang (Đỏ – Vàng – Xanh) kết hợp ngưỡng màu kép **HSV** và bộ lọc đa số 5 khung hình (`Temporal Majority Voting`) giúp triệt tiêu nhiễu nhấp nháy.
- **Suy luận vi phạm Hai Vạch Ảo (Dual Virtual Lines + FSM):** Sử dụng Vạch dừng ($L_1$) và Vạch xác nhận ($L_2$) cùng thuật toán tích có hướng 2D để loại bỏ hoàn toàn báo động giả (xe lấn nhẹ vạch rồi dừng lại hoặc rẽ phải hợp lệ).
- **Trích xuất & Niêm phong chứng cứ số (SHA-256):** Tự động lưu 3 ảnh tiến trình (`frame_before.jpg`, `frame_crossing.jpg`, `frame_after.jpg`), video ngữ cảnh 5 giây (`clip.mp4`) từ bộ đệm vòng `RingBuffer`, và tệp `evidence_info.json` kèm mã băm `sha256_seal`.
- **Giao diện trực quan (PyQt6):** Hỗ trợ kéo thả chuột vẽ vạch ảo, chọn vùng đèn (ROI) trực tiếp trên video và xem lại bằng chứng tức thì.

---

## 📊 Kết Quả Thực Nghiệm Tóm Tắt

- **Độ chính xác YOLOv8s (10.000 ảnh, 5 lớp):** Precision `95.31%` | Recall `94.23%` | mAP@50 **`97.87%`** | mAP@50-95 `84.62%`
- **Nhận diện đèn tín hiệu (Spatial-HSV + Majority Voting):** Accuracy **`97.6%`** | Độ trễ `0.78 ms/frame`
- **Hiệu năng End-to-End (GPU NVIDIA RTX 3050 6GB, FP16):** Độ trễ `18.07 ms/frame` | Thông lượng trung bình **`53.7 FPS`** | VRAM `~1.85 GB`

---

## 🗂️ Cấu Trúc Thư Mục Dự Án

```text
NIENLUANNGANH/
├── main.py                 # Điểm khởi động chính của ứng dụng giao diện (PyQt6)
├── Chay_Giao_Dien.bat      # Script chạy nhanh ứng dụng trên Windows
├── config.yaml             # Cấu hình tham số hệ thống (model, ngưỡng tin cậy, vạch ảo...)
├── requirements.txt        # Danh sách thư viện Python phụ thuộc
├── src/                    # Lõi xử lý AI & logic nghiệp vụ
│   ├── video_loader.py     # Đọc, giải mã luồng video/RTSP và chuẩn hóa khung hình
│   ├── detector.py         # Wrapper mô hình YOLOv8s (hỗ trợ FP16 CUDA)
│   ├── tracker.py          # Bộ bám vết ByteTrack / BoT-SORT gán Track ID và lưu quỹ đạo
│   ├── traffic_light.py    # Nhận diện trạng thái đèn (Spatial-HSV + lọc đa số 5 frame)
│   ├── violation_logic.py  # Logic 2 vạch ảo (tích có hướng 2D) & máy trạng thái FSM
│   └── evidence.py         # Trích xuất 3 ảnh, clip 5s từ RingBuffer và băm SHA-256
├── gui/                    # Giao diện đồ họa người dùng (PyQt6)
│   ├── main_window.py      # Cửa sổ chính: toolbar, vẽ vạch ảo, bảng vi phạm
│   ├── pipeline_worker.py  # Luồng chạy nền (QThread) xử lý AI tách rời luồng UI
│   └── widgets.py          # Các widget tùy chỉnh (VideoLabel, ViolationTable, EvidencePanel)
├── models/                 # Lưu trữ trọng số mô hình (yolov8s_finetuned.pt)
├── videos/                 # Thư mục chứa video giao thông mẫu để chạy thử
└── evidence/               # Thư mục tự động sinh ra lưu hồ sơ vi phạm
```

---

## 🛠️ Hướng Dẫn Cài Đặt (Khi Tải Repo Về)

### 1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11 (64-bit) hoặc Linux
- **Python:** `3.10` hoặc `3.11` (khuyến nghị `3.11.9`)
- **Phần cứng:** Khuyến nghị có GPU NVIDIA hỗ trợ CUDA (từ 4GB VRAM trở lên) để đạt tốc độ thời gian thực; hệ thống vẫn hỗ trợ tự động fallback sang CPU.

### 2. Tạo môi trường ảo & Cài đặt thư viện
Mở terminal tại thư mục gốc của dự án và chạy lần lượt các lệnh sau:

```bash
# 1. Tạo môi trường ảo
python -m venv venv_nln

# 2. Kích hoạt môi trường ảo
# Trên Windows (PowerShell / CMD):
venv_nln\Scripts\activate
# Trên Linux/macOS:
# source venv_nln/bin/activate

# 3. Cài đặt PyTorch hỗ trợ CUDA 12.4 (nếu dùng GPU NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Cài đặt các thư viện còn lại
pip install -r requirements.txt
```

### 3. Chuẩn bị file trọng số & Video mẫu
- Đảm bảo tệp trọng số `yolov8s_finetuned.pt` nằm đúng đường dẫn được khai báo trong `config.yaml` (mặc định: `models/yolov8s_finetuned.pt`).
- Đặt các video giao thông cần kiểm thử vào thư mục `videos/`.

---

## 🚀 Hướng Dẫn Sử Dụng

### Cách 1: Chạy trực tiếp bằng Python
```bash
python main.py
```

### Cách 2: Chạy nhanh trên Windows
Nhấp đúp chuột vào tệp `Chay_Giao_Dien.bat` (tự động kích hoạt môi trường `venv_nln` và mở ứng dụng).

### Các bước vận hành trên giao diện:
1. Nhấn **Chọn video** để nạp một đoạn video giao thông từ máy tính.
2. Nhấn **Vạch dừng** rồi kéo thả chuột trên khung hình video để vẽ đường thẳng $L_1$ (màu vàng).
3. Nhấn **Vạch xác nhận** rồi kéo thả chuột để vẽ đường thẳng $L_2$ (màu tím) nằm phía sau vạch dừng theo chiều xe chạy.
4. Nhấn **🎯 Chọn vị trí cây đèn** để khoanh vùng (ROI) quanh cột đèn giao thông (hoặc bỏ qua nếu muốn AI tự động tìm đèn).
5. Nhấn **Bắt đầu** để hệ thống chạy suy luận thời gian thực.
6. Khi có phương tiện vượt đèn đỏ, bảng **Danh sách vi phạm** bên phải sẽ tự động cập nhật; nhấp vào từng dòng để xem 3 ảnh chụp tiến trình hoặc nhấn **Phát video vi phạm** / **Mở thư mục bằng chứng** (`evidence/violation_.../`).
