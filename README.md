# Fire Detection System

Ứng dụng desktop nhận diện lửa theo thời gian thực bằng YOLO và PyQt5. Ứng dụng hỗ trợ webcam, ảnh và video; hiển thị bounding box, confidence, trạng thái cảnh báo và cho phép lưu kết quả.

![Fire Detection Pipeline](fire_detection_complete_pipeline.png)

## Tính năng

- Nhận diện lửa từ webcam, ảnh hoặc video.
- Giao diện desktop xây dựng bằng PyQt5.
- Điều chỉnh ngưỡng confidence ngay trên giao diện.
- Cảnh báo khi phát hiện lửa liên tục trong khoảng thời gian cấu hình.
- Lưu ảnh/video kết quả vào thư mục `output/`.
- Tự động lựa chọn thiết bị xử lý phù hợp và hỗ trợ CUDA khi PyTorch nhận diện được GPU.

## Cấu trúc dự án

```text
.
├── config.py
├── fire_detection.py
├── fire_detection_complete_pipeline.png
├── models/
│   └── best.pt
├── requirements.txt
└── test_installation.py
```

Các thư mục `input/`, `output/` và `logs/` được tạo tự động khi chạy ứng dụng và không được đưa lên Git. Virtual environment cũng không được commit. File model `models/best.pt` được giữ trong repository theo chủ đích.

> `models/best.pt` có dung lượng khoảng 42 MB. Nếu sau này model vượt giới hạn file của nền tảng Git, hãy chuyển model sang Git LFS.

## Yêu cầu

- Python 3.10 trở lên (khuyến nghị Python 3.11 hoặc 3.12).
- Windows, Linux hoặc macOS có môi trường desktop.
- Webcam nếu sử dụng chế độ camera.
- NVIDIA GPU và driver/CUDA tương thích là tùy chọn; ứng dụng vẫn có thể chạy bằng CPU.

## Cài đặt

Clone repository và di chuyển vào thư mục dự án:

```bash
git clone <repository-url>
cd <repository-folder>
```

Tạo virtual environment:

```bash
python -m venv .venv
```

Kích hoạt môi trường trên Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Trên macOS/Linux:

```bash
source .venv/bin/activate
```

Nâng cấp `pip` và cài dependency:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Lệnh trên cài bản PyTorch mặc định. Nếu cần tăng tốc bằng NVIDIA GPU, hãy chọn lệnh cài PyTorch phù hợp với hệ điều hành và CUDA tại [PyTorch Get Started](https://pytorch.org/get-started/locally/), chạy lệnh đó trước, sau đó chạy:

```bash
pip install -r requirements.txt
```

Kiểm tra môi trường:

```bash
python test_installation.py
```

## Chạy ứng dụng

Đảm bảo file model tồn tại tại `models/best.pt`, sau đó chạy:

```bash
python fire_detection.py
```

Trong giao diện:

1. Chọn nguồn camera, ảnh hoặc video.
2. Điều chỉnh ngưỡng confidence nếu cần.
3. Bắt đầu nhận diện.
4. Kết quả được lưu trong `output/images/` hoặc `output/videos/`.

## Cấu hình

Các thiết lập chính nằm trong `config.py`:

- `YOLO_WEIGHTS_PATH`: đường dẫn tới model.
- `CONFIDENCE_THRESHOLD`: ngưỡng confidence mặc định.
- `IOU_THRESHOLD`: ngưỡng IoU cho quá trình nhận diện.
- `CAMERA_INDEX`: camera mặc định.
- `DETECTION_INTERVAL`: khoảng thời gian giữa hai lần nhận diện.
- `CONSECUTIVE_ALERT_SECONDS`: thời gian phát hiện liên tục trước khi bật cảnh báo.
- `USE_GPU`: bật ưu tiên GPU nếu môi trường hỗ trợ.

Các thư mục runtime được tạo tương đối theo thư mục dự án nên không cần sửa đường dẫn sau khi clone.

## Xử lý lỗi thường gặp

### Không tìm thấy model

Kiểm tra file `models/best.pt` đã được clone đầy đủ và `YOLO_WEIGHTS_PATH` trong `config.py` vẫn là `models/best.pt`.

### Không mở được camera

Đóng các ứng dụng khác đang sử dụng webcam, kiểm tra quyền truy cập camera và thử đổi `CAMERA_INDEX` trong `config.py` từ `0` sang `1`.

### PyTorch không nhận GPU

Kiểm tra bằng:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Nếu kết quả là `False`, cài lại PyTorch với CUDA wheel phù hợp từ trang chính thức của PyTorch. Không cần thay đổi source code.

### Thiếu Qt plugin hoặc không mở được GUI

Đảm bảo đang chạy trong môi trường desktop, đã kích hoạt đúng virtual environment và cài lại PyQt5:

```bash
pip install --force-reinstall PyQt5==5.15.11
```

## Lưu ý

Hệ thống chỉ hỗ trợ phát hiện sớm dựa trên hình ảnh, không thay thế thiết bị báo cháy đạt chuẩn hoặc quy trình an toàn phòng cháy chữa cháy.
