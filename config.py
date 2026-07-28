"""
Config.py - Cấu hình cho Fire Detection Application
"""

import os
from pathlib import Path

# ============= MODEL CONFIGURATION =============
YOLO_WEIGHTS_PATH = "models/best.pt"  # Đường dẫn file weights cho model tốt nhất hiện tại
CONFIDENCE_THRESHOLD = 0.5             # Ngưỡng confidence (0.0 - 1.0)
IOU_THRESHOLD = 0.45                   # Ngưỡng IOU
UNCERTAIN_THRESHOLD = 0.3              # Ngưỡng confidence cho trạng thái nghi ngờ (Uncertain)
DETECTION_INTERVAL = 1.0               # Số giây model sẽ detect lửa một lần
CONSECUTIVE_ALERT_SECONDS = 3          # Số giây liên tiếp phát hiện cháy để kích hoạt báo động nguy hiểm
CONSECUTIVE_RESET_SECONDS = 3          # Số giây liên tiếp không có cháy để tắt báo động nguy hiểm
DEVICE = "gpu"                         # "cpu" hoặc "0", "1" (GPU ID)

# ============= CAMERA CONFIGURATION =============
CAMERA_INDEX = 0                       # Index camera (0 = webcam mặc định)
CAMERA_RESOLUTION = (800, 800)        # Độ phân giải camera (width, height)
CAMERA_FPS = 10                       # Frame per second

# ============= IMAGE PROCESSING =============
IMAGE_MAX_SIZE = 800                   # Input size cho YOLO
CONF_DISPLAY_PRECISION = 2             # Số chữ số thập phân hiển thị confidence

# ============= OUTPUT CONFIGURATION =============
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
VIDEO_OUTPUT_DIR = OUTPUT_DIR / "videos"
IMAGE_OUTPUT_DIR = OUTPUT_DIR / "images"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = BASE_DIR / "models"
INPUT_DIR = BASE_DIR / "input"
INPUT_VIDEOS_DIR = INPUT_DIR / "videos"
INPUT_IMAGES_DIR = INPUT_DIR / "images"

# Tự động tạo các thư mục nếu chưa tồn tại
for directory in [OUTPUT_DIR, VIDEO_OUTPUT_DIR, IMAGE_OUTPUT_DIR, 
                  LOGS_DIR, MODELS_DIR, INPUT_DIR, INPUT_VIDEOS_DIR, INPUT_IMAGES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============= GUI CONFIGURATION =============
WINDOW_TITLE = "🔥 Fire Detection System"
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
GUI_UPDATE_INTERVAL = 30               # ms (milliseconds)

# ============= DETECTION COLORS =============
COLOR_FIRE_BOX = (0, 0, 255)           # BGR: Red for fire
COLOR_TEXT = (255, 255, 255)           # BGR: White
COLOR_BACKGROUND = (0, 0, 0)           # BGR: Black

# ============= LOGGING CONFIGURATION =============
LOG_LEVEL = "INFO"                     # DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FILE = LOGS_DIR / "app.log"

# ============= FILE FILTERS =============
SUPPORTED_IMAGE_FORMATS = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif', '*.tiff')
SUPPORTED_VIDEO_FORMATS = ('*.mp4', '*.avi', '*.mov', '*.mkv', '*.flv', '*.wmv')

# ============= PERFORMANCE SETTINGS =============
USE_GPU = False                        # Dùng GPU nếu có CUDA
HALF_PRECISION = False                 # Dùng FP16 (tiết kiệm VRAM)
BATCH_SIZE = 1                         # Batch size (1 cho real-time)

# ============= ALERT SETTINGS =============
ENABLE_AUDIO_ALERT = False             # Phát âm thanh cảnh báo khi phát hiện cháy
ALERT_SOUND_PATH = "sounds/alert.wav"  # Đường dẫn file âm thanh

# ============= DATABASE (Optional) =============
USE_DATABASE = False                   # Lưu detection history vào database
DB_PATH = BASE_DIR / "detections.db"   # SQLite database

# ============= EXPORT SETTINGS =============
EXPORT_VIDEO_CODEC = "mp4v"            # Video codec (mp4v, H264, XVID)
EXPORT_IMAGE_FORMAT = "jpg"            # Image format (jpg, png)

# ============= DISPLAY SETTINGS =============
SHOW_FPS = True                        # Hiển thị FPS
SHOW_CONFIDENCE = True                 # Hiển thị confidence score
SHOW_CLASS_NAME = True                 # Hiển thị tên class (Fire)
LINE_THICKNESS = 2                     # Độ dày của bounding box
FONT_SCALE = 0.6                       # Kích thước font
FONT_THICKNESS = 1                     # Độ dày font

# ============= DEBUG MODE =============
DEBUG = False                          # Bật debug mode
SAVE_DEBUG_FRAMES = False              # Lưu các frame debug

# Thứ tự ưu tiên device
DEVICE_PRIORITY = [
    "cuda:0",  # GPU 0
    "cuda:1",  # GPU 1
    "cpu"      # CPU fallback
]


def get_device():
    """Tự động chọn device phù hợp"""
    if DEVICE == "cpu":
        return "cpu"
    elif isinstance(DEVICE, int) or DEVICE.isdigit():
        return f"cuda:{DEVICE}"
    return DEVICE


def print_config():
    """In cấu hình hiện tại"""
    print("\n" + "="*50)
    print("[CONFIG] FIRE DETECTION CONFIGURATION")
    print("="*50)
    print(f"Model Weights: {YOLO_WEIGHTS_PATH}")
    print(f"Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"Detection Interval: {DETECTION_INTERVAL}s")
    print(f"Consecutive Alert Duration: {CONSECUTIVE_ALERT_SECONDS}s")
    print(f"Consecutive Reset Duration: {CONSECUTIVE_RESET_SECONDS}s")
    print(f"Device: {get_device()}")
    print(f"Camera Index: {CAMERA_INDEX}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"Debug Mode: {DEBUG}")
    print("="*50 + "\n")


if __name__ == "__main__":
    print_config()
