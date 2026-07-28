"""
Fire Detection Application
Main Application File with PyQt5 GUI
"""

import sys
import cv2
import torch
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
from threading import Thread, Event

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QFileDialog, QComboBox,
    QFrame, QProgressBar, QSplitter, QGridLayout, QSizePolicy
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QThread, QObject
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor

from ultralytics import YOLO
import config

# ============= LOGGING SETUP =============
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(config.LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============= MODERN STYLE SHEETS (QSS) =============
QSS_STYLE = """
QMainWindow {
    background-color: #0f172a;
}
QWidget {
    color: #f1f5f9;
    font-family: 'Segoe UI', Arial, sans-serif;
}
QFrame#sidebar_frame {
    background-color: #1e293b;
    border-radius: 12px;
    border: 1px solid #334155;
    padding: 15px;
}
QFrame#panel_frame {
    background-color: #0f172a;
    border-radius: 8px;
    border: 1px solid #334155;
    padding: 10px;
    margin-bottom: 5px;
}
QLabel#header_title {
    font-size: 16pt;
    font-weight: bold;
    color: #38bdf8;
    padding: 10px 0px;
}
QLabel#section_title {
    font-size: 11pt;
    font-weight: bold;
    color: #f8fafc;
    border-bottom: 1px solid #334155;
    padding-bottom: 4px;
    margin-bottom: 8px;
}
QLabel#stat_label {
    font-size: 10pt;
    color: #94a3b8;
}
QLabel#stat_value {
    font-size: 10pt;
    font-weight: bold;
    color: #f8fafc;
}
QPushButton {
    background-color: #334155;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 8px 12px;
    font-weight: bold;
    color: #f8fafc;
}
QPushButton:hover {
    background-color: #0284c7;
    border-color: #0ea5e9;
}
QPushButton:pressed {
    background-color: #0369a1;
}
QPushButton:disabled {
    background-color: #1e293b;
    border-color: #334155;
    color: #64748b;
}
QPushButton#webcam_start_btn {
    background-color: #059669;
    border-color: #10b981;
}
QPushButton#webcam_start_btn:hover {
    background-color: #10b981;
}
QPushButton#webcam_stop_btn {
    background-color: #b91c1c;
    border-color: #dc2626;
}
QPushButton#webcam_stop_btn:hover {
    background-color: #dc2626;
}
QSlider::groove:horizontal {
    border: 1px solid #475569;
    height: 6px;
    background: #0f172a;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #f8fafc;
    border: 1px solid #0284c7;
    width: 14px;
    height: 14px;
    margin-top: -4px;
    border-radius: 7px;
}
QComboBox {
    background-color: #334155;
    border: 1px solid #475569;
    border-radius: 6px;
    padding: 4px 8px;
    color: #f8fafc;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #1e293b;
    border: 1px solid #334155;
    selection-background-color: #0284c7;
    selection-color: white;
    color: #f8fafc;
}
QProgressBar {
    border: 1px solid #334155;
    background-color: #0f172a;
    border-radius: 4px;
    height: 8px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #ef4444;
    border-radius: 3px;
}
"""

class YOLOWorker(QObject):
    """Worker thread để chạy YOLO detection không block UI"""
    finished = pyqtSignal()
    error = pyqtSignal(str)
    
    def __init__(self, model_path, confidence_threshold, uncertain_threshold, device):
        super().__init__()
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.uncertain_threshold = uncertain_threshold
        self.device = device
        self.model = None
        
    def load_model(self):
        """Load YOLO model"""
        try:
            self.model = YOLO(self.model_path)
            # Chuyển sang device mong muốn
            device_str = self.device
            if device_str == "gpu" or device_str == "0":
                device_str = "cuda:0"
            self.model.to(device_str)
            logger.info(f"Model loaded on {device_str}: {self.model_path}")
            return True
        except Exception as e:
            error_msg = f"Failed to load model: {str(e)}"
            logger.error(error_msg)
            self.error.emit(error_msg)
            return False
    
    def detect(self, frame):
        """Detect fire in frame"""
        if self.model is None:
            return frame, []
        
        try:
            # Chạy predict với ngưỡng thấp nhất trong hai ngưỡng để giữ lại tất cả box cần phân tích
            run_conf = min(self.confidence_threshold, self.uncertain_threshold)
            results = self.model(frame, conf=run_conf, verbose=False)
            detections = []
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = box.conf[0].cpu().item()
                    cls = int(box.cls[0].cpu().item())
                    
                    is_fire = conf >= self.confidence_threshold
                    status_name = "Fire" if is_fire else "Uncertain"
                    
                    detections.append({
                        'box': (x1, y1, x2, y2),
                        'confidence': conf,
                        'class': cls,
                        'class_name': result.names[cls],
                        'status': status_name
                    })
            
            return frame, detections
        except Exception as e:
            logger.error(f"Detection error: {str(e)}")
            return frame, []


class CameraThread(QThread):
    """Thread để đọc frame từ camera"""
    frame_ready = pyqtSignal(np.ndarray)
    finished = pyqtSignal()
    
    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.is_running = True
        self.cap = None
        
    def run(self):
        """Chạy camera capture"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_RESOLUTION[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_RESOLUTION[1])
            self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
            
            logger.info(f"Camera {self.camera_index} opened")
            
            while self.is_running:
                ret, frame = self.cap.read()
                if ret:
                    self.frame_ready.emit(frame)
                else:
                    break
                    
        except Exception as e:
            logger.error(f"Camera error: {str(e)}")
        finally:
            if self.cap:
                self.cap.release()
            self.finished.emit()
    
    def stop(self):
        """Stop camera"""
        self.is_running = False
        self.wait()


class FireDetectionApp(QMainWindow):
    """Main Application Class"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle(config.WINDOW_TITLE)
        self.setGeometry(100, 100, config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
        
        # Cài đặt QSS Style toàn ứng dụng
        self.setStyleSheet(QSS_STYLE)
        
        # Variables
        self.model_path = config.YOLO_WEIGHTS_PATH
        self.confidence_threshold = config.CONFIDENCE_THRESHOLD
        self.uncertain_threshold = config.UNCERTAIN_THRESHOLD
        self.worker = None
        self.camera_thread = None
        self.is_camera_running = False
        self.current_frame = None
        self.detections = []
        self.fps = 0
        self.frame_count = 0
        self.start_time = None
        
        # Pipeline State Tracking
        self.last_detection_time = None
        self.consecutive_fire_seconds = 0
        self.consecutive_safe_seconds = 0
        self.alert_state = False
        self.latest_frame_class = "No Fire"
        
        # Statistics Tracking
        self.total_alerts_triggered = 0
        self.avg_confidence_history = []
        
        # Flashing & Alarm states
        self.flash_state = False
        self.alarm_sound_active = False
        
        # Timers
        self.flash_timer = QTimer(self)
        self.flash_timer.timeout.connect(self.toggle_flash)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_fps)
        self.timer.start(1000)
        
        # Initialize UI
        self.init_ui()
        
        # Load model
        self.load_model()
        
        logger.info("Application initialized")
        config.print_config()
    
    def init_ui(self):
        """Initialize UI Components with modern layouts"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout is Horizontal (Split Left and Right)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)
        
        # ================= LEFT PANE (Video Display) =================
        left_layout = QVBoxLayout()
        left_layout.setSpacing(10)
        
        # Header title
        header_label = QLabel("🔥 HỆ THỐNG PHÁT HIỆN HỎA HOẠN (FIRE DETECTION SYSTEM)")
        header_label.setObjectName("header_title")
        left_layout.addWidget(header_label)
        
        # Video Container Frame
        self.video_container = QFrame()
        self.video_container.setObjectName("video_container")
        self.video_container.setStyleSheet(
            "QFrame#video_container { background-color: #020617; border-radius: 12px; border: 2px solid #334155; }"
        )
        container_layout = QVBoxLayout(self.video_container)
        container_layout.setContentsMargins(6, 6, 6, 6)
        
        self.video_label = QLabel()
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: transparent;")
        container_layout.addWidget(self.video_label)
        
        left_layout.addWidget(self.video_container, 1)
        
        # Classification Banner
        self.classification_banner = QLabel("✅ KHÔNG NGUY HIỂM (SAFE - NO FIRE)")
        self.classification_banner.setObjectName("classification_banner")
        self.classification_banner.setAlignment(Qt.AlignCenter)
        self.classification_banner.setStyleSheet(
            "QLabel#classification_banner { background-color: #059669; color: white; border-radius: 8px; font-size: 14pt; font-weight: bold; padding: 12px; border: 1px solid #10b981; }"
        )
        left_layout.addWidget(self.classification_banner)
        
        # Bottom Status strip
        status_strip = QHBoxLayout()
        self.status_label = QLabel("Status: Sẵn sàng")
        self.status_label.setStyleSheet("font-weight: bold; color: #38bdf8;")
        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setStyleSheet("font-weight: bold; color: #94a3b8;")
        status_strip.addWidget(self.status_label, 1)
        status_strip.addWidget(self.fps_label)
        left_layout.addLayout(status_strip)
        
        main_layout.addLayout(left_layout, 7)
        
        # ================= RIGHT PANE (Sidebar Panel) =================
        sidebar_frame = QFrame()
        sidebar_frame.setObjectName("sidebar_frame")
        sidebar_layout = QVBoxLayout(sidebar_frame)
        sidebar_layout.setSpacing(12)
        sidebar_layout.setContentsMargins(10, 10, 10, 10)
        
        # ---------- Panel 1: Monitoring Statistics ----------
        stats_panel = QFrame()
        stats_panel.setObjectName("panel_frame")
        stats_layout = QVBoxLayout(stats_panel)
        
        title_stats = QLabel("📊 THÔNG SỐ GIÁM SÁT")
        title_stats.setObjectName("section_title")
        stats_layout.addWidget(title_stats)
        
        # Grid layout for stats values
        grid_stats = QGridLayout()
        grid_stats.setSpacing(8)
        
        grid_stats.addWidget(QLabel("Lớp Hiện Tại:"), 0, 0)
        self.class_val_label = QLabel("Không nguy hiểm")
        self.class_val_label.setObjectName("stat_value")
        self.class_val_label.setStyleSheet("color: #10b981;")
        grid_stats.addWidget(self.class_val_label, 0, 1)
        
        grid_stats.addWidget(QLabel(f"Đếm Báo Động ({config.CONSECUTIVE_ALERT_SECONDS}s):"), 1, 0)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, int(config.CONSECUTIVE_ALERT_SECONDS))
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"%v/{config.CONSECUTIVE_ALERT_SECONDS}s")
        self.progress_bar.setAlignment(Qt.AlignCenter)
        grid_stats.addWidget(self.progress_bar, 1, 1)
        
        grid_stats.addWidget(QLabel("Hộp Phát Hiện:"), 2, 0)
        self.box_val_label = QLabel("0")
        self.box_val_label.setObjectName("stat_value")
        grid_stats.addWidget(self.box_val_label, 2, 1)
        
        grid_stats.addWidget(QLabel("Độ Tin Cậy TB:"), 3, 0)
        self.avg_conf_val_label = QLabel("0.00")
        self.avg_conf_val_label.setObjectName("stat_value")
        grid_stats.addWidget(self.avg_conf_val_label, 3, 1)
        
        grid_stats.addWidget(QLabel("Số Lần Báo Động:"), 4, 0)
        self.alert_count_val_label = QLabel("0")
        self.alert_count_val_label.setObjectName("stat_value")
        self.alert_count_val_label.setStyleSheet("color: #f87171;")
        grid_stats.addWidget(self.alert_count_val_label, 4, 1)
        
        stats_layout.addLayout(grid_stats)
        
        self.reset_stats_btn = QPushButton("Reset Thống Kê")
        self.reset_stats_btn.clicked.connect(self.reset_statistics)
        stats_layout.addWidget(self.reset_stats_btn)
        
        sidebar_layout.addWidget(stats_panel)
        
        # ---------- Panel 2: Inputs ----------
        inputs_panel = QFrame()
        inputs_panel.setObjectName("panel_frame")
        inputs_layout = QVBoxLayout(inputs_panel)
        
        title_inputs = QLabel("🔌 NGUỒN ĐẦU VÀO")
        title_inputs.setObjectName("section_title")
        inputs_layout.addWidget(title_inputs)
        
        # Web Camera buttons
        cam_buttons_layout = QHBoxLayout()
        self.camera_btn = QPushButton("▶ Start Camera")
        self.camera_btn.setObjectName("webcam_start_btn")
        self.camera_btn.clicked.connect(self.toggle_camera)
        cam_buttons_layout.addWidget(self.camera_btn)
        
        self.stop_camera_btn = QPushButton("⏹ Stop Camera")
        self.stop_camera_btn.setObjectName("webcam_stop_btn")
        self.stop_camera_btn.setEnabled(False)
        self.stop_camera_btn.clicked.connect(self.stop_camera)
        cam_buttons_layout.addWidget(self.stop_camera_btn)
        inputs_layout.addLayout(cam_buttons_layout)
        
        # Video / Image Load buttons
        file_buttons_layout = QHBoxLayout()
        self.video_btn = QPushButton("📹 Load Video")
        self.video_btn.clicked.connect(self.load_video)
        file_buttons_layout.addWidget(self.video_btn)
        
        self.image_btn = QPushButton("🖼️ Load Image")
        self.image_btn.clicked.connect(self.load_image)
        file_buttons_layout.addWidget(self.image_btn)
        inputs_layout.addLayout(file_buttons_layout)
        
        sidebar_layout.addWidget(inputs_panel)
        
        # ---------- Panel 3: Configuration & Model ----------
        config_panel = QFrame()
        config_panel.setObjectName("panel_frame")
        config_layout = QVBoxLayout(config_panel)
        
        title_config = QLabel("🔧 CẤU HÌNH & MÔ HÌNH")
        title_config.setObjectName("section_title")
        config_layout.addWidget(title_config)
        
        # Model path label with Browse/Reload buttons
        weights_info_layout = QHBoxLayout()
        weights_info_layout.addWidget(QLabel("Weights File:"))
        self.model_label = QLabel(Path(self.model_path).name)
        self.model_label.setObjectName("stat_value")
        self.model_label.setToolTip(self.model_path)
        self.model_label.setStyleSheet("background-color: #1e293b; padding: 4px; border-radius: 4px;")
        weights_info_layout.addWidget(self.model_label, 1)
        config_layout.addLayout(weights_info_layout)
        
        model_buttons_layout = QHBoxLayout()
        self.browse_btn = QPushButton("Browse Weights")
        self.browse_btn.clicked.connect(self.browse_model)
        model_buttons_layout.addWidget(self.browse_btn)
        
        self.reload_btn = QPushButton("Reload")
        self.reload_btn.clicked.connect(self.load_model)
        model_buttons_layout.addWidget(self.reload_btn)
        config_layout.addLayout(model_buttons_layout)
        
        # Slider Confidence
        config_layout.addWidget(QLabel("Confidence Threshold (Ngưỡng Phát Hiện):"))
        slider_conf_layout = QHBoxLayout()
        self.confidence_slider = QSlider(Qt.Horizontal)
        self.confidence_slider.setMinimum(0)
        self.confidence_slider.setMaximum(100)
        self.confidence_slider.setValue(int(self.confidence_threshold * 100))
        self.confidence_slider.sliderMoved.connect(self.update_confidence)
        slider_conf_layout.addWidget(self.confidence_slider, 1)
        self.confidence_label = QLabel(f"{self.confidence_threshold:.2f}")
        self.confidence_label.setFixedWidth(30)
        slider_conf_layout.addWidget(self.confidence_label)
        config_layout.addLayout(slider_conf_layout)
        
        # Slider Uncertain
        config_layout.addWidget(QLabel("Uncertain Threshold (Ngưỡng Nghi Ngờ):"))
        slider_unc_layout = QHBoxLayout()
        self.uncertain_slider = QSlider(Qt.Horizontal)
        self.uncertain_slider.setMinimum(0)
        self.uncertain_slider.setMaximum(100)
        self.uncertain_slider.setValue(int(self.uncertain_threshold * 100))
        self.uncertain_slider.sliderMoved.connect(self.update_uncertain_threshold)
        slider_unc_layout.addWidget(self.uncertain_slider, 1)
        self.uncertain_label = QLabel(f"{self.uncertain_threshold:.2f}")
        self.uncertain_label.setFixedWidth(30)
        slider_unc_layout.addWidget(self.uncertain_label)
        config_layout.addLayout(slider_unc_layout)
        
        # Device select
        device_layout = QHBoxLayout()
        device_layout.addWidget(QLabel("Hardware Device:"))
        self.device_combo = QComboBox()
        self.device_combo.addItem("CPU", "cpu")
        if torch.cuda.is_available():
            self.device_combo.addItem("GPU 0", "cuda:0")
            for idx in range(1, torch.cuda.device_count()):
                self.device_combo.addItem(f"GPU {idx}", f"cuda:{idx}")
        
        # Pre-select matching configuration
        cfg_dev = config.DEVICE
        if cfg_dev == "gpu" or cfg_dev == "0":
            cfg_dev = "cuda:0"
        for i in range(self.device_combo.count()):
            if self.device_combo.itemData(i) == cfg_dev:
                self.device_combo.setCurrentIndex(i)
                
        self.device_combo.currentIndexChanged.connect(self.update_device)
        device_layout.addWidget(self.device_combo, 1)
        config_layout.addLayout(device_layout)
        
        sidebar_layout.addWidget(config_panel)
        
        # ---------- Panel 4: Actions ----------
        actions_panel = QFrame()
        actions_panel.setObjectName("panel_frame")
        actions_layout = QVBoxLayout(actions_panel)
        
        title_actions = QLabel("🛠️ THAO TÁC KHÁC")
        title_actions.setObjectName("section_title")
        actions_layout.addWidget(title_actions)
        
        actions_buttons_layout = QHBoxLayout()
        self.save_btn = QPushButton("💾 Save Frame")
        self.save_btn.clicked.connect(self.save_result)
        self.save_btn.setEnabled(False)
        actions_buttons_layout.addWidget(self.save_btn)
        
        self.clear_btn = QPushButton("Clear Display")
        self.clear_btn.clicked.connect(self.clear_display)
        actions_buttons_layout.addWidget(self.clear_btn)
        
        actions_layout.addLayout(actions_buttons_layout)
        sidebar_layout.addWidget(actions_panel)
        
        # Add sidebar to main layout
        main_layout.addWidget(sidebar_frame, 3)
    
    def load_model(self):
        """Load YOLO Model"""
        self.status_label.setText("Status: Loading model...")
        self.status_label.setStyleSheet("color: #f59e0b; font-weight: bold;")
        
        selected_device = self.device_combo.itemData(self.device_combo.currentIndex())
        self.worker = YOLOWorker(self.model_path, self.confidence_threshold, self.uncertain_threshold, selected_device)
        
        if self.worker.load_model():
            self.status_label.setText("Status: Model loaded successfully")
            self.status_label.setStyleSheet("color: #10b981; font-weight: bold;")
            logger.info(f"Model loaded: {self.model_path}")
        else:
            self.status_label.setText("Status: Failed to load model")
            self.status_label.setStyleSheet("color: #ef4444; font-weight: bold;")
            
    def browse_model(self):
        """Browse and select weights file"""
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "Select YOLO Weights", "", "YOLO Weights (*.pt);;All Files (*)"
        )
        
        if file_path:
            self.model_path = file_path
            self.model_label.setText(Path(file_path).name)
            self.model_label.setToolTip(file_path)
            self.load_model()
            
    def update_confidence(self, value):
        """Update confidence threshold"""
        self.confidence_threshold = value / 100.0
        self.confidence_label.setText(f"{self.confidence_threshold:.2f}")
        if self.worker:
            self.worker.confidence_threshold = self.confidence_threshold
        # Check that it doesn't fall below uncertain threshold
        if self.uncertain_threshold > self.confidence_threshold:
            self.uncertain_threshold = self.confidence_threshold
            self.uncertain_slider.setValue(int(self.uncertain_threshold * 100))
            self.uncertain_label.setText(f"{self.uncertain_threshold:.2f}")
            if self.worker:
                self.worker.uncertain_threshold = self.uncertain_threshold
                
    def update_uncertain_threshold(self, value):
        """Update uncertain threshold"""
        self.uncertain_threshold = value / 100.0
        # Check that it doesn't exceed confidence threshold
        if self.uncertain_threshold > self.confidence_threshold:
            self.uncertain_threshold = self.confidence_threshold
            self.uncertain_slider.setValue(int(self.uncertain_threshold * 100))
        self.uncertain_label.setText(f"{self.uncertain_threshold:.2f}")
        if self.worker:
            self.worker.uncertain_threshold = self.uncertain_threshold
            
    def update_device(self, index):
        """Handle hardware device changes"""
        selected_device = self.device_combo.itemData(index)
        logger.info(f"Switching device to: {selected_device}")
        config.DEVICE = selected_device
        self.load_model()
        
    def toggle_camera(self):
        """Start/Stop Camera"""
        if not self.is_camera_running:
            self.start_camera()
        else:
            self.stop_camera()
            
    def start_camera(self):
        """Start camera capture"""
        self.reset_alert_counters()
        self.is_camera_running = True
        self.camera_btn.setEnabled(False)
        self.stop_camera_btn.setEnabled(True)
        self.status_label.setText("Status: Camera running...")
        self.status_label.setStyleSheet("color: #3b82f6; font-weight: bold;")
        
        self.camera_thread = CameraThread(config.CAMERA_INDEX)
        self.camera_thread.frame_ready.connect(self.process_frame)
        self.camera_thread.finished.connect(self.on_camera_stopped)
        self.camera_thread.start()
        
        self.start_time = datetime.now()
        logger.info("Camera started")
        
    def stop_camera(self):
        """Stop camera capture"""
        if self.camera_thread:
            self.camera_thread.stop()
        self.is_camera_running = False
        self.camera_btn.setEnabled(True)
        self.stop_camera_btn.setEnabled(False)
        self.status_label.setText("Status: Camera stopped")
        self.status_label.setStyleSheet("color: #f59e0b; font-weight: bold;")
        self.reset_alert_counters()
        logger.info("Camera stopped")
        
    def on_camera_stopped(self):
        """Handle camera thread finished"""
        self.is_camera_running = False
        self.camera_btn.setEnabled(True)
        self.stop_camera_btn.setEnabled(False)
        
    def load_video(self):
        """Load video file"""
        self.reset_alert_counters()
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "Select Video", "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;All Files (*)"
        )
        
        if file_path:
            self.process_video(file_path)
            
    def load_image(self):
        """Load image file"""
        self.reset_alert_counters()
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self, "Select Image", "",
            "Image Files (*.jpg *.jpeg *.png *.bmp);;All Files (*)"
        )
        
        if file_path:
            self.process_image(file_path)
            
    def process_frame(self, frame):
        """Process single frame with YOLO detection"""
        if self.worker is None:
            return
            
        current_time = datetime.now()
        # Sampling check for live webcam based on config.DETECTION_INTERVAL
        if self.last_detection_time is None or (current_time - self.last_detection_time).total_seconds() >= config.DETECTION_INTERVAL:
            frame, self.detections = self.worker.detect(frame)
            self.last_detection_time = current_time
            
            # Analyze detections for this frame
            fire_detections = [d for d in self.detections if d['status'] == 'Fire']
            has_fire_this_interval = len(fire_detections) >= 1
            
            if fire_detections:
                avg_conf = sum(d['confidence'] for d in fire_detections) / len(fire_detections)
            else:
                avg_conf = 0.0
                
            self.update_alert_logic(has_fire_this_interval, avg_conf)
            self.update_statistics_ui()
            
        self.current_frame = frame
        
        # Draw detections on current frame (using last stored detections to avoid box blinking)
        annotated_frame = self.draw_detections(frame)
        self.display_frame(annotated_frame)
        
        self.frame_count += 1
        self.save_btn.setEnabled(True)
        
    def process_video(self, video_path):
        """Process video file"""
        self.status_label.setText(f"Status: Processing video...")
        self.status_label.setStyleSheet("color: #3b82f6; font-weight: bold;")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Calculate how many frames correspond to detection interval of video play
        frame_step = max(1, round(fps * config.DETECTION_INTERVAL))
        
        # Setup video writer
        output_path = config.VIDEO_OUTPUT_DIR / f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        
        self.frame_count = 0
        self.start_time = datetime.now()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Perform YOLO detection only once every frame_step frames (detection intervals)
                if self.frame_count % frame_step == 0:
                    frame, self.detections = self.worker.detect(frame)
                    
                    fire_detections = [d for d in self.detections if d['status'] == 'Fire']
                    has_fire_this_interval = len(fire_detections) >= 1
                    
                    if fire_detections:
                        avg_conf = sum(d['confidence'] for d in fire_detections) / len(fire_detections)
                    else:
                        avg_conf = 0.0
                        
                    self.update_alert_logic(has_fire_this_interval, avg_conf)
                    self.update_statistics_ui()
                    
                annotated_frame = self.draw_detections(frame)
                out.write(annotated_frame)
                
                self.display_frame(annotated_frame)
                self.frame_count += 1
                
                # Update FPS counter
                self.update_fps()
                
                # Allow UI thread to update to remain responsive
                QApplication.processEvents()
                
            self.status_label.setText(f"Status: Saved to {output_path.name}")
            self.status_label.setStyleSheet("color: #10b981; font-weight: bold;")
            logger.info(f"Video saved: {output_path}")
            
        finally:
            cap.release()
            out.release()
            
    def process_image(self, image_path):
        """Process image file"""
        self.status_label.setText("Status: Processing image...")
        self.status_label.setStyleSheet("color: #3b82f6; font-weight: bold;")
        
        frame = cv2.imread(image_path)
        if frame is None:
            self.status_label.setText("Status: Failed to load image")
            self.status_label.setStyleSheet("color: #ef4444; font-weight: bold;")
            return
            
        # Run YOLO immediately
        frame, self.detections = self.worker.detect(frame)
        self.current_frame = frame
        
        # Analyze detections (Single frame image mode doesn't need 5s counter, classifies immediately)
        fire_detections = [d for d in self.detections if d['status'] == 'Fire']
        has_fire = len(fire_detections) >= 1
        
        if fire_detections:
            avg_conf = sum(d['confidence'] for d in fire_detections) / len(fire_detections)
            self.avg_confidence_history.append(avg_conf)
        else:
            avg_conf = 0.0
            
        if has_fire:
            self.alert_state = True
            self.total_alerts_triggered += 1
            self.latest_frame_class = "Fire Detected"
            self.trigger_sound_alarm(True)
        else:
            self.alert_state = False
            has_uncertain = any(d['status'] == 'Uncertain' for d in self.detections)
            self.latest_frame_class = "Uncertain" if has_uncertain else "No Fire"
            self.trigger_sound_alarm(False)
            
        self.update_banner_ui()
        self.update_statistics_ui()
        
        annotated_frame = self.draw_detections(frame)
        self.display_frame(annotated_frame)
        
        # Auto save result
        output_path = config.IMAGE_OUTPUT_DIR / f"detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(str(output_path), annotated_frame)
        
        self.status_label.setText(f"Status: Saved to {output_path.name}")
        self.status_label.setStyleSheet("color: #10b981; font-weight: bold;")
        self.save_btn.setEnabled(True)
        logger.info(f"Image saved: {output_path}")
        
    def update_alert_logic(self, has_fire_this_interval, avg_conf):
        """Update warning classification logic based on the sampled detection interval"""
        if avg_conf > 0:
            self.avg_confidence_history.append(avg_conf)
            if len(self.avg_confidence_history) > 100:
                self.avg_confidence_history.pop(0)
                
        prev_alert_state = self.alert_state
        
        if has_fire_this_interval:
            self.consecutive_fire_seconds += config.DETECTION_INTERVAL
            self.consecutive_safe_seconds = 0
            self.latest_frame_class = "Fire Detected"
            
            # Progress value increases
            self.progress_bar.setValue(min(int(self.consecutive_fire_seconds), int(config.CONSECUTIVE_ALERT_SECONDS)))
            
            # Trigger alert after consecutive seconds of fire
            if self.consecutive_fire_seconds >= config.CONSECUTIVE_ALERT_SECONDS:
                self.alert_state = True
        else:
            has_uncertain = any(d['status'] == 'Uncertain' for d in self.detections)
            self.latest_frame_class = "Uncertain" if has_uncertain else "No Fire"
            
            self.consecutive_fire_seconds = 0
            self.consecutive_safe_seconds += config.DETECTION_INTERVAL
            
            # If in alarm state, progress bar displays countdown to safe
            if prev_alert_state:
                self.progress_bar.setValue(int(config.CONSECUTIVE_ALERT_SECONDS) - min(int(self.consecutive_safe_seconds), int(config.CONSECUTIVE_ALERT_SECONDS)))
            else:
                self.progress_bar.setValue(0)
                
            # Stop alert after consecutive seconds of safe
            if self.consecutive_safe_seconds >= config.CONSECUTIVE_RESET_SECONDS:
                self.alert_state = False
                
        # Handle state transitions
        if self.alert_state and not prev_alert_state:
            # Transitioned to Danger
            self.total_alerts_triggered += 1
            logger.info("ALERT STARTED: Danger state activated.")
            self.trigger_sound_alarm(True)
            if not self.flash_timer.isActive():
                self.flash_timer.start(500)
        elif not self.alert_state and prev_alert_state:
            # Transitioned to Safe
            logger.info("ALERT ENDED: Safe state restored.")
            self.trigger_sound_alarm(False)
            self.flash_timer.stop()
            self.reset_flash_ui()
            
        self.update_banner_ui()
        
    def trigger_sound_alarm(self, active):
        """Start or stop the sound alarm asynchronously"""
        if sys.platform == 'win32':
            try:
                import winsound
                if active:
                    if not self.alarm_sound_active:
                        winsound.PlaySound("SystemHand", winsound.SND_ALIAS | winsound.SND_ASYNC | winsound.SND_LOOP)
                        self.alarm_sound_active = True
                else:
                    if self.alarm_sound_active:
                        winsound.PlaySound(None, winsound.SND_PURGE)
                        self.alarm_sound_active = False
            except Exception as e:
                logger.error(f"Error handling winsound: {e}")
                
    def update_banner_ui(self):
        """Update the classification banner text and styling based on alert state"""
        if self.alert_state:
            self.classification_banner.setText("🚨 NGUY HIỂM! PHÁT HIỆN HỎA HOẠN (DANGER - FIRE DETECTED)")
            # Flashing timer handles colors in toggle_flash
        elif self.latest_frame_class == "Uncertain":
            self.classification_banner.setText("⚠️ KHÔNG NGUY HIỂM (NGHI NGỜ CÓ CHÁY / SUSPICIOUS)")
            self.classification_banner.setStyleSheet(
                "QLabel#classification_banner { background-color: #d97706; color: white; border-radius: 8px; font-size: 14pt; font-weight: bold; padding: 12px; border: 1px solid #f59e0b; }"
            )
        else:
            self.classification_banner.setText("✅ KHÔNG NGUY HIỂM (SAFE - NO FIRE)")
            self.classification_banner.setStyleSheet(
                "QLabel#classification_banner { background-color: #059669; color: white; border-radius: 8px; font-size: 14pt; font-weight: bold; padding: 12px; border: 1px solid #10b981; }"
            )
            
    def toggle_flash(self):
        """Toggle flashing banner background for alarm mode"""
        if self.alert_state:
            self.flash_state = not self.flash_state
            if self.flash_state:
                self.classification_banner.setStyleSheet(
                    "QLabel#classification_banner { background-color: #ef4444; color: white; border-radius: 8px; font-size: 14pt; font-weight: bold; padding: 12px; border: 2px solid white; }"
                )
                self.video_container.setStyleSheet(
                    "QFrame#video_container { background-color: #020617; border-radius: 12px; border: 2px solid #ef4444; }"
                )
            else:
                self.classification_banner.setStyleSheet(
                    "QLabel#classification_banner { background-color: #7f1d1d; color: white; border-radius: 8px; font-size: 14pt; font-weight: bold; padding: 12px; border: 2px solid #ef4444; }"
                )
                self.video_container.setStyleSheet(
                    "QFrame#video_container { background-color: #020617; border-radius: 12px; border: 2px solid #7f1d1d; }"
                )
        else:
            self.flash_timer.stop()
            self.reset_flash_ui()
            
    def reset_flash_ui(self):
        """Reset flashing styles to default"""
        self.video_container.setStyleSheet(
            "QFrame#video_container { background-color: #020617; border-radius: 12px; border: 2px solid #334155; }"
        )
        self.update_banner_ui()
        
    def update_statistics_ui(self):
        """Update statistics layout text"""
        self.box_val_label.setText(str(len(self.detections)))
        self.alert_count_val_label.setText(str(self.total_alerts_triggered))
        
        # Class value label
        if self.alert_state:
            self.class_val_label.setText("Nguy hiểm")
            self.class_val_label.setStyleSheet("color: #ef4444; font-weight: bold;")
        elif self.latest_frame_class == "Uncertain":
            self.class_val_label.setText("Nghi ngờ")
            self.class_val_label.setStyleSheet("color: #f59e0b; font-weight: bold;")
        else:
            self.class_val_label.setText("Không nguy hiểm")
            self.class_val_label.setStyleSheet("color: #10b981; font-weight: bold;")
            
        # Average confidence
        if self.avg_confidence_history:
            avg_val = sum(self.avg_confidence_history) / len(self.avg_confidence_history)
            self.avg_conf_val_label.setText(f"{avg_val:.2f}")
        else:
            self.avg_conf_val_label.setText("0.00")
            
    def reset_statistics(self):
        """Reset history values and alert statistics"""
        self.total_alerts_triggered = 0
        self.avg_confidence_history = []
        self.update_statistics_ui()
        logger.info("Statistics reset by user")
        
    def reset_alert_counters(self):
        """Reset consecutive alert tracking state"""
        self.consecutive_fire_seconds = 0
        self.consecutive_safe_seconds = 0
        self.alert_state = False
        self.latest_frame_class = "No Fire"
        self.progress_bar.setValue(0)
        self.trigger_sound_alarm(False)
        self.flash_timer.stop()
        self.reset_flash_ui()
        self.update_statistics_ui()
        
    def draw_detections(self, frame):
        """Draw bounding boxes for both Fire and Uncertain classes on frame"""
        annotated = frame.copy()
        
        if not self.detections:
            # Draw green "No fire detected" status text
            cv2.putText(annotated, "No fire detected", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        else:
            for det in self.detections:
                x1, y1, x2, y2 = det['box']
                conf = det['confidence']
                status = det['status']
                
                # Select visual style depending on status
                if status == 'Fire':
                    box_color = (0, 0, 255) # BGR: Red
                    label = f"FIRE {conf:.2f}"
                else:
                    box_color = (0, 165, 255) # BGR: Orange
                    label = f"UNCERTAIN {conf:.2f}"
                    
                # Draw box
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, config.LINE_THICKNESS)
                
                # Draw text background and text
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                               config.FONT_SCALE, config.FONT_THICKNESS)
                cv2.rectangle(annotated, (x1, y1 - label_size[1] - 8),
                            (x1 + label_size[0], y1), box_color, -1)
                cv2.putText(annotated, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, config.FONT_SCALE,
                           config.COLOR_TEXT, config.FONT_THICKNESS)
                           
        if config.SHOW_FPS:
            cv2.putText(annotated, f"FPS: {self.fps:.1f}", (annotated.shape[1] - 150, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                       
        return annotated
        
    def display_frame(self, frame):
        """Display frame on QLabel with correct scaling"""
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        
        # BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qt_image = QImage(rgb_frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # Scale image to fit the label widget smoothly
        label_width = self.video_label.width()
        label_height = self.video_label.height()
        
        # Fallback if layout size is not yet fully calculated
        if label_width < 100 or label_height < 100:
            container_size = self.video_container.size()
            label_width = max(100, container_size.width() - 15)
            label_height = max(100, container_size.height() - 15)
            
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            label_width,
            label_height,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.video_label.setPixmap(scaled_pixmap)
        
    def update_fps(self):
        """Calculate FPS from processed frames"""
        if self.start_time and self.frame_count > 0:
            elapsed = (datetime.now() - self.start_time).total_seconds()
            if elapsed > 0:
                self.fps = self.frame_count / elapsed
                self.fps_label.setText(f"FPS: {self.fps:.1f}")
                
    def save_result(self):
        """Save current annotated frame to file"""
        if self.current_frame is not None:
            output_path = config.IMAGE_OUTPUT_DIR / f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            annotated = self.draw_detections(self.current_frame)
            cv2.imwrite(str(output_path), annotated)
            self.status_label.setText(f"Status: Frame saved to {output_path.name}")
            self.status_label.setStyleSheet("color: #10b981; font-weight: bold;")
            logger.info(f"Frame saved: {output_path}")
            
    def clear_display(self):
        """Clear current view and reset states"""
        self.video_label.clear()
        self.current_frame = None
        self.detections = []
        self.reset_alert_counters()
        self.status_label.setText("Status: Display cleared")
        self.status_label.setStyleSheet("color: #94a3b8; font-weight: bold;")
        
    def closeEvent(self, event):
        """Handle application exit cleanups"""
        self.trigger_sound_alarm(False)
        if self.camera_thread and self.camera_thread.isRunning():
            self.camera_thread.stop()
        logger.info("Application closed")
        event.accept()


def main():
    """Main entry point"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    window = FireDetectionApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
