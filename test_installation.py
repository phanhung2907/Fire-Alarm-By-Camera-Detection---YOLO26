# -*- coding: utf-8 -*-
"""
test_installation.py - Script kiểm tra cài đặt môi trường cho Fire Detection System
"""

import sys
import io

# Đảm bảo Windows console có thể in unicode mà không bị lỗi charmap
if sys.platform.startswith('win'):
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
    except Exception:
        pass

def main():
    print("="*60)
    print("🔥 KIỂM TRA MÔI TRƯỜNG CÀI ĐẶT - FIRE DETECTION SYSTEM 🔥")
    print("="*60)
    print(f"Python version: {sys.version}")
    print("-"*60)

    # 1. Kiểm tra PyTorch
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"✓ CUDA (GPU Acceleration): {cuda_avail}")
        if cuda_avail:
            print(f"  - GPU Device Name: {torch.cuda.get_device_name(0)}")
            print(f"  - CUDA Device Count: {torch.cuda.device_count()}")
    except ImportError:
        print("✗ PyTorch: CHƯA CÀI ĐẶT (Yêu cầu phiên bản >= 2.0.0)")
    except Exception as e:
        print(f"✗ PyTorch: LỖI KHI IMPORT - {e}")

    # 2. Kiểm tra Torchvision
    try:
        import torchvision
        print(f"✓ Torchvision: {torchvision.__version__}")
    except ImportError:
        print("✗ Torchvision: CHƯA CÀI ĐẶT")
    except Exception as e:
        print(f"✗ Torchvision: LỖI KHI IMPORT - {e}")

    # 3. Kiểm tra Ultralytics
    try:
        from ultralytics import YOLO
        import ultralytics
        print(f"✓ Ultralytics (YOLO): {ultralytics.__version__}")
    except ImportError:
        print("✗ Ultralytics (YOLO): CHƯA CÀI ĐẶT (Yêu cầu phiên bản >= 8.0.0)")
    except Exception as e:
        print(f"✗ Ultralytics: LỖI KHI IMPORT - {e}")

    # 4. Kiểm tra OpenCV
    try:
        import cv2
        print(f"✓ OpenCV (opencv-python): {cv2.__version__}")
    except ImportError:
        print("✗ OpenCV: CHƯA CÀI ĐẶT (Yêu cầu phiên bản >= 4.8.0)")
    except Exception as e:
        print(f"✗ OpenCV: LỖI KHI IMPORT - {e}")

    # 5. Kiểm tra PyQt5
    try:
        from PyQt5 import QtWidgets, QtCore, QtGui
        print("✓ PyQt5: ĐÃ CÀI ĐẶT")
    except ImportError:
        print("✗ PyQt5: CHƯA CÀI ĐẶT (Yêu cầu phiên bản >= 5.15.0)")
    except Exception as e:
        print(f"✗ PyQt5: LỖI KHI IMPORT - {e}")

    # 6. Kiểm tra Pillow
    try:
        import PIL
        from PIL import Image
        print(f"✓ Pillow: {PIL.__version__}")
    except ImportError:
        print("✗ Pillow: CHƯA CÀI ĐẶT")
    except Exception as e:
        print(f"✗ Pillow: LỖI KHI IMPORT - {e}")

    # 7. Kiểm tra tqdm
    try:
        import tqdm
        print(f"✓ tqdm: {tqdm.__version__}")
    except ImportError:
        print("✗ tqdm: CHƯA CÀI ĐẶT")
    except Exception as e:
        print(f"✗ tqdm: LỖI KHI IMPORT - {e}")

    print("="*60)
    print("Kết quả kiểm tra:")
    print("Nếu tất cả các thư viện chính (PyTorch, Ultralytics, OpenCV, PyQt5) đều hiển thị '✓',")
    print("bạn có thể khởi chạy ứng dụng bằng lệnh: python fire_detection.py")
    print("="*60)

if __name__ == "__main__":
    main()
