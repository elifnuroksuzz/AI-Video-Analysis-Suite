import cv2
import json
import os
from datetime import datetime
import numpy as np

def load_config(config_path='config/settings.json'):
    """Konfigürasyon dosyasını yükler"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Hata: {config_path} bulunamadı!")
        return None

def save_config(config, config_path='config/settings.json'):
    """Konfigürasyon dosyasını kaydeder"""
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

def create_output_filename(input_path, suffix='_processed'):
    """Çıktı dosyası için benzersiz isim oluşturur"""
    filename = os.path.basename(input_path)
    name, ext = os.path.splitext(filename)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{name}{suffix}_{timestamp}{ext}"

def resize_frame(frame, target_width=640):
    """Frame'i oranını koruyarak yeniden boyutlandırır"""
    height, width = frame.shape[:2]
    aspect_ratio = height / width
    target_height = int(target_width * aspect_ratio)
    return cv2.resize(frame, (target_width, target_height))

def draw_fps(frame, fps):
    """Frame üzerine FPS bilgisini yazar"""
    cv2.putText(frame, f'FPS: {int(fps)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return frame

def draw_text(frame, text, position=(10, 30), color=(0, 255, 0)):
    """Frame üzerine metin yazar"""
    cv2.putText(frame, text, position,
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame

def create_directories():
    """Gerekli klasörleri oluşturur"""
    dirs = ['data/input', 'data/output', 'models', 'reports']
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✓ Klasörler kontrol edildi/oluşturuldu")

def get_video_info(video_path):
    """Video hakkında detaylı bilgi döndürür"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return None
    
    info = {
        'path': video_path,
        'filename': os.path.basename(video_path),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'fps': int(cap.get(cv2.CAP_PROP_FPS)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': 0
    }
    
    if info['fps'] > 0:
        info['duration'] = info['frame_count'] / info['fps']
    
    cap.release()
    return info

def print_video_info(info):
    """Video bilgilerini formatlı yazdırır"""
    print("\n" + "="*50)
    print("📹 VIDEO BİLGİLERİ")
    print("="*50)
    print(f"Dosya: {info['filename']}")
    print(f"Çözünürlük: {info['width']}x{info['height']}")
    print(f"FPS: {info['fps']}")
    print(f"Toplam Frame: {info['frame_count']:,}")
    print(f"Süre: {info['duration']:.2f} saniye")
    print("="*50 + "\n")