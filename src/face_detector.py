import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.video_processor import VideoProcessor
from src.utils import draw_text

class FaceDetector(VideoProcessor):
    """
    Yüz tanıma ve takip sınıfı
    Haar Cascade kullanarak yüzleri tespit eder
    """
    
    def __init__(self, config_path='config/settings.json'):
        super().__init__(config_path)
        
        # Haar Cascade modelini yükle
        self.face_cascade = None
        self.eye_cascade = None
        self.load_cascade_models()
        
        # İstatistikler
        self.face_stats = {
            'total_faces_detected': 0,
            'frames_with_faces': 0,
            'max_faces_in_frame': 0
        }
        
        print("✓ FaceDetector başlatıldı")
    
    def load_cascade_models(self):
        """Haar Cascade modellerini yükler"""
        # OpenCV'nin built-in modellerini kullan
        face_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        eye_cascade_path = cv2.data.haarcascades + 'haarcascade_eye.xml'
        
        self.face_cascade = cv2.CascadeClassifier(face_cascade_path)
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)
        
        if self.face_cascade.empty():
            print("❌ Yüz tanıma modeli yüklenemedi!")
        else:
            print("✓ Yüz tanıma modeli yüklendi")
        
        if self.eye_cascade.empty():
            print("⚠️  Göz tanıma modeli yüklenemedi")
        else:
            print("✓ Göz tanıma modeli yüklendi")
    
    def detect_faces(self, frame):
        """
        Frame'de yüzleri tespit eder
        
        Returns:
            faces: Tespit edilen yüzlerin koordinatları [(x, y, w, h), ...]
        """
        # Gri tonlamaya çevir (Haar Cascade için gerekli)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Ayarları config'den al
        face_config = self.config['detection']['face_detection']
        
        # Yüzleri tespit et
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=face_config['scale_factor'],
            minNeighbors=face_config['min_neighbors'],
            minSize=tuple(face_config['min_size'])
        )
        
        return faces
    
    def detect_eyes(self, face_roi_gray):
        """
        Yüz bölgesinde gözleri tespit eder
        
        Args:
            face_roi_gray: Yüz bölgesinin gri tonlamalı görüntüsü
            
        Returns:
            eyes: Tespit edilen gözlerin koordinatları
        """
        eyes = self.eye_cascade.detectMultiScale(
            face_roi_gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(20, 20)
        )
        return eyes
    
    def draw_face_rectangles(self, frame, faces):
        """
        Frame üzerine yüz dikdörtgenlerini çizer
        
        Args:
            frame: İşlenecek frame
            faces: Yüz koordinatları listesi
            
        Returns:
            Üzerine çizilmiş frame
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        for i, (x, y, w, h) in enumerate(faces):
            # Yüz dikdörtgeni (yeşil)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Yüz numarası
            cv2.putText(frame, f'Face {i+1}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Yüz bölgesini al
            face_roi_gray = gray[y:y+h, x:x+w]
            face_roi_color = frame[y:y+h, x:x+w]
            
            # Gözleri tespit et
            eyes = self.detect_eyes(face_roi_gray)
            
            # Gözleri çiz (mavi)
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(face_roi_color, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)
            
            # Yüz merkezi nokta
            center_x = x + w // 2
            center_y = y + h // 2
            cv2.circle(frame, (center_x, center_y), 3, (0, 0, 255), -1)
        
        return frame
    
    def process_frame(self, frame):
        """
        Frame'i işler - yüzleri tespit eder ve işaretler
        
        Override: VideoProcessor.process_frame()
        """
        # Önce parent class'ın işlemlerini yap (resize vb.)
        processed = super().process_frame(frame)
        
        # Yüz tanıma aktif mi?
        if not self.config['detection']['face_detection']['enabled']:
            return processed
        
        # Yüzleri tespit et
        faces = self.detect_faces(processed)
        
        # İstatistikleri güncelle
        num_faces = len(faces)
        if num_faces > 0:
            self.face_stats['total_faces_detected'] += num_faces
            self.face_stats['frames_with_faces'] += 1
            self.face_stats['max_faces_in_frame'] = max(
                self.face_stats['max_faces_in_frame'], 
                num_faces
            )
        
        # Yüzleri çiz
        if num_faces > 0:
            processed = self.draw_face_rectangles(processed, faces)
        
        # Bilgi metni ekle
        info_text = f'Faces: {num_faces}'
        processed = draw_text(processed, info_text, (10, 60), (255, 255, 0))
        
        return processed
    
    def print_processing_results(self, output_path):
        """İşleme sonuçlarını yazdırır (override)"""
        # İLK ÖNCE YÜZ İSTATİSTİKLERİNİ YAZDIR
        print("\n📊 YÜZ TANIMA İSTATİSTİKLERİ")
        print("="*60)
        print(f"Toplam Tespit Edilen Yüz: {self.face_stats['total_faces_detected']}")
        print(f"Yüz İçeren Frame Sayısı: {self.face_stats['frames_with_faces']}")
        print(f"Tek Frame'de Max Yüz: {self.face_stats['max_faces_in_frame']}")
        
        if self.processing_stats['frames_processed'] > 0:
            face_percentage = (self.face_stats['frames_with_faces'] / 
                             self.processing_stats['frames_processed']) * 100
            print(f"Yüz İçeren Frame Oranı: {face_percentage:.2f}%")
        
        print("="*60 + "\n")
        
        # SONRA PARENT CLASS'IN METODUNU ÇAĞIR (RAPOR BURADA OLUŞTURULUR)
        super().print_processing_results(output_path)
    
    def get_module_stats(self):
        """Face detection istatistiklerini döndürür (override)"""
        return self.face_stats.copy()


if __name__ == '__main__':
    # Test kodu
    import sys
    
    if len(sys.argv) < 2:
        print("Kullanım: python face_detector.py <video_dosyasi>")
    else:
        detector = FaceDetector()
        detector.process_video(sys.argv[1])