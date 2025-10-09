import cv2
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.video_processor import VideoProcessor
from src.utils import draw_text

class MotionDetector(VideoProcessor):
    """
    Hareket algılama ve takip sınıfı
    Frame farkı ve kontur analizi kullanarak hareketi tespit eder
    """
    
    def __init__(self, config_path='config/settings.json'):
        super().__init__(config_path)
        
        # Önceki frame'leri sakla
        self.prev_frame = None
        self.prev_gray = None
        
        # Background subtractor
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,
            varThreshold=16,
            detectShadows=True
        )
        
        # İstatistikler
        self.motion_stats = {
            'total_motion_detected': 0,
            'frames_with_motion': 0,
            'total_contours': 0,
            'motion_areas': [],  # Her frame'deki hareket alanı
            'motion_intensity': []  # Hareket yoğunluğu
        }
        
        print("✓ MotionDetector başlatıldı")
    
    def detect_motion_frame_diff(self, current_gray):
        """
        Frame farkı metodu ile hareket tespiti
        
        Args:
            current_gray: Mevcut frame'in gri tonlamalı versiyonu
            
        Returns:
            motion_mask: Hareket maskesi
            contours: Tespit edilen konturlar
        """
        if self.prev_gray is None:
            self.prev_gray = current_gray
            return None, []
        
        # Frame farkını hesapla
        frame_diff = cv2.absdiff(self.prev_gray, current_gray)
        
        # Threshold uygula
        threshold = self.config['detection']['motion_detection']['threshold']
        _, thresh = cv2.threshold(frame_diff, threshold, 255, cv2.THRESH_BINARY)
        
        # Morfolojik işlemler (gürültü azaltma)
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.dilate(thresh, kernel, iterations=2)
        thresh = cv2.erode(thresh, kernel, iterations=1)
        
        # Konturları bul
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Önceki frame'i güncelle
        self.prev_gray = current_gray
        
        return thresh, contours
    
    def detect_motion_bg_subtraction(self, frame):
        """
        Background subtraction metodu ile hareket tespiti
        
        Args:
            frame: İşlenecek frame
            
        Returns:
            fg_mask: Ön plan maskesi
            contours: Tespit edilen konturlar
        """
        # Background subtraction uygula
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Gürültüyü azalt
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        
        # Konturları bul
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        return fg_mask, contours
    
    def filter_contours(self, contours):
        """
        Konturları filtreler - küçük gürültüleri eler
        
        Args:
            contours: Kontur listesi
            
        Returns:
            Filtrelenmiş kontur listesi
        """
        min_area = self.config['detection']['motion_detection']['min_area']
        filtered = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                filtered.append(contour)
        
        return filtered
    
    def draw_motion_contours(self, frame, contours):
        """
        Frame üzerine hareket konturlarını çizer
        
        Args:
            frame: İşlenecek frame
            contours: Kontur listesi
            
        Returns:
            Üzerine çizilmiş frame
        """
        total_motion_area = 0
        
        for i, contour in enumerate(contours):
            # Kontur alanı
            area = cv2.contourArea(contour)
            total_motion_area += area
            
            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Dikdörtgen çiz (kırmızı)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            
            # Alan bilgisi
            cv2.putText(frame, f'{int(area)}px', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
            # Kontur çiz (sarı)
            cv2.drawContours(frame, [contour], -1, (0, 255, 255), 2)
            
            # Merkez nokta
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
        
        return frame, total_motion_area
    
    def calculate_motion_intensity(self, motion_mask):
        """
        Hareket yoğunluğunu hesaplar
        
        Args:
            motion_mask: Hareket maskesi
            
        Returns:
            Hareket yoğunluğu (0-100 arası)
        """
        if motion_mask is None:
            return 0
        
        total_pixels = motion_mask.shape[0] * motion_mask.shape[1]
        motion_pixels = cv2.countNonZero(motion_mask)
        intensity = (motion_pixels / total_pixels) * 100
        
        return intensity
    
    def draw_motion_heatmap(self, frame, intensity):
        """
        Hareket yoğunluğuna göre renk göstergesi ekler
        
        Args:
            frame: İşlenecek frame
            intensity: Hareket yoğunluğu (0-100)
            
        Returns:
            İşlenmiş frame
        """
        # Renk skalası: Yeşil (az) -> Sarı (orta) -> Kırmızı (çok)
        if intensity < 1:
            color = (0, 255, 0)  # Yeşil - hareket yok
            status = "NO MOTION"
        elif intensity < 5:
            color = (0, 255, 255)  # Sarı - az hareket
            status = "LOW MOTION"
        elif intensity < 15:
            color = (0, 165, 255)  # Turuncu - orta hareket
            status = "MEDIUM MOTION"
        else:
            color = (0, 0, 255)  # Kırmızı - yüksek hareket
            status = "HIGH MOTION"
        
        # Yoğunluk çubuğu çiz
        bar_width = 200
        bar_height = 20
        bar_x = frame.shape[1] - bar_width - 10
        bar_y = 10
        
        # Arka plan
        cv2.rectangle(frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), 
                     (50, 50, 50), -1)
        
        # Yoğunluk göstergesi
        fill_width = int((intensity / 100) * bar_width)
        cv2.rectangle(frame, (bar_x, bar_y), 
                     (bar_x + fill_width, bar_y + bar_height), 
                     color, -1)
        
        # Metin
        cv2.putText(frame, f'{status} ({intensity:.1f}%)', 
                   (bar_x, bar_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def process_frame(self, frame):
        """
        Frame'i işler - hareketi tespit eder ve işaretler
        
        Override: VideoProcessor.process_frame()
        """
        # Önce parent class'ın işlemlerini yap
        processed = super().process_frame(frame)
        
        # Hareket tespiti aktif mi?
        if not self.config['detection']['motion_detection']['enabled']:
            return processed
        
        # Gri tonlamaya çevir
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        # Hareket tespiti yap (iki metod da kullanılabilir)
        motion_mask, contours = self.detect_motion_frame_diff(gray)
        # fg_mask, contours = self.detect_motion_bg_subtraction(processed)
        
        if motion_mask is not None:
            # Konturları filtrele
            contours = self.filter_contours(contours)
            
            # Hareket yoğunluğunu hesapla
            intensity = self.calculate_motion_intensity(motion_mask)
            self.motion_stats['motion_intensity'].append(intensity)
            
            # İstatistikleri güncelle
            num_contours = len(contours)
            if num_contours > 0:
                self.motion_stats['frames_with_motion'] += 1
                self.motion_stats['total_contours'] += num_contours
                
                # Konturları çiz
                processed, total_area = self.draw_motion_contours(processed, contours)
                self.motion_stats['motion_areas'].append(total_area)
            else:
                self.motion_stats['motion_areas'].append(0)
            
            # Hareket yoğunluğu göstergesi
            processed = self.draw_motion_heatmap(processed, intensity)
            
            # Bilgi metni
            info_text = f'Motion Objects: {num_contours}'
            processed = draw_text(processed, info_text, (10, 60), (0, 255, 255))
        
        return processed
    
    def print_processing_results(self, output_path):
        """İşleme sonuçlarını yazdırır (override)"""
        # İLK ÖNCE HAREKET İSTATİSTİKLERİNİ YAZDIR
        print("\n📊 HAREKET ALGILAMA İSTATİSTİKLERİ")
        print("="*60)
        print(f"Hareket İçeren Frame: {self.motion_stats['frames_with_motion']}")
        print(f"Toplam Hareket Nesnesi: {self.motion_stats['total_contours']}")
        
        if len(self.motion_stats['motion_areas']) > 0:
            avg_area = np.mean(self.motion_stats['motion_areas'])
            max_area = np.max(self.motion_stats['motion_areas'])
            print(f"Ortalama Hareket Alanı: {avg_area:.2f} piksel²")
            print(f"Maksimum Hareket Alanı: {max_area:.2f} piksel²")
        
        if len(self.motion_stats['motion_intensity']) > 0:
            avg_intensity = np.mean(self.motion_stats['motion_intensity'])
            max_intensity = np.max(self.motion_stats['motion_intensity'])
            print(f"Ortalama Hareket Yoğunluğu: {avg_intensity:.2f}%")
            print(f"Maksimum Hareket Yoğunluğu: {max_intensity:.2f}%")
        
        if self.processing_stats['frames_processed'] > 0:
            motion_percentage = (self.motion_stats['frames_with_motion'] / 
                               self.processing_stats['frames_processed']) * 100
            print(f"Hareket İçeren Frame Oranı: {motion_percentage:.2f}%")
        
        print("="*60 + "\n")
        
        # SONRA PARENT CLASS'IN METODUNU ÇAĞIR (RAPOR BURADA OLUŞTURULUR)
        super().print_processing_results(output_path)
    
    def get_module_stats(self):
        """Motion detection istatistiklerini döndürür (override)"""
        return self.motion_stats.copy()


if __name__ == '__main__':
    # Test kodu
    import sys
    
    if len(sys.argv) < 2:
        print("Kullanım: python motion_detector.py <video_dosyasi>")
    else:
        detector = MotionDetector()
        detector.process_video(sys.argv[1])