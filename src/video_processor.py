import cv2
import time
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.utils import *
from src.report_generator import ReportGenerator

class VideoProcessor:
    """
    Ana video işleme sınıfı
    Tüm video işleme operasyonlarını yönetir
    """
    
    def __init__(self, config_path='config/settings.json'):
        """VideoProcessor'ı başlat"""
        self.config = load_config(config_path)
        if self.config is None:
            raise Exception("Konfigürasyon dosyası yüklenemedi!")
        
        self.cap = None
        self.out = None
        self.video_info = None
        self.processing_stats = {
            'frames_processed': 0,
            'start_time': None,
            'end_time': None,
            'avg_fps': 0
        }
        
        # Rapor oluşturucu
        self.report_generator = ReportGenerator()
        
        print("✓ VideoProcessor başlatıldı")
    
    def load_video(self, video_path):
        """Video dosyasını yükler"""
        if not Path(video_path).exists():
            print(f"❌ Hata: {video_path} bulunamadı!")
            return False
        
        self.cap = cv2.VideoCapture(video_path)
        
        if not self.cap.isOpened():
            print(f"❌ Video açılamadı: {video_path}")
            return False
        
        self.video_info = get_video_info(video_path)
        print_video_info(self.video_info)
        return True
    
    def setup_output_writer(self, output_path):
        """Çıktı video yazıcısını ayarlar"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = self.video_info['fps']
        
        if self.config['processing']['resize_frame']:
            width = self.config['processing']['target_width']
            height = int(width * self.video_info['height'] / self.video_info['width'])
        else:
            width = self.video_info['width']
            height = self.video_info['height']
        
        self.out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"✓ Çıktı yazıcısı hazır: {output_path}")
    
    def process_frame(self, frame):
        """
        Tek bir frame'i işler
        Bu metot override edilebilir (alt sınıflarda)
        """
        processed = frame.copy()
        
        # Resize işlemi
        if self.config['processing']['resize_frame']:
            processed = resize_frame(
                processed, 
                self.config['processing']['target_width']
            )
        
        return processed
    
    def process_video(self, input_path, output_path=None, show_preview=True):
        """
        Video dosyasını işler
        
        Args:
            input_path: Giriş video yolu
            output_path: Çıktı video yolu (None ise otomatik oluşturur)
            show_preview: İşleme sırasında önizleme göster
        """
        # Video yükle
        if not self.load_video(input_path):
            return False
        
        # Çıktı yolu oluştur
        if output_path is None:
            output_filename = create_output_filename(input_path)
            output_path = str(Path(self.config['paths']['output_dir']) / output_filename)
        
        # Çıktı yazıcısını ayarla
        if self.config['processing']['save_output']:
            self.setup_output_writer(output_path)
        
        print("\n🎬 Video işleme başladı...")
        print("Çıkmak için 'Q' tuşuna basın\n")
        
        self.processing_stats['start_time'] = time.time()
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            # Frame'i işle
            processed_frame = self.process_frame(frame)
            
            # FPS göster
            if self.config['processing']['show_fps']:
                current_time = time.time()
                elapsed = current_time - self.processing_stats['start_time']
                current_fps = frame_count / elapsed if elapsed > 0 else 0
                processed_frame = draw_fps(processed_frame, current_fps)
            
            # İlerleme bilgisi
            frame_count += 1
            progress = (frame_count / self.video_info['frame_count']) * 100
            
            if frame_count % 30 == 0:  # Her 30 frame'de bir yazdır
                print(f"İşleniyor: {progress:.1f}% ({frame_count}/{self.video_info['frame_count']})", end='\r')
            
            # Çıktıya kaydet
            if self.config['processing']['save_output'] and self.out is not None:
                self.out.write(processed_frame)
            
            # Önizleme göster
            if show_preview:
                cv2.imshow('Video Processing', processed_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n\n⚠️  Kullanıcı tarafından durduruldu")
                    break
        
        # İstatistikleri hesapla
        self.processing_stats['end_time'] = time.time()
        self.processing_stats['frames_processed'] = frame_count
        total_time = self.processing_stats['end_time'] - self.processing_stats['start_time']
        self.processing_stats['avg_fps'] = frame_count / total_time if total_time > 0 else 0
        
        # Temizlik
        self.cleanup()
        
        # Sonuçları yazdır
        self.print_processing_results(output_path)
        
        return True
    
    def cleanup(self):
        """Kaynakları temizler"""
        if self.cap is not None:
            self.cap.release()
        if self.out is not None:
            self.out.release()
        cv2.destroyAllWindows()
    
    def print_processing_results(self, output_path):
        """İşleme sonuçlarını yazdırır"""
        print("\n\n" + "="*60)
        print("✅ VIDEO İŞLEME TAMAMLANDI!")
        print("="*60)
        print(f"İşlenen Frame: {self.processing_stats['frames_processed']:,}")
        print(f"Toplam Süre: {(self.processing_stats['end_time'] - self.processing_stats['start_time']):.2f} saniye")
        print(f"Ortalama FPS: {self.processing_stats['avg_fps']:.2f}")
        
        if self.config['processing']['save_output']:
            print(f"Çıktı Dosyası: {output_path}")
            if Path(output_path).exists():
                file_size = Path(output_path).stat().st_size / (1024*1024)  # MB
                print(f"Dosya Boyutu: {file_size:.2f} MB")
        
        print("="*60 + "\n")
        
        # RAPOR OLUŞTUR
        self.generate_report(output_path)
    
    def generate_report(self, output_path):
        """Analiz raporunu oluşturur ve kaydeder"""
        try:
            module_name = self.__class__.__name__.replace('Detector', '').lower()
            if module_name == 'videoprocessor':
                module_name = 'basic'
            
            module_stats = self.get_module_stats()
            
            if not module_stats or all(v == 0 for v in module_stats.values() if isinstance(v, (int, float))):
                if hasattr(self, 'face_stats'):
                    module_stats = self.face_stats.copy()
                elif hasattr(self, 'motion_stats'):
                    module_stats = self.motion_stats.copy()
                elif hasattr(self, 'flow_stats'):
                    module_stats = self.flow_stats.copy()
            
            self.report_generator.create_report(
                self.video_info,
                self.processing_stats,
                module_stats,
                module_name
            )
            
            self.report_generator.print_summary()
            
            report_filename = Path(output_path).stem + '_report.json'
            self.report_generator.save_json(report_filename)
            
            # YENİ: Grafikleri oluştur
            self.report_generator.generate_charts(module_name)
            
            # YENİ: HTML rapor oluştur
            self.report_generator.generate_html_report()
            
        except Exception as e:
            print(f"⚠️  Rapor oluşturulurken hata: {e}")
            import traceback
            traceback.print_exc()
    
    def get_module_stats(self):
        """
        Modüle özel istatistikleri döndürür
        Alt sınıflarda override edilebilir
        """
        return {}


if __name__ == '__main__':
    # Test kodu
    processor = VideoProcessor()
    processor.process_video('data/input/test_video.mp4')