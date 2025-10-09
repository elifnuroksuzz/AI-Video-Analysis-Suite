import cv2
import sys
from pathlib import Path

# Proje kök dizinini Python path'e ekle
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.face_detector import FaceDetector
from src.motion_detector import MotionDetector

class WebcamAnalyzer:
    """
    Webcam üzerinden gerçek zamanlı video analizi
    Yüz tanıma veya hareket algılama yapabilir
    """
    
    def __init__(self, module='face'):
        """
        WebcamAnalyzer'ı başlat
        
        Args:
            module (str): 'face' veya 'motion'
        """
        print("="*60)
        print("🎥 WEBCAM ANALİZİ")
        print("="*60)
        
        if module == 'face':
            print("📦 Yüz tanıma modülü yükleniyor...")
            self.processor = FaceDetector()
        elif module == 'motion':
            print("📦 Hareket algılama modülü yükleniyor...")
            self.processor = MotionDetector()
        else:
            raise ValueError(f"Geçersiz modül: {module}")
        
        # Webcam'i aç
        self.cap = cv2.VideoCapture(0)
        
        if not self.cap.isOpened():
            raise Exception("❌ Webcam açılamadı! Lütfen kamera bağlantısını kontrol edin.")
        
        # Webcam ayarları
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        self.module = module
        self.frame_count = 0
        
        print("✓ Webcam başarıyla açıldı")
        print("="*60 + "\n")
    
    def run(self):
        """Gerçek zamanlı analiz başlat"""
        print("🎬 Analiz başladı!")
        print("📌 Kontroller:")
        print("   - Q tuşu: Çıkış")
        print("   - S tuşu: Ekran görüntüsü kaydet")
        print("   - SPACE tuşu: Duraklat/Devam\n")
        
        paused = False
        
        while True:
            if not paused:
                ret, frame = self.cap.read()
                
                if not ret:
                    print("❌ Frame okunamadı!")
                    break
                
                self.frame_count += 1
                
                # Frame'i işle
                processed = self.processor.process_frame(frame)
                
                # Frame sayacını ekle
                cv2.putText(processed, f'Frame: {self.frame_count}', (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                # Talimatları ekle
                cv2.putText(processed, 'Q:Quit | S:Screenshot | SPACE:Pause', 
                           (10, processed.shape[0] - 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Göster
                cv2.imshow('Webcam Analysis - ' + self.module.upper(), processed)
            
            # Tuş kontrolü
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n✓ Kullanıcı tarafından durduruldu")
                break
            elif key == ord('s'):
                # Ekran görüntüsü kaydet
                screenshot_name = f'screenshot_{self.module}_{self.frame_count}.jpg'
                cv2.imwrite(screenshot_name, processed)
                print(f"📸 Ekran görüntüsü kaydedildi: {screenshot_name}")
            elif key == ord(' '):
                # Duraklat/Devam
                paused = not paused
                status = "DURAKLATILDI" if paused else "DEVAM EDİYOR"
                print(f"⏸️  {status}")
        
        # Temizlik
        self.cleanup()
    
    def cleanup(self):
        """Kaynakları temizle"""
        self.cap.release()
        cv2.destroyAllWindows()
        
        print("\n" + "="*60)
        print("📊 İSTATİSTİKLER")
        print("="*60)
        print(f"Toplam İşlenen Frame: {self.frame_count}")
        print("="*60)
        print("\n✅ Webcam analizi tamamlandı!")


def main():
    """Ana fonksiyon"""
    import argparse
    
    parser = argparse.ArgumentParser(description='🎥 Webcam Video Analizi')
    parser.add_argument('-m', '--module', 
                       default='face',
                       choices=['face', 'motion'],
                       help='Analiz modülü (default: face)')
    
    args = parser.parse_args()
    
    try:
        analyzer = WebcamAnalyzer(module=args.module)
        analyzer.run()
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()