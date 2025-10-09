
import cv2
import numpy as np
from pathlib import Path
import sys

# Proje kök dizinini Python path'e ekle
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import get_video_info, print_video_info

class VideoComparator:
    """
    İki videoyu yan yana karşılaştırır
    Orijinal ve işlenmiş videoları karşılaştırmak için idealdir
    """
    
    def __init__(self):
        print("="*70)
        print("🔄 VİDEO KARŞILAŞTIRMA ARACI")
        print("="*70 + "\n")
    
    def compare_videos(self, video1_path, video2_path, output_path=None, 
                      show_preview=True, add_labels=True):
        """
        İki videoyu yan yana birleştirir ve karşılaştırır
        
        Args:
            video1_path (str): İlk video (genelde orijinal)
            video2_path (str): İkinci video (genelde işlenmiş)
            output_path (str): Çıktı dosya yolu
            show_preview (bool): Önizleme göster
            add_labels (bool): Video başlıkları ekle
        """
        # Videoları aç
        cap1 = cv2.VideoCapture(video1_path)
        cap2 = cv2.VideoCapture(video2_path)
        
        if not cap1.isOpened():
            print(f"❌ Video açılamadı: {video1_path}")
            return False
        
        if not cap2.isOpened():
            print(f"❌ Video açılamadı: {video2_path}")
            cap1.release()
            return False
        
        # Video bilgilerini al
        print("📹 Video 1 Bilgileri:")
        info1 = get_video_info(video1_path)
        print_video_info(info1)
        
        print("📹 Video 2 Bilgileri:")
        info2 = get_video_info(video2_path)
        print_video_info(info2)
        
        # Video özelliklerini al
        fps = int(cap1.get(cv2.CAP_PROP_FPS))
        width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        total_frames = min(
            int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(cap2.get(cv2.CAP_PROP_FRAME_COUNT))
        )
        
        # Çıktı video yolu oluştur
        if output_path is None:
            video1_name = Path(video1_path).stem
            output_path = f'data/output/{video1_name}_comparison.mp4'
        
        # Video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width*2, height))
        
        print(f"\n🎬 Karşılaştırma başladı...")
        print(f"📊 Toplam Frame: {total_frames}")
        print(f"📁 Çıktı: {output_path}\n")
        
        frame_count = 0
        
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                break
            
            frame_count += 1
            
            # Frame boyutlarını eşitle (gerekirse)
            if frame1.shape != frame2.shape:
                frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
            
            # Yan yana birleştir
            combined = np.hstack((frame1, frame2))
            
            # Ayırıcı çizgi (ortada yeşil)
            cv2.line(combined, (width, 0), (width, height), (0, 255, 0), 4)
            
            if add_labels:
                # Sol taraf başlık
                cv2.rectangle(combined, (0, 0), (300, 80), (0, 0, 0), -1)
                cv2.putText(combined, 'ORIGINAL', (20, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                
                # Sağ taraf başlık
                cv2.rectangle(combined, (width, 0), (width+300, 80), (0, 0, 0), -1)
                cv2.putText(combined, 'PROCESSED', (width+20, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                
                # Frame sayacı (alt ortada)
                counter_text = f'Frame: {frame_count}/{total_frames}'
                text_size = cv2.getTextSize(counter_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                text_x = (width*2 - text_size[0]) // 2
                text_y = height - 20
                
                # Arka plan
                cv2.rectangle(combined, 
                             (text_x - 10, text_y - 30), 
                             (text_x + text_size[0] + 10, text_y + 10),
                             (0, 0, 0), -1)
                
                cv2.putText(combined, counter_text, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Çıktıya yaz
            out.write(combined)
            
            # Önizleme göster
            if show_preview:
                # Önizleme için küçült
                preview = cv2.resize(combined, (width, height//2))
                cv2.imshow('Video Comparison', preview)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("\n⚠️  Kullanıcı tarafından durduruldu")
                    break
            
            # İlerleme göster
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"İşleniyor: {progress:.1f}% ({frame_count}/{total_frames})", end='\r')
        
        # Temizlik
        cap1.release()
        cap2.release()
        out.release()
        cv2.destroyAllWindows()
        
        # Sonuç
        print("\n\n" + "="*70)
        print("✅ KARŞILAŞTIRMA TAMAMLANDI!")
        print("="*70)
        print(f"İşlenen Frame: {frame_count}")
        print(f"Çıktı Dosyası: {output_path}")
        
        if Path(output_path).exists():
            file_size = Path(output_path).stat().st_size / (1024*1024)
            print(f"Dosya Boyutu: {file_size:.2f} MB")
        
        print("="*70 + "\n")
        
        return True
    
    def create_difference_video(self, video1_path, video2_path, output_path=None):
        """
        İki video arasındaki farkları gösterir
        Değişen pikselleri vurgular
        """
        cap1 = cv2.VideoCapture(video1_path)
        cap2 = cv2.VideoCapture(video2_path)
        
        if not cap1.isOpened() or not cap2.isOpened():
            print("❌ Videolar açılamadı!")
            return False
        
        fps = int(cap1.get(cv2.CAP_PROP_FPS))
        width = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        if output_path is None:
            output_path = 'data/output/difference.mp4'
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width*3, height))
        
        print("🔍 Fark analizi başladı...\n")
        
        frame_count = 0
        
        while True:
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                break
            
            frame_count += 1
            
            # Boyut eşitle
            if frame1.shape != frame2.shape:
                frame2 = cv2.resize(frame2, (frame1.shape[1], frame1.shape[0]))
            
            # Farkı hesapla
            diff = cv2.absdiff(frame1, frame2)
            
            # Farkı vurgula (kırmızı)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray_diff, 30, 255, cv2.THRESH_BINARY)
            
            # Fark maskesini renklendir
            diff_colored = np.zeros_like(frame1)
            diff_colored[:, :, 2] = thresh  # Kırmızı kanal
            
            # Üç videoyu yan yana koy: Orijinal | İşlenmiş | Fark
            combined = np.hstack((frame1, frame2, diff_colored))
            
            # Başlıklar
            cv2.putText(combined, 'ORIGINAL', (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, 'PROCESSED', (width+20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(combined, 'DIFFERENCE', (width*2+20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            out.write(combined)
            
            if frame_count % 30 == 0:
                print(f"İşleniyor: Frame {frame_count}", end='\r')
        
        cap1.release()
        cap2.release()
        out.release()
        
        print(f"\n✅ Fark analizi tamamlandı: {output_path}\n")
        return True


def main():
    """Ana fonksiyon"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='🔄 Video Karşılaştırma Aracı',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  
  Temel karşılaştırma:
    python src/video_comparator.py video1.mp4 video2.mp4
  
  Çıktı belirtme:
    python src/video_comparator.py video1.mp4 video2.mp4 -o comparison.mp4
  
  Önizleme olmadan:
    python src/video_comparator.py video1.mp4 video2.mp4 --no-preview
  
  Fark analizi:
    python src/video_comparator.py video1.mp4 video2.mp4 --difference
        """
    )
    
    parser.add_argument('video1', help='İlk video dosyası (orijinal)')
    parser.add_argument('video2', help='İkinci video dosyası (işlenmiş)')
    parser.add_argument('-o', '--output', help='Çıktı dosya yolu')
    parser.add_argument('--no-preview', action='store_true', 
                       help='Önizleme gösterme')
    parser.add_argument('--difference', action='store_true',
                       help='Fark analizi yap')
    
    args = parser.parse_args()
    
    try:
        comparator = VideoComparator()
        
        if args.difference:
            comparator.create_difference_video(
                args.video1,
                args.video2,
                output_path=args.output
            )
        else:
            comparator.compare_videos(
                args.video1,
                args.video2,
                output_path=args.output,
                show_preview=not args.no_preview
            )
    
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()