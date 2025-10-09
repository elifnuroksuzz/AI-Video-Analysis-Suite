"""
Video Analiz Projesi - Ana Program
Gelişmiş video işleme ve analiz sistemi
"""

import sys
import argparse
from pathlib import Path

# Modülleri import et
from src.video_processor import VideoProcessor
from src.face_detector import FaceDetector
from src.motion_detector import MotionDetector
from src.optical_flow import OpticalFlowDetector
from src.utils import create_directories, load_config, print_video_info, get_video_info

class VideoAnalysisSystem:
    """
    Ana video analiz sistemi
    Tüm modülleri yöneten merkezi sınıf
    """
    
    def __init__(self):
        self.config = load_config()
        create_directories()
        
        # Kullanılabilir işlemci modülleri
        self.processors = {
            'basic': VideoProcessor,
            'face': FaceDetector,
            'motion': MotionDetector,
            'optical_flow_lk': lambda: OpticalFlowDetector(method='lucas_kanade'),
            'optical_flow_fb': lambda: OpticalFlowDetector(method='farneback')
        }
        
        print("="*70)
        print("🎬 VİDEO ANALİZ SİSTEMİ")
        print("="*70)
        print("✓ Sistem başlatıldı")
        print(f"✓ Konfigürasyon yüklendi: {len(self.processors)} modül hazır")
        print("="*70 + "\n")
    
    def list_modules(self):
        """Kullanılabilir modülleri listeler"""
        print("\n📋 KULLANILABLE MODÜLLER:")
        print("-" * 70)
        
        modules = {
            'basic': 'Temel video işleme (resize, FPS gösterme)',
            'face': 'Yüz tanıma ve göz tespiti (Haar Cascade)',
            'motion': 'Hareket algılama ve takip (Frame difference)',
            'optical_flow_lk': 'Optik akış - Lucas-Kanade (Sparse)',
            'optical_flow_fb': 'Optik akış - Farneback (Dense)'
        }
        
        for i, (key, desc) in enumerate(modules.items(), 1):
            print(f"{i}. {key:20} - {desc}")
        
        print("-" * 70 + "\n")
    
    def get_processor(self, module_name):
        """Belirtilen modülü döndürür"""
        if module_name not in self.processors:
            print(f"❌ Hata: '{module_name}' modülü bulunamadı!")
            print("Kullanılabilir modüller için: python main.py --list")
            return None
        
        processor_class = self.processors[module_name]
        
        # Lambda fonksiyon mu kontrol et
        if callable(processor_class) and not isinstance(processor_class, type):
            return processor_class()
        else:
            return processor_class()
    
    def process_video(self, video_path, module='basic', output_path=None, 
                     show_preview=True, info_only=False):
        """
        Video işleme ana fonksiyonu
        
        Args:
            video_path: İşlenecek video dosyası
            module: Kullanılacak modül adı
            output_path: Çıktı dosya yolu
            show_preview: Önizleme göster
            info_only: Sadece video bilgilerini göster
        """
        # Video varlığını kontrol et
        video_file = Path(video_path)
        if not video_file.exists():
            print(f"❌ Hata: '{video_path}' dosyası bulunamadı!")
            return False
        
        # Sadece bilgi göster
        if info_only:
            info = get_video_info(video_path)
            if info:
                print_video_info(info)
            return True
        
        # İşlemciyi al
        print(f"📦 Modül yükleniyor: {module}")
        processor = self.get_processor(module)
        
        if processor is None:
            return False
        
        print(f"✓ {module} modülü yüklendi\n")
        
        # Video işleme başlat
        try:
            success = processor.process_video(
                str(video_path),
                output_path=output_path,
                show_preview=show_preview
            )
            
            if success:
                print("\n✅ İşlem başarıyla tamamlandı!")
            else:
                print("\n❌ İşlem sırasında hata oluştu!")
            
            return success
            
        except KeyboardInterrupt:
            print("\n\n⚠️  İşlem kullanıcı tarafından iptal edildi!")
            return False
        except Exception as e:
            print(f"\n❌ Beklenmeyen hata: {str(e)}")
            return False
    
    def batch_process(self, input_dir, module='basic', output_dir=None):
        """
        Klasördeki tüm videoları toplu işler
        
        Args:
            input_dir: Giriş klasörü
            module: Kullanılacak modül
            output_dir: Çıktı klasörü
        """
        input_path = Path(input_dir)
        
        if not input_path.exists():
            print(f"❌ Hata: '{input_dir}' klasörü bulunamadı!")
            return
        
        # Desteklenen video formatları
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
        video_files = []
        
        for ext in video_extensions:
            video_files.extend(list(input_path.glob(f'*{ext}')))
        
        if not video_files:
            print(f"❌ '{input_dir}' klasöründe video dosyası bulunamadı!")
            return
        
        print(f"\n📁 {len(video_files)} video dosyası bulundu")
        print("="*70 + "\n")
        
        # Her videoyu işle
        for i, video_file in enumerate(video_files, 1):
            print(f"\n{'='*70}")
            print(f"📹 Video {i}/{len(video_files)}: {video_file.name}")
            print(f"{'='*70}\n")
            
            output_path = None
            if output_dir:
                output_path = str(Path(output_dir) / f"processed_{video_file.name}")
            
            self.process_video(
                str(video_file),
                module=module,
                output_path=output_path,
                show_preview=False  # Toplu işlemde önizleme kapalı
            )
        
        print(f"\n✅ Toplu işlem tamamlandı! {len(video_files)} video işlendi.")


def create_argument_parser():
    """Komut satırı argüman parser'ını oluşturur"""
    parser = argparse.ArgumentParser(
        description='🎬 Gelişmiş Video Analiz Sistemi',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnek Kullanımlar:
  
  Temel İşleme:
    python main.py video.mp4
    python main.py video.mp4 -m basic
  
  Yüz Tanıma:
    python main.py video.mp4 -m face
  
  Hareket Algılama:
    python main.py video.mp4 -m motion
  
  Optik Akış (Lucas-Kanade):
    python main.py video.mp4 -m optical_flow_lk
  
  Optik Akış (Farneback):
    python main.py video.mp4 -m optical_flow_fb
  
  Çıktı Belirtme:
    python main.py video.mp4 -m face -o output.mp4
  
  Önizleme Olmadan:
    python main.py video.mp4 -m motion --no-preview
  
  Sadece Video Bilgisi:
    python main.py video.mp4 --info
  
  Toplu İşleme:
    python main.py -b data/input -m face
  
  Modül Listesi:
    python main.py --list
        """
    )
    
    # Ana argümanlar
    parser.add_argument('video', nargs='?', help='İşlenecek video dosyası')
    
    parser.add_argument('-m', '--module', 
                       default='basic',
                       choices=['basic', 'face', 'motion', 'optical_flow_lk', 'optical_flow_fb'],
                       help='Kullanılacak analiz modülü (default: basic)')
    
    parser.add_argument('-o', '--output',
                       help='Çıktı video dosyası (belirtilmezse otomatik oluşturulur)')
    
    parser.add_argument('--no-preview',
                       action='store_true',
                       help='İşleme sırasında önizleme gösterme')
    
    parser.add_argument('--info',
                       action='store_true',
                       help='Sadece video bilgilerini göster')
    
    parser.add_argument('-b', '--batch',
                       help='Klasördeki tüm videoları toplu işle')
    
    parser.add_argument('--list',
                       action='store_true',
                       help='Kullanılabilir modülleri listele')
    
    return parser


def main():
    """Ana program giriş noktası"""
    parser = create_argument_parser()
    args = parser.parse_args()
    
    # Sistem başlat
    system = VideoAnalysisSystem()
    
    # Modül listesi
    if args.list:
        system.list_modules()
        return
    
    # Toplu işleme
    if args.batch:
        system.batch_process(
            args.batch,
            module=args.module,
            output_dir='data/output'
        )
        return
    
    # Video argümanı kontrolü
    if not args.video:
        parser.print_help()
        print("\n❌ Hata: Video dosyası belirtilmedi!")
        print("Örnek: python main.py video.mp4")
        return
    
    # Tek video işleme
    system.process_video(
        args.video,
        module=args.module,
        output_path=args.output,
        show_preview=not args.no_preview,
        info_only=args.info
    )


if __name__ == '__main__':
    main()