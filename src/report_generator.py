import json
import datetime
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUI olmadan grafik oluştur

class ReportGenerator:
    """
    Video analiz sonuçlarından detaylı JSON ve HTML raporları oluşturur
    """

    def __init__(self, output_dir='reports'):
        """
        ReportGenerator sınıfını başlatır
        
        Args:
            output_dir (str): Rapor dosyalarının kaydedileceği dizin
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.report_data = {}
        print("✓ ReportGenerator hazır")

    def create_report(self, video_info, processing_stats, module_stats, module_name):
        """
        Tüm analiz verilerini bir araya getirerek raporu oluşturur
        
        Args:
            video_info (dict): Video ile ilgili temel bilgiler
            processing_stats (dict): Video işleme süreciyle ilgili istatistikler
            module_stats (dict): Kullanılan analiz modülüne özel istatistikler
            module_name (str): Analizde kullanılan modülün adı
        """
        timestamp = datetime.datetime.now().isoformat()

        # Raporun ana yapısını oluştur
        self.report_data = {
            'report_info': {
                'generated_at': timestamp,
                'module': module_name,
                'version': '2.0.0',
                'generator': 'Advanced Video Analysis System'
            },
            'video_info': video_info,
            'processing': {
                'frames_processed': processing_stats.get('frames_processed', 0),
                'processing_time': round(processing_stats.get('end_time', 0) - processing_stats.get('start_time', 0), 2),
                'average_fps': round(processing_stats.get('avg_fps', 0), 2),
                'start_time': datetime.datetime.fromtimestamp(processing_stats.get('start_time', 0)).isoformat(),
                'end_time': datetime.datetime.fromtimestamp(processing_stats.get('end_time', 0)).isoformat()
            },
            'analysis_results': self._format_module_stats(module_stats, module_name)
        }
        return self.report_data

    def _convert_to_json_serializable(self, obj):
        """
        NumPy ve diğer JSON uyumlu olmayan tipleri dönüştürür
        """
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.bool_)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_to_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_to_json_serializable(item) for item in obj)
        else:
            return obj

    def _format_module_stats(self, stats, module_name):
        """
        Modüle özel istatistikleri JSON uyumlu hale getirir ve özet oluşturur
        """
        # Tüm veriyi JSON uyumlu hale getir
        formatted = self._convert_to_json_serializable(stats)

        # Modüle göre özet istatistikler oluştur
        summary = {}
        
        if module_name == 'face':
            frames_with_faces = stats.get('frames_with_faces', 0)
            total_faces = stats.get('total_faces_detected', 0)
            summary = {
                'total_faces_detected': int(total_faces),
                'frames_with_faces': int(frames_with_faces),
                'max_faces_in_single_frame': int(stats.get('max_faces_in_frame', 0)),
                'avg_faces_per_frame': round(float(total_faces) / float(frames_with_faces), 2) if frames_with_faces > 0 else 0,
                'detection_success_rate': round((float(frames_with_faces) / float(stats.get('frames_with_faces', 1))) * 100, 2) if frames_with_faces > 0 else 0
            }
        
        elif module_name == 'motion':
            motion_intensity = stats.get('motion_intensity', [])
            motion_areas = stats.get('motion_areas', [])
            frames_with_motion = stats.get('frames_with_motion', 0)
            
            summary = {
                'frames_with_motion': int(frames_with_motion),
                'total_motion_objects': int(stats.get('total_contours', 0))
            }
            
            if motion_intensity and len(motion_intensity) > 0:
                summary['avg_motion_intensity_percent'] = round(float(np.mean(motion_intensity)), 2)
                summary['max_motion_intensity_percent'] = round(float(np.max(motion_intensity)), 2)
                summary['min_motion_intensity_percent'] = round(float(np.min(motion_intensity)), 2)
            
            if motion_areas and len(motion_areas) > 0:
                summary['avg_motion_area_pixels'] = round(float(np.mean(motion_areas)), 2)
                summary['max_motion_area_pixels'] = round(float(np.max(motion_areas)), 2)
                summary['total_motion_area_pixels'] = round(float(np.sum(motion_areas)), 2)

        elif module_name == 'opticalflow':
            frames_analyzed = stats.get('frames_analyzed', 0)
            total_vectors = stats.get('total_vectors', 0)
            avg_magnitude = stats.get('avg_magnitude', [])
            
            summary = {
                'frames_analyzed': int(frames_analyzed),
                'total_tracking_vectors': int(total_vectors)
            }
            
            if avg_magnitude and len(avg_magnitude) > 0:
                summary['avg_motion_speed_pixels_per_frame'] = round(float(np.mean(avg_magnitude)), 2)
                summary['max_motion_speed_pixels_per_frame'] = round(float(np.max(avg_magnitude)), 2)
                summary['min_motion_speed_pixels_per_frame'] = round(float(np.min(avg_magnitude)), 2)
            
            if frames_analyzed > 0 and total_vectors > 0:
                summary['avg_vectors_per_frame'] = round(float(total_vectors) / float(frames_analyzed), 2)

        formatted['summary'] = summary
        return formatted

    def save_json(self, filename=None):
        """
        Oluşturulan raporu JSON dosyası olarak kaydeder
        """
        if not self.report_data:
            print("❌ Rapor verisi boş, dosya kaydedilemedi!")
            return None

        if filename is None:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            base_filename = self.report_data.get('video_info', {}).get('filename', 'report')
            base_filename = Path(base_filename).stem
            filename = f'{base_filename}_report_{timestamp}.json'

        output_path = self.output_dir / filename

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(self.report_data, f, indent=4, ensure_ascii=False)
            print(f"✓ JSON raporu kaydedildi: {output_path}")
            return output_path
        except Exception as e:
            print(f"❌ JSON kaydetme hatası: {e}")
            return None

    def generate_charts(self, module_name):
        """
        Analiz sonuçlarına göre grafikler oluşturur
        """
        if not self.report_data:
            print("❌ Rapor verisi yok, grafik oluşturulamadı!")
            return None

        results = self.report_data.get('analysis_results', {})
        video_name = Path(self.report_data.get('video_info', {}).get('filename', 'video')).stem
        
        try:
            if module_name == 'motion':
                return self._create_motion_charts(results, video_name)
            elif module_name == 'face':
                return self._create_face_charts(results, video_name)
            elif module_name == 'opticalflow':
                return self._create_optical_flow_charts(results, video_name)
        except Exception as e:
            print(f"⚠️  Grafik oluşturma hatası: {e}")
            return None

    def _create_motion_charts(self, results, video_name):
        """Hareket analizi için grafikler oluşturur"""
        motion_intensity = results.get('motion_intensity', [])
        motion_areas = results.get('motion_areas', [])
        
        if not motion_intensity and not motion_areas:
            return None

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        fig.suptitle(f'Hareket Analizi - {video_name}', fontsize=16, fontweight='bold')

        # Hareket yoğunluğu grafiği
        if motion_intensity:
            axes[0].plot(motion_intensity, color='red', linewidth=1)
            axes[0].fill_between(range(len(motion_intensity)), motion_intensity, alpha=0.3, color='red')
            axes[0].set_title('Hareket Yoğunluğu (Zaman İçinde)')
            axes[0].set_xlabel('Frame Numarası')
            axes[0].set_ylabel('Yoğunluk (%)')
            axes[0].grid(True, alpha=0.3)

        # Hareket alanı grafiği
        if motion_areas:
            axes[1].plot(motion_areas, color='blue', linewidth=1)
            axes[1].fill_between(range(len(motion_areas)), motion_areas, alpha=0.3, color='blue')
            axes[1].set_title('Hareket Alanı (Zaman İçinde)')
            axes[1].set_xlabel('Frame Numarası')
            axes[1].set_ylabel('Alan (piksel²)')
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        
        chart_path = self.output_dir / f'{video_name}_motion_charts.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Hareket grafiği oluşturuldu: {chart_path}")
        return chart_path

    def _create_face_charts(self, results, video_name):
        """Yüz tanıma için grafikler oluşturur"""
        summary = results.get('summary', {})
        
        if not summary:
            return None

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        fig.suptitle(f'Yüz Tanıma İstatistikleri - {video_name}', fontsize=16, fontweight='bold')

        # Bar chart
        categories = ['Toplam Yüz', 'Yüz İçeren\nFrame', 'Max Yüz\n(Tek Frame)']
        values = [
            summary.get('total_faces_detected', 0),
            summary.get('frames_with_faces', 0),
            summary.get('max_faces_in_single_frame', 0)
        ]
        
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
        
        # Değerleri barların üzerine yaz
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(value)}',
                   ha='center', va='bottom', fontweight='bold', fontsize=12)
        
        ax.set_ylabel('Sayı', fontsize=12)
        ax.set_title('Yüz Tanıma Metrikleri', fontsize=14)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        
        chart_path = self.output_dir / f'{video_name}_face_charts.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Yüz tanıma grafiği oluşturuldu: {chart_path}")
        return chart_path

    def _create_optical_flow_charts(self, results, video_name):
        """Optik akış için grafikler oluşturur"""
        avg_magnitude = results.get('avg_magnitude', [])
        
        if not avg_magnitude:
            return None

        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        fig.suptitle(f'Optik Akış Analizi - {video_name}', fontsize=16, fontweight='bold')

        ax.plot(avg_magnitude, color='purple', linewidth=1.5, label='Hareket Hızı')
        ax.fill_between(range(len(avg_magnitude)), avg_magnitude, alpha=0.3, color='purple')
        ax.set_xlabel('Frame Numarası', fontsize=12)
        ax.set_ylabel('Ortalama Hız (piksel/frame)', fontsize=12)
        ax.set_title('Hareket Hızı (Zaman İçinde)', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        
        chart_path = self.output_dir / f'{video_name}_optical_flow_charts.png'
        plt.savefig(chart_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Optik akış grafiği oluşturuldu: {chart_path}")
        return chart_path

    def generate_html_report(self):
        """
        Detaylı HTML raporu oluşturur
        """
        if not self.report_data:
            print("❌ Rapor verisi yok, HTML oluşturulamadı!")
            return None

        video_info = self.report_data.get('video_info', {})
        processing = self.report_data.get('processing', {})
        results = self.report_data.get('analysis_results', {})
        summary = results.get('summary', {})
        module_name = self.report_data.get('report_info', {}).get('module', 'unknown')

        html_content = f"""
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Video Analiz Raporu - {video_info.get('filename', 'N/A')}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            min-height: 100vh;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 15px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .header p {{
            font-size: 1.1em;
            opacity: 0.9;
        }}
        .content {{
            padding: 40px;
        }}
        .section {{
            margin-bottom: 30px;
            background: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border-left: 5px solid #667eea;
        }}
        .section h2 {{
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.8em;
            display: flex;
            align-items: center;
        }}
        .section h2::before {{
            content: '📊';
            margin-right: 10px;
            font-size: 1.2em;
        }}
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .info-card {{
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            transition: transform 0.3s;
        }}
        .info-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 5px 20px rgba(0,0,0,0.2);
        }}
        .info-card h3 {{
            color: #667eea;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 10px;
        }}
        .info-card p {{
            font-size: 1.8em;
            font-weight: bold;
            color: #333;
        }}
        .stats-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
            background: white;
            border-radius: 8px;
            overflow: hidden;
        }}
        .stats-table th {{
            background: #667eea;
            color: white;
            padding: 15px;
            text-align: left;
            font-weight: 600;
        }}
        .stats-table td {{
            padding: 15px;
            border-bottom: 1px solid #e0e0e0;
        }}
        .stats-table tr:last-child td {{
            border-bottom: none;
        }}
        .stats-table tr:hover {{
            background: #f5f5f5;
        }}
        .footer {{
            background: #333;
            color: white;
            text-align: center;
            padding: 20px;
            font-size: 0.9em;
        }}
        .badge {{
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: bold;
            margin-left: 10px;
        }}
        .badge-success {{ background: #2ecc71; color: white; }}
        .badge-info {{ background: #3498db; color: white; }}
        .badge-warning {{ background: #f39c12; color: white; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎬 Video Analiz Raporu</h1>
            <p>Gelişmiş Video İşleme ve Analiz Sistemi</p>
            <span class="badge badge-info">{module_name.upper()}</span>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>Video Bilgileri</h2>
                <div class="info-grid">
                    <div class="info-card">
                        <h3>Dosya Adı</h3>
                        <p style="font-size: 1.2em;">{video_info.get('filename', 'N/A')}</p>
                    </div>
                    <div class="info-card">
                        <h3>Süre</h3>
                        <p>{video_info.get('duration', 0):.2f}s</p>
                    </div>
                    <div class="info-card">
                        <h3>Çözünürlük</h3>
                        <p>{video_info.get('width', 0)}x{video_info.get('height', 0)}</p>
                    </div>
                    <div class="info-card">
                        <h3>FPS</h3>
                        <p>{video_info.get('fps', 0)}</p>
                    </div>
                    <div class="info-card">
                        <h3>Toplam Frame</h3>
                        <p>{video_info.get('frame_count', 0):,}</p>
                    </div>
                </div>
            </div>

            <div class="section">
                <h2>İşleme Performansı</h2>
                <div class="info-grid">
                    <div class="info-card">
                        <h3>İşlenen Frame</h3>
                        <p>{processing.get('frames_processed', 0):,}</p>
                    </div>
                    <div class="info-card">
                        <h3>İşleme Süresi</h3>
                        <p>{processing.get('processing_time', 0):.2f}s</p>
                    </div>
                    <div class="info-card">
                        <h3>Ortalama FPS</h3>
                        <p>{processing.get('average_fps', 0):.2f}</p>
                    </div>
                </div>
            </div>

            <div class="section">
                <h2>Analiz Sonuçları</h2>
                <table class="stats-table">
                    <thead>
                        <tr>
                            <th>Metrik</th>
                            <th>Değer</th>
                        </tr>
                    </thead>
                    <tbody>
"""

        # Summary değerlerini tabloya ekle
        for key, value in summary.items():
            key_display = key.replace('_', ' ').title()
            html_content += f"""
                        <tr>
                            <td><strong>{key_display}</strong></td>
                            <td>{value}</td>
                        </tr>
"""

        html_content += """
                    </tbody>
                </table>
            </div>
        </div>
        
        <div class="footer">
            <p>📄 Rapor Oluşturma Zamanı: """ + self.report_data.get('report_info', {}).get('generated_at', 'N/A') + """</p>
            <p>🚀 Advanced Video Analysis System v2.0</p>
        </div>
    </div>
</body>
</html>
"""

        # HTML dosyasını kaydet
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        base_filename = Path(video_info.get('filename', 'report')).stem
        html_filename = f'{base_filename}_report_{timestamp}.html'
        html_path = self.output_dir / html_filename

        try:
            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"✓ HTML raporu oluşturuldu: {html_path}")
            return html_path
        except Exception as e:
            print(f"❌ HTML kaydetme hatası: {e}")
            return None

    def print_summary(self):
        """Rapor özetini terminale yazdırır"""
        if not self.report_data:
            print("❌ Henüz rapor oluşturulmadı!")
            return

        print("\n" + "="*70)
        print("📄 ANALİZ RAPORU ÖZETİ")
        print("="*70)

        video = self.report_data.get('video_info', {})
        proc = self.report_data.get('processing', {})
        results = self.report_data.get('analysis_results', {}).get('summary', {})

        print(f"\n📹 Video: {video.get('filename', 'N/A')}")
        print(f"   Süre: {video.get('duration', 0):.2f}s | Çözünürlük: {video.get('width', 0)}x{video.get('height', 0)}")
        print(f"   İşleme Süresi: {proc.get('processing_time', 0):.2f}s | Ortalama FPS: {proc.get('average_fps', 0):.2f}")

        if results:
            print(f"\n📊 Analiz Sonuçları:")
            for key, value in results.items():
                key_display = key.replace('_', ' ').title()
                print(f"   {key_display}: {value}")
        else:
            print("\n📊 Analiz sonuçları bulunamadı.")
            
        print("="*70 + "\n")


if __name__ == '__main__':
    print("ReportGenerator test ediliyor...\n")
    
    generator = ReportGenerator(output_dir='test_reports')
    
    test_video_info = {
        'filename': 'test_video.mp4',
        'duration': 15.0,
        'width': 1280,
        'height': 720,
        'fps': 30,
        'frame_count': 450
    }
    
    test_proc_stats = {
        'frames_processed': 450,
        'start_time': 1672531200.0,
        'end_time': 1672531218.0,
        'avg_fps': 25.0
    }
    
    test_module_stats_face = {
        'frames_with_faces': 300,
        'total_faces_detected': 550,
        'max_faces_in_frame': 4
    }
    
    generator.create_report(test_video_info, test_proc_stats, test_module_stats_face, 'face')
    generator.print_summary()
    generator.save_json()
    generator.generate_html_report()
    
    print("\n✅ Test tamamlandı!")