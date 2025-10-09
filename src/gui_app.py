import tkinter as tk
from tkinter import filedialog, ttk, messagebox, scrolledtext
from pathlib import Path
import threading
import sys
import queue
import time

# Proje kök dizinini Python path'e ekle
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from main import VideoAnalysisSystem

class VideoAnalysisGUI:
    """
    Video Analiz Sistemi için Tkinter GUI
    Kullanıcı dostu arayüz ile video analizi
    """
    
    def __init__(self):
        self.window = tk.Tk()
        self.window.title("🎬 Video Analiz Sistemi v2.0")
        self.window.geometry("800x700")
        self.window.configure(bg='#f0f0f0')
        
        # Video analiz sistemi
        self.system = VideoAnalysisSystem()
        
        # Queue for thread-safe logging
        self.log_queue = queue.Queue()
        
        # Seçili dosyalar
        self.selected_video = None
        self.selected_videos = []  # Batch için
        
        self.setup_ui()
        self.update_log()
        
    def setup_ui(self):
        """UI bileşenlerini oluştur"""
        
        # ===== BAŞLIK =====
        header_frame = tk.Frame(self.window, bg='#667eea', height=100)
        header_frame.pack(fill='x', pady=0)
        
        title = tk.Label(header_frame, 
                        text="🎬 Video Analiz Sistemi", 
                        font=("Arial", 24, "bold"), 
                        fg="white", 
                        bg='#667eea')
        title.pack(pady=20)
        
        subtitle = tk.Label(header_frame, 
                           text="Gelişmiş Video İşleme ve Analiz", 
                           font=("Arial", 11), 
                           fg="white", 
                           bg='#667eea')
        subtitle.pack()
        
        # ===== ANA İÇERİK =====
        content_frame = tk.Frame(self.window, bg='#f0f0f0')
        content_frame.pack(fill='both', expand=True, padx=20, pady=20)
        
        # Sol panel - Seçenekler
        left_panel = tk.Frame(content_frame, bg='white', relief='raised', bd=2)
        left_panel.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        # Video seçimi bölümü
        video_section = tk.LabelFrame(left_panel, text="📹 Video Seçimi", 
                                     font=("Arial", 12, "bold"),
                                     bg='white', padx=10, pady=10)
        video_section.pack(fill='x', padx=10, pady=10)
        
        self.video_label = tk.Label(video_section, 
                                    text="Video seçilmedi", 
                                    font=("Arial", 10),
                                    fg='gray',
                                    bg='white',
                                    wraplength=300)
        self.video_label.pack(pady=5)
        
        btn_frame = tk.Frame(video_section, bg='white')
        btn_frame.pack(pady=5)
        
        tk.Button(btn_frame, 
                 text="📁 Tek Video Seç", 
                 command=self.select_single_video,
                 bg="#667eea", 
                 fg="white",
                 font=("Arial", 10, "bold"),
                 padx=15,
                 pady=8,
                 cursor='hand2').pack(side='left', padx=5)
        
        tk.Button(btn_frame, 
                 text="📂 Çoklu Video Seç", 
                 command=self.select_multiple_videos,
                 bg="#3498db", 
                 fg="white",
                 font=("Arial", 10, "bold"),
                 padx=15,
                 pady=8,
                 cursor='hand2').pack(side='left', padx=5)
        
        # Modül seçimi
        module_section = tk.LabelFrame(left_panel, text="⚙️ Analiz Modülü", 
                                      font=("Arial", 12, "bold"),
                                      bg='white', padx=10, pady=10)
        module_section.pack(fill='x', padx=10, pady=10)
        
        self.module_var = tk.StringVar(value="face")
        
        modules = [
            ("👤 Yüz Tanıma (Haar Cascade)", "face"),
            ("🎯 Hareket Algılama (Frame Diff)", "motion"),
            ("🌊 Optik Akış - Lucas Kanade", "optical_flow_lk"),
            ("🌈 Optik Akış - Farneback", "optical_flow_fb")
        ]
        
        for text, value in modules:
            rb = tk.Radiobutton(module_section, 
                               text=text, 
                               variable=self.module_var,
                               value=value, 
                               font=("Arial", 10),
                               bg='white',
                               activebackground='white',
                               cursor='hand2')
            rb.pack(anchor='w', pady=3)
        
        # Seçenekler
        options_section = tk.LabelFrame(left_panel, text="🔧 Seçenekler", 
                                       font=("Arial", 12, "bold"),
                                       bg='white', padx=10, pady=10)
        options_section.pack(fill='x', padx=10, pady=10)
        
        self.preview_var = tk.BooleanVar(value=False)
        tk.Checkbutton(options_section, 
                      text="Önizleme Göster",
                      variable=self.preview_var,
                      font=("Arial", 10),
                      bg='white',
                      activebackground='white').pack(anchor='w')
        
        self.report_var = tk.BooleanVar(value=True)
        tk.Checkbutton(options_section, 
                      text="Rapor Oluştur",
                      variable=self.report_var,
                      font=("Arial", 10),
                      bg='white',
                      activebackground='white').pack(anchor='w')
        
        # İşlem butonları
        button_section = tk.Frame(left_panel, bg='white')
        button_section.pack(fill='x', padx=10, pady=20)
        
        self.start_btn = tk.Button(button_section, 
                                   text="🚀 ANALİZİ BAŞLAT", 
                                   command=self.start_analysis,
                                   bg="#2ecc71", 
                                   fg="white",
                                   font=("Arial", 14, "bold"),
                                   padx=20,
                                   pady=12,
                                   cursor='hand2')
        self.start_btn.pack(fill='x', pady=5)
        
        tk.Button(button_section, 
                 text="📊 Modül Listesi", 
                 command=self.show_module_list,
                 bg="#95a5a6", 
                 fg="white",
                 font=("Arial", 10),
                 padx=15,
                 pady=8,
                 cursor='hand2').pack(fill='x', pady=5)
        
        # Sağ panel - Log ve durum
        right_panel = tk.Frame(content_frame, bg='white', relief='raised', bd=2)
        right_panel.pack(side='right', fill='both', expand=True)
        
        log_label = tk.Label(right_panel, 
                            text="📋 İşlem Günlüğü", 
                            font=("Arial", 12, "bold"),
                            bg='white')
        log_label.pack(pady=10)
        
        # Log text area
        self.log_text = scrolledtext.ScrolledText(right_panel, 
                                                  height=20,
                                                  font=("Consolas", 9),
                                                  bg='#1e1e1e',
                                                  fg='#d4d4d4',
                                                  insertbackground='white')
        self.log_text.pack(fill='both', expand=True, padx=10, pady=(0, 10))
        
        # Progress bar
        self.progress = ttk.Progressbar(right_panel, mode='indeterminate')
        self.progress.pack(fill='x', padx=10, pady=5)
        
        # Durum etiketi
        self.status_label = tk.Label(right_panel, 
                                     text="✅ Hazır", 
                                     font=("Arial", 11, "bold"),
                                     fg="#2ecc71",
                                     bg='white')
        self.status_label.pack(pady=10)
        
        # Alt bilgi
        footer = tk.Label(self.window, 
                         text="Advanced Video Analysis System v2.0 | © 2025", 
                         font=("Arial", 8),
                         fg='gray',
                         bg='#f0f0f0')
        footer.pack(side='bottom', pady=5)
        
        # İlk log mesajı
        self.log("🎬 Video Analiz Sistemi başlatıldı")
        self.log("✓ Tüm modüller yüklendi")
        self.log("━" * 50)
    
    def log(self, message):
        """Log mesajı ekle (thread-safe)"""
        self.log_queue.put(message)
    
    def update_log(self):
        """Log queue'den mesajları güncelle"""
        while not self.log_queue.empty():
            message = self.log_queue.get()
            self.log_text.insert('end', f"{message}\n")
            self.log_text.see('end')
        
        self.window.after(100, self.update_log)
    
    def select_single_video(self):
        """Tek video seç"""
        filename = filedialog.askopenfilename(
            title="Video Seç",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*")
            ]
        )
        
        if filename:
            self.selected_video = filename
            self.selected_videos = [filename]
            video_name = Path(filename).name
            self.video_label.config(text=f"✓ {video_name}", fg='green')
            self.log(f"📁 Video seçildi: {video_name}")
    
    def select_multiple_videos(self):
        """Çoklu video seç"""
        filenames = filedialog.askopenfilenames(
            title="Videolar Seç",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv"),
                ("All files", "*.*")
            ]
        )
        
        if filenames:
            self.selected_videos = list(filenames)
            self.selected_video = filenames[0]
            count = len(filenames)
            self.video_label.config(text=f"✓ {count} video seçildi", fg='green')
            self.log(f"📂 {count} video seçildi")
            for i, f in enumerate(filenames, 1):
                self.log(f"  {i}. {Path(f).name}")
    
    def show_module_list(self):
        """Modül listesini göster"""
        self.system.list_modules()
        self.log("━" * 50)
        self.log("📋 KULLANILABILIR MODÜLLER:")
        self.log("━" * 50)
        self.log("1. face - Yüz tanıma (Haar Cascade)")
        self.log("2. motion - Hareket algılama")
        self.log("3. optical_flow_lk - Optik akış (LK)")
        self.log("4. optical_flow_fb - Optik akış (FB)")
        self.log("━" * 50)
    
    def start_analysis(self):
        """Analizi başlat"""
        if not self.selected_videos:
            messagebox.showwarning("Uyarı", "Lütfen en az bir video seçin!")
            return
        
        # Buton devre dışı
        self.start_btn.config(state='disabled', bg='#95a5a6')
        self.status_label.config(text="⏳ İşleniyor...", fg="#f39c12")
        self.progress.start()
        
        # Thread'de çalıştır
        thread = threading.Thread(target=self.process_videos, daemon=True)
        thread.start()
    
    def process_videos(self):
        """Videoları işle (thread)"""
        try:
            module = self.module_var.get()
            show_preview = self.preview_var.get()
            
            self.log(f"\n🚀 Analiz başlatıldı")
            self.log(f"📦 Modül: {module}")
            self.log(f"📹 Video sayısı: {len(self.selected_videos)}")
            self.log("━" * 50)
            
            for i, video_path in enumerate(self.selected_videos, 1):
                video_name = Path(video_path).name
                self.log(f"\n[{i}/{len(self.selected_videos)}] İşleniyor: {video_name}")
                
                success = self.system.process_video(
                    video_path,
                    module=module,
                    show_preview=show_preview
                )
                
                if success:
                    self.log(f"✅ Tamamlandı: {video_name}")
                else:
                    self.log(f"❌ Hata: {video_name}")
            
            self.log("━" * 50)
            self.log(f"🎉 Tüm videolar işlendi!")
            self.log(f"📁 Çıktılar: data/output/")
            self.log(f"📊 Raporlar: reports/")
            
            self.window.after(0, self.analysis_complete)
        
        except Exception as e:
            self.log(f"❌ Hata: {str(e)}")
            self.window.after(0, lambda: self.analysis_error(str(e)))
    
    def analysis_complete(self):
        """Analiz tamamlandı"""
        self.progress.stop()
        self.start_btn.config(state='normal', bg='#2ecc71')
        self.status_label.config(text="✅ Tamamlandı!", fg="#2ecc71")
        
        messagebox.showinfo(
            "Başarılı", 
            "Video analizi tamamlandı!\n\n"
            "📁 Çıktılar: data/output/\n"
            "📊 Raporlar: reports/"
        )
    
    def analysis_error(self, error):
        """Analiz hatası"""
        self.progress.stop()
        self.start_btn.config(state='normal', bg='#2ecc71')
        self.status_label.config(text="❌ Hata!", fg="#e74c3c")
        
        messagebox.showerror("Hata", f"İşlem sırasında hata:\n\n{error}")
    
    def run(self):
        """GUI'yi başlat"""
        self.window.mainloop()


def main():
    """Ana fonksiyon"""
    try:
        app = VideoAnalysisGUI()
        app.run()
    except Exception as e:
        print(f"❌ GUI Hatası: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()