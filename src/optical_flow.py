#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Optical Flow Detector
---------------------

Bu sınıf, VideoProcessor temel sınıfını miras alarak
Lucas‑Kanade (sparse) ve Farneback (dense) yöntemleriyle
optik akış hâsıl eder, görselleştirir ve istatistikleri raporlar.

Kullanım örneği:
    python optical_flow.py <video_dosyasi> [metod]

Metod:
    lucas_kanade (varsayılan)  –   sparse optical flow
    farneback                  –   dense optical flow
"""

import cv2
import numpy as np
from pathlib import Path
import sys

# ----------------------------------------------------------------------
# Proje kök dizinine (src/) erişim için yol ekleniyor
# ----------------------------------------------------------------------
sys.path.append(str(Path(__file__).parent.parent))

# ----------------------------------------------------------------------
# Proje içi yardımcı sınıflar / fonksiyonlar
# ----------------------------------------------------------------------
from src.video_processor import VideoProcessor
from src.utils import draw_text


# ----------------------------------------------------------------------
# OpticalFlowDetector Tanımı
# ----------------------------------------------------------------------
class OpticalFlowDetector(VideoProcessor):
    """
    Optik akış analizi sınıfı.
    Lucas‑Kanade ve Farneback metotlarıyla hareket vektörlerini
    tespit eder ve görselleştirir.
    """

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------
    def __init__(self, config_path='config/settings.json', method='lucas_kanade'):
        super().__init__(config_path)

        # Seçilen yöntem: 'lucas_kanade' veya 'farneback'
        self.method = method.lower()

        # Bir önceki gri‑tonlamalı çerçeve (flow hesaplamaları için)
        self.prev_gray = None

        # ------------------------------------------------------------------
        # Lucas‑Kanade parametreleri
        # ------------------------------------------------------------------
        self.feature_params = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        # ------------------------------------------------------------------
        # Farneback parametreleri
        # ------------------------------------------------------------------
        self.farneback_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        # Takip noktaları (Lucas‑Kanade için)
        self.p0 = None          # Önceki noktalar
        self.color = None       # Çizim renkleri (isteğe bağlı)
        self.mask = None        # Çizim maskesi (isteğe bağlı)

        # İstatistik toplama sözlüğü
        self.flow_stats = {
            'total_vectors': 0,
            'avg_magnitude': [],
            'avg_angle': [],
            'frames_analyzed': 0
        }

        print(f"✓ OpticalFlowDetector başlatıldı (Metod: {self.method})")

    # ------------------------------------------------------------------
    # Yardımcı Metodlar
    # ------------------------------------------------------------------
    def detect_features(self, gray):
        """Gri‑tonlamalı çerçevede takip edilecek özellik noktalarını bulur."""
        return cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)

    # ------------------------------------------------------------------
    # Lucas‑Kanade (Sparse) Optical Flow
    # ------------------------------------------------------------------
    def lucas_kanade_optical_flow(self, current_gray):
        """Sparse optical flow hesaplar ve vektör istatistiklerini günceller."""

        # İlk çerçeve ise sadece başlat ve çık
        if self.prev_gray is None:
            self.prev_gray = current_gray
            self.p0 = self.detect_features(current_gray)
            return None

        # Gerekiyorsa yeni özellik noktaları bul
        if self.p0 is None or len(self.p0) == 0:
            self.p0 = self.detect_features(current_gray)
            if self.p0 is None:
                return None

        # Akışı hesapla
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, current_gray, self.p0, None, **self.lk_params
        )

        # Takip başarısızsa yeniden başlat
        if p1 is None:
            self.prev_gray = current_gray
            self.p0 = self.detect_features(current_gray)
            return None

        # İyi noktaları seç
        good_new = p1[st == 1]
        good_old = self.p0[st == 1]

        # Vektör istatistikleri
        vectors = good_new - good_old
        magnitudes = np.sqrt(vectors[:, 0] ** 2 + vectors[:, 1] ** 2)
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])

        # İstatistikleri güncelle
        if magnitudes.size:
            self.flow_stats['avg_magnitude'].append(np.mean(magnitudes))
            self.flow_stats['avg_angle'].append(np.mean(angles))
            self.flow_stats['total_vectors'] += magnitudes.size

        # Bir sonraki çerçeve için durumu güncelle
        self.prev_gray = current_gray.copy()
        self.p0 = good_new.reshape(-1, 1, 2)

        return {
            'good_new': good_new,
            'good_old': good_old,
            'vectors': vectors,
            'magnitudes': magnitudes,
            'angles': angles
        }

    # ------------------------------------------------------------------
    # Farneback (Dense) Optical Flow
    # ------------------------------------------------------------------
    def farneback_optical_flow(self, current_gray):
        """Dense optical flow hesaplar ve istatistikleri toplar."""

        if self.prev_gray is None:
            self.prev_gray = current_gray
            return None

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, current_gray, None, **self.farneback_params
        )

        # Magnitude ve açı değerlerini elde et
        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # İstatistikleri güncelle
        self.flow_stats['avg_magnitude'].append(np.mean(magnitude))
        self.flow_stats['avg_angle'].append(np.mean(angle))

        # Sonraki iterasyon için kaydet
        self.prev_gray = current_gray.copy()

        return flow

    # ------------------------------------------------------------------
    # Görselleştirme Metodları
    # ------------------------------------------------------------------
    def draw_lucas_kanade_flow(self, frame, flow_data):
        """Lucas‑Kanade akış vektörlerini çizer."""
        if flow_data is None:
            return frame

        good_new = flow_data['good_new']
        good_old = flow_data['good_old']
        magnitudes = flow_data['magnitudes']

        for i, (new, old) in enumerate(zip(good_new, good_old)):
            a, b = map(int, new.ravel())
            c, d = map(int, old.ravel())
            mag = magnitudes[i]

            # Hız seviyesine göre renk seçimi
            if mag < 2:
                color = (0, 255, 0)        # Yeşil – yavaş
            elif mag < 5:
                color = (0, 255, 255)      # Sarı – orta
            else:
                color = (0, 0, 255)        # Kırmızı – hızlı

            cv2.line(frame, (c, d), (a, b), color, 2)
            cv2.circle(frame, (c, d), 3, (255, 0, 0), -1)   # Başlangıç
            cv2.circle(frame, (a, b), 5, color, -1)        # Bitiş

        return frame

    def draw_farneback_flow(self, frame, flow):
        """Farneback akış alanını HSV renk kodlamasıyla görselleştirir."""
        if flow is None:
            return frame

        h, w = frame.shape[:2]

        # HSV görüntüsü oluştur (değer = magnitude, ton = angle)
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 1] = 255

        magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = angle * 180 / np.pi / 2           # Hue
        hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        # Orijinal frame ile karıştır
        result = cv2.addWeighted(frame, 0.7, flow_bgr, 0.3, 0)

        # Daha seyrek ok çizgileri (her 16 pikselde bir)
        step = 16
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                if np.hypot(fx, fy) > 1:   # Eşik
                    cv2.arrowedLine(
                        result,
                        (x, y),
                        (int(x + fx), int(y + fy)),
                        (0, 255, 0),
                        1,
                        tipLength=0.3
                    )
        return result

    def draw_flow_statistics(self, frame):
        """Akış istatistiklerini çerçevenin üzerine yazar."""
        if not self.flow_stats['avg_magnitude']:
            return frame

        avg_mag = self.flow_stats['avg_magnitude'][-1]

        # Durum belirleme ve renk seçimi
        if avg_mag < 1:
            color = (0, 255, 0)      # Yeşil – Durağan
            status = "STATIC"
        elif avg_mag < 3:
            color = (0, 255, 255)    # Sarı – Yavaş
            status = "SLOW"
        elif avg_mag < 7:
            color = (0, 165, 255)    # Turuncu – Orta
            status = "MODERATE"
        else:
            color = (0, 0, 255)      # Kırmızı – Hızlı
            status = "FAST"

        # Bilgi kutusu
        cv2.rectangle(frame, (10, 90), (300, 150), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 90), (300, 150), color, 2)

        cv2.putText(frame,
                    f'Status: {status}',
                    (20, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2)

        cv2.putText(frame,
                    f'Avg Speed: {avg_mag:.2f} px/frame',
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1)

        return frame

    # ------------------------------------------------------------------
    # VideoProcessor’dan Gelen Çerçeve İşleme
    # ------------------------------------------------------------------
    def process_frame(self, frame):
        """
        Tek bir çerçeveyi işler:
        - Gri‑tonlamaya çevirir.
        - Seçilen metoda göre optical flow hesaplar.
        - Görselleştirir ve istatistik kutusunu ekler.
        """
        # Parent sınıfının (VideoProcessor) temel işlemlerini uygula
        processed = super().process_frame(frame)

        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        # --------------------------------------------------------------
        # Akış hesaplama & çizim
        # --------------------------------------------------------------
        if self.method == 'lucas_kanade':
            flow_data = self.lucas_kanade_optical_flow(gray)
            if flow_data:
                processed = self.draw_lucas_kanade_flow(processed, flow_data)
                info = f'Tracking Points: {len(flow_data["good_new"])}'
                processed = draw_text(processed, info, (10, 60), (0, 255, 255))

        elif self.method == 'farneback':
            flow = self.farneback_optical_flow(gray)
            if flow is not None:
                processed = self.draw_farneback_flow(processed, flow)

        # --------------------------------------------------------------
        # İstatistik kutusunu ekle
        # --------------------------------------------------------------
        if self.flow_stats['avg_magnitude']:
            processed = self.draw_flow_statistics(processed)

        self.flow_stats['frames_analyzed'] += 1
        return processed

    # ------------------------------------------------------------------
    # Sonuçların Konsola Yazdırılması
    # ------------------------------------------------------------------
    def print_processing_results(self, output_path):
        """Video işleme sonuçlarını ve optical‑flow istatistiklerini raporlar."""
        super().print_processing_results(output_path)

        print("\n📊 OPTİK AKIŞ İSTATİSTİKLERİ")
        print("=" * 60)
        print(f"Metod               : {self.method.upper()}")
        print(f"Analiz Edilen Frame : {self.flow_stats['frames_analyzed']}")

        if self.method == 'lucas_kanade':
            avg_pts = (self.flow_stats['total_vectors'] /
                       max(self.flow_stats['frames_analyzed'], 1))
            print(f"Ortalama Takip Noktası : {avg_pts:.1f}")

        if self.flow_stats['avg_magnitude']:
            overall_avg = np.mean(self.flow_stats['avg_magnitude'])
            max_avg = np.max(self.flow_stats['avg_magnitude'])
            print(f"Ortalama Hareket Hızı : {overall_avg:.2f} px/frame")
            print(f"Maksimum Hareket Hızı : {max_avg:.2f} px/frame")
        print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Modül‑istatistikleri (harici erişim için)
    # ------------------------------------------------------------------
    def get_module_stats(self):
        """Toplanan optical‑flow istatistiklerinin bir kopyasını döndürür."""
        return self.flow_stats.copy()


# ----------------------------------------------------------------------
# Komut satırından doğrudan çalıştırma
# ----------------------------------------------------------------------
if __name__ == '__main__':
    """
    Örnek:
        python optical_flow.py my_video.mp4 lucas_kanade
        python optical_flow.py my_video.mp4 farneback
    """
    if len(sys.argv) < 2:
        print("Kullanım: python optical_flow.py <video_dosyasi> [metod]")
        print("Metod: lucas_kanade (default) veya farneback")
        sys.exit(1)

    video_path = sys.argv[1]
    method = sys.argv[2].lower() if len(sys.argv) > 2 else 'lucas_kanade'

    detector = OpticalFlowDetector(method=method)
    detector.process_video(video_path)
