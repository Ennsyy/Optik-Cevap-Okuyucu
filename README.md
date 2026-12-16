# Optik Cevap Kâğıdı Okuyucu (OMR)

Klasik görüntü işleme teknikleri (OpenCV & NumPy) ve Streamlit arayüzü kullanılarak geliştirilmiş, derin öğrenme modeli gerektirmeyen otomatik optik form okuma ve sınav değerlendirme uygulaması.

[Demo Videosunu İzle](demo/demo.mp4)

## Özellikler
- **Köşe İşaretçisi Tespiti & Perspektif Düzeltme:** Formun 4 köşesindeki siyah referans karelerini bularak eğik çekilmiş fotoğrafları `800x1120` kuşbakışı görünüme düzleştirir.
- **Otomatik Izgara Hizalama:** `cv2.HoughCircles` ile baloncuk çemberlerini algılar ve manuel koordinat kalibrasyonuna gerek kalmadan şık merkezlerini hizalar.
- **Otomatik Cevap Anahtarı Çekme:** Cevap Optiği bölümüne yüklenen anahtar formundan doğru şıkları otomatik okur ve Test Optiği bölümündeki öğrenci formunu buna göre puanlar.
- **Detaylı Analiz & CSV Dışa Aktarma:** Doğru, yanlış ve boş sayılarıyla birlikte yüzdelik başarı oranlarını hesaplar ve sonuçları `.csv` olarak indirmenizi sağlar.

## Kullanılan Görüntü İşleme Yöntemleri
- `cv2.cvtColor` (`COLOR_BGR2GRAY`) — Gri tonlama dönüşümü
- `cv2.GaussianBlur` (`5x5`) — Yüksek frekanslı gürültü bastırma
- `cv2.morphologyEx` (`MORPH_OPEN` / `MORPH_CLOSE`) — Köşe kare maskesi iyileştirme
- `cv2.getPerspectiveTransform` & `cv2.warpPerspective` — 4 noktalı perspektif düzeltme
- `cv2.createCLAHE` — Yerel kontrast dengeleme
- `cv2.threshold` (`OTSU`) & `cv2.adaptiveThreshold` — Birleşik ikili eşikleme
- `cv2.HoughCircles` — Otomatik şık baloncuk ızgarası tespiti

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/Ennsyy/optik-cevap-okuyucu.git
cd optik-cevap-okuyucu
pip install -r requirements.txt
streamlit run app.py
```

## Proje Yapısı

```text
optik-cevap-okuyucu/
├── app.py                     # Streamlit kullanıcı arayüzü
├── requirements.txt           # Gerekli Python kütüphaneleri
├── src/
│   ├── omr_engine.py          # Görüntü işleme ve optik okuma motoru
│   └── grader.py              # Karşılaştırma, oran ve puanlama modülü
├── notebooks/
│   └── yontemler.ipynb        # Görüntü işleme adımlarının görsel analizi
├── ornek_goruntuler/          # Örnek optik form görselleri
└── demo/
    └── demo.mp4               # Çalışan arayüz ekran kaydı
```

## Geliştirici
- **Muzaffer Enes Haklı** — Kastamonu Üniversitesi Tosya MYO, Yapay Zekâ Operatörlüğü Programı