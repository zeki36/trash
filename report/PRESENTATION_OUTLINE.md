# Final Sunum Taslağı (Deliverable 4 — 12–15 dk + 5 dk Soru-Cevap)

**Proje:** Derin Öğrenme Tabanlı Atık Sınıflandırma ve Otomatik Ayrıştırma Sistemi  
**Sunanlar:** İrem Şen (240711030) | Berika Polat (240711023)  
**Ortam:** Google Colab (Tesla T4 GPU), PyTorch 2.14.1, Seed = 42  

---

### Slayt 1 — Problem (1 dk)
- Kentsel atık artışı ve manuel ayrıştırmanın maliyeti, yavaşlığı, hata/kontaminasyon riski.
- Hedef: Tekil atık görselini 6 geri dönüşüm sınıfına milisaniyeler içinde ayıran derin öğrenme sistemi.

### Slayt 2 — Motivasyon & Araştırma Sorusu (1 dk)
- Akıllı geri dönüşüm konteynerleri (IoT) ve endüstriyel bantlarda otomatik sınıflandırma.
- **Araştırma Sorusu:** *"Önerilen DL modelleri, baseline (`HOG+SVM`, `HOG+RF`, `SimpleCNN`) modellerine göre nasıl performans gösterir ve farkı hangi faktörler açıklar?"*

### Slayt 3 — Veri Seti (TrashNet) ve EDA (1.5 dk)
- Kaynak: Kaggle `feyzazkefe/trashnet` (2.527 RGB görsel, `512×384` px, 6 sınıf).
- Dengesizlik: `paper` 594 (%23.5) vs `trash` 137 (%5.4) — **4.34× dengesizlik oranı**.
- İzole Stratified Bölümleme: `%70` Eğitim (1.768) / `%15` Val (379) / `%15` Test (380).
- **Görseller:** `results/eda/class_distribution.png`, `sample_images.png`.

### Slayt 4 — Metodoloji & Ön İşleme (1.5 dk)
- `224×224` resize + ImageNet normalizasyonu.
- Dinamik eğitim artırmaları (`±20°`, flip, zoom `±%10`, parlaklık/kontrast).
- **Sınıf Ağırlıkları (Class Weights)** (`trash` dengesizliği için) + **Mixup / CutMix**.
- **Görsel:** Boru hattı akış şeması.

### Slayt 5 — Model Mimarileri (1.5 dk)
- 3 Baseline: `HOG+SVM`, `HOG+RF`, sıfırdan `SimpleCNN` (0.62M).
- Transfer Learning (2 aşamalı fine-tuning): `ResNet-50` (23.5M), `ResNet-50+CutMix`, `MobileNetV3-Large` (4.2M), `MobileNetV3-Small` (1.5M), `EfficientNet-B0` (4.0M), `ViT-B/16` (85.8M).

### Slayt 6 — Kontrollü Deneyler & Ablation (2 dk)
- **5 Faktörlü Deney (Val):** `lr=1e-3` (%94.72) vs `3e-5` (%88.92) (**+5.80 puan**); `AdamW` (%94.72) vs `SGD` (%84.96) (**+9.76 puan**); `CutMix` overfit gap **`-0.0427`**.
- **Ablation:** En kritik bileşen **Data Augmentation** (çıkarılınca Macro-F1 `0.9211 → 0.8989`, overfit gap `+0.0865`).
- **Görseller:** `results/plots/experimental_study.png`, `ablation_study.png`.

### Slayt 7 — Test Sonuçları & Eğitim Analizi (2 dk)
- **`ResNet-50`:** **%93.42 Test Acc**, **0.9301 Macro-F1**, **0.9965 ROC-AUC**, `metal` %100 Recall, `trash` **0.900 F1** (ara rapor: 0.78!).
- **Overfitting Yanıtı:** Standart `ResNet-50` hafif overfitting (`gap=+0.0579`, Early Stopping epoch 29); `ResNet-50+CutMix` overfitting yok (`val_acc=%95.25`, `gap=-0.0740`).
- **Görseller:** `training_curves_resnet50.png`, `training_curves_resnet50_cutmix.png`, `confusion_matrix_resnet50.png`.

### Slayt 8 — Model Karşılaştırması: Doğruluk–Gecikme Matrisi (1.5 dk)
- Transfer Learning vs Baseline: **+17.89 ila +22.63 puan** artış!
- Sunucu / Yüksek doğruluk → **`ResNet-50`** (%93.42, 7.52 ms, 89.7 MB).
- IoT / Akıllı Çöp Kutusu → **`MobileNetV3-Large`** (%91.84, **6.93 ms / 144.3 FPS**, **16.06 MB**, en iyi `trash` F1: **0.9268**).
- `ViT-B/16`: En iyi `cardboard` (0.957) ve `paper` (0.950), ama **327.3 MB / 14.08 ms**.
- **Görseller:** `model_comparison_bar.png`, `accuracy_vs_latency.png`.

### Slayt 9 — Hata Analizi & Grad-CAM (1.5 dk)
- `ResNet-50`: 380 test görselinde **355 doğru / 25 hatalı**.
- En çok karışan çiftler: `cardboard→paper` (5), `glass→metal` (3), `plastic→metal` (3).
- Grad-CAM: Model arka planı değil nesnenin doku/kenar/yansıma bölgelerini izliyor.
- Çapraz model bulgusu: `cardboard128`, `cardboard41`, `plastic479`, `glass55` birden çok modelde hata verdi → **açı/şeffaflık/etiket belirsizliği**.
- **Görseller:** `resnet50_gradcam_showcase.png`, `resnet50_correct_examples.png`, `resnet50_incorrect_examples.png`.

### Slayt 10 — Sonuçlar, Sınırlılıklar & Gelecek Çalışmalar (1 dk)
- Ara rapordaki %88.4 → **%93.42** (`+5.02 puan`); `trash` F1 `0.78 → 0.900 / 0.927`.
- Sınırlılıklar: Beyaz arka plan kısıtı, tekil nesne varsayımı, `trash` örnek azlığı (137).
- Gelecek adım: TACO/TrashBox ile alan uyarlaması, YOLOv8/RT-DETR çoklu nesne, ONNX/INT8 quantization ile Raspberry Pi/Jetson saha testi.
