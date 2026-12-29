# Derin Öğrenme Tabanlı Atık Sınıflandırma ve Otomatik Ayrıştırma Sistemi

**Ders:** Deep Learning — Atatürk Üniversitesi  
**Öğrenciler:** İrem Şen (240711030) | Berika Polat (240711023)  
**Veri Seti:** [TrashNet — Kaggle (`feyzazkefe/trashnet`)](https://www.kaggle.com/datasets/feyzazkefe/trashnet) (Orijinal: Thung & Yang, 2016) — 6 Sınıf, 2.527 RGB Görsel  

---

## 1. Proje Amacı ve Araştırma Sorusu

Bu proje, Atatürk Üniversitesi Derin Öğrenme Dersi proje paketi kurallarına ve proje ara raporuna uygun olarak geliştirilmiştir.

**Temel Araştırma Sorusu:**
> *"Önerilen derin öğrenme yaklaşımları (Transfer Learning: ResNet-50, MobileNetV3, EfficientNet-B0, ViT-B/16), uygun referans (baseline) modellerine (HOG+SVM, HOG+Random Forest, sıfırdan SimpleCNN) kıyasla nasıl performans gösterir ve performans farkını hangi faktörler açıklar?"*

---

## 2. Klasör Yapısı (Reproducibility Standardı)

```text
trash/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   ├── raw/                     # TrashNet görselleri (indirme scripti ile oluşturulur)
│   └── splits/                  # Sabit stratified %70/%15/%15 CSV dosyaları (seed=42)
├── notebooks/
│   └── TrashNet_Full_Pipeline.ipynb
├── src/
│   ├── config.py                # Yollar, sınıflar, seed, cihaz (MPS/CUDA/CPU) ve TrainConfig
│   ├── download_data.py         # Otomatik TrashNet indirici ve bütünlük kontrolü
│   ├── preprocessing.py         # 224x224 resize, ImageNet norm, aug, Mixup/CutMix, Class Weights, HOG+Renk
│   ├── eda.py                   # Keşifsel veri analizi grafikleri ve JSON özeti
│   ├── model.py                 # SimpleCNN, ResNet-50, MobileNetV3, EfficientNet, ViT-B/16, latency benchmark
│   ├── train.py                 # Klasik ML baseline + 2 aşamalı DL eğitim, early stopping, eğriler
│   ├── evaluate.py              # Accuracy, Precision/Recall/F1, CM, ROC-AUC, PR-AUC, Error Analysis
│   ├── explain.py               # Saf PyTorch Grad-CAM açıklanabilirlik modülü
│   ├── experiments.py           # Kontrollü deneysel çalışma (5 faktör) + Ablation çalışması
│   ├── inference.py             # Tekil/klasör görsel tahmini + geri dönüşüm kutusu + Grad-CAM
│   └── run_all.py               # Uçtan uca pipeline çalıştırıcısı (--mode quick / full)
├── models/                      # Eğitilmiş .pt ve .joblib model ağırlıkları
├── results/
│   ├── eda/                     # Sınıf dağılımı, örnek görseller, RGB histogram, korelasyon matrisi
│   ├── plots/                   # Eğitim eğrileri, CM, ROC/PR, karşılaştırma, Accuracy-Latency grafiği
│   ├── metrics/                 # JSON/CSV metrikleri, deney ve ablation tabloları
│   ├── errors/                  # >=5 doğru & >=5 hatalı sınıflandırılan test örnekleri + JSON analiz
│   └── gradcam/                 # Grad-CAM ısı haritası görselleştirmeleri
└── report/
    ├── FINAL_REPORT.md          # Deliverable 3 (17 zorunlu bölüm — tamamlanmış rapor)
    └── PRESENTATION_OUTLINE.md  # Deliverable 4 (10 slayt, 12-15 dk sunum taslağı)
```

---

## 3. Yeniden Üretilebilirlik (Reproducibility) Bilgileri

| Özellik | Değer |
| --- | --- |
| **Python Sürümü** | Python 3.9+ (Geliştirme ortamı: 3.9.6; 3.10/3.11 uyumlu) |
| **Çerçeve (Framework)** | PyTorch >= 2.1.0, torchvision >= 0.16.0, scikit-learn >= 1.3.0 |
| **Donanım / GPU** | Otomatik algılama: `CUDA` → `Apple Silicon MPS` (M2 16 GB) → `CPU` |
| **Rastgele Tohum (Seed)** | `RANDOM_SEED = 42` (`PYTHONHASHSEED`, `random`, `numpy`, `torch`) |
| **Giriş Boyutu** | `224 × 224 × 3` (RGB) |
| **Normalizasyon** | `Mean = [0.485, 0.456, 0.406]`, `Std = [0.229, 0.224, 0.225]` |
| **Veri Bölümleme** | Stratified `%70` Eğitim (1.768) / `%15` Doğrulama (379) / `%15` Test (380) |
| **Ana Model (ResNet-50)** | 2 Aşamalı Fine-Tuning, `AdamW (wd=1e-2)`, `LR=1e-4`, `CosineAnnealingLR`, `Batch=32`, `Epoch=30` |

> Her `src.run_all` çalıştırmasında exact ortam sürüm bilgileri `results/metrics/environment_info.json` dosyasına otomatik kaydedilir.

---

## 4. Kurulum ve Çalıştırma

### Adım 1: Sanal Ortam ve Paket Kurulumu

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Adım 2: Veri Setini İndir ve Stratified Bölümleme Oluştur

```bash
python -m src.download_data
python -m src.preprocessing
```

### Adım 3: Keşifsel Veri Analizi (EDA)

```bash
python -m src.eda
```

Üretilen çıktılar: `results/eda/` (sınıf dağılımı, örnek görseller, RGB histogramları, parlaklık/kontrast kutu grafikleri, korelasyon matrisi).

### Adım 4: Modellerin Eğitimi

**Klasik Makine Öğrenmesi Baseline (HOG + Renk Histogramı → SVM & Random Forest):**
```bash
python -m src.train --model classical
```

**Temel CNN Baseline (Sıfırdan Eğitim):**
```bash
python -m src.train --model simple_cnn --epochs 25 --lr 1e-3 --no-two-stage --no-pretrained --no-class-weights
```

**Ana Model (ResNet-50, 2 Aşamalı Transfer Learning):**
```bash
python -m src.train --model resnet50 --epochs 30 --stage1-epochs 8 --lr 1e-4 --batch-size 32
```

**Hafif/Verimli Mimariler & Vision Transformer (Ara Rapor Sonraki Adımlar):**
```bash
python -m src.train --model mobilenet_v3_small --epochs 25 --lr 2e-4
python -m src.train --model mobilenet_v3_large --epochs 25 --lr 1e-4
python -m src.train --model efficientnet_b0 --epochs 25 --lr 1e-4
python -m src.train --model vit_b_16 --epochs 20 --lr 5e-5 --batch-size 16
```

**Sınıf Dengesizliği & Gelişmiş Veri Artırma (CutMix / Mixup):**
```bash
python -m src.train --model resnet50 --epochs 30 --mix-mode cutmix --tag cutmix
python -m src.train --model resnet50 --epochs 30 --mix-mode mixup --tag mixup
```

### Adım 5: Kontrollü Deneysel Çalışma (≥3 Faktör) ve Ablation Çalışması

```bash
python -m src.experiments --suite both --model resnet50 --epochs 12 --stage1-epochs 4
```

*İncelenen faktörler:* Öğrenme oranı (`lr`), `dropout`, optimizatör (`AdamW` vs `SGD`), `Mixup/CutMix`, `batch_size`.  
*Ablation bileşenleri:* Sınıf ağırlıkları, veri artırma, dropout, iki aşamalı fine-tuning, CutMix.  
*(Tüm seçimler yalnızca **validation** seti üzerinde yapılır; **test** seti sızdırılmaz.)*

### Adım 6: Final Değerlendirme, Karşılaştırma Matrisi ve Hata Analizi

```bash
python -m src.evaluate --all
```

Üretilen çıktılar:
- `results/metrics/model_comparison.csv` (Accuracy, Macro/Weighted F1, ROC-AUC, PR-AUC, Trash-F1, Parametre, MB, Latency ms, FPS)
- `results/plots/confusion_matrix_*.png` & `results/plots/roc_pr_*.png`
- `results/plots/accuracy_vs_latency.png`
- `results/errors/*_correct_examples.png` & `*_incorrect_examples.png` (en az 5 doğru + 5 hatalı örnek ve Grad-CAM)
- `results/gradcam/*_gradcam_showcase.png`

### Adım 7: Tekil Görsel / Akıllı Geri Dönüşüm Tahmini (Inference)

```bash
python -m src.inference --checkpoint models/resnet50.pt --image ornek_plastik.jpg --gradcam
```

Çıktı olarak sınıf (TR/EN), güven skoru, Top-3 olasılık, **hedef geri dönüşüm kutusu**, gecikme süresi (ms) ve Grad-CAM ısı haritasını üretir.

### Hızlı Tek Komutla Çalıştırma

```bash
# Hızlı doğrulama (Klasik + SimpleCNN + ResNet-50 + MobileNetV3-Small)
python -m src.run_all --mode quick

# Tam çalışma (tüm mimariler + deneyler + ablation + final test analizi)
python -m src.run_all --mode full
```

---

## 5. Final Test Sonuçları Özeti (Tesla T4 GPU, İzole Test Seti `n = 380`)

| Model | Test Acc (%) | Macro-F1 | ROC-AUC | `trash` F1 | Boyut (MB) | Gecikme (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`resnet50`** | **%93.42** | **0.9301** | **0.9965** | 0.9000 | 89.72 | 7.52 | 133.1 |
| `vit_b_16` | %92.89 | 0.9227 | 0.9961 | 0.8718 | 327.31 | 14.08 | 71.0 |
| `resnet50_cutmix` | %92.37 | 0.9158 | 0.9950 | 0.8571 | 89.72 | 8.33 | 120.0 |
| **`mobilenet_v3_large`** | %91.84 | 0.9190 | 0.9945 | **0.9268** | **16.06** | **6.93** | **144.3** |
| `mobilenet_v3_small` | %90.26 | 0.8985 | 0.9898 | 0.8500 | 5.81 | 8.46 | 118.2 |
| `efficientnet_b0` | %90.00 | 0.8955 | 0.9899 | 0.8718 | 15.32 | 8.64 | 115.8 |
| `hog_rf` *(Baseline)* | %75.53 | 0.7451 | 0.9488 | 0.7059 | 20.98 | — | — |
| `simple_cnn` *(Baseline)* | %74.21 | 0.7363 | 0.9432 | 0.6857 | 2.36 | 0.97 | 1030.8 |
| `hog_svm` *(Baseline)* | %70.79 | 0.6939 | 0.9345 | 0.6154 | 24.05 | — | — |

Tam rapor: [FINAL_REPORT.md](report/FINAL_REPORT.md) | Sunum taslağı: [PRESENTATION_OUTLINE.md](report/PRESENTATION_OUTLINE.md)

---

## 6. Ders Gereksinimleri Kontrol Listesi

- [x] Problem tanımı ve motivasyon (`README.md`, `report/FINAL_REPORT.md`)
- [x] TrashNet veri seti, kaynakça ve stratified %70/%15/%15 bölümleme (test seti izole)
- [x] Keşifsel veri analizi (EDA): örnek görseller, sınıf dağılımı, RGB histogram, korelasyon matrisi
- [x] Ön işleme gerekçeleri: resize, ImageNet norm, augmentation, Mixup/CutMix, Class Weights
- [x] En az 1 baseline (3 adet: `HOG+SVM`, `HOG+Random Forest`, sıfırdan `SimpleCNN`)
- [x] En az 2 derin öğrenme modeli (`ResNet-50`, `MobileNetV3-Small/Large`, `EfficientNet-B0`, `ViT-B/16`)
- [x] Kontrollü deneysel çalışma (≥3 faktör: 5 faktör çalıştırıldı ve analiz edildi)
- [x] Kapsamlı metrikler: Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC, PR-AUC
- [x] Eğitim analizi: Train/Val Loss & Accuracy eğrileri, Early Stopping ve Overfitting tanı raporu
- [x] Ablation çalışması (6 varyant çalıştırıldı ve analiz edildi)
- [x] Açıklanabilir Yapay Zeka: Grad-CAM (`results/gradcam/`)
- [x] Zorunlu Hata Analizi: 6 doğru ve 6 hatalı test örneği (`results/errors/`)
- [x] Reproducibility klasör yapısı, README, `requirements.txt`, seed, donanım & sürüm logları
- [x] Tamamlanmış Final Rapor (17 bölüm) ve Sunum taslağı (10 slayt)

---

## 7. Kaynakça

1. Thung, G., & Yang, M. (2016). *Classification of trash for recyclability status*. Stanford University CS229 Project Report.
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition*. CVPR, 770–778.
3. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking model scaling for convolutional neural networks*. ICML, 6105–6114.
4. Howard, A., et al. (2019). *Searching for MobileNetV3*. ICCV, 1314–1324.
5. Dosovitskiy, A., et al. (2020). *An image is worth 16x16 words: Transformers for image recognition at scale*. arXiv:2010.11929.
6. Selvaraju, R. R., et al. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization*. ICCV.
7. Zhang, H., et al. (2018). *mixup: Beyond empirical risk minimization*. ICLR.
8. Yun, S., et al. (2019). *CutMix: Regularization strategy to train strong classifiers with localizable features*. ICCV.
