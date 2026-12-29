# Derin Öğrenme Tabanlı Atık Sınıflandırma ve Otomatik Ayrıştırma Sistemi
## Final Proje Raporu (Deliverable 3)

**Ders:** Deep Learning — Atatürk Üniversitesi  
**Öğrenciler:** İrem Şen (240711030) | Berika Polat (240711023)  
**Veri Seti:** TrashNet — Kaggle (`feyzazkefe/trashnet`; orijinal: Thung & Yang, 2016)  
**Deney Ortamı:** Google Colab, NVIDIA Tesla T4 GPU, Python 3.13.18, PyTorch 2.14.1+cu130, `RANDOM_SEED = 42`  

---

## 1. Abstract (Özet)

Bu çalışmada, kentsel geri dönüşüm süreçlerini hızlandırmak ve hata oranını azaltmak amacıyla derin öğrenme tabanlı çok sınıflı bir atık sınıflandırma ve otomatik ayrıştırma sistemi geliştirilmiştir. Çalışma kapsamında Kaggle üzerinde yayınlanan **TrashNet** veri seti (6 sınıf, 2.527 RGB görsel) sızıntısız (stratified) `%70` eğitim (`1.768`), `%15` doğrulama (`379`) ve izole `%15` test (`380`) olarak bölünmüştür. Ders kapsamında belirlenen temel araştırma sorusunu yanıtlamak için **3 referans (baseline) model** (`HOG+SVM`, `HOG+Random Forest`, sıfırdan eğitilen `SimpleCNN`) ile **5 transfer öğrenme (Transfer Learning) yaklaşımı** (`ResNet-50`, `ResNet-50 + CutMix`, `MobileNetV3-Large`, `MobileNetV3-Small`, `EfficientNet-B0`, `ViT-B/16` — toplam 9 karşılaştırmalı model) aynı izole test seti üzerinde değerlendirilmiştir.

İzole test setinde en yüksek doğruluk ve Macro-F1 skoruna iki aşamalı ince ayar ve dengeli sınıf ağırlıkları ile eğitilen **`ResNet-50`** ulaşmıştır (**Test Doğruluğu: %93.42**, **Macro-F1: 0.9301**, **ROC-AUC: 0.9965**, **PR-AUC: 0.9830**, `trash` F1: **0.9000**, gecikme: **7.52 ms / 133.1 FPS**). En iyi baseline olan `HOG+RF` (%75.53) ve sıfırdan eğitilen `SimpleCNN` (%74.21) ile kıyaslandığında transfer öğrenme **+17.89 ila +22.63 puan** doğruluk artışı sağlamıştır. Uç cihaz / akıllı çöp konteyneri (IoT) senaryosu için **`MobileNetV3-Large`** yalnızca **4.21M parametre (16.06 MB)** ve **6.93 ms (144.3 FPS)** ile **%91.84 doğruluk** ve tüm modeller arasındaki en yüksek azınlık sınıf (`trash`) F1 skorunu (**0.9268**) elde etmiştir. Ayrıca 5 faktörlü kontrollü deneysel çalışma, 6 varyantlı ablation çalışması, Grad-CAM açıklanabilirlik analizi ve 6 doğru + 6 hatalı test örneği üzerinde detaylı hata analizi tamamlanmıştır.

---

## 2. Introduction (Giriş)

Hızlı kentleşme ve tüketim alışkanlıklarındaki artış, küresel ölçekte katı atık yönetimini kritik bir çevre ve sürdürülebilirlik problemi haline getirmiştir. Geleneksel manuel ayrıştırma yöntemleri yüksek işgücü maliyeti, düşük işlem hızı, insan hatası ve hijyen/sağlık riskleri barındırmaktadır. Geri dönüştürülebilir materyallerin yanlış sınıfa atılması (kontaminasyon), özellikle kağıt/karton ve plastik/cam hatlarında tüm partinin geri dönüşüm dışı kalmasına yol açmaktadır.

Bilgisayarlı görü ve derin öğrenme alanındaki gelişmeler, konveyör bantlarda veya akıllı çöp konteynerlerinde (IoT) kamera görüntülerinden milisaniyeler içinde otomatik atık ayrıştırmayı mümkün kılmaktadır. Bu projede hem yüksek doğruluk hem de gerçek zamanlı çıkarım gecikmesi (latency) dengesi gözetilerek klasik makine öğrenmesi, sıfırdan eğitilmiş evrişimli sinir ağı, modern transfer öğrenme CNN mimarileri ve Vision Transformer (`ViT-B/16`) sistematik ve bilimsel olarak karşılaştırılmıştır.

---

## 3. Problem Definition (Problem Tanımı)

- **Ele Alınan Problem:** Tekil bir atık nesnesi fotoğrafının 6 temel geri dönüşüm sınıfından birine atanması ve ilgili geri dönüşüm kutusuna yönlendirilmesi.
- **Neden Önemlidir?** Geri dönüşüm tesislerinde doğruluğu artırır, işgücü maliyetini düşürür ve IoT tabanlı akıllı ayrıştırma kutularına (ör. Mavi: Kağıt/Karton, Yeşil: Cam, Sarı: Plastik, Gri: Metal, Siyah: Genel Çöp) doğrudan entegre edilebilir.
- **Neden Derin Öğrenme Uygundur?** Ezilme, katlanma, bükülme, şeffaf plastik/cam yansımaları ve değişken aydınlatma gibi koşullar altında elle tasarlanmış (hand-crafted) HOG veya renk histogramı öznitelikleri karmaşık doku sürekliliğini yakalamakta yetersiz kalmaktadır. Derin sinir ağları hiyerarşik öznitelikleri veriden otomatik öğrenir ve ön-eğitimli ImageNet temsillerini az veriyle dahi etkili biçimde aktarabilir.
- **Girdi:** `224 × 224 × 3` boyutunda normalize edilmiş RGB atık görüntüsü.
- **Çıktı:** 6 sınıf için Softmax olasılık dağılımı (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`), en olası sınıf tahmini ve hedef geri dönüşüm kutusu.
- **Problem Türü:** Çok sınıflı görüntü sınıflandırma (*Multi-class Image Classification*).

**Temel Araştırma Sorusu:**
> *"Önerilen derin öğrenme yaklaşımları (Transfer Learning CNN ve Vision Transformer modelleri), uygun referans (baseline) modellerine (`HOG+SVM`, `HOG+RF`, sıfırdan `SimpleCNN`) kıyasla nasıl performans gösterir ve bu performans farkını hangi faktörler açıklar?"*

---

## 4. Related Work (İlgili Çalışmalar)

- **TrashNet (Thung & Yang, 2016):** Stanford CS229 kapsamında oluşturulan 2.527 görsellik standart atık sınıflandırma veri setidir; ilk çalışmada SVM ve sıfırdan eğitilmiş sığ CNN'lerle kısıtlı doğruluk seviyeleri raporlanmıştır.
- **ResNet (He et al., 2016):** Artık bağlantılar (*skip connections*) sayesinde derin ağlarda gradyan kaybolması sorununu çözerek transfer öğrenmede güvenilir bir referans omurga haline gelmiştir.
- **MobileNetV3 (Howard et al., 2019):** Donanım duyarlı ağ mimarisi araması (NAS), derinlikçe ayrılabilir evrişimler (*depthwise separable convolutions*) ve Squeeze-and-Excitation bloklarıyla uç cihazlarda düşük gecikme sağlar.
- **EfficientNet (Tan & Le, 2019):** Derinlik, genişlik ve çözünürlüğü bileşik ölçekleme (*compound scaling*) ile dengeleyerek yüksek parametre verimliliği sunar.
- **Vision Transformer — ViT-B/16 (Dosovitskiy et al., 2020):** Görüntüyü `16×16` yamalara (*patches*) ayırarak öz-dikkat (*self-attention*) mekanizmasıyla global bağlamı modeller; ezilmiş veya kısmi şekil bozukluğuna sahip nesnelerde CNN'lere güçlü bir alternatiftir.
- **Mixup (Zhang et al., 2018) & CutMix (Yun et al., 2019):** Görüntüleri ve etiketleri birleştirerek aşırı öğrenmeyi bastıran ve karar sınırlarını yumuşatan modern düzenlileştirme yöntemleridir.
- **Grad-CAM (Selvaraju et al., 2017):** Son evrişim katmanındaki gradyan ağırlıklı aktivasyonları görselleştirerek modelin tahmin kanıtlarını insan tarafından yorumlanabilir ısı haritalarına dönüştürür.

---

## 5. Dataset (Veri Seti ve Keşifsel Veri Analizi)

### 5.1 Veri Seti Tanımı
- **Adı:** TrashNet (Kaggle aynası: `feyzazkefe/trashnet`)
- **URL:** `https://www.kaggle.com/datasets/feyzazkefe/trashnet`
- **Orijinal Kaynak:** Thung & Yang (2016), Stanford University CS229 Project Report
- **Toplam Örnek:** `2.527` RGB görsel (tamamı `512 × 384` piksel, beyaz arka plan)
- **Sınıf Sayısı:** `6` (`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`)
- **Genel Kanal İstatistikleri (`eda_summary.json`):** Ortalama RGB = `[0.6731, 0.6398, 0.6048]`, Standart Sapma RGB = `[0.1799, 0.1792, 0.1898]`

### 5.2 Sınıf Dağılımı ve Stratified Bölümleme (`seed=42`)

| Sınıf (EN / TR) | Toplam | Oran (%) | Eğitim (%70) | Doğrulama (%15) | Test (%15) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `paper` (Kağıt) | 594 | %23.51 | 416 | 89 | 89 |
| `glass` (Cam) | 501 | %19.83 | 350 | 75 | 76 |
| `plastic` (Plastik) | 482 | %19.07 | 337 | 72 | 73 |
| `metal` (Metal) | 410 | %16.22 | 287 | 61 | 62 |
| `cardboard` (Karton) | 403 | %15.95 | 282 | 61 | 60 |
| `trash` (Genel Çöp) | 137 | %5.42 | 96 | 21 | 20 |
| **Toplam** | **2.527** | **%100.0** | **1.768** | **379** | **380** |

- **Dengesizlik Oranı (Max / Min):** `594 / 137 = 4.34×` (`trash` sınıfı belirgin biçimde azınlıktadır).
- **Veri Sızıntısı Önlemi:** `data/splits/test.csv` (`380` görsel) eğitim, hiperparametre seçimi, kontrollü deneyler ve ablation çalışmaları boyunca **kesinlikle kullanılmamıştır**; yalnızca final değerlendirmede (`src/evaluate.py`) açılmıştır.

### 5.3 EDA Görselleştirmeleri
- Sınıf dağılımı ve stratified bölünme: [class_distribution.png](file:///Users/iremsen/Desktop/trash/results/eda/class_distribution.png)
- Sınıf bazlı örnek görseller: [sample_images.png](file:///Users/iremsen/Desktop/trash/results/eda/sample_images.png)
- Sınıf bazlı ortalama RGB renk histogramları: [rgb_histograms.png](file:///Users/iremsen/Desktop/trash/results/eda/rgb_histograms.png)
- Parlaklık ve kontrast dağılımı: [image_stats.png](file:///Users/iremsen/Desktop/trash/results/eda/image_stats.png)
- Kanal ve kontrast korelasyon matrisi: [pixel_correlation.png](file:///Users/iremsen/Desktop/trash/results/eda/pixel_correlation.png)

---

## 6. Data Preprocessing (Veri Ön İşleme ve Gerekçeleri)

Tüm ön işleme adımları `src/preprocessing.py` içinde tekrar üretilebilir şekilde uygulanmıştır:

| Adım | Uygulama | Kullanım Gerekçesi |
| --- | --- | --- |
| **1. Yeniden Boyutlandırma** | `512×384` → `224×224` | Ön-eğitimli ImageNet mimarilerinin standart giriş boyutuna uyum ve tutarlı hesaplama maliyeti |
| **2. Ölçekleme & Normalizasyon** | `[0, 255] → [0, 1]`, ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` | Transfer öğrenme ağırlık dağılımına uyum ve gradyan akışının kararlılığı |
| **3. Dinamik Veri Artırma** *(yalnızca eğitim)* | `RandomRotation(±20°)`, `RandomHorizontalFlip(0.5)`, `RandomAffine(scale=0.9–1.1)`, `ColorJitter(brightness=0.2, contrast=0.2)` | Kısıtlı veri setinde (1.768 eğitim görseli) ezberlemeyi bastırmak ve yönelim/ölçek/ışık yansıması çeşitliliğini simüle etmek |
| **4. Gelişmiş Veri Artırma (Mixup / CutMix)** | `alpha=0.4, prob=0.5` | Karar sınırlarını yumuşatmak ve özellikle aşırı öğrenme eğilimini bastırmak (`resnet50_cutmix` deneyinde doğrulandı) |
| **5. Dengeli Sınıf Ağırlıkları (Class Weights)** | Yalnızca eğitim kümesi frekanslarından ters oranlı ağırlık (`CrossEntropyLoss(weight=w)`) | `trash` (%5.42) azınlık sınıfının kayıp fonksiyonundaki katkısını dengelemek; `trash` F1 skorunun `0.78` (ara rapor) → **`0.9000–0.9268`** düzeyine çıkmasına katkı sağlamıştır |
| **6. Klasik Baseline Öznitelikleri** | `128×128` görselden HOG (9 yön, 16×16 hücre, 2×2 blok) + 16'lık RGB & HSV histogramları (`1.860` boyut) | Derin öğrenme dışı klasik ML baseline (`SVM` ve `Random Forest`) karşılaştırması için |

---

## 7. Methodology (Yöntem)

Deneysel akış, ders yönergesindeki karşılaştırmalı araştırma tasarımına birebir uygundur:

```text
TrashNet (2.527 görsel, Kaggle feyzazkefe/trashnet)
   └── Stratified Split: Train (1.768) | Val (379) | Test (380, izole)
          ├── Klasik ML Baseline: HOG+Renk (1.860 dim) -> SVM (RBF) & Random Forest (300 ağaç)
          ├── DL Baseline (Sıfırdan): SimpleCNN (3 Conv + 2 Dense)
          ├── Transfer Learning (2 Aşamalı Fine-Tuning + Class Weights):
          │      ├── ResNet-50 (Referans Ana Model)
          │      ├── ResNet-50 + CutMix
          │      ├── MobileNetV3-Large & MobileNetV3-Small (IoT/Hafif)
          │      ├── EfficientNet-B0 (Verimli CNN)
          │      └── ViT-B/16 (Global Self-Attention Transformer)
          ├── Validation Üzerinde: 5 Faktörlü Kontrollü Deney + 6 Varyantlı Ablation
          └── İzole Test Seti: Metrikler, ROC/PR-AUC, Accuracy-Latency, Grad-CAM, Hata Analizi
```

---

## 8. Model Architecture (Model Mimarileri)

| Model | Yaklaşım | Parametre | Boyut (MB) | İnce Ayar Stratejisi |
| --- | --- | ---: | ---: | --- |
| `hog_svm` | HOG + RGB/HSV + RBF SVM (`C=10`) | — | 24.05 | Klasik ML (`class_weight='balanced'`) |
| `hog_rf` | HOG + RGB/HSV + Random Forest (`300`) | — | 20.98 | Klasik ML (`class_weight='balanced'`) |
| `simple_cnn` | 3×(Conv2D+BN+ReLU+MaxPool) + 2 Dense | 619.782 | 2.36 | Sıfırdan eğitim (pretrained değil) |
| `mobilenet_v3_small` | ImageNet Pretrained + Dropout + Linear | 1.524.006 | 5.81 | 2 Aşamalı (son %30 blok + head) |
| `efficientnet_b0` | ImageNet Pretrained + Dropout + Linear | 4.015.234 | 15.32 | 2 Aşamalı (son %30 blok + head) |
| `mobilenet_v3_large` | ImageNet Pretrained + Dropout + Linear | 4.209.718 | 16.06 | 2 Aşamalı (son %30 blok + head) |
| `resnet50` / `resnet50_cutmix` | ImageNet Pretrained + Dropout + Linear | 23.520.326 | 89.72 | 2 Aşamalı (`layer3`, `layer4`, `fc`) |
| `vit_b_16` | ImageNet Pretrained + Dropout + Linear | 85.803.270 | 327.31 | 2 Aşamalı (son 3 encoder bloğu + `ln` + `head`) |

---

## 9. Experimental Setup (Deneysel Düzenek)

`results/metrics/environment_info.json` çıktısına göre exact ortam parametreleri:

| Bileşen | Değer |
| --- | --- |
| **Platform / OS** | Linux 6.6.159+ (`x86_64`, Google Colab) |
| **GPU / Donanım** | NVIDIA **Tesla T4** (`cuda`) |
| **Python Sürümü** | `3.13.18` |
| **PyTorch / torchvision** | `2.14.1+cu130` / `0.29.1+cu130` |
| **Rastgele Tohum (Seed)** | `42` (`PYTHONHASHSEED`, `random`, `numpy`, `torch`) |
| **Kayıp / Optimizatör / Scheduler** | `CrossEntropyLoss` (Class Weights) / `AdamW (wd=1e-2)` / `CosineAnnealingLR` |
| **Gradient Clipping / Early Stopping** | `max_norm = 5.0` / `patience = 8` (Stage 1 sonrasında aktif, Macro-F1 kriterli) |
| **Önemli Hiperparametreler** | `ResNet-50`: 30 ep (8+22), `bs=32`, `lr=1e-4`; `MobileNetV3/EffNet`: 25 ep (6+19); `ViT-B/16`: 15 ep (4+11), `bs=16`, `lr=5e-5` |

---

## 10. Results (Deneysel Sonuçlar)

### 10.1 İzole Test Seti Model Karşılaştırması (`n = 380` görsel)

| Model | Test Acc (%) | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | ROC-AUC | PR-AUC | `trash` F1 | Boyut (MB) | Gecikme (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`resnet50`** | **%93.42** | **0.9327** | **0.9297** | **0.9301** | **0.9341** | **0.9965** | **0.9830** | 0.9000 | 89.72 | 7.52 | 133.1 |
| `vit_b_16` | %92.89 | 0.9269 | 0.9198 | 0.9227 | 0.9291 | 0.9961 | 0.9798 | 0.8718 | 327.31 | 14.08 | 71.0 |
| `resnet50_cutmix` | %92.37 | 0.9155 | 0.9193 | 0.9158 | 0.9239 | 0.9950 | 0.9794 | 0.8571 | 89.72 | 8.33 | 120.0 |
| **`mobilenet_v3_large`** | %91.84 | 0.9228 | 0.9210 | 0.9190 | 0.9186 | 0.9945 | 0.9745 | **0.9268** | **16.06** | **6.93** | **144.3** |
| `mobilenet_v3_small` | %90.26 | 0.8988 | 0.8994 | 0.8985 | 0.9025 | 0.9898 | 0.9625 | 0.8500 | **5.81** | 8.46 | 118.2 |
| `efficientnet_b0` | %90.00 | 0.9036 | 0.8930 | 0.8955 | 0.8994 | 0.9899 | 0.9604 | 0.8718 | 15.32 | 8.64 | 115.8 |
| `hog_rf` *(Baseline)* | %75.53 | 0.7752 | 0.7278 | 0.7451 | 0.7536 | 0.9488 | 0.8331 | 0.7059 | 20.98 | — | — |
| `simple_cnn` *(Baseline)* | %74.21 | 0.7630 | 0.7215 | 0.7363 | 0.7439 | 0.9432 | 0.8094 | 0.6857 | 2.36 | 0.97 | 1030.8 |
| `hog_svm` *(Baseline)* | %70.79 | 0.6961 | 0.6922 | 0.6939 | 0.7073 | 0.9345 | 0.7921 | 0.6154 | 24.05 | — | — |

*(Not: Klasik baseline modellerin doğrulama seti sonuçları `hog_rf`: %74.14 Val Acc / 0.6995 Macro-F1; `hog_svm`: %72.82 Val Acc / 0.7186 Macro-F1.)*

**Temel Karşılaştırma Bulguları:**
1. En iyi derin öğrenme modeli (`resnet50`: %93.42), en iyi klasik baseline (`hog_rf`: %75.53) üzerine **+17.89 puan**, sıfırdan CNN (`simple_cnn`: %74.21) üzerine **+19.21 puan** ve `hog_svm` (%70.79) üzerine **+22.63 puan** üstünlük sağlamıştır.
2. Tüm transfer öğrenme modelleri **%90.00 ve üzeri** test doğruluğuna ve **0.9898–0.9965** Macro ROC-AUC değerlerine ulaşmıştır.
3. `vit_b_16`, global öz-dikkat mekanizması sayesinde en yüksek `cardboard` (**F1: 0.9573**) ve `paper` (**F1: 0.9497**) skorlarını üretmiş; ancak **327.31 MB** boyutu (`MobileNetV3-Large`'dan ~20× büyük) ve **14.08 ms** gecikmesiyle uç cihazlar için maliyetli kalmıştır.
4. `mobilenet_v3_large`, Tesla T4 üzerinde transfer öğrenme modelleri arasındaki **en düşük çıkarım gecikmesini (6.93 ms, 144.3 FPS)**, **16.06 MB** boyutu ve en yüksek `trash` F1 skorunu (**0.9268**) bir arada sunarak **akıllı geri dönüşüm konteyneri (IoT) için en dengeli model** olmuştur.

Grafikler: [model_comparison_bar.png](file:///Users/iremsen/Desktop/trash/results/plots/model_comparison_bar.png) | [accuracy_vs_latency.png](file:///Users/iremsen/Desktop/trash/results/plots/accuracy_vs_latency.png) | [confusion_matrix_resnet50.png](file:///Users/iremsen/Desktop/trash/results/plots/confusion_matrix_resnet50.png) | [roc_pr_resnet50.png](file:///Users/iremsen/Desktop/trash/results/plots/roc_pr_resnet50.png)

### 10.2 Sınıf Bazlı Detaylı Test Metrikleri (En İyi 3 Farklı Aile)

| Sınıf | Destek | `ResNet-50` (P / R / **F1**) | `ViT-B/16` (P / R / **F1**) | `MobileNetV3-Large` (P / R / **F1**) |
| --- | ---: | :---: | :---: | :---: |
| `cardboard` | 60 | 0.964 / 0.900 / **0.931** | 0.982 / 0.933 / **0.957** | 1.000 / 0.883 / **0.938** |
| `glass` | 76 | 0.972 / 0.908 / **0.939** | 0.958 / 0.895 / **0.925** | 0.971 / 0.868 / **0.917** |
| `metal` | 62 | 0.899 / **1.000** / **0.947** | 0.923 / 0.968 / **0.945** | 0.824 / 0.984 / **0.897** |
| `paper` | 89 | 0.905 / 0.966 / **0.935** | 0.944 / 0.955 / **0.950** | 0.897 / 0.978 / **0.935** |
| `plastic` | 73 | 0.957 / 0.904 / **0.930** | 0.859 / 0.918 / **0.887** | 0.940 / 0.863 / **0.900** |
| `trash` | 20 | 0.900 / 0.900 / **0.900** | 0.895 / 0.850 / **0.872** | 0.905 / **0.950** / **0.927** |

Özellikle `ResNet-50`, test setindeki **62 metal görselinin tamamını (62/62, %100.0 Recall)** doğru yakalamış; ara raporda en zayıf iki sınıf olan `plastic` (`0.82 → 0.930`) ve `trash` (`0.78 → 0.900 / 0.927`) belirgin şekilde iyileşmiştir.

### 10.3 Kontrollü Deneysel Çalışma (5 Faktör — Doğrulama Seti, `ResNet-50`, 12 Epoch)

| Deney | Değiştirilen Faktör | LR | Dropout | Opt. | Mix | BS | Val Acc (%) | Val Macro-F1 | Val Loss | Overfit Gap |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `exp_ref` | Referans | `1e-4` | 0.3 | AdamW | none | 32 | %93.40 | 0.9211 | 0.2071 | +0.0609 |
| **`exp_lr_1e-3`** | **Learning Rate** | **`1e-3`** | 0.3 | AdamW | none | 32 | **%94.72** | **0.9382** | **0.2009** | +0.0465 |
| `exp_lr_3e-5` | Learning Rate | `3e-5` | 0.3 | AdamW | none | 32 | %88.92 | 0.8743 | 0.3164 | +0.0588 |
| `exp_dropout_0.0` | Dropout | `1e-4` | 0.0 | AdamW | none | 32 | %93.93 | 0.9336 | 0.2123 | +0.0579 |
| `exp_dropout_0.5` | Dropout | `1e-4` | 0.5 | AdamW | none | 32 | %93.40 | 0.9197 | 0.2125 | +0.0569 |
| `exp_opt_sgd` | Optimizer | `1e-3` | 0.3 | **SGD** | none | 32 | %84.96 | 0.8195 | 0.4746 | +0.0181 |
| `exp_mixup` | Mixup/CutMix | `1e-4` | 0.3 | AdamW | **mixup** | 32 | %92.35 | 0.9054 | 0.2401 | +0.0055 |
| `exp_cutmix` | Mixup/CutMix | `1e-4` | 0.3 | AdamW | **cutmix** | 32 | %93.14 | 0.9216 | 0.2141 | **-0.0427** |
| `exp_bs_16` | Batch Size | `1e-4` | 0.3 | AdamW | none | **16** | %93.40 | 0.9299 | 0.2160 | +0.0586 |

**Faktörlerin Performans Etkisi (Neden-Sonuç Analizi):**
1. **Öğrenme Oranı (En Büyük Etki):** `lr=3e-5` (12 epoch içinde yetersiz yakınsama: **%88.92**, `val_loss=0.3164`) ile `lr=1e-3` (**%94.72**, `val_loss=0.2009`) arasında **+5.80 puan** fark oluşmuştur. Kısa ince ayar bütçesinde `1e-3`, `CosineAnnealingLR` ile hızla düşük kayıp havzasına inmiştir.
2. **Optimizatör (`AdamW` vs `SGD`):** Aynı `lr=1e-3` değerinde `SGD` (**%84.96**, `val_loss=0.4746`) belirgin biçimde yavaş yakınsamış; adaptif moment kestirimi ve ayrıştırılmış ağırlık azalması (`decoupled weight decay`) nedeniyle `AdamW` **+9.76 puan** üstün gelmiştir.
3. **Mixup / CutMix:** Eğitim kaybı/doğruluğu karıştırılmış görüntüler üzerinden hesaplandığı için aşırı öğrenme açığını neredeyse sıfırlamış (`Mixup: +0.0055`, `CutMix: -0.0427`). 12 epoch sonunda `CutMix`, referansa göre daha yüksek Macro-F1 (`0.9216` vs `0.9211`) vermiş ve tam eğitimde (26 epoch) **%95.25** en yüksek doğrulama doğruluğuna ulaşmıştır.
4. **Dropout:** `0.0 → 0.5` aralığında 12 epoch sonunda dar bir bantta (%93.40–%93.93) seyretmiştir; veri artırma ve ağırlık azalması zaten güçlü düzenlileştirme sağladığından `0.5` hafif kapasite kaybına (`underfitting` eğilimi) neden olmuştur.
5. **Batch Size:** `bs=16` aynı doğruluğu (%93.40) korurken daha gürültülü gradyan güncellemeleriyle Macro-F1'i `+0.0088` artırmıştır (`0.9211 → 0.9299`).

Grafik: [experimental_study.png](file:///Users/iremsen/Desktop/trash/results/plots/experimental_study.png)

### 10.4 Eğitim Analizi ve Overfitting Değerlendirmesi

| Model | Toplam / En İyi Epoch | Final Train Acc | Final Val Acc | Acc Gap (Tr-Val) | Loss Gap (Val-Tr) | Tanı |
| --- | :---: | ---: | ---: | ---: | ---: | --- |
| `simple_cnn` | 25 / 25 | %76.75 | %79.16 | -0.0240 | -0.0101 | Dengeli (ancak **underfitting**) |
| `resnet50` | 29 / 21 *(ES)* | %99.72 | %93.93 | +0.0579 | +0.2313 | **Hafif overfitting** |
| **`resnet50_cutmix`** | 26 / 18 *(ES)* | %87.85 | **%95.25** | **-0.0740** | **-0.1373** | **İyi düzenlileştirilmiş (overfitting yok)** |
| `mobilenet_v3_large` | 25 / 22 | %99.66 | %91.29 | +0.0837 | +0.3101 | Hafif overfitting |
| `mobilenet_v3_small` | 25 / 22 | %97.46 | %88.65 | +0.0880 | +0.3250 | Hafif overfitting |
| `efficientnet_b0` | 25 / 21 | %97.91 | %88.92 | +0.0899 | +0.2306 | Hafif overfitting |
| `vit_b_16` | 15 / 11 | %100.00 | %92.35 | +0.0765 | +0.2323 | Hafif overfitting |

> **Zorunlu Soru: *"Model aşırı öğrenme (overfitting) yapıyor mu? Nereden biliyoruz?"***  
> - **Standart `ResNet-50`** ([training_curves_resnet50.png](file:///Users/iremsen/Desktop/trash/results/plots/training_curves_resnet50.png)): **Evet, hafif (kontrollü) düzeyde overfitting gözlemlenmektedir.** Bunu iki nicel kanıttan anlıyoruz: (1) Stage 2 fine-tuning (epoch 9) sonrası `train_loss` ~`0.01`'e inerken `val_loss` epoch 14–21 arasında `0.20–0.24` bandında yataylaşmıştır (`loss_gap = +0.2313`); (2) final `train_acc` (%99.72) ile `val_acc` (%93.93) arasında **`+5.79 puan`** fark oluşmuştur. **Early Stopping** (`patience=8`) 29. epoch'ta eğitimi durdurarak en iyi doğrulama kontrol noktasını (epoch 21) seçmiş ve ağır overfitting'i önlemiştir.  
> - **`ResNet-50 + CutMix`** ([training_curves_resnet50_cutmix.png](file:///Users/iremsen/Desktop/trash/results/plots/training_curves_resnet50_cutmix.png)): **Hayır, overfitting gözlemlenmemektedir.** CutMix karıştırılmış görüntülerde ezberlemeyi engellemiş, `val_acc` (%95.25) `train_acc`'nin (%87.85) üzerinde kalmıştır (`acc_gap = -0.0740`, `loss_gap = -0.1373`).  
> - **`SimpleCNN`** ([training_curves_simple_cnn.png](file:///Users/iremsen/Desktop/trash/results/plots/training_curves_simple_cnn.png)): Overfitting değil, düşük kapasite kaynaklı **underfitting** sergilemektedir (eğitim ve doğrulama eğrileri ~0.64 kayıpta birlikte kalmıştır).

---

## 11. Ablation Study (Ablation Çalışması)

`ResNet-50` üzerinde doğrulama setinde (12 epoch) birer bileşen çıkarılarak elde edilen sonuçlar (`results/metrics/ablation_study.csv`):

| Varyant | Class Weights | Augmentation | Dropout (0.3) | Two-Stage | CutMix | Val Acc (%) | Val Macro-F1 | Val Loss | Overfit Gap |
| --- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| Full Model (All Components) | ✓ | ✓ | ✓ | ✓ | ✓ | %93.14 | 0.9216 | 0.2141 | **-0.0427** |
| w/o CutMix | ✓ | ✓ | ✓ | ✓ | ✗ | %93.40 | 0.9211 | 0.2071 | +0.0609 |
| w/o Class Weights | ✗ | ✓ | ✓ | ✓ | ✗ | %93.67 | 0.9223 | 0.2110 | +0.0588 |
| **w/o Data Augmentation** | ✓ | **✗** | ✓ | ✓ | ✗ | **%92.35** | **0.8989** | **0.2505** | **+0.0865** |
| w/o Dropout | ✓ | ✓ | **✗** | ✓ | ✗ | %93.93 | 0.9336 | 0.2123 | +0.0579 |
| **w/o Two-Stage Fine-Tuning** | ✓ | ✓ | ✓ | **✗** | ✗ | **%94.46** | **0.9386** | **0.1963** | +0.0496 |

**Katkı Analizi:**
- **Veri Artırma (Data Augmentation) en kritik bileşendir:** Çıkarıldığında `Val Acc` %92.35'e, `Macro-F1` **0.8989**'a (`-0.0222` düşüş) gerilemiş, `Val Loss` `0.2505`'e yükselmiş ve **overfitting açığı `+0.0865` ile en yüksek seviyesine çıkmıştır**.
- **CutMix:** 12 epoch'luk kısa bütçede hafif doğruluk maliyeti (`-0.26 puan`) getirirken Macro-F1'i koruyup (`+0.0005`) overfitting açığını **`+0.0609 → -0.0427`** düzeyine indirmiştir; uzun eğitimde (26 epoch) en yüksek doğrulama doğruluğuna (%95.25) ulaşmıştır.
- **Two-Stage Fine-Tuning (Kısa vs Uzun Bütçe Etkisi):** Yalnızca 12 epoch'luk ablation bütçesinde ilk 4 epoch gövdenin dondurulması kalan ince ayar süresini kısalttığı için uçtan uca eğitim (`%94.46`) daha hızlı yakınsamıştır.
- **Class Weights:** Genel doğruluğu çok hafif etkilerken (`-0.27 puan`) azınlık `trash` sınıfında geri çağırmayı artırarak tam test setinde `0.9000–0.9268` F1 başarımını desteklemiştir.

Grafik: [ablation_study.png](file:///Users/iremsen/Desktop/trash/results/plots/ablation_study.png)

---

## 12. Error Analysis (Zorunlu Hata Analizi)

`ResNet-50` izole test setindeki `380` görselden **`355`'ini doğru (%93.42)**, yalnızca **`25`'ini hatalı** sınıflandırmıştır.

**En Sık Karışan Sınıf Çiftleri (`resnet50_error_analysis.json`):**
1. `cardboard → paper`: **5 adet** (toplam hatanın %20'si)
2. `glass → metal`: **3 adet**
3. `plastic → metal`: **3 adet**
4. `glass → plastic`: **2 adet** | `plastic → glass`: **2 adet** | `paper → cardboard`: **2 adet** | `trash → paper`: **2 adet**

### 12.1 Doğru Sınıflandırılan 6 Örnek (`resnet50_correct_examples.png`)

| # | Dosya | Gerçek Sınıf | Tahmin (Güven) | Grad-CAM Görsel Kanıtı |
| --- | --- | --- | --- | --- |
| 1 | `cardboard71.jpg` | `cardboard` | `cardboard` (%100.0) | Odak doğrudan oluklu karton dokusu ve kat çizgilerinde (mavi bant/arka plan dışlanmış) |
| 2 | `plastic96.jpg` | `plastic` | `plastic` (%100.0) | Odak ezilmiş şeffaf pet şişe gövdesi ve etiket sınırında |
| 3 | `paper359.jpg` | `paper` | `paper` (%100.0) | Odak buruşmuş çizgili kağıt dokusu üzerinde |
| 4 | `metal406.jpg` | `metal` | `metal` (%100.0) | Odak alüminyum folyonun parlak metalik yansıma ve kıvrımlarında |
| 5 | `trash130.jpg` | `trash` | `trash` (%100.0) | Odak kompozit diş macunu tüpünün gövde/boyun bölgesinde |
| 6 | `glass19.jpg` | `glass` | `glass` (%100.0) | Odak cam şişe boynu, kapak ve parlak etiket yansımasında |

Görsel: [resnet50_correct_examples.png](file:///Users/iremsen/Desktop/trash/results/errors/resnet50_correct_examples.png)

### 12.2 Hatalı Sınıflandırılan 6 Örnek ve Kök Neden Analizi (`resnet50_incorrect_examples.png`)

| # | Dosya | Gerçek → Tahmin (Güven) | Top-3 Olasılık | Kök Neden Analizi |
| --- | --- | --- | --- | --- |
| 1 | `cardboard128.jpg` | `cardboard → paper` (%99.9) | paper:99.9%, cardboard:0.1% | **Belirsiz açı & parlak baskılı yüzey:** Çok yakın çekim köşe açısı nedeniyle beyaz parlak baskılı karton kenarı Grad-CAM'de kalın kağıt/broşür gibi görünmüş *(aynı görsel `MobileNetV3-Large`'da da %99.7 ile `paper` tahmin edildi)* |
| 2 | `cardboard41.jpg` | `cardboard → paper` (%99.6) | paper:99.6%, cardboard:0.4% | **Düşük aydınlatma & düz/ince doku:** Üstten çekilmiş düz Converse ayakkabı kutusu kapağında oluklu karton dokusu görünmüyor, kalın renkli kağıda çok benziyor *(`MobileNetV3-Large`'da da %99.9 ile `paper`)* |
| 3 | `plastic479.jpg` | `plastic → trash` (%99.4) | trash:99.4%, plastic:0.5% | **Düşük kontrast & şeffaflık:** Beyaz arka planda neredeyse görünmez şeffaf plastik poşet; yüksek şeffaflık ve küçük baskı nedeniyle geri dönüştürülemeyen atık olarak algılanmış *(`MobileNetV3-Large`'da da %97.7 ile `trash`)* |
| 4 | `plastic441.jpg` | `plastic → glass` (%98.5) | glass:98.5%, plastic:1.4% | **Optik yansıma & bakış açısı:** Mavi şişe tabanına/kapağına tam üstten bakış; dairesel ışık kırılması ve saydamlık cam şişe tabanıyla neredeyse özdeş |
| 5 | `cardboard99.jpg` | `cardboard → paper` (%97.8) | paper:97.8%, cardboard:2.1% | **Aşırı kırpma / bağlam eksikliği:** Kareyi çapraz kesen çok dar bir açık renk karton şeridi; kalınlık ve oluklu kenar ipuçları yetersiz |
| 6 | `cardboard171.jpg` | `cardboard → metal` (%97.3) | metal:97.3%, glass:1.3% | **Küçük nesne & şekil bozukluğu:** Geniş beyaz arka planın ortasında küçük, keskin açılarla bükülmüş ince parça metal tel/folyo parçasına benziyor |

> **Çapraz Model Doğrulaması:** `cardboard128.jpg`, `cardboard41.jpg`, `plastic479.jpg` ve `glass55.jpg` görsellerinin birbirinden tamamen farklı mimariler (`ResNet-50`, `MobileNetV3-Large`, `ViT-B/16`) tarafından da aynı biçimde hatalı sınıflandırılması, kalan hataların önemli bölümünün model kapasitesinden ziyade **veri setindeki belirsiz çekim açıları, şeffaflık ve sınır örneklerden (*ambiguous samples / label ambiguity*)** kaynaklandığını kanıtlamaktadır.

Görsel: [resnet50_incorrect_examples.png](file:///Users/iremsen/Desktop/trash/results/errors/resnet50_incorrect_examples.png)

---

## 13. Explainability (Açıklanabilir Yapay Zeka — Grad-CAM)

[resnet50_gradcam_showcase.png](file:///Users/iremsen/Desktop/trash/results/gradcam/resnet50_gradcam_showcase.png) görseli, `ResNet-50`'nin `layer4[-1].conv3` katmanından alınan Grad-CAM ısı haritalarını göstermektedir:

> **Zorunlu Soru: *"Model tahminini yaparken girdi görüntüsündeki hangi kanıtlara odaklandı?"***  
> - Isı haritaları, modelin beyaz arka plan gürültüsü veya yapay köşe izleri gibi kestirme yollara (*shortcut learning*) **sapmadığını**, aksine doğrudan nesnenin materyal/doku bölgelerine odaklandığını göstermektedir:
>   - `cardboard`: Oluklu karton lif dokusu ve kıvrım ekseni (mavi bant alanları baskılanmış).
>   - `plastic`: Ezilmiş şişe gövdesindeki bükülme ve etiket geçiş çizgileri.
>   - `paper`: Buruşuk çizgili sayfanın merkezindeki kağıt yüzeyi.
>   - `metal`: Alüminyum folyonun parlak speküler yansımaları ve keskin kıvrım tepeleri.
> - Hatalı örneklerde de (`cardboard128.jpg`, `plastic441.jpg`) odak nesne üzerinde kalmış; ancak nesnenin **parlak baskılı yüzeyi** veya **dairesel ışık kırılması** doğrudan yanlış sınıfın görsel imzasıyla çakışmıştır.

---

## 14. Discussion (Tartışma)

1. **Doğruluk–Verimlilik Dengesi (Akıllı Geri Dönüşüm Uygulaması):**  
   - Sunucu / yüksek doğruluklu tesis bandı için **`ResNet-50`** (**%93.42**, Macro-F1 **0.9301**, `metal` Recall %100) en iyi tercihtir.  
   - Gömülü sistemler / Raspberry Pi / Jetson / akıllı çöp konteyneri (IoT) için **`MobileNetV3-Large`** (**%91.84**, yalnızca **16.06 MB**, **6.93 ms / 144.3 FPS**, en iyi `trash` F1: **0.9268**) en yüksek fayda/maliyet oranını sunmaktadır.  
   - Çok kısıtlı bellek ortamları için **`MobileNetV3-Small`** (**5.81 MB**, **%90.26**) dahi %90 barajını aşmıştır.
2. **CNN vs Vision Transformer:** `ViT-B/16` (`cardboard` 0.957, `paper` 0.950) yapısal/düz dokularda çok güçlü olmuş; ancak şeffaf yansımalı sınıflarda (`glass ↔ plastic`: 9 hata) küçük veri seti nedeniyle `ResNet-50`'nin yerel konvolüsyonel indüktif önyargısının (*inductive bias*) gerisinde kalmıştır.
3. **Ara Rapordan Finale İlerleme:** Ara rapordaki `ResNet-50` **%88.4** doğruluğundan, dengeli sınıf ağırlıkları, iki aşamalı ince ayar ve gelişmiş hiperparametre yönetimiyle **%93.42**'ye (**+5.02 puan**); `plastic` F1 `0.82 → 0.930` ve `trash` F1 `0.78 → 0.900 / 0.927` seviyesine çıkılmıştır.

---

## 15. Limitations (Sınırlılıklar)

1. **Alan Kayması (Domain Shift):** TrashNet görüntüleri laboratuvar benzeri tek tip beyaz arka plan önünde çekilmiştir; gerçek çöp kutularında kirli/karmaşık arka planlarda ek alan uyarlaması gerekir.
2. **Tekil Nesne Varsayımı:** Mevcut sistem görüntü başına tek bir sınıf tahmin eder; iç içe veya birden fazla nesne için nesne tespiti (ör. YOLOv8 / RT-DETR) gereklidir.
3. **`trash` Sınıfı Çeşitliliği:** Yalnızca 137 görsel (`20` test görseli) bulunduğundan, bu sınıftaki tek bir hata F1 skorunu birkaç puan değiştirebilmektedir.
4. **Hafif Overfitting Eğilimi:** Standart çapraz entropi eğitiminde `train_acc` %99+'a ulaşmakta; ileride CutMix + etiket yumuşatma (*label smoothing*) kombinasyonu daha da dengeli olasılık kalibrasyonu sağlayacaktır.
5. **ViT İçin Grad-CAM Desteği:** Grad-CAM evrişimli katmanlara uygulandığı için `ViT-B/16` için açıklanabilirlikte *Attention Rollout* ayrıca eklenebilir.

---

## 16. Conclusion (Sonuç)

Bu projede, TrashNet veri seti üzerinde uçtan uca, tamamen tekrar üretilebilir ve bilimsel olarak karşılaştırmalı bir derin öğrenme atık sınıflandırma sistemi geliştirilmiştir. Toplam **9 model** izole test setinde değerlendirilmiş; **`ResNet-50` (%93.42)** doğrulukta, **`MobileNetV3-Large` (%91.84, 16.06 MB, 6.93 ms, `trash` F1: 0.9268)** hız/boyut/azınlık sınıf dengesinde öne çıkmıştır. Kontrollü deneyler `learning rate` ve `AdamW` optimizatörünün en belirleyici faktörler olduğunu, ablation çalışması ise **veri artırmanın en kritik bileşen** ve **CutMix'in en etkili overfitting bastırıcı** olduğunu kanıtlamıştır. Grad-CAM ve çapraz model hata analizleri, kalan %6.58'lik hatanın büyük kısmının şeffaf plastik/cam yansımaları ve belirsiz çekim açılarından kaynaklandığını doğrulamıştır.

**Gelecek Çalışmalar:**
- Gerçek dünya çoklu-arka-plan atık veri setleriyle (ör. TACO, TrashBox) ince ayar ve *domain generalization* testleri,
- Çoklu nesne ayrıştırma için YOLOv8 / RT-DETR nesne tespiti entegrasyonu,
- `MobileNetV3-Large` modelinin ONNX / INT8 quantization ile Raspberry Pi veya Jetson Nano üzerinde gerçek kamera ile saha testi.

---

## 17. References (Kaynakça)

1. Thung, G., & Yang, M. (2016). *Classification of trash for recyclability status*. Stanford University CS229 Project Report. (Kaggle mirror: `https://www.kaggle.com/datasets/feyzazkefe/trashnet`)
2. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition*. Proceedings of the IEEE CVPR, 770–778.
3. Howard, A., Sandler, M., Chu, G., Chen, L.-C., Chen, B., Tan, M., ... & Le, Q. (2019). *Searching for MobileNetV3*. Proceedings of the IEEE/CVF ICCV, 1314–1324.
4. Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking model scaling for convolutional neural networks*. Proceedings of ICML, 6105–6114.
5. Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., ... & Houlsby, N. (2020). *An image is worth 16x16 words: Transformers for image recognition at scale*. arXiv:2010.11929.
6. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual explanations from deep networks via gradient-based localization*. Proceedings of the IEEE ICCV, 618–626.
7. Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). *mixup: Beyond empirical risk minimization*. Proceedings of ICLR.
8. Yun, S., Han, D., Oh, S. J., Chun, S., Choe, J., & Yoo, Y. (2019). *CutMix: Regularization strategy to train strong classifiers with localizable features*. Proceedings of the IEEE/CVF ICCV, 6023–6032.
