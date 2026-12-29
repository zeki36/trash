# TrashNet Veri Seti (Data)

Bu proje **TrashNet** veri setinin Kaggle sürümünü (`feyzazkefe/trashnet`) kullanır:

- **Kaggle URL:** https://www.kaggle.com/datasets/feyzazkefe/trashnet
- **Orijinal Kaynak:** Thung & Yang (2016), Stanford CS229
- **Toplam Görsel:** 2.527 RGB görsel (beyaz arka plan, `512×384` px → eğitimde `224×224`)
- **6 Sınıf:** `cardboard` (403), `glass` (501), `metal` (410), `paper` (594), `plastic` (482), `trash` (137)
- **Bölümleme (`data/splits/`):** Stratified `%70` Eğitim (`1.768`), `%15` Doğrulama (`379`), `%15` Test (`380`), `seed=42`

## Otomatik İndirme (`kagglehub`)

```bash
python -m src.download_data
```

Kod öncelikle `kagglehub.dataset_download("feyzazkefe/trashnet")` ile Kaggle'dan indirir; Kaggle ortamında çalışıyorsanız `/kaggle/input/trashnet` yolunu otomatik algılar. Gerekirse GitHub / Hugging Face yedeklerine düşer.

## Manuel İndirme (Alternatif)

https://www.kaggle.com/datasets/feyzazkefe/trashnet adresinden arşivi indirip `data/raw/` klasörüne çıkarın. İç içe klasör (`dataset-resized/dataset-resized/`) olsa bile `find_dataset_root()` otomatik bulur.

Beklenen klasör yapısı:

```text
data/raw/dataset-resized/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

> **Not:** `data/splits/test.csv` yalnızca final değerlendirmede (`src/evaluate.py`) kullanılır. Eğitim, hiperparametre arama ve ablation çalışmalarında kesinlikle kullanılmaz.
