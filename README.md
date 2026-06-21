# 🏠 Türkiye Konut Fiyat Endeksi — Zaman Serisi ve Makine Öğrenmesi ile Karşılaştırmalı Analiz

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)](https://xgboost.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Bu repo, Türkiye'deki **Konut Fiyat Endeksi (KFE)** üzerinde makroekonomik göstergelerin etkisini analiz eden ve üç farklı model ile tahminleme yapan lisans tez çalışmasının kaynak kodlarını içermektedir.

---

## 📊 Çalışma Özeti

**Veri kaynağı:** TCMB Elektronik Veri Dağıtım Sistemi (EVDS)  
**Dönem:** Ocak 2010 – Mart 2026 (aylık, n ≈ 195 gözlem)  
**Bağımlı değişken:** Konut Fiyat Endeksi (KFE)  

| Bağımsız Değişken | EVDS Kodu |
|---|---|
| Tüketici Fiyat Endeksi (TÜFE) | TP.FG.J0 |
| İşsizlik Oranı (%) | TP.TIG08 |
| İşgücüne Katılım Oranı (%) | TP.TIG06 |
| USD/TRY Döviz Kuru | TP.DK.USD.S.YTL |

---

## 🤖 Modeller ve Sonuçlar

| Model | R² | RMSE | MAE | MAPE |
|---|---|---|---|---|
| Doğrusal Regresyon (OLS) | 0.2908 | 33.96 | 27.71 | %17.02 |
| ARIMAX | 0.4330 | 30.36 | 21.98 | %13.95 |
| **XGBoost (Önerilen)** | **0.9248** | **11.06** | **9.59** | **%6.15** |

---

## 📁 Dosya Yapısı

```
VeriAnalizi_KFE_Modeller/
│
├── model_final.py      # Ana model: XGBoost + ARIMAX + OLS karşılaştırması
│                       # GridSearchCV optimizasyonu, Şekil 1-10 üretimi
│
├── model.py            # Erken geliştirme aşaması modeli
├── model2.py           # Ara versiyon modeli
│
├── veri_cek.py         # TCMB EVDS API'den veri çekme scripti
├── requirements.txt    # Gerekli Python kütüphaneleri
└── README.md
```

---

## ⚙️ Kurulum ve Kullanım

```bash
# 1. Repoyu klonla
git clone https://github.com/bymayfe/VeriAnalizi_KFE_Modeller.git
cd VeriAnalizi_KFE_Modeller

# 2. Bağımlılıkları yükle
pip install -r requirements.txt

# 3. Veriyi hazırla
#    TCMB EVDS'den tez_veriseti_2010_2026.xlsx dosyasını indirin
#    veya veri_cek.py ile otomatik çekin (API anahtarı gerekir)
python veri_cek.py

# 4. Ana modeli çalıştır
python model_final.py
```

**Çıktılar:**
- `sekil_1_makro_egilimler.png` — `sekil_10_projeksiyon.png` (10 grafik)
- `model_karsilastirma_ve_tahminler.xlsx` (model sonuçları)
- `model_anlamlilik_ozetleri.txt` (istatistiksel özetler)

---

## 🔑 TCMB EVDS API Anahtarı

`veri_cek.py` için EVDS API anahtarı gereklidir.  
→ [https://evds2.tcmb.gov.tr/](https://evds2.tcmb.gov.tr/) adresinden ücretsiz temin edilebilir.

---

## 🧠 Model Mimarisi (model_final.py)

```
load_and_prepare_data()   →  Veri yükleme, log dönüşüm, lag özellikleri (t-1, t-2)
         ↓
train_models()            →  OLS + ARIMAX(1,0,0) + Hibrit XGBoost
         ↓                   (LinearRegression trend + XGBRegressor artık)
         ↓                   GridSearchCV: 5 hiperparametre, TimeSeriesSplit(3)
plot_*() fonksiyonları    →  Şekil 1-10 görselleştirme
         ↓
forecast_future()         →  6 aylık iteratif projeksiyon
```

---

## 📈 Temel Bulgular

- **XGBoost**, gecikmeli makroekonomik değişkenler (t-1, t-2) ile konut fiyatlarındaki varyansın **%92.48'ini** açıklamaktadır.
- En önemli değişkenler: **1 ay gecikmeli işsizlik (%13.51)**, **1 ay gecikmeli TÜFE (%11.83)**, **1 ay gecikmeli dolar kuru (%11.79)**
- Bu durum, makroekonomik şokların konut piyasasına **1-2 aylık gecikme** ile yansıdığını göstermektedir.

---

## 📜 Lisans

MIT License — Akademik çalışmalarda atıf yapılması yeterlidir.

---

*Bilecik Şeyh Edebali Üniversitesi — İstatistik ve Bilgisayar Bilimleri Bölümü — 2026*
