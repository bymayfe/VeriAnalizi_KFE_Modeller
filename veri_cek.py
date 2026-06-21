# 2. Kütüphaneleri içeri aktaralım
import evds
import pandas as pd

# 3. Senin API anahtarın
API_KEY = "mVUVAyprTQ"
evds_api = evds.evdsAPI(API_KEY)

# 4. Çekmek istediğimiz verilerin EVDS kodları (Konut kodunu güncelledim)
veri_kodlari = [
    "TP.FG.J0",       # TÜFE (Tüketici Fiyat Endeksi)
    "TP.KFE.TR",      # Konut Fiyat Endeksi (Türkiye - YENİ KOD)
    "TP.TIG08",       # İşsizlik Oranı (%)
    "TP.TIG06",       # İşgücü Katılım Oranı (%)
    "TP.DK.USD.S.YTL" # ABD Doları Döviz Satış Kuru
]

# 5. Verileri çekelim (Senin belirlediğin 2002 - 2026 aralığı)
print("Veriler Merkez Bankası EVDS sisteminden çekiliyor, lütfen bekle kral...")
df = evds_api.get_data(veri_kodlari, startdate="01-01-2002", enddate="01-05-2026")

# Sütun isimlerini okunabilir hale getirelim (Konut sütununu güncelledim)
df.rename(columns={
    "Tarih": "Tarih",
    "TP_FG_J0": "TUFE",
    "TP_KFE_TR": "Konut_Fiyat_Endeksi",  # Eski TP_HKFE_01 yerine bu geldi
    "TP_TIG08": "Issizlik_Orani",
    "TP_TIG06": "Isgucu_Katilim_Orani",
    "TP_DK_USD_S_YTL": "Dolar_Kuru"
}, inplace=True)

# 6. Veriyi incelemek için ilk 5 satırını ekrana yazdıralım
print("\n--- Verilerin İlk 5 Satırı ---")
print(df.head())

# 7. Veriyi Excel dosyası olarak kaydedelim
dosya_adi = "tez_veriseti_2002_2026.xlsx"
df.to_excel(dosya_adi, index=False)
print(f"\n✅ Veriler başarıyla çekildi ve '{dosya_adi}' olarak kaydedildi!")