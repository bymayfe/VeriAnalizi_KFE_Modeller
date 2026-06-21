import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import sys
from scipy import stats as scipy_stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================

def calc_metrics(y_true, y_pred, model_name, dataset_name):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f"  [{model_name}] {dataset_name} | R²={r2:.4f} | RMSE={rmse:.2f} | MAE={mae:.2f} | MAPE={mape:.2f}%")
    return {"Model": model_name, "Set": dataset_name, "R2": r2, "RMSE": rmse, "MAE": mae, "MAPE(%)": mape}

def descriptive_stats(df, target, features):
    """Tanımlayıcı istatistikler + Jarque-Bera normallik testi"""
    cols = [target] + features
    rows = []
    for col in cols:
        s = df[col].dropna()
        jb_stat, jb_p = scipy_stats.jarque_bera(s)
        rows.append({
            "Değişken": col,
            "Gözlem": len(s),
            "Ortalama": round(s.mean(), 4),
            "Std Sapma": round(s.std(), 4),
            "Min": round(s.min(), 4),
            "Max": round(s.max(), 4),
            "Çarpıklık": round(s.skew(), 4),
            "Basıklık": round(s.kurtosis(), 4),
            "JB İstatistiği": round(jb_stat, 4),
            "JB p-değeri": round(jb_p, 6)
        })
    return pd.DataFrame(rows)

# ============================================================
# VERİ YÜKLEME & ÖZELLİK MÜHENDİSLİĞİ
# ============================================================

print("="*60)
print("  TEZ MODELİ - XGBoost / ARIMAX / Doğrusal Regresyon")
print("="*60)

df_raw = pd.read_excel("tez_veriseti_2010_2026.xlsx")
df_raw['Tarih'] = pd.to_datetime(df_raw['Tarih'])
df_raw.set_index('Tarih', inplace=True)

target   = 'Konut_Fiyat_Endeksi'
features = ['TUFE', 'Issizlik_Orani', 'Isgucu_Katilim_Orani', 'Dolar_Kuru']

# Özet istatistikleri ham veriden al ve kaydet
desc = descriptive_stats(df_raw.dropna(), target, features)
desc.to_excel("ozet_istatistikler.xlsx", index=False)
print("\n✅ Özet istatistikler 'ozet_istatistikler.xlsx' olarak kaydedildi.")
print(desc.to_string(index=False))

# Gecikmeli dış değişkenler (t-1, t-2)
df = df_raw.copy()
for col in features:
    df[f'{col}_lag1'] = df[col].shift(1)
    df[f'{col}_lag2'] = df[col].shift(2)

# KFE'nin kendi gecikmeli değerleri (Otoregresif özellikler - XGBoost'a trend algılama gücü verir)
df['KFE_lag1'] = df[target].shift(1)
df['KFE_lag2'] = df[target].shift(2)
df['KFE_lag3'] = df[target].shift(3)

df.dropna(inplace=True)

xgb_features = (
    [col for col in features] +
    [f'{col}_lag1' for col in features] +
    [f'{col}_lag2' for col in features] +
    ['KFE_lag1', 'KFE_lag2', 'KFE_lag3']
)

# Exogenous değişkenler (ARIMAX ve LR için) - sadece dış değişkenler
exog_features = (
    [col for col in features] +
    [f'{col}_lag1' for col in features] +
    [f'{col}_lag2' for col in features]
)

X_xgb  = df[xgb_features]
X_exog = df[exog_features]
y      = df[target]

# %80 Eğitim / %20 Test
train_size       = int(len(df) * 0.8)
X_xgb_train     = X_xgb.iloc[:train_size]
X_xgb_test      = X_xgb.iloc[train_size:]
X_exog_train    = X_exog.iloc[:train_size]
X_exog_test     = X_exog.iloc[train_size:]
y_train          = y.iloc[:train_size]
y_test           = y.iloc[train_size:]

print(f"\nEğitim seti: {len(y_train)} ay | Test seti: {len(y_test)} ay")

# ============================================================
# MODEL 1 - XGBoost (Optimize, Aşırı Öğrenmeye Karşı)
# ============================================================
print("\n--- XGBoost GridSearchCV Optimizasyonu Başlıyor ---")

tscv = TimeSeriesSplit(n_splits=5)
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 4],
    'subsample': [0.7, 0.8],
    'colsample_bytree': [0.7, 0.8],
    'reg_alpha': [0.5, 1],     # L1
    'reg_lambda': [1, 5],      # L2
    'min_child_weight': [3, 5] # Ağacın yaprak düğümlerinin min ağırlığı - aşırı öğrenmeyi önler
}

xgb_base = XGBRegressor(objective='reg:squarederror', random_state=42, verbosity=0)
gs = GridSearchCV(xgb_base, param_grid, cv=tscv, scoring='r2', n_jobs=-1, verbose=0)
gs.fit(X_xgb_train, y_train)
best_xgb = gs.best_estimator_

print(f"  En İyi Parametreler: {gs.best_params_}")

y_xgb_train_pred = best_xgb.predict(X_xgb_train)
y_xgb_test_pred  = best_xgb.predict(X_xgb_test)

print("\nXGBoost Performansı:")
xgb_train_m = calc_metrics(y_train, y_xgb_train_pred, "XGBoost", "Eğitim")
xgb_test_m  = calc_metrics(y_test,  y_xgb_test_pred,  "XGBoost", "Test")

# ============================================================
# MODEL 2 - ARIMAX (1,1,1)
# ============================================================
print("\n--- ARIMAX (1,1,1) Eğitiliyor ---")

arimax_mdl = ARIMA(y_train, exog=X_exog_train, order=(1, 1, 1))
arimax_fit = arimax_mdl.fit()
print(arimax_fit.summary())

y_arimax_train_pred = arimax_fit.fittedvalues
y_arimax_test_pred  = arimax_fit.forecast(steps=len(y_test), exog=X_exog_test)

print("\nARIMAX Performansı:")
arimax_train_m = calc_metrics(y_train, y_arimax_train_pred, "ARIMAX", "Eğitim")
arimax_test_m  = calc_metrics(y_test,  y_arimax_test_pred,  "ARIMAX", "Test")

# ============================================================
# MODEL 3 - Doğrusal Regresyon
# ============================================================
print("\n--- Doğrusal Regresyon Eğitiliyor ---")

lr = LinearRegression()
lr.fit(X_exog_train, y_train)

y_lr_train_pred = lr.predict(X_exog_train)
y_lr_test_pred  = lr.predict(X_exog_test)

print("\nDoğrusal Regresyon Performansı:")
lr_train_m = calc_metrics(y_train, y_lr_train_pred, "Doğrusal Regresyon", "Eğitim")
lr_test_m  = calc_metrics(y_test,  y_lr_test_pred,  "Doğrusal Regresyon", "Test")

# ============================================================
# PERFORMANS TABLOSU - KAYDET
# ============================================================
perf_df = pd.DataFrame([xgb_train_m, xgb_test_m, arimax_train_m, arimax_test_m, lr_train_m, lr_test_m])
perf_df.to_excel("model_performans_metrikleri.xlsx", index=False)
print("\n✅ Performans metrikleri 'model_performans_metrikleri.xlsx' olarak kaydedildi.")

# ============================================================
# GRAFİKLER
# ============================================================
print("\n--- Grafikler oluşturuluyor ---")
plt.style.use('seaborn-v0_8-whitegrid')
colors = {'gercek': 'black', 'xgb': '#E63946', 'arimax': '#F4A261', 'lr': '#2A9D8F', 'future': '#8338EC'}

# Grafik 1: XGBoost - Tam Dönem Tahmin
fig, ax = plt.subplots(figsize=(15, 6))
ax.plot(y.index, y.values, label='Gerçek KFE', color=colors['gercek'], lw=2)
ax.plot(X_xgb_train.index, y_xgb_train_pred, label='XGBoost - Eğitim', color=colors['xgb'], alpha=0.6, lw=1.5)
ax.plot(X_xgb_test.index,  y_xgb_test_pred,  label='XGBoost - Test',   color=colors['xgb'], lw=2)
ax.axvline(X_xgb_train.index[-1], color='gray', ls='--', label='Eğitim/Test Ayrımı')
ax.set_title('XGBoost: Gerçek KFE ve Tahminler (2010-2026)', fontsize=14, fontweight='bold')
ax.set_xlabel('Tarih'); ax.set_ylabel('KFE')
ax.legend(); plt.tight_layout()
plt.savefig('grafik_1_xgboost_tahmin.png', dpi=300); plt.close()

# Grafik 2: ARIMAX - Tam Dönem Tahmin
fig, ax = plt.subplots(figsize=(15, 6))
ax.plot(y.index, y.values, label='Gerçek KFE', color=colors['gercek'], lw=2)
ax.plot(X_exog_train.index, y_arimax_train_pred, label='ARIMAX - Eğitim', color=colors['arimax'], alpha=0.6, lw=1.5)
ax.plot(X_exog_test.index,  y_arimax_test_pred,  label='ARIMAX - Test',   color=colors['arimax'], lw=2)
ax.axvline(X_exog_train.index[-1], color='gray', ls='--', label='Eğitim/Test Ayrımı')
ax.set_title('ARIMAX: Gerçek KFE ve Tahminler (2010-2026)', fontsize=14, fontweight='bold')
ax.set_xlabel('Tarih'); ax.set_ylabel('KFE')
ax.legend(); plt.tight_layout()
plt.savefig('grafik_2_arimax_tahmin.png', dpi=300); plt.close()

# Grafik 3: 3 Modelin Test Seti Karşılaştırması
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(y_test.index, y_test.values,       label='Gerçek KFE',           color=colors['gercek'], lw=2, marker='o', ms=3)
ax.plot(X_xgb_test.index,  y_xgb_test_pred,  label=f'XGBoost (R²={xgb_test_m["R2"]:.3f})',     color=colors['xgb'],   lw=2)
ax.plot(X_exog_test.index, y_arimax_test_pred,label=f'ARIMAX (R²={arimax_test_m["R2"]:.3f})',  color=colors['arimax'],lw=2, ls='-.')
ax.plot(X_exog_test.index, y_lr_test_pred,    label=f'Doğrusal Reg. (R²={lr_test_m["R2"]:.3f})', color=colors['lr'],  lw=2, ls='--')
ax.set_title('Test Seti: 3 Model Karşılaştırması', fontsize=14, fontweight='bold')
ax.set_xlabel('Tarih'); ax.set_ylabel('KFE')
ax.legend(); plt.tight_layout()
plt.savefig('grafik_3_model_karsilastirma.png', dpi=300); plt.close()

# Grafik 4: Özellik Önemi (XGBoost)
imp_df = pd.DataFrame({'Özellik': xgb_features, 'Önem': best_xgb.feature_importances_}).sort_values('Önem', ascending=False)
fig, ax = plt.subplots(figsize=(10, 8))
sns.barplot(x='Önem', y='Özellik', data=imp_df.head(15), palette='viridis', ax=ax)
ax.set_title('XGBoost: En Önemli 15 Özellik', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('grafik_4_ozellik_onemi.png', dpi=300); plt.close()

# Grafik 5: Performans Barları (R² karşılaştırması)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
metrics_list = ['R2', 'RMSE', 'MAE']
test_rows = perf_df[perf_df['Set'] == 'Test']
for i, metric in enumerate(metrics_list):
    vals = test_rows[metric].values
    mdls = test_rows['Model'].values
    bar_colors = [colors['xgb'], colors['arimax'], colors['lr']]
    axes[i].bar(mdls, vals, color=bar_colors, width=0.5)
    axes[i].set_title(f'Test Seti - {metric}', fontweight='bold')
    axes[i].tick_params(axis='x', rotation=15)
    for j, v in enumerate(vals):
        axes[i].text(j, v + 0.01 * abs(v), f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
plt.suptitle('3 Model Performans Karşılaştırması (Test Seti)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('grafik_5_performans_barlari.png', dpi=300); plt.close()

print("✅ 5 adet grafik kaydedildi.")

# ============================================================
# GELECEĞİN 6 AY TAHMİNİ - 3 MODEL
# ============================================================
print("\n--- 6 Aylık İleri Tahmin Oluşturuluyor ---")

last_date = df.index[-1]
future_dates = pd.date_range(last_date, periods=7, freq='MS')[1:]

# Son gözlem değerleri
last_kfe  = y.iloc[-1]
last_kfe2 = y.iloc[-2]
last_kfe3 = y.iloc[-3]
last_feats = df[features].iloc[-1].values
last_lag1  = df[features].iloc[-2].values
last_lag2  = df[features].iloc[-3].values

# XGBoost - Özyinelemeli (Recursive) Tahmin
xgb_future = []
kfe_prev = [last_kfe, last_kfe2, last_kfe3]
feat_curr = last_feats.copy()
feat_l1   = last_lag1.copy()
feat_l2   = last_lag2.copy()

for _ in range(6):
    row_data = np.concatenate([feat_curr, feat_l1, feat_l2, [kfe_prev[0], kfe_prev[1], kfe_prev[2]]])
    row_df   = pd.DataFrame([row_data], columns=xgb_features)
    pred_val = best_xgb.predict(row_df)[0]
    xgb_future.append(pred_val)
    kfe_prev = [pred_val, kfe_prev[0], kfe_prev[1]]
    feat_l2  = feat_l1.copy()
    feat_l1  = feat_curr.copy()

# ARIMAX - Forecast (exog için son değerleri sab tut)
exog_future_rows = []
for _ in range(6):
    exog_future_rows.append(np.concatenate([last_feats, last_lag1, last_lag2]))
exog_future_df = pd.DataFrame(exog_future_rows, columns=exog_features, index=future_dates)
arimax_future = arimax_fit.forecast(steps=6, exog=exog_future_df).values

# LR Forecast
lr_future = lr.predict(exog_future_df)

# ============================================================
# EXCEL ÇIKTISI - TAM VERİSETİ
# ============================================================
print("--- Excel Dosyaları Kaydediliyor ---")

# Geçmiş + Test tahminleri (Tüm dönem)
result_df = pd.DataFrame(index=df.index)
result_df['Gercek_KFE'] = y.values

xgb_all  = np.concatenate([y_xgb_train_pred, y_xgb_test_pred])
arx_all  = np.concatenate([y_arimax_train_pred, y_arimax_test_pred])
lr_all   = np.concatenate([y_lr_train_pred, y_lr_test_pred])

result_df['XGBoost_Tahmin']         = xgb_all
result_df['ARIMAX_Tahmin']           = arx_all
result_df['DogrusalRegresyon_Tahmin']= lr_all
result_df['Set'] = ['Egitim'] * len(y_train) + ['Test'] * len(y_test)

# Gelecek 6 Ay
future_df = pd.DataFrame({
    'Gercek_KFE': np.nan,
    'XGBoost_Tahmin': xgb_future,
    'ARIMAX_Tahmin': arimax_future,
    'DogrusalRegresyon_Tahmin': lr_future,
    'Set': 'Gelecek_6Ay'
}, index=future_dates)

final_df = pd.concat([result_df, future_df])
final_df.index.name = 'Tarih'
final_df.reset_index(inplace=True)
final_df.to_excel("model_tahmin_sonuclari.xlsx", index=False)

# Grafik 6: Gelecek 6 Ay Tahmin
fig, ax = plt.subplots(figsize=(15, 6))
# Son 24 gerçek veri
son24 = y.iloc[-24:]
ax.plot(son24.index, son24.values, label='Gerçek KFE (Son 24 Ay)', color=colors['gercek'], lw=2)
ax.plot(future_dates, xgb_future,   label='XGBoost Tahmini',         color=colors['xgb'],    lw=2, marker='o', ms=5)
ax.plot(future_dates, arimax_future, label='ARIMAX Tahmini',          color=colors['arimax'], lw=2, marker='s', ms=5, ls='-.')
ax.plot(future_dates, lr_future,     label='Doğrusal Regresyon Tah.', color=colors['lr'],     lw=2, marker='^', ms=5, ls='--')
ax.axvline(last_date, color='gray', ls=':', label='Tahmin Başlangıcı')
ax.set_title('Gelecek 6 Aylık KFE Tahmini - 3 Model', fontsize=14, fontweight='bold')
ax.set_xlabel('Tarih'); ax.set_ylabel('KFE')
ax.legend(); plt.tight_layout()
plt.savefig('grafik_6_gelecek_tahmin.png', dpi=300); plt.close()

print("\n" + "="*60)
print("  ✅ TÜM İŞLEMLER TAMAMLANDI")
print("="*60)
print("  Kaydedilen Dosyalar:")
print("  📊 ozet_istatistikler.xlsx")
print("  📊 model_performans_metrikleri.xlsx")
print("  📊 model_tahmin_sonuclari.xlsx")
print("  🖼️  grafik_1_xgboost_tahmin.png")
print("  🖼️  grafik_2_arimax_tahmin.png")
print("  🖼️  grafik_3_model_karsilastirma.png")
print("  🖼️  grafik_4_ozellik_onemi.png")
print("  🖼️  grafik_5_performans_barlari.png")
print("  🖼️  grafik_6_gelecek_tahmin.png")
print("="*60)
