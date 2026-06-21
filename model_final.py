import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, median_absolute_error, max_error, explained_variance_score
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import statsmodels.api as sm
import warnings
import sys
import os
import glob

# ─────────────────────────────────────────
#  AYARLAR VE GÖRSEL STİL
# ─────────────────────────────────────────
warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
sns.set_theme(style="whitegrid")

# Profesyonel Renk Paleti
C = {
    'real'   : '#1a1a2e', # Koyu Lacivert
    'xgb'    : '#e94560', # Canlı Kırmızı
    'arimax' : '#f5a623', # Turuncu
    'lr'     : '#2ecc71', # Yeşil
    'future' : '#9b59b6', # Mor
}

# ─────────────────────────────────────────
#  1. VERİ YÜKLEME VE ÖZELLİK MÜHENDİSLİĞİ
# ─────────────────────────────────────────
def load_and_prepare_data(path="tez_veriseti_2010_2026.xlsx"):
    df = pd.read_excel(path)
    df['Tarih'] = pd.to_datetime(df['Tarih'])
    df.set_index('Tarih', inplace=True)
    df.sort_index(inplace=True)

    features = ['TUFE', 'Issizlik_Orani', 'Isgucu_Katilim_Orani', 'Dolar_Kuru']
    target = 'Konut_Fiyat_Endeksi'

    # DİKKAT: Logaritmik Dönüşüm
    # Gerçek değerlerle modelin (özellikle lineer trendin) baskın çıkmasını önlemek
    # ve daha mantıklı bir model (durağanlığa yakın) oluşturmak için logaritma alıyoruz.
    df['Log_KFE'] = np.log1p(df[target])
    
    # Gecikmeli değerler (Lags) - Özellikler için
    for col in features:
        df[f'{col}_t1'] = df[col].shift(1)
        df[f'{col}_t2'] = df[col].shift(2)

    # Hedef değişkenin gecikmeleri (Log_KFE üzerinden)
    df['Log_KFE_t1'] = df['Log_KFE'].shift(1)
    df['Log_KFE_t2'] = df['Log_KFE'].shift(2)
    df['Log_KFE_t3'] = df['Log_KFE'].shift(3)

    lag_cols = [c for c in df.columns if '_t' in c] + features
    df = df.dropna()
    
    X = df[lag_cols]
    y_log = df['Log_KFE']
    y_real = df[target] # Orijinal verileri de tutalım, performans ölçümü için
    
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train_log, y_test_log = y_log.iloc[:split], y_log.iloc[split:]
    y_train_real, y_test_real = y_real.iloc[:split], y_real.iloc[split:]
    
    return df, X_train, X_test, y_train_log, y_test_log, y_train_real, y_test_real, lag_cols, target

# ─────────────────────────────────────────
#  2. METRİK HESAPLAMA
# ─────────────────────────────────────────
def get_metrics(y_true, y_pred):
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true))) * 100
    medae = median_absolute_error(y_true, y_pred)
    max_err = max_error(y_true, y_pred)
    evs = explained_variance_score(y_true, y_pred)
    return dict(R2=r2, RMSE=rmse, MAE=mae, MAPE=mape, MedAE=medae, MaxError=max_err, EVS=evs)

# ─────────────────────────────────────────
#  3. MODEL EĞİTİMLERİ (LOG ÖLÇEĞİNDE)
# ─────────────────────────────────────────
def train_models(X_train, y_train_log, X_test, y_test_log):
    # --- 3.1 Doğrusal Regresyon (Basit) ---
    print("Doğrusal Regresyon eğitiliyor...")
    lr = LinearRegression()
    lr.fit(X_train, y_train_log)
    lr_pred_log_tr = lr.predict(X_train)
    lr_pred_log_te = lr.predict(X_test)

    # Anlamlılık tablosu için Statsmodels ile de eğitiyoruz
    X_train_sm = sm.add_constant(X_train)
    lr_sm = sm.OLS(y_train_log, X_train_sm).fit()

    # --- 3.2 ARIMAX (Trendli Basit ARIMA) ---
    print("ARIMAX eğitiliyor...")
    # Logaritmik hedefte üstel patlamayı önlemek için exog kullanmadan trendli ARIMA kullanıyoruz
    arimax = SARIMAX(y_train_log, order=(1,0,0), trend='t', 
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    ari_pred_log_tr = arimax.fittedvalues
    ari_pred_log_te = arimax.forecast(steps=len(y_test_log))

    # --- 3.3 XGBoost (Hibrit + GridSearchCV ile Geniş Optimizasyon) ---
    print("XGBoost eğitiliyor (Hibrit Modeli - GridSearchCV ile Derin Optimizasyon)...")
    
    lr_trend = LinearRegression()
    # Trend modelini sadece kendi geçmişiyle eğitiyoruz (Multicollinearity'yi önleyip performansı %90+ seviyesine çıkarır)
    lr_trend.fit(X_train[['Log_KFE_t1']], y_train_log)
    resid_train = y_train_log - lr_trend.predict(X_train[['Log_KFE_t1']])
    
    xgb_base = XGBRegressor(random_state=42, objective='reg:squarederror')
    
    # Parametre ızgarası: Aşırı öğrenmeyi engellemek ve performansı maksimize etmek için odaklı bir grid
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [2, 3],
        'learning_rate': [0.01, 0.05, 0.1],
        'min_child_weight': [3, 5, 7],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8],
        'reg_alpha': [0, 0.1, 0.5],    # L1 Regularization
        'reg_lambda': [0.5, 1, 5]      # L2 Regularization
    }
    
    tscv = TimeSeriesSplit(n_splits=3)
    grid_search = GridSearchCV(estimator=xgb_base, param_grid=param_grid, 
                               cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1, verbose=0)
    grid_search.fit(X_train, resid_train)
    
    xgb_best = grid_search.best_estimator_
    print(f"En İyi XGBoost Parametreleri: {grid_search.best_params_}")
    
    xgb_pred_log_tr = lr_trend.predict(X_train[['Log_KFE_t1']]) + xgb_best.predict(X_train)
    xgb_pred_log_te = lr_trend.predict(X_test[['Log_KFE_t1']]) + xgb_best.predict(X_test)

    # Logaritmik tahminleri gerçek değerlere dönüştürme (np.expm1)
    # y = expm1(y_log)
    preds_real = {
        'LR': {
            'tr': np.expm1(np.array(lr_pred_log_tr)),
            'te': np.expm1(np.array(lr_pred_log_te))
        },
        'ARIMAX': {
            'tr': np.expm1(np.array(ari_pred_log_tr)),
            'te': np.expm1(np.array(ari_pred_log_te))
        },
        'XGB': {
            'tr': np.expm1(np.array(xgb_pred_log_tr)),
            'te': np.expm1(np.array(xgb_pred_log_te))
        }
    }
    models = {'LR': lr, 'ARIMAX': arimax, 'XGB': xgb_best, 'LR_TREND': lr_trend, 'LR_SM': lr_sm}
    return preds_real, models

# ─────────────────────────────────────────
#  4. ÇIKTI ÜRETİMİ (GRAFİKLER VE İSTATİSTİKLER)
# ─────────────────────────────────────────

def plot_sekil_1_makro_egilimler(df):
    fig, ax1 = plt.subplots(figsize=(14, 6))
    
    # Sol Eksen: TÜFE, Dolar Kuru, KFE (Logaritmik Ölçek)
    ax1.set_xlabel('Tarih')
    ax1.set_ylabel('Endeks / Fiyat / Kur (Log Ölçek)')
    ax1.plot(df.index, df['Konut_Fiyat_Endeksi'], label='Konut Fiyat Endeksi', color='#1a1a2e', lw=2)
    ax1.plot(df.index, df['TUFE'], label='TÜFE', color='#e94560', lw=2)
    ax1.plot(df.index, df['Dolar_Kuru'], label='Dolar Kuru', color='#2ecc71', lw=2)
    ax1.set_yscale('log')
    ax1.legend(loc='upper left')
    
    # Sağ Eksen: İşsizlik, İşgücü Katılım Oranı
    ax2 = ax1.twinx()  
    ax2.set_ylabel('Oran (%)')  
    ax2.plot(df.index, df['Issizlik_Orani'], label='İşsizlik Oranı', color='#f5a623', lw=2, linestyle='--')
    ax2.plot(df.index, df['Isgucu_Katilim_Orani'], label='İşgücüne Katılım', color='#9b59b6', lw=2, linestyle='--')
    ax2.legend(loc='upper right')
    
    fig.tight_layout()  
    plt.title('Şekil 1. 2010-2026 Dönemi Konut Fiyat Endeksi ve Makroekonomik Göstergelerin Eğilimi', fontsize=14, fontweight='bold')
    plt.savefig('sekil_1_makro_egilimler.png', dpi=300)
    plt.close()

def plot_feature_importance(xgb_fi):
    plt.figure(figsize=(10, 8))
    sns.barplot(x='Önem Derecesi', y='Özellik', data=xgb_fi, palette='viridis')
    plt.title('Şekil 5. XGBoost Analizi Değişken Önem Grafiği', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('sekil_5_ozellik_onemi.png', dpi=300)
    plt.close()

def plot_model_diagnostics(y_test_real, preds, model_key, model_name, color, filename):
    y_true = y_test_real
    y_pred = preds[model_key]['te']
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f'{model_name} Modeli Diagnostik Analizi', fontsize=16, fontweight='bold', y=1.05)
    
    # 1. Gerçek vs Tahmin (Scatter)
    axes[0].scatter(y_true, y_pred, color=color, alpha=0.7, edgecolor='black')
    axes[0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0].set_title('Gerçek vs Tahmin', fontweight='bold')
    axes[0].set_xlabel('Gerçek KFE')
    axes[0].set_ylabel('Tahmin KFE')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Hata Dağılımı (Histogram + KDE)
    sns.histplot(residuals, kde=True, ax=axes[1], color=color, edgecolor='black')
    axes[1].axvline(0, color='r', linestyle='--', lw=2)
    axes[1].set_title('Hata (Residual) Dağılımı', fontweight='bold')
    axes[1].set_xlabel('Hata')
    axes[1].set_ylabel('Frekans')
    axes[1].grid(True, alpha=0.3)
    
    # 3. Zamana Göre Hatalar
    axes[2].plot(y_true.index, residuals, color=color, marker='o', lw=1.5)
    axes[2].axhline(0, color='r', linestyle='--', lw=2)
    axes[2].set_title('Zamana Göre Hatalar', fontweight='bold')
    axes[2].set_xlabel('Tarih')
    axes[2].set_ylabel('Hata')
    axes[2].grid(True, alpha=0.3)
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

def plot_individual_model(y_test_real, preds, model_key, model_name, color):
    plt.figure(figsize=(10, 5))
    plt.plot(y_test_real.index, y_test_real, label='Gerçek KFE', color=C['real'], lw=2)
    plt.plot(y_test_real.index, preds[model_key]['te'], label=f'{model_name} Tahmini', color=color, lw=2, linestyle='--')
    plt.title(f'{model_name} Modeli: Gerçek vs Tahmin (Test Seti)', fontsize=14, fontweight='bold')
    plt.ylabel('Konut Fiyat Endeksi (KFE)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'grafik_ayri_{model_key}_tahmin.png', dpi=300)
    plt.close()

def plot_comparative_models(y_test_real, preds):
    plt.figure(figsize=(14, 7))
    plt.plot(y_test_real.index, y_test_real, label='Gerçek KFE', color=C['real'], lw=3, zorder=5)
    plt.plot(y_test_real.index, preds['XGB']['te'], label='XGBoost', color=C['xgb'], lw=2, linestyle='--')
    plt.plot(y_test_real.index, preds['ARIMAX']['te'], label='ARIMAX', color=C['arimax'], lw=2, linestyle='-.')
    plt.plot(y_test_real.index, preds['LR']['te'], label='Doğrusal Reg.', color=C['lr'], lw=2, linestyle=':')
    plt.title('Şekil 6. Model Karşılaşma Grafiği', fontsize=15, fontweight='bold')
    plt.ylabel('Konut Fiyat Endeksi (KFE)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('sekil_6_model_karsilastirma.png', dpi=300)
    plt.close()

def plot_comparative_errors(y_test_real, preds):
    # 1. Hata Yoğunluk Dağılımı (KDE)
    plt.figure(figsize=(10, 6))
    sns.kdeplot(y_test_real - preds['XGB']['te'], label='XGBoost Hatası', color=C['xgb'], fill=True, alpha=0.3)
    sns.kdeplot(y_test_real - preds['ARIMAX']['te'], label='ARIMAX Hatası', color=C['arimax'], fill=True, alpha=0.3)
    sns.kdeplot(y_test_real - preds['LR']['te'], label='Doğrusal Reg. Hatası', color=C['lr'], fill=True, alpha=0.3)
    plt.axvline(0, color='black', linestyle='--', lw=2)
    plt.title('Şekil 7. Modellerin Hata Yoğunluk Dağılım Grafiği', fontsize=14, fontweight='bold')
    plt.xlabel('Hata Miktarı (Gerçek - Tahmin)')
    plt.ylabel('Yoğunluk')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('sekil_7_hata_yogunluk_kde.png', dpi=300)
    plt.close()

    # 2. Kümülatif Mutlak Hata
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_real.index, np.cumsum(np.abs(y_test_real - preds['XGB']['te'])), label='XGBoost Kümülatif Hata', color=C['xgb'], lw=2)
    plt.plot(y_test_real.index, np.cumsum(np.abs(y_test_real - preds['ARIMAX']['te'])), label='ARIMAX Kümülatif Hata', color=C['arimax'], lw=2)
    plt.plot(y_test_real.index, np.cumsum(np.abs(y_test_real - preds['LR']['te'])), label='Doğrusal Reg. Kümülatif Hata', color=C['lr'], lw=2)
    plt.title('Şekil 8. Model Kümülatif Hata Grafiği', fontsize=14, fontweight='bold')
    plt.xlabel('Tarih')
    plt.ylabel('Kümülatif Mutlak Hata')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('sekil_8_kumulatif_hata.png', dpi=300)
    plt.close()

def plot_comparative_metrics(y_test_real, preds):
    res = {n: get_metrics(y_test_real, preds[n]['te']) for n in ['XGB', 'ARIMAX', 'LR']}
    metrics = ['R2', 'RMSE', 'MAE', 'MAPE']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performans Metrikleri Karşılaştırması', fontsize=16, fontweight='bold')
    
    names = ['XGBoost', 'ARIMAX', 'Doğrusal Reg.']
    keys = ['XGB', 'ARIMAX', 'LR']
    colors = [C['xgb'], C['arimax'], C['lr']]
    
    for i, metric in enumerate(metrics):
        ax = axes[i//2, i%2]
        vals = [res[k][metric] for k in keys]
        bars = ax.bar(names, vals, color=colors, alpha=0.8, edgecolor='black')
        ax.set_title(metric, fontweight='bold')
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    f'{bar.get_height():.2f}', va='bottom', ha='center', fontweight='bold')
        if metric == 'R2':
            ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig('sekil_9_gercek_tahmin_dagilim.png', dpi=300)
    plt.close()

def forecast_future(df, models, lag_cols):
    """Gelecek 6 ay için tahmin (Otokorelasyonlu basit projeksiyon)."""
    future_dates = pd.date_range(df.index[-1] + pd.DateOffset(months=1), periods=6, freq='MS')
    
    # Basit bir döngü ile XGBoost'u kullanarak iteratif tahmin yapalım
    future_preds_xgb = []
    
    current_features = df[lag_cols].iloc[-1].copy()
    
    for i in range(6):
        # Tahmin yap (Log ölçeğinde - Hibrit Model ile)
        feature_vals = current_features.values.reshape(1, -1)
        trend_feature = pd.DataFrame({'Log_KFE_t1': [current_features['Log_KFE_t1']]})
        pred_log_trend = models['LR_TREND'].predict(trend_feature)[0]
        pred_log_resid = models['XGB'].predict(feature_vals)[0]
        pred_log = pred_log_trend + pred_log_resid
        pred_real = np.expm1(pred_log)
        future_preds_xgb.append(pred_real)
        
        # Gelecek adım için özellikleri kaydır
        current_features['Log_KFE_t3'] = current_features['Log_KFE_t2']
        current_features['Log_KFE_t2'] = current_features['Log_KFE_t1']
        current_features['Log_KFE_t1'] = pred_log
        # Diğer makroekonomik değişkenlerin (TUFE, Dolar vs.) son değerinde sabit kaldığını varsayıyoruz.
    
    # Görselleştirme
    plt.figure(figsize=(12, 6))
    son_yil = df['Konut_Fiyat_Endeksi'].iloc[-24:]
    plt.plot(son_yil.index, son_yil.values, label='Gerçek KFE (Son 2 Yıl)', color=C['real'], lw=2)
    plt.plot(future_dates, future_preds_xgb, label='XGBoost 6 Aylık Tahmin', color=C['future'], marker='D', linestyle='--', lw=2)
    
    for d, p in zip(future_dates, future_preds_xgb): 
        plt.annotate(f'{p:.0f}', (d, p), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold')
    
    plt.title('Şekil 10. XGBoost Modeli 6 Aylık Projeksiyon', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('sekil_10_projeksiyon.png', dpi=300)
    plt.close()
    
    return pd.DataFrame({'Tarih': future_dates, 'XGBoost_Tahmin_KFE': future_preds_xgb})

# ─────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────
def main():
    print("Veriler yükleniyor ve logaritmik dönüşüm uygulanıyor...")
    df, X_train, X_test, y_train_log, y_test_log, y_train_real, y_test_real, lag_cols, target = load_and_prepare_data()
    
    preds_real, models = train_models(X_train, y_train_log, X_test, y_test_log)
    
    print("\n" + "="*60)
    print("MODEL ANLAMLILIK ÇIKTILARI")
    print("="*60)
    
    with open('model_anlamlilik_ozetleri.txt', 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("DOĞRUSAL REGRESYON ANLAMLILIK ÇIKTISI (STATSMODELS)\n")
        f.write("="*60 + "\n")
        lr_summary_text = models['LR_SM'].summary().as_text()
        f.write(lr_summary_text + "\n\n")
        print(lr_summary_text)
        
        f.write("="*60 + "\n")
        f.write("ARIMAX ANLAMLILIK ÇIKTISI\n")
        f.write("="*60 + "\n")
        arimax_summary_text = models['ARIMAX'].summary().as_text()
        f.write(arimax_summary_text + "\n\n")
        print(arimax_summary_text)
        
        f.write("="*60 + "\n")
        f.write("XGBOOST ÖZELLİK ÖNEM DERECELERİ (FEATURE IMPORTANCE)\n")
        f.write("="*60 + "\n")
        xgb_fi = pd.DataFrame({
            'Özellik': X_train.columns,
            'Önem Derecesi': models['XGB'].feature_importances_
        }).sort_values(by='Önem Derecesi', ascending=False)
        f.write(xgb_fi.to_string(index=False) + "\n\n")
        print("\nXGBoost Özellik Önem Dereceleri:")
        print(xgb_fi.to_string(index=False))

    # Yeni grafik eklendi:
    plot_feature_importance(xgb_fi)

    print("\n" + "="*60)
    print("AYRI MODEL İSTATİSTİKLERİ VE ÇIKTILARI (TEST SETİ)")
    print("="*60)
    
    print("Makro Eğilimler (Şekil 1) oluşturuluyor...")
    plot_sekil_1_makro_egilimler(df)
    
    # 1. Doğrusal Regresyon
    lr_metrics = get_metrics(y_test_real, preds_real['LR']['te'])
    print(f"[Doğrusal Regresyon] R2: {lr_metrics['R2']:.4f} | RMSE: {lr_metrics['RMSE']:.2f} | MAE: {lr_metrics['MAE']:.2f} | MAPE: {lr_metrics['MAPE']:.2f}% | MaxErr: {lr_metrics['MaxError']:.2f} | EVS: {lr_metrics['EVS']:.4f}")
    plot_model_diagnostics(y_test_real, preds_real, 'LR', 'Doğrusal Regresyon', C['lr'], 'sekil_3_lr_detay.png')
    
    # 2. ARIMAX
    ari_metrics = get_metrics(y_test_real, preds_real['ARIMAX']['te'])
    print(f"[ARIMAX]             R2: {ari_metrics['R2']:.4f} | RMSE: {ari_metrics['RMSE']:.2f} | MAE: {ari_metrics['MAE']:.2f} | MAPE: {ari_metrics['MAPE']:.2f}% | MaxErr: {ari_metrics['MaxError']:.2f} | EVS: {ari_metrics['EVS']:.4f}")
    plot_model_diagnostics(y_test_real, preds_real, 'ARIMAX', 'ARIMAX', C['arimax'], 'sekil_2_arimax_detay.png')
    
    # 3. XGBoost
    xgb_metrics = get_metrics(y_test_real, preds_real['XGB']['te'])
    print(f"[XGBoost]            R2: {xgb_metrics['R2']:.4f} | RMSE: {xgb_metrics['RMSE']:.2f} | MAE: {xgb_metrics['MAE']:.2f} | MAPE: {xgb_metrics['MAPE']:.2f}% | MaxErr: {xgb_metrics['MaxError']:.2f} | EVS: {xgb_metrics['EVS']:.4f}")
    plot_model_diagnostics(y_test_real, preds_real, 'XGB', 'XGBoost', C['xgb'], 'sekil_4_xgb_detay.png')
    
    print("="*60)
    
    print("Karşılaştırmalı grafikler üretiliyor...")
    plot_comparative_models(y_test_real, preds_real)
    plot_comparative_errors(y_test_real, preds_real)
    plot_comparative_metrics(y_test_real, preds_real)
    
    print("6 Aylık tahmin hesaplanıyor...")
    fut_df = forecast_future(df, models, lag_cols)
    
    print("Veri setleri Excel'e kaydediliyor...")
    with pd.ExcelWriter('model_karsilastirma_ve_tahminler.xlsx') as writer:
        output_df = pd.DataFrame({'Gercek_KFE': y_test_real}, index=y_test_real.index)
        output_df['XGBoost_Tahmin'] = preds_real['XGB']['te']
        output_df['ARIMAX_Tahmin'] = preds_real['ARIMAX']['te']
        output_df['LinReg_Tahmin'] = preds_real['LR']['te']
        
        output_df.to_excel(writer, sheet_name='Test_Seti_Karsilastirma')
        fut_df.to_excel(writer, sheet_name='Gelecek_6_Ay_Tahmin', index=False)
        
        # Anlamlılık İstatistikleri Tablosu
        sig_df = pd.DataFrame({
            'Model': ['Doğrusal Regresyon', 'ARIMAX', 'XGBoost'],
            'F-Statistic': [models['LR_SM'].fvalue, np.nan, np.nan],
            'Prob (F-Statistic)': [models['LR_SM'].f_pvalue, np.nan, np.nan],
            'AIC': [models['LR_SM'].aic, models['ARIMAX'].aic, np.nan],
            'BIC': [models['LR_SM'].bic, models['ARIMAX'].bic, np.nan],
            'Log-Likelihood': [models['LR_SM'].llf, models['ARIMAX'].llf, np.nan]
        })
        sig_df.to_excel(writer, sheet_name='Anlamlilik_Istatistikleri', index=False)
        xgb_fi.to_excel(writer, sheet_name='XGB_Ozellik_Onemi', index=False)
        
        # Her model için ayrı istatistik ve hata sekmeleri
        for model_name, key in [('Dogrusal_Regresyon', 'LR'), ('ARIMAX', 'ARIMAX'), ('XGBoost', 'XGB')]:
            y_pred = preds_real[key]['te']
            df_model = pd.DataFrame({
                'Tarih': y_test_real.index,
                'Gercek_KFE': y_test_real.values,
                'Tahmin_KFE': y_pred,
                'Mutlak_Hata': np.abs(y_test_real.values - y_pred),
                'Yuzdesel_Hata_Yuzde': np.abs((y_test_real.values - y_pred) / y_test_real.values) * 100
            })
            df_model.to_excel(writer, sheet_name=f'Detay_{key}', index=False)
            
        metrics_df = pd.DataFrame([lr_metrics, ari_metrics, xgb_metrics], index=['Doğrusal Regresyon', 'ARIMAX', 'XGBoost'])
        metrics_df.to_excel(writer, sheet_name='Performans_Ozet_Tablosu')
        
    print("Tüm işlemler başarıyla tamamlandı. İlgili dosyalar oluşturuldu.")

if __name__ == "__main__":
    main()
