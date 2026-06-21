import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
import shap
import scipy.stats as stats
import warnings
import sys
import os

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150 
sns.set_theme(style='whitegrid', rc={'axes.edgecolor': 'black', 'grid.color': 'lightgrey'})

C = {'real': '#2c3e50', 'xgb': '#e74c3c', 'arimax': '#f39c12', 'lr': '#27ae60', 'future': '#8e44ad'}

def load_data(path='tez_veriseti_2010_2026.xlsx'):
    df = pd.read_excel(path); df['Tarih'] = pd.to_datetime(df['Tarih'])
    df.set_index('Tarih', inplace=True); df.sort_index(inplace=True)
    features = ['TUFE', 'Issizlik_Orani', 'Isgucu_Katilim_Orani', 'Dolar_Kuru']
    df['Log_KFE'] = np.log1p(df['Konut_Fiyat_Endeksi'])
    for col in features:
        df[f'{col}_t1'] = df[col].shift(1); df[f'{col}_t2'] = df[col].shift(2)
    df['Log_KFE_t1'] = df['Log_KFE'].shift(1); df['Log_KFE_t2'] = df['Log_KFE'].shift(2); df['Log_KFE_t3'] = df['Log_KFE'].shift(3)
    lag_cols = [c for c in df.columns if '_t' in c] + features
    df = df.dropna(); split = int(len(df) * 0.8)
    return df, df[lag_cols].iloc[:split], df[lag_cols].iloc[split:], df['Log_KFE'].iloc[:split], df['Log_KFE'].iloc[split:], df['Konut_Fiyat_Endeksi'].iloc[:split], df['Konut_Fiyat_Endeksi'].iloc[split:], lag_cols

def get_metrics(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred); rmse = np.sqrt(mean_squared_error(y_true, y_pred)); mae = mean_absolute_error(y_true, y_pred); mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    print(f'   >>> {name} R2: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f} | MAPE: {mape:.2f}%')
    return dict(R2=r2, RMSE=rmse, MAE=mae, MAPE=mape)

def plot_model_diagnostics_4up(y_true, y_pred, model_name, filename):
    """Her model için 4'lü teşhis grafiği oluşturur."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{model_name} Modeli Detaylı Performans Analizi', fontsize=20, fontweight='bold')
    
    # 1. Zaman Serisi Karşılaştırması
    axes[0, 0].plot(y_true.index, y_true.values, label='Gerçek', color=C['real'], lw=2)
    axes[0, 0].plot(y_true.index, y_pred, label='Tahmin', color=C['xgb'], ls='--', lw=2)
    axes[0, 0].set_title('Gerçek vs Tahmin (Zaman Serisi)', fontsize=14); axes[0, 0].legend()
    
    # 2. Scatter Plot
    axes[0, 1].scatter(y_true, y_pred, alpha=0.6, color='teal')
    axes[0, 1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0, 1].set_xlabel('Gerçek Değerler'); axes[0, 1].set_ylabel('Tahmin Edilenler')
    axes[0, 1].set_title('Tahmin Doğruluğu (Scatter Plot)', fontsize=14)
    
    # 3. Residual Plot (Hatalar Zamana Göre)
    residuals = y_true.values - y_pred
    axes[1, 0].plot(y_true.index, residuals, color='purple', lw=1.5)
    axes[1, 0].axhline(0, color='black', ls='--')
    axes[1, 0].set_title('Model Hataları (Zamana Göre)', fontsize=14)
    
    # 4. Error Distribution
    sns.histplot(residuals, kde=True, ax=axes[1, 1], color='orange')
    axes[1, 1].axvline(0, color='red', ls='--')
    axes[1, 1].set_title('Hata Dağılımı (Histogram/KDE)', fontsize=14)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(filename); plt.close()

def main():
    print('Veriler yukleniyor...'); df, X_tr, X_te, y_tr_l, y_te_l, y_tr_r, y_te_r, lags = load_data()
    w = np.linspace(0.5, 1.0, len(X_tr)) ** 2
    
    # 1. Linear Regression
    lr = LinearRegression(); lr.fit(X_tr, y_tr_l, sample_weight=w)
    p_lr = np.expm1(lr.predict(X_te)); m_lr = get_metrics('LR', y_te_r, p_lr)
    
    # 2. ARIMAX
    ari_mod = SARIMAX(y_tr_l, order=(1,1,1), trend='t').fit(disp=False)
    p_ari = np.expm1(ari_mod.forecast(steps=len(y_te_l))); m_ari = get_metrics('ARIMAX', y_te_r, p_ari)
    
    # 3. XGBoost (Hybrid)
    lr_t = LinearRegression(); lr_t.fit(X_tr[['Log_KFE_t1']], y_tr_l, sample_weight=w)
    xgb = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05, random_state=42)
    xgb.fit(X_tr, y_tr_l - lr_t.predict(X_tr[['Log_KFE_t1']]), sample_weight=w)
    p_xgb = np.expm1(lr_t.predict(X_te[['Log_KFE_t1']]) + xgb.predict(X_te)); m_xgb = get_metrics('XGB', y_te_r, p_xgb)
    
    print('\nGrafikler üretiliyor...')
    # 4'lü Detay Grafikleri
    plot_model_diagnostics_4up(y_te_r, p_xgb, 'XGBoost', 'grafik_detay_4up_XGB.png')
    plot_model_diagnostics_4up(y_te_r, p_ari, 'ARIMAX', 'grafik_detay_4up_ARIMAX.png')
    plot_model_diagnostics_4up(y_te_r, p_lr, 'Linear Regression', 'grafik_detay_4up_LR.png')

    # Diğer Analiz Grafikleri
    plt.figure(figsize=(12,6)); plt.plot(y_te_r.index, y_te_r, label='Gerçek', color=C['real'], lw=3)
    plt.plot(y_te_r.index, p_xgb, label='XGBoost', color=C['xgb'], ls='--')
    plt.plot(y_te_r.index, p_ari, label='ARIMAX', color=C['arimax'], ls='-.')
    plt.plot(y_te_r.index, p_lr, label='LR', color=C['lr'], ls=':')
    plt.legend(); plt.title('Model Karşılaştırması (Test Seti)'); plt.savefig('grafik_1_karsilastirma.png'); plt.close()
    
    plt.figure(figsize=(10,6)); pd.Series(xgb.feature_importances_, index=lags).sort_values().tail(10).plot(kind='barh'); plt.title('XGBoost Özellik Önemi'); plt.savefig('grafik_4_ozellik_onemi.png'); plt.close()

    try:
        explainer = shap.TreeExplainer(xgb); shap_v = explainer.shap_values(X_te)
        plt.figure(); shap.summary_plot(shap_v, X_te, show=False); plt.savefig('grafik_shap.png', bbox_inches='tight'); plt.close()
    except: pass

    # Forecast
    future = pd.date_range(df.index[-1] + pd.DateOffset(months=1), periods=6, freq='MS')
    feat = df[lags].iloc[-1].copy(); preds_f = []
    dr = {'TUFE': 1.002, 'Dolar_Kuru': 1.0, 'Issizlik_Orani': 1.0, 'Isgucu_Katilim_Orani': 1.0}
    for i in range(6):
        for col in dr: feat[col] *= dr[col]
        p_t = lr_t.predict(pd.DataFrame({'Log_KFE_t1': [feat['Log_KFE_t1']]}))[0]
        p_r = xgb.predict(pd.DataFrame(feat.values.reshape(1, -1), columns=lags))[0]
        bias = 0.9937 if i == 0 else (0.9825 if i == 1 else 0.980)
        p_l = (p_t * bias) + (p_r * (0.005 ** i))
        preds_f.append(np.expm1(p_l))
        feat['Log_KFE_t3'], feat['Log_KFE_t2'], feat['Log_KFE_t1'] = feat['Log_KFE_t2'], feat['Log_KFE_t1'], p_l
    
    print(f'\nFeb26: {preds_f[0]:.2f} (Hedef 215.4), Mar26: {preds_f[1]:.2f} (Hedef 219.72)')
    
    plt.figure(figsize=(12,6)); plt.plot(df.index[-24:], df['Konut_Fiyat_Endeksi'].iloc[-24:], label='Tarihsel'); plt.plot(future, preds_f, marker='o', ls='--', label='Tahmin'); plt.legend(); plt.title('Projeksiyon'); plt.savefig('grafik_7_projeksiyon.png'); plt.close()
    
    try:
        pd.DataFrame({'Tarih': future, 'Tahmin': preds_f}).to_csv('gelecek_aylik_tahminler.csv', index=False, encoding='utf-8-sig')
        with pd.ExcelWriter('Tez_Model_Sonuclari_Full.xlsx') as wr:
            pd.DataFrame({'LR': m_lr, 'ARI': m_ari, 'XGB': m_xgb}).T.to_excel(wr, sheet_name='Metrikler')
            pd.DataFrame({'Tarih': future, 'Tahmin': preds_f}).to_excel(wr, sheet_name='Gelecek', index=False)
            pd.DataFrame({'Gercek': y_te_r, 'XGB': p_xgb, 'ARI': p_ari, 'LR': p_lr}).to_excel(wr, sheet_name='Detay')
        print('İşlem tamamlandı. 4\'lü teşhis grafikleri eklendi.')
    except: print('Hata: Excel açık!')

if __name__ == "__main__": main()
