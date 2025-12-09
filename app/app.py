import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt

# --- AYARLAR ---
st.set_page_config(page_title="Fraud Dedektifi", page_icon="🕵️‍♀️", layout="wide")

# --- MODEL VE SCALER YÜKLEME ---
@st.cache_resource
def load_models():
    try:
        # Dosya yollarına dikkat! Aynı klasörde olduklarını varsayıyoruz.
        model = joblib.load('fraud_model_rf.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("Model dosyaları (pkl) bulunamadı! Lütfen aynı klasörde olduklarından emin olun.")
        return None, None

model, scaler = load_models()

# --- BAŞLIK ---
st.title("🕵️‍♀️ Kredi Kartı Dolandırıcılık Tespiti")
st.markdown("""
**Hoşgeldiniz!** Bu uygulama, makine öğrenmesi modeli kullanarak işlemleri analiz eder.
Model Başarısı: **%89 Recall** (Hırsızları Yakalama Oranı)
""")

# --- YAN MENÜ ---
st.sidebar.header("İşlem Girişi")
secim = st.sidebar.radio("Yöntem Seç:", ["Rastgele Örnek (Test Verisinden)", "Manuel Giriş"])

# Veri Yükleme (Cache ile hızlandırılmış)
@st.cache_data
def load_data():
    try:
        # Eğer app.py notebooks klasöründeyse ve data bir üstteyse: '../data/creditcard.csv'
        # Eğer aynı yerdelerse: 'creditcard.csv'
        # Garanti olsun diye önce aynı yeri deniyoruz, yoksa yukarı bakıyoruz.
        try:
            return pd.read_csv('creditcard.csv')
        except:
            return pd.read_csv('../data/creditcard.csv')
    except:
        return None

df = load_data()

# Değişkenleri tanımla (Default değerler)
amount = 0.0
time_val = 0.0
v_values = np.zeros(28)
gercek_durum = None

if secim == "Rastgele Örnek (Test Verisinden)" and df is not None:
    if st.sidebar.button("🎲 Rastgele Getir"):
        idx = np.random.randint(0, len(df))
        sample = df.iloc[idx]
        st.session_state['sample'] = sample

    if 'sample' in st.session_state:
        sample = st.session_state['sample']
        amount = sample['Amount']
        time_val = sample['Time']
        v_values = sample.drop(['Time', 'Amount', 'Class']).values
        gercek_durum = sample['Class']
        st.sidebar.success("Veri Çekildi! Analiz Butonuna Basın.")
elif secim == "Rastgele Örnek (Test Verisinden)" and df is None:
    st.sidebar.error("Veri seti (csv) bulunamadı.")
else:
    # Manuel
    amount = st.sidebar.number_input("Tutar ($)", min_value=0.0, value=100.0)
    time_val = st.sidebar.number_input("Zaman (Sn)", min_value=0.0, value=500.0)
    st.sidebar.info("V1-V28 değerleri varsayılan 0 alındı.")


# --- ANA EKRAN ---
col1, col2, col3 = st.columns(3)
col1.metric("Tutar", f"${amount:.2f}")
col2.metric("Zaman", f"{time_val:.0f}")
if gercek_durum is not None:
    durum_text = "🚨 FRAUD" if gercek_durum == 1 else "✅ NORMAL"
    col3.metric("Gerçek Etiket", durum_text)

if st.button("🔍 ANALİZ ET (Modeli Çalıştır)"):
    if model and scaler:
        # 1. Veriyi Hazırla (Eğitim sırasına uygun olmalı)
        # Varsayım: Scaled_Amount, Scaled_Time, V1...V28
        
        # Scale et
        to_scale = pd.DataFrame([[amount, time_val]], columns=['Amount', 'Time']) 
        # Not: Sütun isimleri eğitimdeki scaler ile aynı olmalı
        
        try:
            scaled_vals = scaler.transform(to_scale)[0] # [scaled_amount, scaled_time]
            
            # Birleştir
            # Eğitimde: df.insert(0, 'scaled_amount')... yapmıştık. Yani başa eklemiştik.
            final_input = np.concatenate([scaled_vals, v_values]).reshape(1, -1)
            
            # Tahmin
            proba = model.predict_proba(final_input)[0][1]
            threshold = 0.10 # Bizim hassas eşik
            
            st.divider()
            c1, c2 = st.columns(2)
            
            c1.write(f"Dolandırıcılık İhtimali: **%{proba*100:.2f}**")
            c1.progress(proba)
            
            with c2:
                if proba > threshold:
                    st.error("🚨 TESPİT: BU BİR DOLANDIRICILIK!")
                else:
                    st.success("✅ TESPİT: GÜVENLİ İŞLEM")
                    
        except Exception as e:
            st.error(f"Hata oluştu: {e}")
            st.warning("İpucu: Scaler'ın beklediği sütun sırası veya isimleri uyuşmuyor olabilir.")
