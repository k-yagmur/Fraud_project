# 🕵️‍♀️ Credit Card Fraud Detection (Kredi Kartı Dolandırıcılık Tespiti)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Library](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit-red)

## 📖 Proje Hakkında (Executive Summary)

Bu proje, bankacılık sektöründe kritik bir problem olan **Kredi Kartı Dolandırıcılığı (Fraud)** işlemlerini tespit etmek amacıyla geliştirilmiş uçtan uca bir Makine Öğrenmesi (Machine Learning) projesidir.

**İş Problemi:**
Bankalar için bir dolandırıcılık işlemini kaçırmanın maliyeti (örneğin 20.000 TL), şüpheli bir işlemi teyit etmek için müşteriyi aramanın operasyonel maliyetinden (örneğin 10 TL) çok daha yüksektir.

**Hedef:**
Bu nedenle modelimizin önceliği, dolandırıcıları kaçırmamak (**Yüksek Recall**) üzerine kurulmuştur. Yanlış alarm (False Positive) oranı kabul edilebilir sınırlar içinde tutularak, dolandırıcılık yakalama başarısı maksimize edilmiştir.

---

## 📊 Veri Seti

Projede kullanılan veri seti, Eylül 2013'te Avrupalı kart sahipleri tarafından yapılan işlemleri içermektedir.
* **Kaynak:** [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
* **Boyut:** 284,807 işlem.
* **Özellikler:** Gizlilik nedeniyle `V1`'den `V28`'e kadar olan özellikler PCA (Principal Component Analysis) ile dönüştürülmüştür. Sadece `Time` (Zaman) ve `Amount` (Tutar) orijinal halindedir.
* **Veri Özelliği** Veri seti aşırı dengesizdir (**Imbalanced**). İşlemlerin sadece **%0.172**'si dolandırıcılıktır.

---

## 🛠️ Yöntem

Bu projede aşağıdaki adımlar izlenmiştir:

1.  **Exploratory Data Analysis (EDA):**
    * Veri dengesizliğinin görselleştirilmesi.
    * `Time` ve `Amount` değişkenlerinin dolandırıcılık ile ilişkisinin analizi.
    * Dolandırıcıları ele veren "gizli" PCA özelliklerinin (V14, V17 vb.) tespiti.

2.  **Veri Ön İşleme (Preprocessing):**
    * **Data Leakage Önlemi:** Veri seti Train/Test olarak ayrıldıktan sonra işlem yapıldı.
    * **Scaling:** `RobustScaler` kullanılarak `Amount` ve `Time` değişkenlerindeki aykırı değerlerin (Outliers) etkisi azaltıldı.
    * **Undersampling:** Sadece eğitim setindeki (Train set) çoğunluk sınıfı azaltılarak modelin dolandırıcılığı öğrenmesi sağlandı.

3.  **Modelleme:**
    * **Baseline:** Logistic Regression.
    * **Final Model:** Random Forest Classifier.
    * **Threshold Tuning:** Varsayılan %50 eşik değeri yerine, dolandırıcıları daha hassas yakalamak için eşik değeri **%10 (0.10)** seviyesine çekildi.

4.  **Deployment:**
    * Eğitilen model `Streamlit` kullanılarak interaktif bir web uygulamasına dönüştürüldü.

---

## 📈 Sonuçlar (Model Performansı)

Test seti (gerçek dünya verisi - dengesiz) üzerinde elde edilen sonuçlar:

| Metric | Değer | Açıklama |
| :--- | :--- | :--- |
| **Recall (Duyarlılık)** | **0.89** | Dolandırıcıların %89'u başarıyla yakalandı. |
| **Precision** | **0.72** | Alarm verilen işlemlerin %72'si gerçekten dolandırıcıydı. |
| **Accuracy** | **0.99** | Genel doğruluk (Dengesiz veride yanıltıcı olabilir, Recall'a odaklandık). |

**İşletme Etkisi:**
Modelimiz, test setindeki 98 dolandırıcılık vakasının **87 tanesini** yakalamayı başarmıştır.

---

## 📁 Proje Yapısı

```
Fraud_project/
├── notebooks/
│   ├── EDA.ipynb               # Keşifsel analiz, ön işleme ve modelleme (ana not defteri)
│   ├── EDA_ilk_surum.ipynb     # Analizin ilk sürümü
│   ├── grafik_tutar_analizi.png
│   └── korelasyon_cubuk_grafigi.png
├── app/
│   ├── app.py                  # Streamlit uygulaması
│   ├── fraud_model_rf.pkl      # Eğitilmiş Random Forest modeli
│   └── scaler.pkl              # RobustScaler
├── requirements.txt
└── README.md
```

## ▶️ Çalıştırma

1. Veri setini [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) üzerinden indirip `creditcard.csv` dosyasını proje kökünde bir `data/` klasörüne koyun: `data/creditcard.csv` (dosya büyük olduğu için repoya eklenmedi).
2. Bağımlılıkları kurun ve uygulamayı başlatın:

```bash
pip install -r requirements.txt
cd app
streamlit run app.py
```

## 💡 Öğrenme Çıktıları

- **Metrik seçimi:** Recall, precision ve accuracy değerlerinin hepsinin her zaman yüksek olmasını beklemek doğru bir yaklaşım değil; doğru kombinasyon iş hedefine göre seçilir.
- **Dengesiz veri:** Bankacılık verisinde SMOTE ve undersampling gibi tekniklerin ne zaman tercih edilip ne zaman edilmediği.
- **Modeli canlıya almak:** Bir modelin Streamlit ile kullanılabilir bir uygulamaya dönüştürülmesi ve bu sürecin teknik adımları.
- **Yeni bir alanın verisini anlamak:** Yabancı olduğum bir sektörün veri yapısını ve çok boyutlu, anonimleştirilmiş (PCA) veriyi yorumlamak.

## 📝 Not

Bu proje öğrenme odaklıdır ve gerçek sektör verisinin bir simülasyonu olarak tasarlandı. Kodu yazarken yapay zekâ destekli kodlama araçlarından bilinçli olarak yararlandım; amacım, sektörde yaygınlaşan bu çalışma biçimini öğrenme sürecimin bir parçası hâline getirmekti.

🔗 Projenin vaka çalışması: [k-yagmur.github.io/projeler/dolandiricilik-tespiti](https://k-yagmur.github.io/projeler/dolandiricilik-tespiti/)
