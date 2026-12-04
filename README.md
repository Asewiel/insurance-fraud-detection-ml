# Agentic AI – Sigorta Dolandırıcılığı Tespiti

## Proje Hakkında

Bu proje, araç sigortası hasar başvurularında dolandırıcılık tespiti amacıyla makine öğrenmesi ve çoklu yapay zekâ ajanları kullanılarak geliştirilmiştir.

Proje, üç farklı yapay zekâ ajanının koordineli çalışmasıyla veri ön işleme, model oluşturma ve optimizasyon, yapay zekâ destekli analiz ve yönetici raporlaması süreçlerini gerçekleştirir.

## Kullanılan Teknolojiler

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- LightGBM
- LangGraph
- LangChain
- OpenAI API
- Streamlit
- Plotly, Matplotlib, Seaborn

## Proje Mimarisi

Proje üç temel ajandan oluşmaktadır:

1. **Veri Ön İşleme Ajanı:** Veri setini analiz eder ve modelleme için hazırlar.
2. **Modelleme Ajanı:** Makine öğrenmesi modellerini eğitir, değerlendirir ve optimizasyon gerçekleştirir.
3. **LLM Analiz Ajanı:** Model sonuçlarını yorumlayarak yönetici raporu oluşturur.

## Makine Öğrenmesi Modelleri

- Random Forest
- XGBoost
- LightGBM

## Veri Seti

- Kaynak: Kaggle – Vehicle Insurance Claim Fraud Detection
- Hazırlayan: Shivam Bansal
- Lisans: CC0 – Public Domain
- Hedef değişken: `FraudFound_P`

Veri seti `data/fraud_oracle.csv` konumunda bulunmalıdır.

## Kurulum

Projeyi bilgisayarınıza indirdikten sonra gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

## API Anahtarı Ayarları

OpenAI API anahtarınızı `.streamlit/secrets.toml` dosyasına aşağıdaki formatta tanımlayın:

```toml
OPENAI_API_KEY = "YOUR_OPENAI_API_KEY"
```

Örnek yapılandırma dosyası `.streamlit/secrets.toml.example` içerisinde bulunmaktadır.

**Önemli:** Gerçek API anahtarınızı GitHub üzerinde paylaşmayın.

## Uygulamayı Çalıştırma

Proje ana dizininde aşağıdaki komutu çalıştırın:

```bash
streamlit run app.py
```

Uygulama tarayıcıda açıldıktan sonra veri setini yükleyerek dolandırıcılık tespit sürecini başlatabilirsiniz.