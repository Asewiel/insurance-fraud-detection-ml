# Agentic AI ile Sigorta Hasarlarında Dolandırıcılık Risk Analizi

## 1. Proje Özeti

Bu projede sigorta hasarlarında dolandırıcılık riskinin tahmin edilmesi
amacıyla LangGraph tabanlı çok ajanlı bir Agentic AI sistemi
geliştirilmiştir.

Sistem üç temel ajandan oluşmaktadır:

- Agent 1 — Data Preprocessing & Feature Engineering
- Agent 2 — Model Building, Cross Validation & Optimization
- Agent 3 — LLM Insight & Executive Reporting

Sistem; veri ön işleme, makine öğrenmesi modellerinin oluşturulması,
model değerlendirmesi, optimizasyon ve sonuçların LLM tarafından
iş dilinde yorumlanması süreçlerini uçtan uca gerçekleştirmektedir.

## 2. Problem Tanımı

Sigorta sektöründe dolandırıcılık vakalarının tespit edilmesi,
hasar yönetimi süreçlerinde önemli bir analiz problemidir.

Bu projede amaç, bir sigorta hasarının dolandırıcılık içerip
içermediğini tahmin eden bir sınıflandırma sistemi geliştirmektir.

Hedef değişken:

**FraudFound_P**

- 0 → Dolandırıcılık bulunmayan hasar
- 1 → Dolandırıcılık bulunan hasar

Veri setinde dolandırıcılık sınıfı azınlık sınıfı olduğu için model
değerlendirmesinde yalnızca Accuracy metriğine odaklanılmamıştır.

## 3. Neden Agentic AI?

Klasik bir makine öğrenmesi pipeline'ından farklı olarak süreç,
uzmanlaşmış ajanların oluşturduğu bir workflow üzerinden
yürütülmektedir.

Agentic AI yaklaşımı ile:

- veri hazırlama,
- model geliştirme,
- model değerlendirme,
- sonuçların yorumlanması

ayrı görevler halinde ele alınmış ve LangGraph üzerinden birbirine
bağlanmıştır.

LLM özellikle görev planlama, sonuçların yorumlanması ve iş
içgörülerinin oluşturulması aşamalarında kullanılmıştır.

## 4. Veri Seti

Kullanılan veri seti:

**fraud_oracle.csv**

Veri setinde:

- **15.420 satır**
- **33 kolon**
- **0 eksik değer**

bulunmaktadır.

Preprocessing sonrasında:

- **15.420 satır**
- **142 model özelliği**
- **0 eksik değer**

elde edilmiştir.

Hedef değişken:

**FraudFound_P**

## 5. Agentic AI Mimarisi

Sistemin temel akışı:

CSV → Agent 1 → Agent 2 → Agent 3 → Final Report

### Agent 1 — Data Preprocessing & Feature Engineering

Agent 1'in görevleri:

- veri yapısının incelenmesi
- gereksiz değişkenlerin çıkarılması
- geçersiz değerlerin ele alınması
- kategorik değişkenlerin encode edilmesi
- modelleme için kullanılabilir veri setinin oluşturulması

### Agent 2 — Model Building & Optimization

Agent 2 tarafından üç sınıflandırma modeli kullanılmıştır:

1. Random Forest
2. XGBoost
3. LightGBM

Değerlendirme metrikleri:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC

Ayrıca 5-Fold Cross Validation uygulanmış ve XGBoost üzerinde
GridSearchCV ile optimizasyon gerçekleştirilmiştir.

### Agent 3 — LLM Insight & Executive Reporting

Agent 3, OpenAI tabanlı LLM kullanarak:

- model performansını yorumlar,
- precision/recall dengesini değerlendirir,
- fraud-risk sonuçlarını yorumlar,
- confusion matrix sonuçlarını açıklar,
- feature importance sonuçlarını yorumlar,
- iş etkilerini değerlendirir,
- öneriler ve sonraki adımları üretir.

## 6. LangGraph Yapısı

Workflow:

START → agent1_preprocessing → agent2_modeling → agent3_reporting → END

LangGraph state içerisinde veri, preprocessing sonuçları,
model sonuçları, cross-validation sonuçları, optimize edilmiş
model sonuçları, confusion matrix, feature importance ve
LLM raporu taşınmaktadır.

## 7. Model Sonuçları

Final model sonuçları:

| Model         |   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |
|:--------------|-----------:|------------:|---------:|-------:|----------:|
| Random Forest |     0.9381 |      0.3500 |   0.0378 | 0.0683 |    0.8244 |
| XGBoost       |     0.8560 |      0.2262 |   0.5784 | 0.3252 |    0.8479 |
| LightGBM      |     0.8470 |      0.1979 |   0.5081 | 0.2848 |    0.8254 |

## 8. 5-Fold Cross Validation

Final cross-validation sonuçları:

| Model         |   CV Accuracy |   CV Precision |   CV Recall |   CV F1 |   CV ROC-AUC |
|:--------------|--------------:|---------------:|------------:|--------:|-------------:|
| Random Forest |        0.9385 |         0.3739 |      0.0401 |  0.0722 |       0.8265 |
| XGBoost       |        0.8523 |         0.2086 |      0.5244 |  0.2982 |       0.8488 |
| LightGBM      |        0.8553 |         0.2053 |      0.4930 |  0.2897 |       0.8345 |

## 9. XGBoost Optimizasyonu

Optimize edilmiş XGBoost'un final test sonuçları:

|   Accuracy |   Precision |   Recall |     F1 |   ROC-AUC |
|-----------:|------------:|---------:|-------:|----------:|
|     0.8071 |      0.1894 |   0.6757 | 0.2959 |    0.8475 |

Optimizasyon sonucunda Recall değeri yükselirken Accuracy ve
Precision değerlerinde düşüş görülmüştür.

Bu sonuç, daha fazla fraud vakasını yakalamaya çalışırken
yanlış pozitif sayısının da artabileceğini göstermektedir.

## 10. Confusion Matrix

Optimize edilmiş XGBoost için final confusion matrix:

| Unnamed: 0   |   Predicted 0 |   Predicted 1 |
|:-------------|--------------:|--------------:|
| Actual 0     |          2364 |           535 |
| Actual 1     |            60 |           125 |

Bu sonuç:

- TN = 2364
- FP = 535
- FN = 60
- TP = 125

olduğunu göstermektedir.

Model 185 gerçek fraud vakasının 125'ini tespit ederken
60 fraud vakasını kaçırmıştır.

## 11. Feature Importance

Optimize edilmiş XGBoost modelinin en yüksek importance değerlerine sahip ilk 15 özelliği:

| Feature                                   |   Importance |
|:------------------------------------------|-------------:|
| categorical__BasePolicy_Liability         |     0.087200 |
| categorical__Fault_Policy Holder          |     0.068721 |
| categorical__Fault_Third Party            |     0.058118 |
| numeric__Deductible                       |     0.028297 |
| categorical__PolicyType_Sedan - Liability |     0.021043 |
| categorical__PolicyType_Sedan - Collision |     0.015127 |
| categorical__BasePolicy_Collision         |     0.011282 |
| categorical__Make_VW                      |     0.010151 |
| numeric__Year                             |     0.010124 |
| categorical__MonthClaimed_Jan             |     0.008973 |
| categorical__AgeOfPolicyHolder_over 65    |     0.008880 |
| categorical__MonthClaimed_Oct             |     0.008830 |
| categorical__AgentType_External           |     0.008572 |
| categorical__Month_Dec                    |     0.008342 |
| categorical__BasePolicy_All Perils        |     0.008201 |

Feature importance değerleri modelin tahminlerindeki katkıyı
gösterir; tek başına nedensel bir ilişki anlamına gelmez.

## 12. İş Etkileri

Dolandırıcılık tespitinde yanlış negatif ve yanlış pozitif
hatalarının operasyonel etkileri farklı olabilir.

Recall değerinin artırılması daha fazla potansiyel fraud vakasının
yakalanmasına yardımcı olabilir.

Bununla birlikte yanlış pozitiflerin artması manuel inceleme
yükünü artırabilir.

Gerçek üretim ortamında classification threshold belirlenirken
operasyonel kapasite ve hata maliyetleri dikkate alınmalıdır.

## 13. LLM Reasoning

Projede LLM üç temel reasoning noktasında kullanılmıştır:

### 1. Görev Planlama

Agent 1, veri yapısını ve preprocessing gereksinimlerini
değerlendirerek modelleme öncesi veri hazırlama planının
oluşturulmasına katkı sağlar.

### 2. Sonuçların Yorumlanması

Agent 3; model metriklerini, cross-validation sonuçlarını,
fraud-risk göstergelerini ve confusion matrix sonuçlarını yorumlar.

### 3. İş İçgörüsü ve Aksiyon

Agent 3, teknik model sonuçlarını iş diline dönüştürerek
öneriler, sınırlamalar ve sonraki adımları üretir.

## 14. Streamlit Uygulaması

Geliştirilen Streamlit uygulamasında:

- CSV dosyası yükleme
- target kolonunun seçilmesi
- Agent workflow durumunun görüntülenmesi
- preprocessing özeti
- model performans tablosu
- model karşılaştırma grafiği
- cross-validation sonuçları
- optimized XGBoost sonuçları
- confusion matrix
- feature importance
- LLM reasoning paneli
- executive report
- sonuçların dışa aktarılması

özellikleri bulunmaktadır.

## 15. Kısıtlar

- Model performansı kullanılan veri setinin kapsamı ve kalitesiyle
  sınırlıdır.
- Fraud sınıfının azınlık sınıfı olması değerlendirmeyi
  zorlaştırmaktadır.
- Feature importance nedensellik anlamına gelmemektedir.
- Classification threshold gerçek operasyon maliyetleri
  dikkate alınarak ayrıca değerlendirilmelidir.
- Daha kapsamlı feature engineering ile model performansı
  geliştirilebilir.

## 16. Gelecek Çalışmalar

Gelecekte:

- daha kapsamlı feature engineering,
- farklı classification threshold değerlerinin denenmesi,
- ensemble yöntemlerinin değerlendirilmesi,
- yeni verilerle modelin yeniden eğitilmesi,
- model monitoring,
- gerçek hasar süreçlerine entegrasyon

çalışmaları gerçekleştirilebilir.

## 17. Sonuç

Bu projede LangGraph kullanılarak üç ajanlı bir Agentic AI sistemi
geliştirilmiştir.

Sistem; veri preprocessing, makine öğrenmesi modelleme ve LLM tabanlı
sonuç yorumlama aşamalarını tek bir workflow içerisinde birleştirmiştir.

Streamlit arayüzü sayesinde veri yükleme, model sonuçlarını
görüntüleme, grafik oluşturma, LLM raporunu inceleme ve sonuçları
dışa aktarma işlemleri kullanıcıya sunulmuştur.

Proje sonucunda Agentic AI yaklaşımının makine öğrenmesi tabanlı
sigorta dolandırıcılığı risk analizinin farklı aşamalarını tek bir
workflow içerisinde birleştirmek için kullanılabileceği gösterilmiştir.