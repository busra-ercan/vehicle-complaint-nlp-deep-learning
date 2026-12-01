# From Driver Narrative to Faulty System
### NLP Classification of NHTSA Vehicle Complaints & Electrical Failure-Mode Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/busraercan/vehicle-complaint-classifier/blob/main/odev2_ariza_sistemi_nlp.ipynb)

**[English](#english) | [Türkçe](#türkçe)**

---

## English

### Overview
Vehicle owners describe defects to NHTSA (U.S. National Highway Traffic Safety Administration) in free text. This project predicts **which vehicle system** a complaint belongs to from the text alone (10 classes), and adds an **expert-driven analysis of electrical complaints** built on wiring-harness engineering experience and ISO standards.

**Why it matters:** routing thousands of complaints to the right engineering team faster, and spotting fleet-level failure trends early. The model does not replace DTC/CAN diagnostics for a single vehicle. It adds the driver's description as an extra source of information, which helps most for intermittent electrical faults that leave no fault code.

### Data
- **Source:** [NHTSA ODI Complaints, 2020–2024](https://www.nhtsa.gov/nhtsa-datasets-and-apis) (`COMPLAINTS_RECEIVED_2020-2024.zip`). Public U.S. government data; the notebook downloads it automatically.
- **Input:** complaint narrative (`CDESCR`). **Target:** top-level system from `COMPDESC`.
- **10 classes:** Engine, Power Train, Electrical System, Steering, Air Bags, Service Brakes, Structure, Fuel/Propulsion, Visibility/Wiper, Exterior Lighting.
- Only single-system complaints are kept, to avoid ambiguous labels.

### Method
- **Leakage control:** duplicate and conflicting texts removed; recall campaign numbers and system names written in the text removed; overlap checks between splits.
- **Split:** stratified 70% train / 15% validation / 15% test.
- **Models, compared under identical conditions:**
  - Baselines (most frequent class, stratified random)
  - TF-IDF + Logistic Regression
  - TF-IDF (word + character n-grams) + Linear SVM
  - Embedding + Bidirectional LSTM *(required deep learning model)*
  - DistilBERT fine-tuning *(additional model)*
- **Model selection:** macro F1 on the validation set. The test set is used only once, for final reporting.

### Results (test set)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Baseline – most frequent | 0.117 | 0.021 |
| TF-IDF + Logistic Regression | – | 0.893 |
| **TF-IDF (word + char) + Linear SVM** | – | **0.897** |
| Embedding + BiLSTM | – | 0.876 |
| DistilBERT *(selected on validation, F1 0.900)* | 0.895 | 0.896 |

- The top three models are within **0.004** macro F1, so they are **practically equivalent**. The SVM is recommended for deployment because training and inference are far cheaper.
- The BiLSTM brought no gain: systems are mostly described with distinctive keywords (brake, airbag, transmission), which TF-IDF already captures.
- **Easiest class:** Steering (F1 0.966). **Hardest:** Electrical System (F1 0.793).

### Electrical System: Failure-Mode Analysis
**Why is electrical the hardest class?** Its errors are spread across all other systems. An electrical fault shows its **symptom in another system**: a loose connector reaches the driver as "the engine stalled", "the headlights went out" or "the wipers stopped". In the other direction, 5% of engine complaints were predicted as electrical. About 45% of EV complaints are electrical, against about 11% for other vehicles.

**Expert lexicon:** 17,689 electrical complaints were searched with a lexicon of **7 wiring-harness failure modes** and **3 stress factors**, based on ISO 19642, 6722, 8092, 16750-3, 20653, 7637, 11452 and field experience. Relationships were tested with Fisher's exact test.

| Finding | Result |
|---|---|
| Coverage | Only ~18% of complaints match a failure mode; most drivers describe symptoms, not causes |
| Most frequent mode | Intermittent interruption (9.3%); fretting is one possible cause |
| **Method validation** | Rain / car wash → moisture ingress: **9.9×** (n=50, p<0.001). A known physical relationship was recovered from text |
| EV vs. other vehicles | EVs show significantly less insulation/thermal damage (−4.0 pts), moisture ingress (−2.0 pts) and EMI (−1.0 pts), all p<0.001. Partly confounded by vehicle age |
| Expert hypothesis: vibration → wear / interruption | Direction as expected (1.27×) but not significant (n=24, p=0.22); abrasion has only 6 complaints. Complaint text is not enough to test it; field and warranty data are needed |
| Fault codes (DTC) | Only 0.8% of electrical complaints mention a DTC (most frequent: P2138) |

### Limitations & Next Steps
- Label noise: the system is chosen by the person filing the complaint.
- Multi-system complaints were excluded. Next step: **multi-label** classification (sigmoid output + binary cross-entropy).
- DistilBERT was trained on a 40k subset for 2 epochs; full-data training may help.
- Hierarchical subsystem classification (e.g. `ELECTRICAL SYSTEM:WIRING`).
- **Linking complaints to DTC and warranty records by VIN.**

### How to Run
1. Open the notebook with the **Open in Colab** badge above.
2. **Runtime → Change runtime type → T4 GPU** (required for LSTM and DistilBERT).
3. **Runtime → Run all.** The data is downloaded automatically. Total time is about 25–30 minutes on a T4 GPU.

All settings (sample sizes, epochs, enabling/disabling DistilBERT) are in the `AYAR` dictionary at the top. `random_state = 42` throughout.

### Repository Structure
```
├── odev2_ariza_sistemi_nlp.ipynb   # Main notebook (15 sections, Turkish)
└── README.md
```

### Author
**Büşra Ercan** – Automotive R&D engineer (wiring-harness design, 10 years) and data science trainee.
Kaggle: [busraercan](https://www.kaggle.com/busraercan)

---

## Türkçe

### Genel Bakış
Araç sahipleri arızaları NHTSA'ya (ABD Ulusal Karayolu Trafik Güvenliği İdaresi) serbest metinle bildirir. Bu proje, şikayetin **hangi araç sistemine** ait olduğunu yalnızca metinden tahmin eder (10 sınıf). Buna ek olarak kablo demeti mühendisliği deneyimi ve ISO standartlarına dayanan bir **elektrik şikayetleri uzman analizi** içerir.

**Neden önemli:** Binlerce şikayeti doğru mühendislik ekibine daha hızlı yönlendirmek ve filo düzeyindeki arıza eğilimlerini erken fark etmek. Model, tek bir aracın teşhisinde DTC/CAN diyagnozunun yerini almaz. Sürücü anlatımını ek bir bilgi kaynağına dönüştürür. Bu özellikle kod bırakmayan aralıklı elektrik arızalarında işe yarar.

### Veri
- **Kaynak:** [NHTSA ODI Şikayetleri, 2020–2024](https://www.nhtsa.gov/nhtsa-datasets-and-apis) (`COMPLAINTS_RECEIVED_2020-2024.zip`). Kamuya açık ABD devlet verisi; notebook veriyi otomatik indirir.
- **Girdi:** şikayet metni (`CDESCR`). **Hedef:** `COMPDESC` sütunundaki üst düzey sistem.
- **10 sınıf:** Motor, Aktarma organları, Elektrik sistemi, Direksiyon, Hava yastıkları, Frenler, Gövde/yapı, Yakıt/tahrik, Görüş/silecek, Dış aydınlatma.
- Etiket belirsizliğini önlemek için yalnızca tek sisteme ait şikayetler kullanıldı.

### Yöntem
- **Sızıntı kontrolü:** Tekrar eden ve çelişkili metinler çıkarıldı; metinde geçen geri çağırma kampanya numaraları ve sistem adları temizlendi; kümeler arası örtüşme test edildi.
- **Ayırma:** Katmanlı %70 eğitim / %15 doğrulama / %15 test.
- **Aynı koşullarda karşılaştırılan modeller:**
  - Baseline'lar (en sık sınıf, katmanlı rastgele)
  - TF-IDF + Logistic Regression
  - TF-IDF (kelime + karakter n-gram) + Linear SVM
  - Embedding + Çift yönlü LSTM *(ödevde istenen derin öğrenme modeli)*
  - DistilBERT ince ayarı *(ek model)*
- **Model seçimi:** Doğrulama kümesinde makro F1. Test kümesi yalnızca bir kez, son raporlama için kullanıldı.

### Sonuçlar (test kümesi)

| Model | Accuracy | Makro F1 |
|---|---|---|
| Baseline – en sık sınıf | 0,117 | 0,021 |
| TF-IDF + Logistic Regression | – | 0,893 |
| **TF-IDF (kelime + karakter) + Linear SVM** | – | **0,897** |
| Embedding + BiLSTM | – | 0,876 |
| DistilBERT *(doğrulamada seçildi, F1 0,900)* | 0,895 | 0,896 |

- En iyi üç model arasındaki makro F1 farkı yalnızca **0,004**, yani modeller **pratikte eşdeğer**. Eğitim ve tahmin maliyeti çok daha düşük olan SVM gerçek kullanım için önerilir.
- BiLSTM ek kazanç sağlamadı: Sistemler çoğunlukla ayırt edici anahtar kelimelerle (brake, airbag, transmission) anlatılıyor ve TF-IDF bunları zaten yakalıyor.
- **En kolay sınıf:** Direksiyon (F1 0,966). **En zor:** Elektrik sistemi (F1 0,793).

### Elektrik Sistemi: Arıza Modu Analizi
**Elektrik neden en zor sınıf?** Hataları tüm diğer sistemlere dağılıyor. Elektrik arızası **belirtisini başka bir sistemde gösterir**: Gevşek bir konnektör sürücüye "motor stop etti", "farlar söndü" ya da "silecek durdu" diye yansır. Ters yönde de motor şikayetlerinin %5'i elektrik olarak tahmin edildi. EV şikayetlerinin yaklaşık %45'i elektrik sistemine aitken, diğer araçlarda bu oran yaklaşık %11.

**Uzman sözlüğü:** 17.689 elektrik şikayeti, ISO 19642, 6722, 8092, 16750-3, 20653, 7637, 11452 standartlarına ve saha deneyimine dayanan **7 kablo demeti arıza modu** ve **3 stres faktörü** içeren bir sözlükle tarandı. İlişkiler Fisher kesin testiyle sınandı.

| Bulgu | Sonuç |
|---|---|
| Kapsam | Şikayetlerin yalnızca ~%18'i bir arıza moduyla eşleşiyor; sürücülerin çoğu nedeni değil belirtiyi anlatıyor |
| En sık mod | Aralıklı kesinti (%9,3); fretting olası nedenlerden biri |
| **Yöntemin doğrulanması** | Yağış / araç yıkama → nem girişi: **9,9 kat** (n=50, p<0,001). Bilinen bir fiziksel ilişki metinden yeniden bulundu |
| EV ve diğer araçlar | EV'lerde yalıtım/ısıl hasar (−4,0 puan), nem girişi (−2,0 puan) ve EMI (−1,0 puan) anlamlı olarak daha az, hepsi p<0,001. Kısmen araç yaşından etkilenmiş olabilir |
| Uzman hipotezi: titreşim → aşınma / kesinti | Yön beklendiği gibi (1,27 kat) ama anlamlı değil (n=24, p=0,22); sürtünme için yalnızca 6 şikayet var. Şikayet metni bu hipotezi test etmeye yetmiyor; saha ve garanti verisi gerekli |
| Arıza kodları (DTC) | Elektrik şikayetlerinin yalnızca %0,8'inde DTC geçiyor (en sık: P2138) |

### Sınırlılıklar ve Sonraki Adımlar
- Etiket gürültüsü: Sistemi şikayeti giren kişi seçiyor.
- Birden fazla sistemi anlatan şikayetler çıkarıldı. Sonraki adım: **çok etiketli** sınıflandırma (sigmoid çıkış + binary cross-entropy).
- DistilBERT 40 bin örneklik alt kümeyle 2 epoch eğitildi; tüm veriyle eğitim sonucu iyileştirebilir.
- Alt sistem düzeyinde hiyerarşik sınıflandırma (ör. `ELECTRICAL SYSTEM:WIRING`).
- **Şikayetlerin VIN üzerinden DTC ve garanti kayıtlarıyla birleştirilmesi.**

### Nasıl Çalıştırılır
1. Notebook'u yukarıdaki **Open in Colab** rozetiyle aç.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU** (LSTM ve DistilBERT için gerekli).
3. **Çalışma zamanı → Tümünü çalıştır.** Veri otomatik indirilir. T4 GPU ile toplam süre yaklaşık 25–30 dakika.

Tüm ayarlar (örneklem boyutları, epoch sayısı, DistilBERT'i açma/kapama) en baştaki `AYAR` sözlüğünde. Her yerde `random_state = 42`.

### Depo Yapısı
```
├── odev2_ariza_sistemi_nlp.ipynb   # Ana notebook (15 bölüm, Türkçe)
└── README.md
```

### Yazar
**Büşra Ercan** – Otomotiv Ar-Ge mühendisi (kablo demeti tasarımı, 10 yıl) ve veri bilimi eğitimi katılımcısı.
Kaggle: [busraercan](https://www.kaggle.com/busraercan)
