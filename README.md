# 👁️ Diyabetik Retinopati Evre Sınıflandırma Projesi (Diabetic Retinopathy Classification)

Bu proje, göz dibi (fundus) görüntülerinden yararlanarak **Diyabetik Retinopati (DR)** hastalığının evrelerini derin öğrenme yöntemleriyle otomatik olarak sınıflandırmayı amaçlamaktadır. Projede **EfficientNet-B5** mimarisi kullanılmış ve geleneksel **Softmax Çoklu Sınıflandırma** yöntemi ile hastalığın klinik ilerlemesini dikkate alan **Ordinal Sınıflandırma (Sıralı Regresyon)** yöntemi karşılaştırılmıştır.

---

## 📸 Veri Seti Örnekleri ve Klinik Evreler
Projede kullanılan görsellerin klinik evreleri ve uygulanan görüntü ön işleme adımlarının karşılaştırması aşağıda sunulmuştur:

![Diyabetik Retinopati Evreleri Örneği](assets/dataset_examples.png)

*Yukarıdaki görselde, veri setinden seçilen her bir evreye ait orijinal görüntüler (üst satır) ve uygulanan özel ön işleme aşamalarından sonraki halleri (alt satır) sunulmuştur. Ön işleme sayesinde damar tıkanıklıkları, mikroanevrizmalar ve kanamalar belirginleştirilmiştir.*

### 📂 Veri Seti Bilgisi
Bu çalışmada kullanılan veri seti, Kaggle'da düzenlenen **APTOS 2019 Blindness Detection** yarışmasından alınmıştır.
> [!TIP]
> 🔗 **Veri setine ulaşmak ve indirmek için:** [Kaggle - APTOS 2019 Blindness Detection Dataset](https://www.kaggle.com/c/aptos2019-blindness-detection)

---

## 🔬 Proje Mimarisi: YOLO mu yoksa Sınıflandırma mı?
Bu proje bir **Görüntü Sınıflandırma (Image Classification)** projesidir, YOLO (Object Detection) projesi değildir. 
* YOLO nesnelerin konumunu tespit etmek (bounding box çizmek) için kullanılırken, bu projede tüm göz dibi görüntüsü analiz edilerek doğrudan hastanın DR evresi tahmin edilmektedir.
* **Kullanılan Model:** ImageNet ağırlıklarıyla önceden eğitilmiş (pretrained) **EfficientNet-B5** mimarisidir.
* **Giriş Boyutu:** 400x400 piksel, 3 kanal (RGB).
* **Optimizasyon:** Adam Optimizer (öğrenme oranı $5 \times 10^{-5}$ olarak ayarlanmıştır).

---

## 🛠️ Özel Görüntü Ön İşleme (Preprocessing) Hattı
Göz dibi fotoğraflarında aydınlatma farklılıkları, karanlık kenarlar ve düşük kontrast problemleri yaygındır. Bu engelleri aşmak için OpenCV kütüphanesiyle özel bir ön işleme hattı uygulanmıştır:
1. **Kenar Kesme (Contour-based Cropping):** Görüntüdeki siyah arka plan sınırları kontur bulma algoritması ile tespit edilerek, sadece gözün bulunduğu dairesel alan kırpılır.
2. **Yeniden Boyutlandırma:** Görüntüler model girişine uygun olarak $400 \times 400$ boyutuna getirilir.
3. **Contrast Limited Adaptive Histogram Equalization (CLAHE):** LAB renk uzayına geçilerek L (Luminance) kanalına CLAHE uygulanır. Bu sayede kılcal damarlar, kanamalar ve eksudalar (akıntılar) yüksek kontrastla görünür kılınır.
4. **Arka Plan Çıkarma (Background Subtraction):** 3x3 median blur uygulanmış görüntüden 37x37 median blur uygulanmış arka plan çıkarılarak retina üzerindeki lezyonlar daha belirgin hale getirilir.

---

## 📐 Ordinal Sınıflandırma Nedir? (Neden Softmax'ten Farklı?)
Diyabetik Retinopati evreleri ($0$: Normal, $1$: Hafif, $2$: Orta, $3$: Ağır, $4$: Proliferatif) birbirinden bağımsız kategoriler değildir. Hastalık **akümülatif (birikimli)** ilerler:
* $1.$ evreye sahip bir hastada sadece mikroanevrizmalar varken,
* $2.$ evreye geçen bir hastada hafif evre belirtilerine ek olarak kanamalar ve sert eksudalar eklenir,
* $3.$ evrede belirtiler daha da yoğunlaşır ve
* $4.$ evrede (proliferatif) yeni damar oluşumları (neovaskülarizasyon) gözlenir.

Geleneksel **Softmax**, sınıfları birbirinden tamamen bağımsız kabul eder. Örneğin; gerçek evresi $0$ olan bir görüntüye $1$ tahmin etmekle $4$ tahmin etmek arasında Softmax kaybı açısından hiçbir fark yoktur. Ancak tıbbi açıdan $4$ tahmini yapmak çok daha büyük bir hatadır.

### 🔢 Ordinal Encoding Tekniği
Bu durumu çözmek için **Ordinal Encoding** uygulanmıştır. Sınıf etiketleri tekil sayılar (0, 1, 2, 3, 4) yerine şu şekilde ikili (binary) vektörler olarak kodlanır:
* **Evre 0 (Normal):** `[1, 0, 0, 0, 0]`
* **Evre 1 (Hafif):** `[1, 1, 0, 0, 0]`
* **Evre 2 (Orta):** `[1, 1, 1, 0, 0]`
* **Evre 3 (Ağır):** `[1, 1, 1, 1, 0]`
* **Evre 4 (Proliferatif):** `[1, 1, 1, 1, 1]`

Modelin son katmanında `Sigmoid` aktivasyon fonksiyonu kullanılır ve her düğüm ayrı bir soruyu yanıtlar: *"Hastalık evresi en az $i$ mi?"* Kayıp fonksiyonu olarak her bir çıkış düğümü için **Binary Cross Entropy Loss (BCELoss)** hesaplanır. Bu sayede model, uzak sınıflara tahmin yaptığında daha ağır cezalandırılır ve yakın tahminler yapmaya zorlanır (regularization). Tahmin edilen sınıfı geri çözmek için ikili çıktılardaki en büyük $1$ değerinin indeksi alınır (`decode_ordinal`).

---

## 📈 Kod Sürümleri ve Gelişim Aşamaları
Proje, baseline modelden başlayarak adım adım iyileştirilmiştir:

* **`train_pytorch.py` (Temel Versiyon):**
  * Sadece 5 epoch eğitilen, temel ordinal BCELoss kullanan başlangıç kodu.
  * Eğitim/Doğrulama (Train/Val) ayırımı rastgele yapılmıştır (stratify kullanılmamıştır).
  * Kayıt tutma (logging) ve checkpoint mekanizması bulunmamaktadır.
* **`train_pytorch_v2.py`:**
  * Çıktılar `v2` klasöründe organize edilmiştir.
  * Erken durdurma (**EarlyStopping**, patience=8) ve öğrenme oranını düşüren dinamik mekanizma (**ReduceLROnPlateau**) eklenmiştir.
  * Eğitim geçmişi CSV ve JSON formatlarında kaydedilmeye başlanmıştır.
  * En iyi validation doğruluğuna göre model checkpoint'leri kaydedilmiştir.
* **`train_pytorch_v3.py`:**
  * Test kümesi üzerinde değerlendirme eklenmiştir.
  * Kaggle'ın dummy etiketli `sample_submission.csv` dosyası kullanıldığı için test başarısı düşük (~%61) ve yanıltıcı görünmüştür.
* **`train_pytorch_v4.py`:**
  * Test seti hatası düzeltilmiştir. Labeled olan orijinal `train.csv` verisi **%85 Eğitim**, **%7.5 Doğrulama** ve **%7.5 Test** olarak bölünmüştür.
  * Sınıf dengesizliğini gidermek için tüm bölünmeler **stratified (tabakalı)** olarak yapılmıştır.
  * Model temiz bir test kümesinde test edilerek doğru sonuçlar elde edilmiştir.
* **`train_pytorch_v5.py` (Son Karşılaştırma Sürümü):**
  * Projenin zirve noktasıdır. **Ordinal Regression** ile **Geleneksel Softmax** yaklaşımlarını aynı stratified veri bölünmesinde (85/7.5/7.5) kafa kafaya yarıştırır.
  * İki model de ayrı ayrı eğitilir; eğitim geçmişleri, confusion matrix'leri ve sınıf bazlı raporları kaydedilerek kıyaslanır.

---

## 📊 V5 Sonuçları ve Başarım Karşılaştırması

Aynı ön işleme adımları ve aynı veri kümesi üzerinde yapılan karşılaştırma sonuçları şu şekildedir:

| Metrik | Ordinal Yaklaşım (Önerilen) | Softmax (Geleneksel) | Fark / Kazanım |
| :--- | :---: | :---: | :---: |
| **En İyi Epoch** | 8 | 3 | - |
| **En İyi Val Acc** | %95.20 | %82.55 | +%12.65 |
| **Test Kaybı (Loss)** | 0.1480 | 0.5099 | -0.3619 (Daha kararlı) |
| **Test Binary Doğruluğu** | %95.49 | - | - |
| **Test Sınıf Doğruluğu (Class Acc)** | **%82.55** | **%78.91** | **+%3.64** |

### 📈 Eğitim Tarihçesi Karşılaştırması
Aşağıdaki grafikte Ordinal ve Softmax modellerinin validation doğruluğu ve kaybının epoch'lara göre değişimi görülmektedir:

![Ordinal vs Softmax Grafik](assets/comparison_ordinal_vs_softmax.png)

### 📊 Karışıklık Matrisleri (Confusion Matrices) Karşılaştırması
İki yöntemin test kümesindeki sınıf tahmin dağılımları karşılaştırıldığında, Ordinal yaklaşımın gerçek sınıflara çok daha yakın ve köşegen etrafında yoğunlaşmış tahminler ürettiği görülmektedir:

| Ordinal Karışıklık Matrisi (%) | Softmax Karışıklık Matrisi (%) |
| :---: | :---: |
| ![Ordinal CM](assets/confusion_matrix_percentage_ordinal.png) | ![Softmax CM](assets/confusion_matrix_percentage_softmax.png) |

> [!IMPORTANT]
> **Temel Bulgular:**
> 1. **Sınıf Doğruluğu (Class Accuracy):** Ordinal model, ham sınıfların tahmin edilmesinde Softmax'e kıyasla **+%3.64 net doğruluk kazancı** sağlamıştır (%82.55 vs %78.91).
> 2. **Hata Dağılımı:** Softmax modeli evre 0 olan bir hastayı doğrudan evre 3 veya 4 tahmin edebilirken, Ordinal model hatalarını genellikle en yakın sınıfa (örneğin evre 1 ise evre 2) yaparak klinik açıdan çok daha güvenli ve tutarlı bir performans sergilemiştir.

> [!WARNING]
> **⚠️ Önemli Geliştirme Notu (Doğruluk Farkları ve Test Kodu):**
> Projede doğrulama (validation) skorlarının oldukça yüksek çıkmasına rağmen (%95.20), test sınıf doğruluğunun daha düşük seviyede (%82.55) kalması iki ana nedene dayanmaktadır:
> 1. **Metrik Çelişkisi:** Eğitim sırasında loglanan ve %95'e ulaşan doğrulama skoru, 5 boyutlu ikili vektörün her bir elemanı için ayrı ayrı hesaplanan **ikili doğruluktur (binary accuracy)**. Gerçek sınıf doğruluğu (exact class match) hesaplandığında bu oran doğrulama setinde de benzer şekilde düşmektedir.
> 2. **Test Değerlendirme Logic Hataları:** Test kodunun (özellikle veri yükleme, veri büyütme adımları ve tahminlerin geri çözülmesi) tam olarak kararlı çalışmadığı ve test aşamasında mantıksal hatalar barındırabileceği değerlendirilmektedir. Projenin gelecekteki geliştirme aşamalarında **test değerlendirme mantığının yeniden gözden geçirilmesi ve optimize edilmesi** kritik önem taşımaktadır.


---

## 🚀 Projeyi Çalıştırma

### Gerekli Kütüphaneler
Projenin çalışması için gerekli Python paketlerini yükleyin:
```bash
pip install pandas numpy opencv-python matplotlib tqdm efficientnet_pytorch scikit-learn seaborn torch torchvision pillow
```

### Karşılaştırma Eğitimini Başlatma (V5)
Hem Ordinal hem de Softmax modellerini aynı anda eğitip sonuçları kıyaslamak için:
```bash
python train_pytorch_v5.py
```
Eğitim tamamlandığında `v5` ve `assets` klasöründe karşılaştırma grafikleri, test raporları ve karışıklık matrisleri otomatik olarak oluşturulacaktır.
