# DeepWeeds Yabancı Ot Sınıflandırma (MobileNetV2)

Bu projede **DeepWeeds** veri seti (9 sınıf, 17.509 arazi görüntüsü) üzerinde **MobileNetV2** mimarisi kullanılarak farklı optimizasyon algoritmalarının sınıflandırma başarımı karşılaştırılmıştır.

## Veri Seti ve Deney Kurulumu
* **Veri Bölünmesi:** Ortak `metadata.csv` üzerinden stratifiye **%80 Train (14.007) / %10 Validation (1.751) / %10 Test (1.751)**
* **Ön İşleme:** `224x224` (`Image.BICUBIC`, JPEG kalitesi 95) ve ImageNet normalizasyonu
* **Donanım & Eğitim:** PyTorch + CUDA (AMP Mixed Precision), `seed = 83`, `Batch Size = 16`, `15 Epoch`

---

## Deney Sonuçları ve Karşılaştırma

| Deney | Model | Optimizer | Learning Rate | Batch Size | En İyi Val Loss | Test Accuracy (%) | Balanced Accuracy (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Deney 1 (Baseline)** | MobileNetV2 | SGD (`momentum=0.0`) | `1e-3` | 16 | `0.3750` (Epoch 15) | **%86.92** | **%81.74** |
| **Deney 2** | MobileNetV2 | Adam (`weight_decay=0.0`) | `1e-4` | 16 | `0.2122` (Epoch 5) | **%92.80** | **%90.41** |

---

## Eğitim Eğrileri Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`) |
| :---: | :---: |
| ![SGD Loss](Grafikler/DeepWeeds_SGD/train_val_loss.png) | ![Adam Loss](Grafikler/DeepWeeds_Adam/train_val_loss.png) |
| ![SGD Accuracy](Grafikler/DeepWeeds_SGD/train_val_accuracy.png) | ![Adam Accuracy](Grafikler/DeepWeeds_Adam/train_val_accuracy.png) |

---

## Test Confusion Matrix Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`) |
| :---: | :---: |
| ![SGD Confusion Matrix](Grafikler/DeepWeeds_SGD/test_confusion_matrix.png) | ![Adam Confusion Matrix](Grafikler/DeepWeeds_Adam/test_confusion_matrix.png) |

---

## Bulgular ve Değerlendirme
* **Optimizasyon ve Yakınsama Farkı:** Momentumsuz SGD (`lr=1e-3`) 15 epoch boyunca yavaş ve doğrusal bir düşüş sergilerken, adaptif öğrenme oranına sahip Adam (`lr=1e-4`) **5. epoch'ta `0.2122` validation loss** ile en iyi genelleme noktasına ulaşmıştır.
* **Balanced Accuracy Artışı:** Adam optimizasyonu ile genel test doğruluğu **%86.92'den %92.80'e** (+5.88 puan), sınıf dengesizliğini hesaba katan Balanced Accuracy ise **%81.74'ten %90.41'e** (+8.67 puan) yükselmiştir.
* **Sınıf Bazlı İyileşme:** Özellikle `parthenium` (`F1: 0.7962` → `0.9515`), `prickly_acacia` (`F1: 0.7946` → `0.9099`) ve `snake_weed` (`F1: 0.7143` → `0.8286`) sınıflarında belirgin ayrım artışı sağlanmıştır.
* **Overfitting Gözlemi:** Adam deneyinde 5. epoch sonrasında eğitim doğruluğu `%98.99` seviyesine çıkarken doğrulama kaybının hafif artışa geçmesi (`0.2122` → `0.2741`), sonraki aşamalarda `weight_decay` veya `Data Augmentation` gibi düzenlileştirme yöntemlerinin faydalı olacağını göstermektedir.
