# DeepWeeds Yabancı Ot Sınıflandırma (MobileNetV2)

Bu projede **DeepWeeds** veri seti (9 sınıf, 17.509 arazi görüntüsü) üzerinde **MobileNetV2** mimarisi kullanılarak farklı optimizasyon algoritmalarının ve düzenlileştirme (regularization) yaklaşımlarının sınıflandırma başarımı karşılaştırılmıştır.

## Veri Seti ve Deney Kurulumu
- **Veri Bölünmesi:** Ortak `metadata.csv` üzerinden stratifiye **%80 Train (14.007) / %10 Validation (1.751) / %10 Test (1.751)**
- **Ön İşleme:** `224x224` (`Image.BICUBIC`, JPEG kalitesi 95) ve ImageNet normalizasyonu
- **Donanım & Eğitim:** PyTorch + CUDA (AMP Mixed Precision), `seed = 83`, `Batch Size = 16`, `15 Epoch`

---

## Deney Sonuçları ve Karşılaştırma

| Deney | Model | Optimizer | Learning Rate | Batch Size | En İyi Val Loss | Test Accuracy (%) | Balanced Accuracy (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Deney 1 (Baseline)** | MobileNetV2 | SGD (`momentum=0.0`) | `1e-3` | 16 | `0.3750` (Epoch 15) | **%86.92** | **%81.74** |
| **Deney 2** | MobileNetV2 | Adam (`weight_decay=0.0`) | `1e-4` | 16 | `0.2122` (Epoch 5) | **%92.80** | **%90.41** |
| **Deney 3** | MobileNetV2 | Adam (`weight_decay=1e-4`) | `1e-4` | 16 | `0.2104` (Epoch 11) | **%92.52** | **%89.10** |

---

## Eğitim Eğrileri Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`, `wd=0.0`) | Deney 3: Adam (`lr=1e-4`, `wd=1e-4`) |
| :---: | :---: | :---: |
| ![SGD Loss](Grafikler/DeepWeeds_SGD/train_val_loss.png) | ![Adam Loss](Grafikler/DeepWeeds_Adam/train_val_loss.png) | ![Adam WD Loss](Grafikler/DeepWeeds_Adam_WD/train_val_loss.png) |
| ![SGD Accuracy](Grafikler/DeepWeeds_SGD/train_val_accuracy.png) | ![Adam Accuracy](Grafikler/DeepWeeds_Adam/train_val_accuracy.png) | ![Adam WD Accuracy](Grafikler/DeepWeeds_Adam_WD/train_val_accuracy.png) |

---

## Test Confusion Matrix Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`, `wd=0.0`) | Deney 3: Adam (`lr=1e-4`, `wd=1e-4`) |
| :---: | :---: | :---: |
| ![SGD Confusion Matrix](Grafikler/DeepWeeds_SGD/test_confusion_matrix.png) | ![Adam Confusion Matrix](Grafikler/DeepWeeds_Adam/test_confusion_matrix.png) | ![Adam WD Confusion Matrix](Grafikler/DeepWeeds_Adam_WD/test_confusion_matrix.png) |

---

## Bulgular ve Değerlendirme
- **Optimizasyon ve Yakınsama Farkı:** Momentumsuz SGD (`lr=1e-3`) 15 epoch boyunca yavaş ve doğrusal bir düşüş sergilerken, adaptif öğrenme oranına sahip saf Adam (`lr=1e-4`, `weight_decay=0.0`) **5. epoch'ta `0.2122` validation loss** ile en yüksek test başarımına (`%92.80` Test Accuracy, `%90.41` Balanced Accuracy) ulaşmıştır.
- **Sınıf Bazlı İyileşme:** SGD'den saf Adam'a geçişte özellikle `parthenium` (`F1: 0.7962` → `0.9515`), `prickly_acacia` (`F1: 0.7946` → `0.9099`) ve `snake_weed` (`F1: 0.7143` → `0.8286`) sınıflarında belirgin ayrım artışı sağlanmıştır.
- **L2 Weight Decay Etkisi (Deney 3):** `Adam` optimizasyonuna `weight_decay=1e-4` eklendiğinde en düşük validation loss değeri iyileşerek **11. epoch'ta `0.2104`** seviyesine inmiş; model **`%92.52` Test Accuracy** ve **`%89.10` Balanced Accuracy** elde ederek özellikle `parkinsonia` (`F1: 0.9510`), `prickly_acacia` (`F1: 0.9209`) ve `rubber_vine` (`F1: 0.9215`) sınıflarında yüksek tutarlılık göstermiştir.
- **Overfitting Gözlemi:** Hem Deney 2 (`%98.99`) hem de Deney 3 (`%99.13`) eğitimlerinde doğruluk %99 bandına ulaşırken doğrulama kaybının `0.21` civarında plato çizmesi, klasik L2 cezasının tek başına ezberlemeyi tam olarak kıramadığını ve sonraki aşamalarda **AdamW** (decoupled weight decay) ile **Data Augmentation** yaklaşımlarının denenmesi gerektiğini göstermektedir.
