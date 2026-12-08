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
| **Deney 4** | MobileNetV2 | AdamW (`weight_decay=1e-4`) | `1e-4` | 16 | `0.2198` (Epoch 5) | **%92.06** | **%89.21** |

---

## Eğitim Eğrileri Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`, `wd=0.0`) |
| :---: | :---: |
| ![SGD Loss](Grafikler/DeepWeeds_SGD/train_val_loss.png) | ![Adam Loss](Grafikler/DeepWeeds_Adam/train_val_loss.png) |
| ![SGD Accuracy](Grafikler/DeepWeeds_SGD/train_val_accuracy.png) | ![Adam Accuracy](Grafikler/DeepWeeds_Adam/train_val_accuracy.png) |

| Deney 3: Adam (`lr=1e-4`, `wd=1e-4`) | Deney 4: AdamW (`lr=1e-4`, `wd=1e-4`) |
| :---: | :---: |
| ![Adam WD Loss](Grafikler/DeepWeeds_Adam_WD/train_val_loss.png) | ![AdamW Loss](Grafikler/DeepWeeds_AdamW/train_val_loss.png) |
| ![Adam WD Accuracy](Grafikler/DeepWeeds_Adam_WD/train_val_accuracy.png) | ![AdamW Accuracy](Grafikler/DeepWeeds_AdamW/train_val_accuracy.png) |

---

## Test Confusion Matrix Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`, `wd=0.0`) |
| :---: | :---: |
| ![SGD Confusion Matrix](Grafikler/DeepWeeds_SGD/test_confusion_matrix.png) | ![Adam Confusion Matrix](Grafikler/DeepWeeds_Adam/test_confusion_matrix.png) |

| Deney 3: Adam (`lr=1e-4`, `wd=1e-4`) | Deney 4: AdamW (`lr=1e-4`, `wd=1e-4`) |
| :---: | :---: |
| ![Adam WD Confusion Matrix](Grafikler/DeepWeeds_Adam_WD/test_confusion_matrix.png) | ![AdamW Confusion Matrix](Grafikler/DeepWeeds_AdamW/test_confusion_matrix.png) |

---

## Bulgular ve Değerlendirme
- **Optimizasyon ve Yakınsama Farkı:** Momentumsuz SGD (`lr=1e-3`) 15 epoch boyunca yavaş ve doğrusal bir düşüş sergilerken, adaptif öğrenme oranına sahip saf Adam (`lr=1e-4`, `weight_decay=0.0`) **5. epoch'ta `0.2122` validation loss** ile en yüksek test başarımına (`%92.80` Test Accuracy, `%90.41` Balanced Accuracy) ulaşmıştır.
- **Sınıf Bazlı İyileşme:** SGD'den saf Adam'a geçişte özellikle `parthenium` (`F1: 0.7962` → `0.9515`), `prickly_acacia` (`F1: 0.7946` → `0.9099`) ve `snake_weed` (`F1: 0.7143` → `0.8286`) sınıflarında belirgin ayrım artışı sağlanmıştır.
- **Weight Decay ve AdamW Karşılaştırması (Deney 3 & 4):** `Adam` ile L2 ceza (`%92.52` Acc, `%89.10` Bal Acc) ve ayrıştırılmış ağırlık çürümesi uygulayan `AdamW` (`%92.06` Acc, `%89.21` Bal Acc) birbirine çok yakın genelleme başarımı göstermiştir. `AdamW`, `parthenium` (`F1: 0.9608`) ve `snake_weed` (`F1: 0.8390`) sınıflarında tüm deneyler arasındaki en yüksek F1 skorlarını yakalamıştır.
- **Overfitting Gözlemi:** Augmentation uygulanmayan tüm adaptif deneylerde (Deney 2, 3, 4) eğitim doğruluğunun %99 bandına ulaşmasına karşın doğrulama kaybının 5. epoch civarında plato çizip sonrasında hafif yükselmesi, ağırlık cezalarının tek başına ezberlemeyi durduramadığını ve sonraki aşamada **Data Augmentation** uygulanması gerektiğini kanıtlamaktadır.
