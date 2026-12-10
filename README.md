# DeepWeeds Yabancı Ot Sınıflandırma (MobileNetV2)

Bu projede **DeepWeeds** veri seti (9 sınıf, 17.509 arazi görüntüsü) üzerinde **MobileNetV2** mimarisi kullanılarak farklı optimizasyon algoritmalarının, ağırlık çürümesi (weight decay) parametrelerinin, veri artırma (Data Augmentation) tekniklerinin, Dropout düzenlileştirmesinin ve `ReduceLROnPlateau` öğrenme oranı zamanlayıcısının sınıflandırma başarımı karşılaştırılmıştır.

## Veri Seti ve Deney Kurulumu
- **Veri Bölünmesi:** Ortak `metadata.csv` üzerinden stratifiye **%80 Train (14.007) / %10 Validation (1.751) / %10 Test (1.751)**
- **Ön İşleme:** `224x224` (`Image.BICUBIC`, JPEG kalitesi 95) ve ImageNet normalizasyonu
- **Donanım & Eğitim:** PyTorch + CUDA (AMP Mixed Precision), `seed = 83`, `Batch Size = 16`, `20 Epoch`

---

## Deney Sonuçları ve Karşılaştırma

| Deney | Model | Optimizer / Ayarlar | Learning Rate | Augmentation | En İyi Val Loss | Test Accuracy (%) | Balanced Accuracy (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Deney 1 (Baseline)** | MobileNetV2 | SGD (`momentum=0.0`) | `1e-3` | Yok | `0.3054` (Epoch 20) | **%89.15** | **%84.30** |
| **Deney 2** | MobileNetV2 | Adam (`weight_decay=0.0`) | `1e-5` | Yok | `0.2535` (Epoch 20) | **%91.21** | **%88.33** |
| **Deney 3** | MobileNetV2 | Adam (`weight_decay=1e-4`) | `1e-5` | Yok | `0.2556` (Epoch 20) | **%91.60** | **%88.48** |
| **Deney 4** | MobileNetV2 | AdamW (`weight_decay=1e-4`) | `1e-5` | Yok | `0.2535` (Epoch 20) | **%91.21** | **%88.33** |
| **Deney 5** | MobileNetV2 | Adam (`weight_decay=1e-4`) | `5e-5` | Var | `0.1466` (Epoch 18) | **%94.86** | **%93.49** |
| **Deney 6 (En İyi)** | MobileNetV2 | Adam (`wd=1e-4`) + Dropout (`0.4`) + `ReduceLROnPlateau` | `1e-4` (→ `2.5e-5`) | Var | **`0.1402`** (Epoch 20) | **%95.20** | **%93.68** |

---

## Eğitim Eğrileri Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-5`, `wd=0.0`) |
| :---: | :---: |
| ![SGD Loss](Grafikler/DeepWeeds_SGD/train_val_loss.png) | ![Adam Loss](Grafikler/DeepWeeds_Adam/train_val_loss.png) |
| ![SGD Accuracy](Grafikler/DeepWeeds_SGD/train_val_accuracy.png) | ![Adam Accuracy](Grafikler/DeepWeeds_Adam/train_val_accuracy.png) |

| Deney 3: Adam (`lr=1e-5`, `wd=1e-4`) | Deney 4: AdamW (`lr=1e-5`, `wd=1e-4`) |
| :---: | :---: |
| ![Adam WD Loss](Grafikler/DeepWeeds_Adam_WD/train_val_loss.png) | ![AdamW Loss](Grafikler/DeepWeeds_AdamW/train_val_loss.png) |
| ![Adam WD Accuracy](Grafikler/DeepWeeds_Adam_WD/train_val_accuracy.png) | ![AdamW Accuracy](Grafikler/DeepWeeds_AdamW/train_val_accuracy.png) |

| Deney 5: Adam + WD (`1e-4`) + Data Augmentation | Deney 6: Adam + WD (`1e-4`) + Aug + Dropout (`0.4`) + Plateau |
| :---: | :---: |
| ![Adam WD Aug Loss](Grafikler/DeepWeeds_Adam_WD_Aug/train_val_loss.png) | ![Adam WD Aug Drop Plateau Loss](Grafikler/DeepWeeds_Adam_WD_Aug_Drop04_Plateau/train_val_loss.png) |
| ![Adam WD Aug Accuracy](Grafikler/DeepWeeds_Adam_WD_Aug/train_val_accuracy.png) | ![Adam WD Aug Drop Plateau Accuracy](Grafikler/DeepWeeds_Adam_WD_Aug_Drop04_Plateau/train_val_accuracy.png) |

---

## Test Confusion Matrix Karşılaştırması

| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-5`, `wd=0.0`) |
| :---: | :---: |
| ![SGD Confusion Matrix](Grafikler/DeepWeeds_SGD/test_confusion_matrix.png) | ![Adam Confusion Matrix](Grafikler/DeepWeeds_Adam/test_confusion_matrix.png) |

| Deney 3: Adam (`lr=1e-5`, `wd=1e-4`) | Deney 4: AdamW (`lr=1e-5`, `wd=1e-4`) |
| :---: | :---: |
| ![Adam WD Confusion Matrix](Grafikler/DeepWeeds_Adam_WD/test_confusion_matrix.png) | ![AdamW Confusion Matrix](Grafikler/DeepWeeds_AdamW/test_confusion_matrix.png) |

| Deney 5: Adam + WD (`1e-4`) + Data Augmentation | Deney 6: Adam + WD (`1e-4`) + Aug + Dropout (`0.4`) + Plateau |
| :---: | :---: |
| ![Adam WD Aug Confusion Matrix](Grafikler/DeepWeeds_Adam_WD_Aug/test_confusion_matrix.png) | ![Adam WD Aug Drop Plateau Confusion Matrix](Grafikler/DeepWeeds_Adam_WD_Aug_Drop04_Plateau/test_confusion_matrix.png) |

---

## Bulgular ve Değerlendirme
- **Optimizasyon ve Yakınsama Farkı:** Momentumsuz SGD (`lr=1e-3`) 20 epoch boyunca doğrusal ve kararlı bir düşüş sergileyerek `0.3054` validation loss ve `%89.15` Test Accuracy elde ederken, adaptif öğrenme oranına sahip saf Adam (`lr=1e-5`, `weight_decay=0.0`) aşırı uyum (overfitting) göstermeden 20. epoch sonunda `0.2535` validation loss, `%91.21` Test Accuracy ve `%88.33` Balanced Accuracy seviyesine ulaşmıştır.
- **Weight Decay ve AdamW Karşılaştırması (Deney 3 & 4):** `lr=1e-5` ve `weight_decay=1e-4` ile 20 epoch eğitilen `Adam + L2` düzenlileştirmesi aşırı uyumu engelleyerek Test Accuracy değerini **`%91.60`** seviyesine yükseltmiştir. `lr=1e-5` ile 20 epoch eğitilen `AdamW` ise aşırı uyum göstermeden saf Adam ile aynı başarımı (`%91.21` Test Accuracy, `%88.33` Balanced Accuracy) vermiş; düşük öğrenme oranında (`1e-5`) ayrıştırılmış weight decay etkisinin sınırlı kaldığı gözlemlenmiştir.
- **Data Augmentation ve Sabit LR Etkisi (Deney 5):** Eğitim setine `RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation` ve `ColorJitter` dönüşümleri eklendiğinde eğitim ve doğrulama eğrileri paralel ilerlemiş, `lr=5e-5` ile 18. epoch'ta `0.1466` validation loss, **`%94.86` Test Accuracy** ve **`%93.49` Balanced Accuracy** elde edilmiştir.
- **Dropout ve `ReduceLROnPlateau` Etkisi (Deney 6):** Sınıflandırıcı katmanında `Dropout(0.4)` ve `ReduceLROnPlateau` (`factor=0.5`, `patience=2`) ile `1e-4` başlangıç öğrenme oranından `5e-5` ve `2.5e-5` seviyelerine kademeli geçiş yapıldığında validation loss 20. epoch'ta **`0.1402`** seviyesine inmiş ve proje genelindeki en yüksek başarım olan **`%95.20` Test Accuracy** ile **`%93.68` Balanced Accuracy** sağlanmıştır.
- **Sınıf Bazlı İyileşme:** Son deneyde `lantana` F1 skoru **`0.9479`** (`100/107`), `rubber_vine` recall değeri **`%98.02`** (`99/101`), `parkinsonia` F1 skoru **`0.9665`** (`101/103`), `chinee_apple` recall değeri **`%90.27`** (`102/113`, F1: `0.9107`) ve `snake_weed` F1 skoru **`0.8955`** (recall `%88.24`) seviyelerine ulaşarak sınıflar arasında dengeli ve yüksek bir ayrım elde edilmiştir.
