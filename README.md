\# DeepWeeds Yabancı Ot Sınıflandırma (MobileNetV2)



Bu projede \*\*DeepWeeds\*\* veri seti (9 sınıf, 17.509 arazi görüntüsü) üzerinde \*\*MobileNetV2\*\* mimarisi kullanılarak farklı optimizasyon algoritmalarının sınıflandırma başarımı karşılaştırılmıştır.



\## Veri Seti ve Deney Kurulumu

\* \*\*Veri Bölünmesi:\*\* Ortak `metadata.csv` üzerinden stratifiye \*\*%80 Train (14.007) / %10 Validation (1.751) / %10 Test (1.751)\*\*

\* \*\*Ön İşleme:\*\* `224x224` (`Image.BICUBIC`, JPEG kalitesi 95) ve ImageNet normalizasyonu

\* \*\*Donanım \& Eğitim:\*\* PyTorch + CUDA (AMP Mixed Precision), `seed = 83`, `Batch Size = 16`, `15 Epoch`



\---



\## Deney Sonuçları ve Karşılaştırma



| Deney | Model | Optimizer | Learning Rate | Batch Size | En İyi Val Loss | Test Accuracy (%) | Balanced Accuracy (%) |

| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |

| \*\*Deney 1 (Baseline)\*\* | MobileNetV2 | SGD (`momentum=0.0`) | `1e-3` | 16 | `0.3750` | \*\*%86.92\*\* | \*\*%81.74\*\* |

| \*\*Deney 2\*\* | MobileNetV2 | Adam (`weight\_decay=0.0`) | `1e-4` | 16 | `X.XXXX` | \*\*%XX.XX\*\* | \*\*%XX.XX\*\* |



\---



\## Eğitim Eğrileri Karşılaştırması



| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`) |

| :---: | :---: |

| !\[SGD Loss](Grafikler/DeepWeeds\_SGD/train\_val\_loss.png) | !\[Adam Loss](Grafikler/DeepWeeds\_Adam/train\_val\_loss.png) |

| !\[SGD Accuracy](Grafikler/DeepWeeds\_SGD/train\_val\_accuracy.png) | !\[Adam Accuracy](Grafikler/DeepWeeds\_Adam/train\_val\_accuracy.png) |



\---



\## Test Confusion Matrix Karşılaştırması



| Deney 1: SGD (`lr=1e-3`) | Deney 2: Adam (`lr=1e-4`) |

| :---: | :---: |

| !\[SGD Confusion Matrix](Grafikler/DeepWeeds\_SGD/test\_confusion\_matrix.png) | !\[Adam Confusion Matrix](Grafikler/DeepWeeds\_Adam/test\_confusion\_matrix.png) |



\---



\## Bulgular ve Değerlendirme

\* \*\*Deney 1 (SGD Baseline) Analizi:\*\* Momentumsuz SGD (`lr=1e-3`) ile 15 epoch boyunca istikrarlı bir düşüş gözlemlenmiş; eğitim sonunda `0.3750` validation loss ile \*\*%86.92 Test Accuracy\*\* ve \*\*%81.74 Balanced Accuracy\*\* elde edilmiştir.

\* \*\*Sınıf Bazlı Performans:\*\* `negative` (`F1: 0.9263`), `parkinsonia` (`F1: 0.8738`) ve `rubber\_vine` (`F1: 0.8700`) en yüksek doğrulukla ayrıştırılırken; morfolojik benzerlik nedeniyle en fazla karışıklık `chinee\_apple` (`F1: 0.6825`) ve `snake\_weed` (`F1: 0.7143`) sınıfları arasında yaşanmıştır.

