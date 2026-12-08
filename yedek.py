import shutil

import pandas as pd

import numpy as np

import cv2

import copy

from tqdm import tqdm

import time

import random

import os

import torch

import torch.nn as nn

import torch.optim as optim

from torch.utils.data import DataLoader

from torchvision import datasets, transforms, models

import matplotlib.pyplot as plt

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Kullanılan cihaz:", device)



#%%

DROPOUT = 0.5

LR = 0.0001

EPOCH = 10

seed = 83

BATCH_SIZE = 64

WEIGHT_DECAY = 1e-4

save_dir = os.path.join("Grafikler", "Augmentation2")

os.makedirs(save_dir, exist_ok=True)



#%%

if not os.path.exists("Hazir_VeriSeti"):

CSV_YOLU = "metadata.csv"

KAYNAK_KLASOR = "DataSet"

HEDEF_KLASOR = "Hazir_VeriSeti"

df = pd.read_csv(CSV_YOLU)


dosya_haritasi = {}

for kok_dizin, alt_klasorler, dosyalar in os.walk(KAYNAK_KLASOR):

for dosya in dosyalar:

if dosya.lower().endswith(".png"):

dosya_haritasi[dosya] = os.path.join(kok_dizin, dosya)


print(f"DataSet klasöründe bulunan toplam PNG: {len(dosya_haritasi)}")


kopyalanan = 0

bulunamayan = 0


for _, satir in df.iterrows():

grup = satir["grp"]

sinif_adi = "Benign" if satir["label"] == 0 else "Malignant"

dosya_adi = os.path.basename(satir["filename"])


if dosya_adi in dosya_haritasi:

hedef_alt_klasor = os.path.join(HEDEF_KLASOR, grup, sinif_adi)

os.makedirs(hedef_alt_klasor, exist_ok=True)


hedef_yol = os.path.join(hedef_alt_klasor, dosya_adi)

shutil.copy2(dosya_haritasi[dosya_adi], hedef_yol)

kopyalanan += 1

else:

bulunamayan += 1


print(f"İşlem tamamlandı! Kopyalanan: {kopyalanan}, Bulunamayan: {bulunamayan}")



#%%

for kok_dizin, alt_klasorler, dosyalar in os.walk("Hazir_VeriSeti"):

for dosya in tqdm(dosyalar, desc=os.path.basename(kok_dizin)):

if dosya.lower().endswith(".png"):

tam_yol = os.path.join(kok_dizin, dosya)

img = cv2.imread(tam_yol)

if img is not None and img.shape[:2] != (224, 224):

resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)

cv2.imwrite(tam_yol, resized)


print("Bütün resimler 224x224 boyutuna getirildi")



#%%

# Data Augmentation

egitim_donusum = transforms.Compose([

transforms.RandomHorizontalFlip(p=0.5),

transforms.RandomVerticalFlip(p=0.5),

transforms.RandomChoice([

transforms.RandomRotation((0, 0)),

transforms.RandomRotation((90, 90)),

transforms.RandomRotation((180, 180)),

transforms.RandomRotation((270, 270))

]),

transforms.ToTensor(),

transforms.Normalize(mean=[0.485, 0.456, 0.406],

std=[0.229, 0.224, 0.225])

])



val_donusum = transforms.Compose([

transforms.ToTensor(),

transforms.Normalize(mean=[0.485, 0.456, 0.406],

std=[0.229, 0.224, 0.225])

])



test_donusum = transforms.Compose([

transforms.ToTensor(),

transforms.Normalize(mean=[0.485, 0.456, 0.406],

std=[0.229, 0.224, 0.225])

])



#%%

ana_dizin = "Hazir_VeriSeti"

egitim_seti = datasets.ImageFolder(os.path.join(ana_dizin, "train"), transform=egitim_donusum)

val_seti = datasets.ImageFolder(os.path.join(ana_dizin, "val"), transform=val_donusum)

test_seti = datasets.ImageFolder(os.path.join(ana_dizin, "test"), transform=test_donusum)



hedef_sayi = 4500

rng = random.Random(seed)



benign_ornekler = [s for s in egitim_seti.samples if s[1] == 0]

malignant_ornekler = [s for s in egitim_seti.samples if s[1] == 1]



benign_dengeli = benign_ornekler + rng.choices(benign_ornekler, k=hedef_sayi - len(benign_ornekler))

malignant_dengeli = malignant_ornekler + rng.choices(malignant_ornekler, k=hedef_sayi - len(malignant_ornekler))



egitim_seti.samples = benign_dengeli + malignant_dengeli

egitim_seti.imgs = egitim_seti.samples

egitim_seti.targets = [s[1] for s in egitim_seti.samples]



class_names = test_seti.classes

print("Sınıf etiketleri:", egitim_seti.class_to_idx)



egitim_loader = DataLoader(egitim_seti, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

val_loader = DataLoader(val_seti, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

test_loader = DataLoader(test_seti, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)



#%%

torch.manual_seed(seed)

torch.cuda.manual_seed_all(seed)

np.random.seed(seed)

random.seed(seed)

model = models.mobilenet_v2(weights="DEFAULT")



giris_ozellik = model.classifier[1].in_features

model.classifier[1] = nn.Linear(giris_ozellik, 2)



model = model.to(device)



criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW(model.parameters() ,

lr=LR ,

weight_decay = WEIGHT_DECAY

)



best_val_loss = float('inf')

best_model_wts = copy.deepcopy(model.state_dict())

start_time = time.time()



history = {

'train_loss': [],

'val_loss': [],

'train_acc': [],

'val_acc': []

}



for ep in range(EPOCH):

epoch_start = time.time()

model.train()

egitim_kayip = 0.0

egitim_dogru = 0


for goruntuler, etiketler in tqdm(egitim_loader, desc=f"Epoch {ep+1}/{EPOCH}"):

goruntuler = goruntuler.to(device)

etiketler = etiketler.to(device)


optimizer.zero_grad()

cikti = model(goruntuler)

kayip = criterion(cikti, etiketler)

kayip.backward()

optimizer.step()


egitim_kayip += kayip.item() * goruntuler.size(0)

_, tahminler = torch.max(cikti, 1)

egitim_dogru += (tahminler == etiketler).sum().item()


ort_egitim_kayip = egitim_kayip / len(egitim_seti)

egitim_acc = egitim_dogru / len(egitim_seti)



model.eval()

val_kayip = 0.0

val_dogru = 0



with torch.no_grad():

for goruntuler, etiketler in val_loader:

goruntuler = goruntuler.to(device)

etiketler = etiketler.to(device)

cikti = model(goruntuler)

kayip = criterion(cikti, etiketler)



val_kayip += kayip.item() * goruntuler.size(0)

_, tahminler = torch.max(cikti, 1)

val_dogru += (tahminler == etiketler).sum().item()


ort_val_kayip = val_kayip / len(val_seti)

val_acc = val_dogru / len(val_seti)

epoch_time = time.time() - epoch_start



history['train_loss'].append(ort_egitim_kayip)

history['val_loss'].append(ort_val_kayip)

history['train_acc'].append(egitim_acc)

history['val_acc'].append(val_acc)


print("=" * 58)

print(f"EPOCH {ep+1:02d}/{EPOCH:02d} | Süre: {epoch_time:.1f} sn")

print("-" * 58)

print(f"TRAIN -> Loss: {ort_egitim_kayip:.4f} | Acc: %{egitim_acc*100:.2f}")

print(f"VAL -> Loss: {ort_val_kayip:.4f} | Acc: %{val_acc*100:.2f}")


if ort_val_kayip < best_val_loss:

best_val_loss = ort_val_kayip

best_model_wts = copy.deepcopy(model.state_dict())



torch.save(

best_model_wts,

"En_iyi_model_Augmentation2.pth"

)

print(">>> YENİ EN İYİ MODEL KAYDEDİLDİ <<<")



print(f"\nToplam Eğitim Süresi: {(time.time() - start_time) / 60:.2f} dakika")



#%%

epochs_range = range(1, EPOCH + 1)



# ==========================================================

# 1. GRAFİK: TRAIN & VAL LOSS

# ==========================================================

plt.figure(figsize=(10, 5))

plt.plot(epochs_range, history['train_loss'], label='Train Loss', marker='o')

plt.plot(epochs_range, history['val_loss'], label='Val Loss', marker='s')

plt.title('Train ve Validation Loss Değişimi')

plt.xlabel('Epoch')

plt.ylabel('Loss')

plt.legend()

plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

plt.savefig(os.path.join(save_dir, 'train_val_loss.png'), dpi=300)

plt.show()



# ==========================================================

# 2. GRAFİK: TRAIN & VAL ACCURACY

# ==========================================================

plt.figure(figsize=(10, 5))

plt.plot(epochs_range, [a * 100 for a in history['train_acc']], label='Train Accuracy (%)', marker='o')

plt.plot(epochs_range, [a * 100 for a in history['val_acc']], label='Val Accuracy (%)', marker='s')

plt.title('Train ve Validation Accuracy Değişimi')

plt.xlabel('Epoch')

plt.ylabel('Accuracy (%)')

plt.legend()

plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()

plt.savefig(os.path.join(save_dir, 'train_val_accuracy.png'), dpi=300)

plt.show()



# ==========================================================

# 3. TEST DEĞERLENDİRMESİ VE CONFUSION MATRIX

# ==========================================================

model.load_state_dict(

torch.load("En_iyi_model_Augmentation2.pth", map_location=device)

)

model.eval()



all_preds = []

all_labels = []

test_running_corrects = 0



with torch.no_grad():

for inputs, labels in tqdm(test_loader, desc="Test Değerlendirmesi"):

inputs = inputs.to(device)

labels = labels.to(device)



outputs = model(inputs)

_, preds = torch.max(outputs, 1)



test_running_corrects += torch.sum(preds == labels.data)

all_preds.extend(preds.cpu().numpy())

all_labels.extend(labels.cpu().numpy())



test_acc = (test_running_corrects.double() / len(test_seti)).item()

print(f"\n>>> TEST ACCURACY (En İyi Model): %{test_acc*100:.2f} <<<\n")

print("Sınıflandırma Raporu:")

print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))



cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)



fig, ax = plt.subplots(figsize=(6, 6))

disp.plot(cmap='Blues', ax=ax, values_format='d')

plt.title(f'Test Confusion Matrix (Acc: %{test_acc*100:.2f})')

plt.tight_layout()

plt.savefig(os.path.join(save_dir, 'test_confusion_matrix.png'), dpi=300)

plt.show()



#%%

import os
import cv2
import numpy as np
from tqdm import tqdm

veri = np.load("pneumoniamnist_224.npz")
hedef_klasor = "Pneumonia_VeriSeti"
siniflar = {0: "Normal", 1: "Pneumonia"}

for bolum in ["train", "val", "test"]:
    resimler = veri[f"{bolum}_images"]
    etiketler = veri[f"{bolum}_labels"].flatten()

    for i, (img, lbl) in enumerate(tqdm(zip(resimler, etiketler), total=len(resimler), desc=bolum)):
        klasor = os.path.join(hedef_klasor, bolum, siniflar[int(lbl)])
        os.makedirs(klasor, exist_ok=True)
        cv2.imwrite(os.path.join(klasor, f"{bolum}_{i:04d}.png"), img)

print("Tamamlandı! Klasörden fotoğraflara bakabilirsin.")