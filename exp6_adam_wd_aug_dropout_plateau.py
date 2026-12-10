import pandas as pd
import numpy as np
import copy
from tqdm import tqdm
from PIL import Image
import time
import random
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
print("Kullanılan cihaz:", device)

#%%
MOR      = "\033[95m"
MAVI     = "\033[96m"
SARI     = "\033[93m"
YESIL_BG = "\033[1;97;42m"
KALIN    = "\033[1m"
SIFIRLA  = "\033[0m"

#%%
DROPOUT = 0.4
LR = 1e-4
EPOCH = 20
seed = 83
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4

RESIZE_BOYUT = (224, 224)
RESIZE_YONTEM = Image.BICUBIC
JPEG_KALITE = 95

MODEL_ADI = "En_iyi_model_DeepWeeds_Adam_WD_Aug_Drop04_Plateau.pth"
DENEY_BILGI = f"MobileNetV2 | Adam (wd={WEIGHT_DECAY}) + Aug + Drop({DROPOUT}) + Plateau | LR: {LR} | Batch: {BATCH_SIZE} | Epoch: {EPOCH}"
save_dir = os.path.join("Grafikler", "DeepWeeds_Adam_WD_Aug_Drop04_Plateau")
os.makedirs(save_dir, exist_ok=True)

#%%
KAYNAK_KLASOR = "Dataset"
RESIM_KLASORU = os.path.join(KAYNAK_KLASOR, "images")
HEDEF_KLASOR = "DeepWeeds_VeriSeti"
METADATA_YOLU = "metadata.csv"

if not os.path.exists(HEDEF_KLASOR):
    df = pd.read_csv(METADATA_YOLU)

    df.columns = [c.strip() for c in df.columns]

    df["Filename"] = df["Filename"].astype(str).str.strip()
    df["Species"] = df["Species"].astype(str).str.strip().str.replace(" ", "_")
    df["grp"] = df["grp"].astype(str).str.strip().str.lower()


    train_df = df[df["grp"] == "train"].reset_index(drop=True)
    val_df = df[df["grp"] == "val"].reset_index(drop=True)
    test_df = df[df["grp"] == "test"].reset_index(drop=True)

    print("Ortak veri seti bölünmesi:")
    print("Train:", len(train_df))
    print("Validation:", len(val_df))
    print("Test:", len(test_df))


    bolumler = {
        "train": train_df,
        "val": val_df,
        "test": test_df
    }

    kopyalanan = 0
    bulunamayan = 0

    for bolum_adi, parca_df in bolumler.items():

        for _, satir in tqdm(
            parca_df.iterrows(),
            total=len(parca_df),
            desc=f"Hazırlanıyor ({bolum_adi})"
        ):

            dosya_adi = satir["Filename"]
            sinif_adi = satir["Species"]

            kaynak_yol = os.path.join(RESIM_KLASORU, dosya_adi)

            hedef_alt = os.path.join(
                HEDEF_KLASOR,
                bolum_adi,
                sinif_adi
            )

            os.makedirs(hedef_alt, exist_ok=True)

            hedef_yol = os.path.join(hedef_alt, dosya_adi)

            try:
                with Image.open(kaynak_yol) as img:
                    img_224 = img.convert("RGB").resize(RESIZE_BOYUT, RESIZE_YONTEM)
                    img_224.save(hedef_yol, quality=JPEG_KALITE)
                kopyalanan += 1
            except FileNotFoundError:
                bulunamayan += 1

    print("\nVeri seti hazırlama tamamlandı!")
    print("Hazırlanan:", kopyalanan)
    print("Bulunamayan:", bulunamayan)
else:
    print(f"'{HEDEF_KLASOR}' klasörü zaten mevcut, hazırlama adımı atlandı.")

#%%

egitim_donusum = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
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
ana_dizin = HEDEF_KLASOR

egitim_seti = datasets.ImageFolder(
    os.path.join(ana_dizin, "train"),
    transform=egitim_donusum
)

val_seti = datasets.ImageFolder(
    os.path.join(ana_dizin, "val"),
    transform=val_donusum
)

test_seti = datasets.ImageFolder(
    os.path.join(ana_dizin, "test"),
    transform=test_donusum
)

metadata = pd.read_csv("metadata.csv")
metadata.columns = [c.strip() for c in metadata.columns]

metadata["Filename"] = metadata["Filename"].astype(str).str.strip()
metadata["grp"] = metadata["grp"].astype(str).str.strip().str.lower()
metadata["Species"] = (
    metadata["Species"]
    .astype(str)
    .str.strip()
    .str.replace(" ", "_")
    .str.lower()
)

metadata["Label"] = metadata["Label"].astype(int)

sinif_eslesmesi = (
    metadata[["Species", "Label"]]
    .drop_duplicates()
    .set_index("Species")["Label"]
    .to_dict()
)

csv_sirasi = {}
for grp_adi in ["train", "val", "test"]:
    dosyalar = metadata[metadata["grp"] == grp_adi]["Filename"].tolist()
    csv_sirasi[grp_adi] = {dosya: i for i, dosya in enumerate(dosyalar)}


def etiketleri_duzenle(veri_seti, grp_adi):

    yeni_samples = []

    for yol, eski_etiket in veri_seti.samples:

        klasor_adi = veri_seti.classes[eski_etiket].lower()

        yeni_etiket = sinif_eslesmesi[klasor_adi]

        yeni_samples.append((yol, yeni_etiket))

    yeni_samples.sort(key=lambda s: csv_sirasi[grp_adi][os.path.basename(s[0])])

    veri_seti.samples = yeni_samples
    veri_seti.imgs = yeni_samples
    veri_seti.targets = [etiket for _, etiket in yeni_samples]

    veri_seti.class_to_idx = sinif_eslesmesi

    veri_seti.classes = [
        species
        for species, label in sorted(
            sinif_eslesmesi.items(),
            key=lambda x: x[1]
        )
    ]


etiketleri_duzenle(egitim_seti, "train")
etiketleri_duzenle(val_seti, "val")
etiketleri_duzenle(test_seti, "test")

class_names = egitim_seti.classes
num_classes = len(class_names)

print("Sınıf eşleşmeleri:", sinif_eslesmesi)
print("Sınıf sıralaması:", class_names)

print("Sınıf etiketleri:", egitim_seti.class_to_idx)
print(f"Train: {len(egitim_seti)} | Val: {len(val_seti)} | Test: {len(test_seti)}")

train_sayilari = np.bincount(egitim_seti.targets)
val_sayilari   = np.bincount(val_seti.targets)
test_sayilari  = np.bincount(test_seti.targets)

print("\nSınıf Dağılımı:")
print(f"{'Sınıf Adı':<25} | {'Train':>6} | {'Val':>5} | {'Test':>5} | {'Toplam':>6}")
print("-" * 58)
for i, sinif in enumerate(class_names):
    toplam = train_sayilari[i] + val_sayilari[i] + test_sayilari[i]
    print(f"{sinif:<25} | {train_sayilari[i]:>6} | {val_sayilari[i]:>5} | {test_sayilari[i]:>5} | {toplam:>6}")
print("-" * 58 + "\n")

shuffle_generator = torch.Generator()
shuffle_generator.manual_seed(seed)

egitim_loader = DataLoader(egitim_seti, batch_size=BATCH_SIZE, shuffle=True,
                           generator=shuffle_generator, pin_memory=True)
val_loader    = DataLoader(val_seti,    batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)
test_loader   = DataLoader(test_seti,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

#%%
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)

model = models.mobilenet_v2(weights="DEFAULT")

giris_ozellik = model.classifier[1].in_features

torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
model.classifier[0] = nn.Dropout(p=DROPOUT)
model.classifier[1] = nn.Linear(giris_ozellik, num_classes)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2
)
use_amp = (device.type == 'cuda')
scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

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

    for goruntuler, etiketler in tqdm(egitim_loader, desc=f"Epoch {ep+1}/{EPOCH}", colour="cyan"):
        goruntuler = goruntuler.to(device, non_blocking=True)
        etiketler = etiketler.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=use_amp):
            cikti = model(goruntuler)
            kayip = criterion(cikti, etiketler)

        scaler.scale(kayip).backward()
        scaler.step(optimizer)
        scaler.update()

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
            goruntuler = goruntuler.to(device, non_blocking=True)
            etiketler = etiketler.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=use_amp):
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

    print(f"{SARI}{'=' * 58}{SIFIRLA}")
    print(f"{SARI}{KALIN}EPOCH {ep+1:02d}/{EPOCH:02d}  |  Süre: {epoch_time:.1f} sn{SIFIRLA}")
    print(f"{MAVI}{KALIN}TRAIN  ->{SIFIRLA}{MAVI}  Loss: {ort_egitim_kayip:.4f}  |  Acc: %{egitim_acc*100:.2f}{SIFIRLA}")
    print(f"{MOR}{KALIN}VAL    ->{SIFIRLA}{MOR}  Loss: {ort_val_kayip:.4f}  |  Acc: %{val_acc*100:.2f}{SIFIRLA}")

    if ort_val_kayip < best_val_loss:
        best_val_loss = ort_val_kayip
        best_model_wts = copy.deepcopy(model.state_dict())

        torch.save(
            best_model_wts,
            MODEL_ADI
        )
        print(">>> YENİ EN İYİ MODEL KAYDEDİLDİ <<<\n")
   
    guncel_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(ort_val_kayip)
    yeni_lr = optimizer.param_groups[0]["lr"]
    if yeni_lr != guncel_lr:
        print(f">>> LR DÜŞÜRÜLDÜ: {guncel_lr:.2e} -> {yeni_lr:.2e} <<<\n")
       
print(f"\n{YESIL_BG} Toplam Eğitim Süresi: {(time.time() - start_time) / 60:.2f} dakika {SIFIRLA}")

#%%
epochs_range = range(1, EPOCH + 1)
best_epoch = int(np.argmin(history['val_loss'])) + 1
best_val_acc = history['val_acc'][best_epoch - 1] * 100

# 1. GRAFİK: TRAIN & VAL LOSS
plt.figure(figsize=(10, 5.5))
plt.plot(epochs_range, history['train_loss'], label='Train Loss', marker='o')
plt.plot(epochs_range, history['val_loss'], label='Val Loss', marker='s')
plt.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.75,
            label=f'En İyi Model (Epoch {best_epoch}: {best_val_loss:.4f})')
plt.suptitle('Train ve Validation Loss Değişimi', fontsize=13, fontweight='bold', y=0.98)
plt.title(DENEY_BILGI, fontsize=10, color='#333333', pad=10)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'train_val_loss.png'), dpi=300)
plt.show()

# 2. GRAFİK: TRAIN & VAL ACCURACY
plt.figure(figsize=(10, 5.5))
plt.plot(epochs_range, [a * 100 for a in history['train_acc']], label='Train Accuracy (%)', marker='o')
plt.plot(epochs_range, [a * 100 for a in history['val_acc']], label='Val Accuracy (%)', marker='s')
plt.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.75,
            label=f'En İyi Model (Epoch {best_epoch}: %{best_val_acc:.2f})')
plt.suptitle('Train ve Validation Accuracy Değişimi', fontsize=13, fontweight='bold', y=0.98)
plt.title(DENEY_BILGI, fontsize=10, color='#333333', pad=10)
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.xticks(epochs_range)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'train_val_accuracy.png'), dpi=300)
plt.show()

# 3. TEST DEĞERLENDİRMESİ VE CONFUSION MATRIX
model.load_state_dict(torch.load(MODEL_ADI, map_location=device))
model.eval()

all_preds = []
all_labels = []
test_running_corrects = 0

with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
    for inputs, labels in tqdm(test_loader, desc="Test Değerlendirmesi"):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        test_running_corrects += torch.sum(preds == labels.data)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

test_acc = (test_running_corrects.double() / len(test_seti)).item()
bal_acc = balanced_accuracy_score(all_labels, all_preds)

print(f"\n>>> TEST ACCURACY (En İyi Model): %{test_acc*100:.2f} <<<")
print(f">>> TEST BALANCED ACCURACY:       %{bal_acc*100:.2f} <<<\n")
print("Sınıflandırma Raporu:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots(figsize=(9.5, 8.5))
disp.plot(cmap='Blues', ax=ax, values_format='d', xticks_rotation=35)
plt.suptitle(f'Test Confusion Matrix (Acc: %{test_acc*100:.2f} | Bal Acc: %{bal_acc*100:.2f})', fontsize=13, fontweight='bold', y=0.98)
plt.title(DENEY_BILGI, fontsize=10, color='#333333', pad=10)
plt.tight_layout()
plt.savefig(os.path.join(save_dir, 'test_confusion_matrix.png'), dpi=300)
plt.show()

