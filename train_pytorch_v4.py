import pandas as pd
import numpy as np
import os
import cv2 as cv
import matplotlib.pyplot as plt
from tqdm import tqdm
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns

# EfficientNet için: pip install efficientnet_pytorch
from efficientnet_pytorch import EfficientNet

# ========================
# AYARLAR
# ========================

# Dosya yolları
CSV_PATH = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\train.csv"
IMAGE_DIR = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\train_images"

# V4 klasörü ve alt klasörler oluştur
OUTPUT_DIR = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\v4"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "ckp")
BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best_model")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)

# Model ismi
MODEL_NAME = "efficientnet_b5"

# CUDA kontrolü
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ========================
# GÖRÜNTÜ ÖN İŞLEME FONKSİYONU
# ========================

def preprocess_image(img_path):
    """
    Orijinal Keras kodundaki ön işleme adımlarını birebir uygular:
    1. 400x400 resize
    2. BGR to RGB
    3. Contour ile siyah alanları kırpma
    4. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    5. Median blur ve background subtraction
    """
    img = cv.imread(img_path)
    img = cv.resize(img, (400, 400))
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    
    # Contour bulma için gri tonlama
    copy_img = img.copy()
    copy_img = cv.cvtColor(copy_img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(copy_img, (5, 5), 0)
    thresh = cv.threshold(blur, 10, 255, cv.THRESH_BINARY)[1]
    
    # Contour bulma
    contours = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
    contours = contours[0][0][:, 0, :]
    
    # Uç noktaları bul
    left = tuple(contours[contours[:, 0].argmin()])
    right = tuple(contours[contours[:, 0].argmax()])
    top = tuple(contours[contours[:, 1].argmin()])
    bottom = tuple(contours[contours[:, 1].argmax()])
    
    x1 = left[0]
    y1 = top[1]
    x2 = right[0]
    y2 = bottom[1]
    
    # Kırpma ve yeniden boyutlandırma
    copy2_img = img.copy()
    if x2 - x1 > 100 and y2 - y1 > 100:
        copy2_img = copy2_img[y1:y2, x1:x2]
        copy2_img = cv.resize(copy2_img, (400, 400))
    
    # CLAHE uygulama (LAB renk uzayında)
    lab = cv.cvtColor(copy2_img, cv.COLOR_RGB2LAB)
    l, a, b = cv.split(lab)
    clahe = cv.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv.merge((cl, a, b))
    result = cv.cvtColor(limg, cv.COLOR_LAB2RGB)
    
    # Median blur ve background subtraction
    median_blur = cv.medianBlur(result, 3)
    background = cv.medianBlur(result, 37)
    mask = cv.addWeighted(median_blur, 1, background, -1, 255)
    added_img = cv.bitwise_and(median_blur, mask)
    
    return added_img


# ========================
# ORDINAL ENCODING FONKSIYONLARI
# ========================

def diagnosis_to_ordinal(diagnosis):
    """
    Tek bir diagnosis değerini ordinal encoding'e çevirir.
    0 -> [1,0,0,0,0]
    1 -> [1,1,0,0,0]
    2 -> [1,1,1,0,0]
    3 -> [1,1,1,1,0]
    4 -> [1,1,1,1,1]
    """
    ordinal = np.zeros(5, dtype='uint8')
    for i in range(diagnosis + 1):
        ordinal[i] = 1
    return ordinal


def decode_ordinal(labels):
    """Ordinal encoding'den orijinal sınıflara dönüştürme"""
    decoded = []
    for label in labels:
        if label[4] == 1:
            decoded.append(4)
        elif label[3] == 1:
            decoded.append(3)
        elif label[2] == 1:
            decoded.append(2)
        elif label[1] == 1:
            decoded.append(1)
        else:
            decoded.append(0)
    return np.array(decoded)


# ========================
# VERİ YÜKLEME
# ========================

print("CSV dosyası okunuyor...")
df = pd.read_csv(CSV_PATH, sep=',')
files = os.listdir(IMAGE_DIR)

print(f"Toplam eğitim görüntü sayısı: {len(files)}")

# Dosya isimlerini ID olarak al (uzantı olmadan)
file_ids = [f.replace('.png', '') for f in files]

# DataFrame'i dosya sırasına göre düzenle
df_ordered = df[df['id_code'].isin(file_ids)].copy()
df_ordered = df_ordered.set_index('id_code').loc[file_ids].reset_index()

print(f"Eşleşen görüntü sayısı: {len(df_ordered)}")

# Tüm görselleri ön işle
print("Görseller işleniyor...")
img_list = []
label_list = []
valid_indices = []

for idx, row in tqdm(df_ordered.iterrows(), total=len(df_ordered), desc="Preprocessing"):
    img_id = row['id_code']
    diagnosis = row['diagnosis']
    img_path = os.path.join(IMAGE_DIR, f"{img_id}.png")
    
    try:
        processed_img = preprocess_image(img_path)
        img_list.append(processed_img)
        label_list.append(diagnosis)  # Orijinal label (stratify için)
        valid_indices.append(idx)
    except Exception as e:
        print(f"Hata: {img_id} - {e}")
        continue

X = np.array(img_list)
y = np.array(label_list)  # Orijinal diagnosis değerleri (0-4)

print(f"İşlenen görüntü boyutu: {X.shape}")
print(f"Label boyutu: {y.shape}")

# Sınıf dağılımı
print("\n📊 Orijinal Sınıf Dağılımı:")
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Sınıf {u}: {c} örnek ({c/len(y)*100:.2f}%)")

# ========================
# TRAIN / VALIDATION / TEST SPLIT (85 / 7.5 / 7.5) with STRATIFY
# ========================

print("\n" + "=" * 70)
print("📂 TRAIN / VALIDATION / TEST SPLIT (85% / 7.5% / 7.5%) + STRATIFY")
print("=" * 70)

# İlk split: Train+Val (92.5%) vs Test (7.5%)
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.075,  # 7.5% test
    random_state=2019,
    shuffle=True,
    stratify=y  # Sınıf dağılımını koru
)

# İkinci split: Train (85%) vs Val (7.5%)
# 7.5 / 92.5 = 0.0811 -> yani train_val'ın ~8.1%'i validation olacak
val_ratio = 0.075 / 0.925  # = 0.0811

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=val_ratio,
    random_state=2019,
    shuffle=True,
    stratify=y_train_val  # Sınıf dağılımını koru
)

print(f"\n✅ Train boyutu: {X_train.shape[0]} örnek ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"✅ Validation boyutu: {X_val.shape[0]} örnek ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"✅ Test boyutu: {X_test.shape[0]} örnek ({X_test.shape[0]/len(X)*100:.1f}%)")

# Her set için sınıf dağılımı
print("\n📊 Train Sınıf Dağılımı:")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Sınıf {u}: {c} örnek ({c/len(y_train)*100:.2f}%)")

print("\n📊 Validation Sınıf Dağılımı:")
unique, counts = np.unique(y_val, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Sınıf {u}: {c} örnek ({c/len(y_val)*100:.2f}%)")

print("\n📊 Test Sınıf Dağılımı:")
unique, counts = np.unique(y_test, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  Sınıf {u}: {c} örnek ({c/len(y_test)*100:.2f}%)")

# Ordinal encoding uygula
print("\n🔄 Ordinal encoding uygulanıyor...")
y_train_ordinal = np.array([diagnosis_to_ordinal(d) for d in y_train])
y_val_ordinal = np.array([diagnosis_to_ordinal(d) for d in y_val])
y_test_ordinal = np.array([diagnosis_to_ordinal(d) for d in y_test])

print(f"Train ordinal shape: {y_train_ordinal.shape}")
print(f"Val ordinal shape: {y_val_ordinal.shape}")
print(f"Test ordinal shape: {y_test_ordinal.shape}")

# ========================
# PYTORCH DATASET
# ========================

class RetinaDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # PIL formatına çevir (transforms için)
        image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        label = torch.tensor(label, dtype=torch.float32)
        return image, label


# ========================
# DATA AUGMENTATION
# ========================

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
])

# Dataset ve DataLoader
train_dataset = RetinaDataset(X_train, y_train_ordinal, transform=train_transform)
val_dataset = RetinaDataset(X_val, y_val_ordinal, transform=val_transform)
test_dataset = RetinaDataset(X_test, y_test_ordinal, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False)

# ========================
# MODEL (EfficientNet-B5)
# ========================

class RetinaModel(nn.Module):
    def __init__(self, num_classes=5):
        super(RetinaModel, self).__init__()
        
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b5')
        
        in_features = self.efficientnet._fc.in_features
        self.efficientnet._fc = nn.Identity()
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(in_features, num_classes)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.efficientnet(x)
        x = self.dropout(x)
        x = self.fc(x)
        x = self.sigmoid(x)
        return x


# Model oluştur
model = RetinaModel(num_classes=5)
model = model.to(device)
print("\n✅ Model oluşturuldu!")

# ========================
# LOSS VE OPTIMIZER
# ========================

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.00005)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    factor=0.25,
    patience=3,
    verbose=True,
    min_lr=0.000001
)

# ========================
# EĞİTİM FONKSİYONLARI
# ========================

def train_epoch(model, train_loader, criterion, optimizer, device, steps_per_epoch=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    step_count = 0
    for batch_idx, (images, labels) in enumerate(tqdm(train_loader, desc="Training")):
        if steps_per_epoch is not None and step_count >= steps_per_epoch:
            break
        
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        predicted = (outputs > 0.5).float()
        total += labels.numel()
        correct += (predicted == labels).sum().item()
        
        step_count += 1
    
    epoch_loss = running_loss / step_count if step_count > 0 else 0
    epoch_acc = correct / total if total > 0 else 0
    return epoch_loss, epoch_acc


def validate_epoch(model, val_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            predicted = (outputs > 0.5).float()
            total += labels.numel()
            correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader) if len(val_loader) > 0 else 0
    epoch_acc = correct / total if total > 0 else 0
    
    return epoch_loss, epoch_acc, np.array(all_predictions), np.array(all_labels)


# ========================
# CLASSIFICATION REPORT & CONFUSION MATRIX - TERMINAL VE PNG
# ========================

def save_classification_report_and_cm(y_true, y_pred, prefix, output_dir, show_terminal=True):
    """
    Classification report ve confusion matrix'i hem terminale bas hem PNG olarak kaydet.
    CSV KAYDETMEZ!
    """
    
    class_names = ['No DR (0)', 'Mild (1)', 'Moderate (2)', 'Severe (3)', 'Proliferative (4)']
    
    # ========================
    # CLASSIFICATION REPORT
    # ========================
    if show_terminal:
        print("\n" + "=" * 70)
        print(f"🔍 CLASSIFICATION REPORT - {prefix}")
        print("=" * 70)
    
    class_report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    
    if show_terminal:
        print(class_report)
    
    # Dict olarak al ve PNG'ye dönüştür
    class_report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    
    # Classification report'u tablo olarak görselleştir
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Metrikleri çıkar
    metrics_data = []
    for class_name in class_names:
        if class_name in class_report_dict:
            metrics_data.append([
                class_name,
                f"{class_report_dict[class_name]['precision']:.4f}",
                f"{class_report_dict[class_name]['recall']:.4f}",
                f"{class_report_dict[class_name]['f1-score']:.4f}",
                f"{int(class_report_dict[class_name]['support'])}"
            ])
    
    # Accuracy ve macro/weighted avg ekle
    metrics_data.append(['', '', '', '', ''])
    metrics_data.append([
        'Accuracy',
        '',
        '',
        f"{class_report_dict['accuracy']:.4f}",
        f"{int(class_report_dict['weighted avg']['support'])}"
    ])
    metrics_data.append([
        'Macro Avg',
        f"{class_report_dict['macro avg']['precision']:.4f}",
        f"{class_report_dict['macro avg']['recall']:.4f}",
        f"{class_report_dict['macro avg']['f1-score']:.4f}",
        f"{int(class_report_dict['macro avg']['support'])}"
    ])
    metrics_data.append([
        'Weighted Avg',
        f"{class_report_dict['weighted avg']['precision']:.4f}",
        f"{class_report_dict['weighted avg']['recall']:.4f}",
        f"{class_report_dict['weighted avg']['f1-score']:.4f}",
        f"{int(class_report_dict['weighted avg']['support'])}"
    ])
    
    table = ax.table(cellText=metrics_data,
                     colLabels=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.3, 0.15, 0.15, 0.15, 0.15])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Header'ı vurgula
    for i in range(5):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax.axis('off')
    ax.set_title(f'Classification Report - {prefix}', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    report_png_path = os.path.join(output_dir, f'classification_report_{prefix}.png')
    plt.savefig(report_png_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    if show_terminal:
        print(f"✅ Classification report PNG kaydedildi: {report_png_path}")
    
    # ========================
    # CONFUSION MATRIX - SAYISAL
    # ========================
    if show_terminal:
        print("\n" + "=" * 70)
        print(f"📊 CONFUSION MATRIX (SAYISAL) - {prefix}")
        print("=" * 70)
    
    cm = confusion_matrix(y_true, y_pred)
    
    if show_terminal:
        print("\n📊 Sayısal Confusion Matrix:")
        print(cm)
    
    # Görselleştirme - Sayısal
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'label': 'Sayı'}, annot_kws={'size': 11})
    ax.set_title(f'Confusion Matrix - Sayısal ({prefix})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen', fontsize=12)
    ax.set_ylabel('Gerçek', fontsize=12)
    
    plt.tight_layout()
    cm_num_path = os.path.join(output_dir, f'confusion_matrix_numerical_{prefix}.png')
    plt.savefig(cm_num_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    if show_terminal:
        print(f"✅ Sayısal Confusion Matrix PNG kaydedildi: {cm_num_path}")
    
    # ========================
    # CONFUSION MATRIX - YÜZDESEL
    # ========================
    if show_terminal:
        print("\n" + "=" * 70)
        print(f"📊 CONFUSION MATRIX (YÜZDESEL) - {prefix}")
        print("=" * 70)
    
    # NaN değerlerini önle
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # 0 bölme hatasını önle
    cm_percent = cm.astype('float') / row_sums * 100
    
    if show_terminal:
        print("\n📊 Yüzdesel Confusion Matrix (%):")
        print(np.round(cm_percent, 2))
    
    # Görselleştirme - Yüzdesel
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_percent, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, cbar_kws={'label': 'Yüzde (%)'}, annot_kws={'size': 11})
    ax.set_title(f'Confusion Matrix - Yüzdesel % ({prefix})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen', fontsize=12)
    ax.set_ylabel('Gerçek', fontsize=12)
    
    plt.tight_layout()
    cm_pct_path = os.path.join(output_dir, f'confusion_matrix_percentage_{prefix}.png')
    plt.savefig(cm_pct_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    if show_terminal:
        print(f"✅ Yüzdesel Confusion Matrix PNG kaydedildi: {cm_pct_path}")
    
    return class_report_dict, cm


# ========================
# EARLY STOPPING CLASS (VAL_LOSS için)
# ========================

class EarlyStopping:
    def __init__(self, patience=8, verbose=True, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
    
    def __call__(self, val_loss):
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.val_loss_min = val_loss
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.val_loss_min = val_loss
            self.counter = 0


# ========================
# EĞİTİM
# ========================

epochs = 50
steps_per_epoch = 1000

history = {
    'epoch': [],
    'loss': [],
    'accuracy': [],
    'val_loss': [],
    'val_accuracy': [],
    'learning_rate': []
}

# Early stopping (val_loss için)
early_stopping = EarlyStopping(patience=8, verbose=True)

# Best model tracking (val_acc için)
best_val_acc = 0.0
best_epoch = 0
best_train_loss = 0.0
best_train_acc = 0.0
best_val_loss = 0.0

# model.txt dosyası
model_txt_path = os.path.join(OUTPUT_DIR, 'model.txt')

print("\n" + "=" * 70)
print("🚀 EĞİTİM BAŞLIYOR")
print("=" * 70)

with open(model_txt_path, 'w', encoding='utf-8') as model_file:
    model_file.write("EĞİTİM GEÇMİŞİ - V4\n")
    model_file.write("=" * 70 + "\n")
    model_file.write(f"Split: 85% Train / 7.5% Validation / 7.5% Test (Stratified)\n")
    model_file.write(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}\n")
    model_file.write("=" * 70 + "\n\n")

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")
    print("-" * 70)
    
    train_loss, train_acc = train_epoch(
        model, train_loader, criterion, optimizer, device, steps_per_epoch
    )
    val_loss, val_acc, val_predictions, val_true_labels = validate_epoch(
        model, val_loader, criterion, device
    )
    
    current_lr = optimizer.param_groups[0]['lr']
    
    # ReduceLROnPlateau güncelle
    scheduler.step(val_loss)
    
    # History kaydet
    history['epoch'].append(epoch + 1)
    history['loss'].append(train_loss)
    history['accuracy'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_acc)
    history['learning_rate'].append(current_lr)
    
    # Terminal'e yazdır
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    print(f"Learning Rate: {current_lr:.8f}")
    
    # model.txt'ye kaydet - Her epoch için
    with open(model_txt_path, 'a', encoding='utf-8') as model_file:
        model_file.write(f"Epoch {epoch + 1}/{epochs}\n")
        model_file.write(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}\n")
        model_file.write(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}\n")
        model_file.write("-" * 70 + "\n\n")
    
    # Her epoch'u checkpoint olarak kaydet (ckp klasörüne)
    checkpoint_name = f"{MODEL_NAME}_epoch{epoch + 1}.pth"
    checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_name)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"📁 Checkpoint kaydedildi: {checkpoint_name}")
    
    # Best model kontrolü (VAL_ACC'ye göre - En yüksek val_acc!)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch + 1
        best_train_loss = train_loss
        best_train_acc = train_acc
        best_val_loss = val_loss
        
        print(f"\n🏆 NEW BEST MODEL DETECTED! Val Acc: {val_acc:.4f} (Epoch {best_epoch})")
    
    # Early stopping kontrolü (val_loss için)
    early_stopping(val_loss)
    
    if early_stopping.early_stop:
        print("\n❌ Early stopping triggered!")
        break

# ========================
# TÜM EPOCHLAR BİTTİKTEN SONRA BEST MODEL KAYDET
# ========================

print("\n" + "=" * 70)
print("🏆 BEST MODEL KAYIT EDİLİYOR")
print("=" * 70)

# Best epoch'un checkpoint'inden best model'ı kopyala
best_checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{MODEL_NAME}_epoch{best_epoch}.pth")
best_model_name = f"{MODEL_NAME}_epoch{best_epoch}_bestacc_{best_val_acc:.4f}.pth"
best_model_path = os.path.join(BEST_MODEL_DIR, best_model_name)

# Best model'ı yükle ve kaydet
model.load_state_dict(torch.load(best_checkpoint_path))
torch.save(model.state_dict(), best_model_path)

print(f"✅ Best Model Kaydedildi!")
print(f"📌 Model İsmi: {best_model_name}")
print(f"📌 Epoch: {best_epoch}")
print(f"📌 Val Acc: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"📌 Kayıt Yolu: {best_model_path}")

# model.txt'ye best model bilgisi ekle
with open(model_txt_path, 'a', encoding='utf-8') as model_file:
    model_file.write("\n" + "=" * 70 + "\n")
    model_file.write("🏆 BEST MODEL BİLGİSİ (VAL_ACC'ye göre)\n")
    model_file.write("=" * 70 + "\n")
    model_file.write(f"Best Epoch: {best_epoch}\n")
    model_file.write(f"Model İsmi: {best_model_name}\n")
    model_file.write(f"Train Loss: {best_train_loss:.4f}, Train Acc: {best_train_acc:.4f}\n")
    model_file.write(f"Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.4f}\n")
    model_file.write(f"Kayıt Yolu: {best_model_path}\n")

# ========================
# TEST SETİ DEĞERLENDİRME (GERÇEK ETİKETLER!)
# ========================

print("\n" + "=" * 70)
print("🧪 TEST SETİ DEĞERLENDİRME (GERÇEK ETİKETLER)")
print("=" * 70)
print(f"Test seti boyutu: {len(X_test)} örnek")

# Best model ile test seti değerlendir
model.eval()

all_test_predictions = []
all_test_labels = []
test_running_loss = 0.0
test_correct = 0
test_total = 0

with torch.no_grad():
    for images, labels in tqdm(test_loader, desc="Test Evaluation"):
        images = images.to(device)
        labels = labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        test_running_loss += loss.item()
        
        predicted = (outputs > 0.5).float()
        test_total += labels.numel()
        test_correct += (predicted == labels).sum().item()
        
        all_test_predictions.extend(predicted.cpu().numpy())
        all_test_labels.extend(labels.cpu().numpy())

test_loss = test_running_loss / len(test_loader) if len(test_loader) > 0 else 0
test_acc = test_correct / test_total if test_total > 0 else 0

print(f"\n📊 TEST SETİ SONUÇLARI (ORDINAL):")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Acc (Ordinal): {test_acc:.4f} ({test_acc*100:.2f}%)")

# Ordinal'den sınıflara decode et
y_test_true_classes = decode_ordinal(np.array(all_test_labels))
y_test_pred_classes = decode_ordinal(np.array(all_test_predictions))

# Test seti için classification report ve confusion matrix
# Hem terminale yazdır hem PNG olarak kaydet
report_dict, cm = save_classification_report_and_cm(
    y_test_true_classes, 
    y_test_pred_classes, 
    f"TEST_BestModel_Epoch{best_epoch}", 
    OUTPUT_DIR,
    show_terminal=True
)

# model.txt'ye test sonuçlarını ekle
with open(model_txt_path, 'a', encoding='utf-8') as model_file:
    model_file.write("\n" + "=" * 70 + "\n")
    model_file.write("🧪 TEST SETİ SONUÇLARI (ORDINAL)\n")
    model_file.write("=" * 70 + "\n")
    model_file.write(f"Test Loss: {test_loss:.4f}\n")
    model_file.write(f"Test Acc (Ordinal): {test_acc:.4f} ({test_acc*100:.2f}%)\n")
    model_file.write(f"Test Örnek Sayısı: {len(X_test)}\n")

# ========================
# HISTORY KAYDETME
# ========================

history_df = pd.DataFrame(history)
history_csv_path = os.path.join(OUTPUT_DIR, 'training_history.csv')
history_df.to_csv(history_csv_path, index=False)

history_json_path = os.path.join(OUTPUT_DIR, 'training_history.json')
with open(history_json_path, 'w') as f:
    json.dump(history, f, indent=4)

# ========================
# EĞİTİM GRAFİKLERİ
# ========================

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Loss grafiği
axes[0, 0].plot(history['epoch'], history['loss'], label='Train Loss', marker='o', linewidth=2)
axes[0, 0].plot(history['epoch'], history['val_loss'], label='Val Loss', marker='s', linewidth=2)
axes[0, 0].axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch})')
axes[0, 0].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Accuracy grafiği
axes[0, 1].plot(history['epoch'], history['accuracy'], label='Train Accuracy', marker='o', linewidth=2)
axes[0, 1].plot(history['epoch'], history['val_accuracy'], label='Val Accuracy', marker='s', linewidth=2)
axes[0, 1].axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch})')
axes[0, 1].axhline(y=best_val_acc, color='green', linestyle=':', alpha=0.5, label=f'Best Val Acc ({best_val_acc:.4f})')
axes[0, 1].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Learning Rate
axes[1, 0].plot(history['epoch'], history['learning_rate'], marker='o', color='green', linewidth=2)
axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Learning Rate')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_yscale('log')

# Loss Difference
axes[1, 1].plot(history['epoch'], np.array(history['loss']) - np.array(history['val_loss']),
                marker='o', color='red', linewidth=2, label='Loss Difference (Train - Val)')
axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
axes[1, 1].axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5, label=f'Best Epoch ({best_epoch})')
axes[1, 1].set_title('Train-Val Loss Difference (Overfitting Check)', fontsize=14, fontweight='bold')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Loss Difference')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
training_plot_path = os.path.join(OUTPUT_DIR, 'training_history.png')
plt.savefig(training_plot_path, dpi=300, bbox_inches='tight')
plt.close()

# ========================
# ÖZET BİLGİLER
# ========================

print("\n" + "=" * 70)
print("📊 ÖZET BİLGİLER")
print("=" * 70)

print(f"\n📂 SPLIT BİLGİSİ:")
print(f"   📌 Train: {len(X_train)} örnek (85%)")
print(f"   📌 Validation: {len(X_val)} örnek (7.5%)")
print(f"   📌 Test: {len(X_test)} örnek (7.5%)")
print(f"   📌 Stratified: ✅ Evet")

print(f"\n🏆 BEST MODEL:")
print(f"   📌 İsim: {best_model_name}")
print(f"   📌 Epoch: {best_epoch}")
print(f"   📌 Train Loss: {best_train_loss:.4f}, Train Acc: {best_train_acc:.4f}")
print(f"   📌 Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.4f}")

print(f"\n🧪 TEST SETİ:")
print(f"   📌 Test Loss: {test_loss:.4f}")
print(f"   📌 Test Acc (Ordinal): {test_acc:.4f} ({test_acc*100:.2f}%)")

print(f"\n📁 ÇIKTI KLASÖRÜ: {OUTPUT_DIR}")
print(f"📁 Checkpoint klasörü: {CHECKPOINT_DIR} ({len(history['epoch'])} model)")
print(f"📁 Best model klasörü: {BEST_MODEL_DIR}")

print(f"\n📋 KAYDEDİLEN DOSYALAR:")
print(f"  ✅ Eğitim geçmişi: training_history.csv, training_history.json")
print(f"  ✅ Eğitim grafikleri: training_history.png")
print(f"  ✅ Model log: model.txt")
print(f"  ✅ Classification report: classification_report_TEST_BestModel_Epoch{best_epoch}.png")
print(f"  ✅ Confusion matrix (sayısal): confusion_matrix_numerical_TEST_BestModel_Epoch{best_epoch}.png")
print(f"  ✅ Confusion matrix (yüzdesel): confusion_matrix_percentage_TEST_BestModel_Epoch{best_epoch}.png")
print(f"  ✅ Tüm epochlar: {CHECKPOINT_DIR}/{MODEL_NAME}_epoch*.pth")
print(f"  ✅ En iyi model: {best_model_name}")

print("\n" + "=" * 70)
print("🎉 V4 PROGRAM BAŞARIYLA TAMAMLANDI!")
print("=" * 70)
