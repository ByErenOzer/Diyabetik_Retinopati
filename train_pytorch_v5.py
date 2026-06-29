import pandas as pd
import numpy as np
import os
import cv2 as cv
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import copy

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

# V5 klasörü ve alt klasörler oluştur
OUTPUT_DIR = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\v5"

# Ordinal ve Softmax için ayrı klasörler
ORDINAL_DIR = os.path.join(OUTPUT_DIR, "ordinal")
SOFTMAX_DIR = os.path.join(OUTPUT_DIR, "softmax")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(ORDINAL_DIR, exist_ok=True)
os.makedirs(os.path.join(ORDINAL_DIR, "ckp"), exist_ok=True)
os.makedirs(os.path.join(ORDINAL_DIR, "best_model"), exist_ok=True)
os.makedirs(SOFTMAX_DIR, exist_ok=True)
os.makedirs(os.path.join(SOFTMAX_DIR, "ckp"), exist_ok=True)
os.makedirs(os.path.join(SOFTMAX_DIR, "best_model"), exist_ok=True)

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
    Orijinal Keras kodundaki ön işleme adımlarını birebir uygular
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
    """Tek bir diagnosis değerini ordinal encoding'e çevirir."""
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

for idx, row in tqdm(df_ordered.iterrows(), total=len(df_ordered), desc="Preprocessing"):
    img_id = row['id_code']
    diagnosis = row['diagnosis']
    img_path = os.path.join(IMAGE_DIR, f"{img_id}.png")
    
    try:
        processed_img = preprocess_image(img_path)
        img_list.append(processed_img)
        label_list.append(diagnosis)
    except Exception as e:
        print(f"Hata: {img_id} - {e}")
        continue

X = np.array(img_list)
y = np.array(label_list)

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

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.075,
    random_state=2019,
    shuffle=True,
    stratify=y
)

val_ratio = 0.075 / 0.925

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=val_ratio,
    random_state=2019,
    shuffle=True,
    stratify=y_train_val
)

print(f"\n✅ Train boyutu: {X_train.shape[0]} örnek ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"✅ Validation boyutu: {X_val.shape[0]} örnek ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"✅ Test boyutu: {X_test.shape[0]} örnek ({X_test.shape[0]/len(X)*100:.1f}%)")

# ========================
# LABEL ENCODING (Ordinal ve Softmax için)
# ========================

# Ordinal encoding
y_train_ordinal = np.array([diagnosis_to_ordinal(d) for d in y_train])
y_val_ordinal = np.array([diagnosis_to_ordinal(d) for d in y_val])
y_test_ordinal = np.array([diagnosis_to_ordinal(d) for d in y_test])

# Softmax için orijinal labels (0-4)
y_train_softmax = y_train.copy()
y_val_softmax = y_val.copy()
y_test_softmax = y_test.copy()

print(f"\nOrdinal Train shape: {y_train_ordinal.shape}")
print(f"Softmax Train shape: {y_train_softmax.shape}")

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
        
        image = Image.fromarray(image)
        
        if self.transform:
            image = self.transform(image)
        
        if isinstance(label, np.ndarray):
            label = torch.tensor(label, dtype=torch.float32)
        else:
            label = torch.tensor(label, dtype=torch.long)
        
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

# ========================
# MODEL TANIMLARI
# ========================

class OrdinalRetinaModel(nn.Module):
    """Ordinal Encoding için Model (Sigmoid çıkış)"""
    def __init__(self, num_classes=5):
        super(OrdinalRetinaModel, self).__init__()
        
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


class SoftmaxRetinaModel(nn.Module):
    """Softmax için Model (Multi-class classification)"""
    def __init__(self, num_classes=5):
        super(SoftmaxRetinaModel, self).__init__()
        
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b5')
        in_features = self.efficientnet._fc.in_features
        self.efficientnet._fc = nn.Identity()
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(in_features, num_classes)
        # Softmax CrossEntropyLoss içinde var, burada eklemeye gerek yok
    
    def forward(self, x):
        x = self.efficientnet(x)
        x = self.dropout(x)
        x = self.fc(x)
        return x  # Raw logits döndür


# ========================
# EĞİTİM FONKSİYONLARI
# ========================

def train_epoch_ordinal(model, train_loader, criterion, optimizer, device, steps_per_epoch=None):
    """Ordinal encoding için eğitim"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    step_count = 0
    for batch_idx, (images, labels) in enumerate(tqdm(train_loader, desc="Training (Ordinal)")):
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


def validate_epoch_ordinal(model, val_loader, criterion, device):
    """Ordinal encoding için validation"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation (Ordinal)"):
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


def train_epoch_softmax(model, train_loader, criterion, optimizer, device, steps_per_epoch=None):
    """Softmax için eğitim"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    step_count = 0
    for batch_idx, (images, labels) in enumerate(tqdm(train_loader, desc="Training (Softmax)")):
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
        
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        step_count += 1
    
    epoch_loss = running_loss / step_count if step_count > 0 else 0
    epoch_acc = correct / total if total > 0 else 0
    return epoch_loss, epoch_acc


def validate_epoch_softmax(model, val_loader, criterion, device):
    """Softmax için validation"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Validation (Softmax)"):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader) if len(val_loader) > 0 else 0
    epoch_acc = correct / total if total > 0 else 0
    
    return epoch_loss, epoch_acc, np.array(all_predictions), np.array(all_labels)


# ========================
# CLASSIFICATION REPORT & CONFUSION MATRIX
# ========================

def save_classification_report_and_cm(y_true, y_pred, prefix, output_dir, show_terminal=True):
    """Classification report ve confusion matrix kaydet"""
    
    class_names = ['No DR (0)', 'Mild (1)', 'Moderate (2)', 'Severe (3)', 'Proliferative (4)']
    
    if show_terminal:
        print("\n" + "=" * 70)
        print(f"🔍 CLASSIFICATION REPORT - {prefix}")
        print("=" * 70)
    
    class_report = classification_report(y_true, y_pred, target_names=class_names, digits=4, zero_division=0)
    
    if show_terminal:
        print(class_report)
    
    class_report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    
    # PNG kaydet
    fig, ax = plt.subplots(figsize=(12, 6))
    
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
    
    metrics_data.append(['', '', '', '', ''])
    metrics_data.append(['Accuracy', '', '', f"{class_report_dict['accuracy']:.4f}", f"{int(class_report_dict['weighted avg']['support'])}"])
    metrics_data.append(['Macro Avg', f"{class_report_dict['macro avg']['precision']:.4f}", f"{class_report_dict['macro avg']['recall']:.4f}", f"{class_report_dict['macro avg']['f1-score']:.4f}", f"{int(class_report_dict['macro avg']['support'])}"])
    metrics_data.append(['Weighted Avg', f"{class_report_dict['weighted avg']['precision']:.4f}", f"{class_report_dict['weighted avg']['recall']:.4f}", f"{class_report_dict['weighted avg']['f1-score']:.4f}", f"{int(class_report_dict['weighted avg']['support'])}"])
    
    table = ax.table(cellText=metrics_data, colLabels=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'], cellLoc='center', loc='center', colWidths=[0.3, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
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
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    
    if show_terminal:
        print("\n📊 Sayısal Confusion Matrix:")
        print(cm)
    
    # Sayısal CM
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f'Confusion Matrix - Sayısal ({prefix})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen', fontsize=12)
    ax.set_ylabel('Gerçek', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_numerical_{prefix}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Yüzdesel CM
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_percent = cm.astype('float') / row_sums * 100
    
    if show_terminal:
        print("\n📊 Yüzdesel Confusion Matrix (%):")
        print(np.round(cm_percent, 2))
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_percent, annot=True, fmt='.2f', cmap='Greens', xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(f'Confusion Matrix - Yüzdesel % ({prefix})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Tahmin Edilen', fontsize=12)
    ax.set_ylabel('Gerçek', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'confusion_matrix_percentage_{prefix}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    return class_report_dict, cm


# ========================
# EARLY STOPPING CLASS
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
    
    def reset(self):
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf


# ========================
# EĞİTİM PARAMETRELERİ
# ========================

epochs = 50
steps_per_epoch = 1000

# ========================
# 1. ORDINAL ENCODİNG EĞİTİMİ
# ========================

print("\n" + "=" * 80)
print("🔢 ORDINAL ENCODING İLE EĞİTİM BAŞLIYOR")
print("=" * 80)

# Dataset ve DataLoader (Ordinal)
train_dataset_ord = RetinaDataset(X_train, y_train_ordinal, transform=train_transform)
val_dataset_ord = RetinaDataset(X_val, y_val_ordinal, transform=val_transform)
test_dataset_ord = RetinaDataset(X_test, y_test_ordinal, transform=val_transform)

train_loader_ord = DataLoader(train_dataset_ord, batch_size=2, shuffle=True)
val_loader_ord = DataLoader(val_dataset_ord, batch_size=2, shuffle=False)
test_loader_ord = DataLoader(test_dataset_ord, batch_size=2, shuffle=False)

# Model, Loss, Optimizer
model_ordinal = OrdinalRetinaModel(num_classes=5).to(device)
criterion_ordinal = nn.BCELoss()
optimizer_ordinal = optim.Adam(model_ordinal.parameters(), lr=0.00005)
scheduler_ordinal = optim.lr_scheduler.ReduceLROnPlateau(optimizer_ordinal, mode='min', factor=0.25, patience=3, verbose=True, min_lr=0.000001)
early_stopping_ordinal = EarlyStopping(patience=8, verbose=True)

# History
history_ordinal = {'epoch': [], 'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': [], 'learning_rate': []}
best_val_acc_ord = 0.0
best_epoch_ord = 0
best_train_loss_ord, best_train_acc_ord, best_val_loss_ord = 0.0, 0.0, 0.0

# model.txt
model_txt_ord = os.path.join(ORDINAL_DIR, 'model.txt')
with open(model_txt_ord, 'w', encoding='utf-8') as f:
    f.write("ORDINAL ENCODING EĞİTİM GEÇMİŞİ\n" + "=" * 70 + "\n\n")

for epoch in range(epochs):
    print(f"\n[ORDINAL] Epoch {epoch + 1}/{epochs}")
    print("-" * 70)
    
    train_loss, train_acc = train_epoch_ordinal(model_ordinal, train_loader_ord, criterion_ordinal, optimizer_ordinal, device, steps_per_epoch)
    val_loss, val_acc, _, _ = validate_epoch_ordinal(model_ordinal, val_loader_ord, criterion_ordinal, device)
    
    current_lr = optimizer_ordinal.param_groups[0]['lr']
    scheduler_ordinal.step(val_loss)
    
    history_ordinal['epoch'].append(epoch + 1)
    history_ordinal['loss'].append(train_loss)
    history_ordinal['accuracy'].append(train_acc)
    history_ordinal['val_loss'].append(val_loss)
    history_ordinal['val_accuracy'].append(val_acc)
    history_ordinal['learning_rate'].append(current_lr)
    
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    with open(model_txt_ord, 'a', encoding='utf-8') as f:
        f.write(f"Epoch {epoch + 1}/{epochs}\n")
        f.write(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}\n")
        f.write(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}\n")
        f.write("-" * 70 + "\n\n")
    
    # Checkpoint kaydet
    torch.save(model_ordinal.state_dict(), os.path.join(ORDINAL_DIR, "ckp", f"{MODEL_NAME}_epoch{epoch + 1}.pth"))
    
    # Best model kontrolü
    if val_acc > best_val_acc_ord:
        best_val_acc_ord = val_acc
        best_epoch_ord = epoch + 1
        best_train_loss_ord, best_train_acc_ord, best_val_loss_ord = train_loss, train_acc, val_loss
        print(f"\n🏆 [ORDINAL] NEW BEST MODEL! Val Acc: {val_acc:.4f} (Epoch {best_epoch_ord})")
    
    early_stopping_ordinal(val_loss)
    if early_stopping_ordinal.early_stop:
        print("\n❌ [ORDINAL] Early stopping triggered!")
        break

# Best model kaydet
best_model_ord = torch.load(os.path.join(ORDINAL_DIR, "ckp", f"{MODEL_NAME}_epoch{best_epoch_ord}.pth"))
model_ordinal.load_state_dict(best_model_ord)
torch.save(model_ordinal.state_dict(), os.path.join(ORDINAL_DIR, "best_model", f"{MODEL_NAME}_best_epoch{best_epoch_ord}.pth"))

# Test (Ordinal)
print("\n🧪 [ORDINAL] TEST SETİ DEĞERLENDİRME")
model_ordinal.eval()
all_ord_preds, all_ord_labels = [], []
test_loss_ord, test_correct_ord, test_total_ord = 0.0, 0, 0

with torch.no_grad():
    for images, labels in tqdm(test_loader_ord, desc="Test (Ordinal)"):
        images, labels = images.to(device), labels.to(device)
        outputs = model_ordinal(images)
        loss = criterion_ordinal(outputs, labels)
        test_loss_ord += loss.item()
        
        predicted = (outputs > 0.5).float()
        test_total_ord += labels.numel()
        test_correct_ord += (predicted == labels).sum().item()
        
        all_ord_preds.extend(predicted.cpu().numpy())
        all_ord_labels.extend(labels.cpu().numpy())

test_acc_ord = test_correct_ord / test_total_ord
test_loss_ord = test_loss_ord / len(test_loader_ord)

y_true_ord = decode_ordinal(np.array(all_ord_labels))
y_pred_ord = decode_ordinal(np.array(all_ord_preds))

print(f"\n📊 [ORDINAL] Test Loss: {test_loss_ord:.4f}, Test Acc (Ordinal): {test_acc_ord:.4f}")
save_classification_report_and_cm(y_true_ord, y_pred_ord, f"ORDINAL_TEST_Epoch{best_epoch_ord}", ORDINAL_DIR)

# History kaydet
pd.DataFrame(history_ordinal).to_csv(os.path.join(ORDINAL_DIR, 'training_history.csv'), index=False)


# ========================
# 2. SOFTMAX EĞİTİMİ
# ========================

print("\n" + "=" * 80)
print("🎯 SOFTMAX (MULTI-CLASS) İLE EĞİTİM BAŞLIYOR")
print("=" * 80)

# Dataset ve DataLoader (Softmax)
train_dataset_soft = RetinaDataset(X_train, y_train_softmax, transform=train_transform)
val_dataset_soft = RetinaDataset(X_val, y_val_softmax, transform=val_transform)
test_dataset_soft = RetinaDataset(X_test, y_test_softmax, transform=val_transform)

train_loader_soft = DataLoader(train_dataset_soft, batch_size=2, shuffle=True)
val_loader_soft = DataLoader(val_dataset_soft, batch_size=2, shuffle=False)
test_loader_soft = DataLoader(test_dataset_soft, batch_size=2, shuffle=False)

# Model, Loss, Optimizer
model_softmax = SoftmaxRetinaModel(num_classes=5).to(device)
criterion_softmax = nn.CrossEntropyLoss()
optimizer_softmax = optim.Adam(model_softmax.parameters(), lr=0.00005)
scheduler_softmax = optim.lr_scheduler.ReduceLROnPlateau(optimizer_softmax, mode='min', factor=0.25, patience=3, verbose=True, min_lr=0.000001)
early_stopping_softmax = EarlyStopping(patience=8, verbose=True)

# History
history_softmax = {'epoch': [], 'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': [], 'learning_rate': []}
best_val_acc_soft = 0.0
best_epoch_soft = 0
best_train_loss_soft, best_train_acc_soft, best_val_loss_soft = 0.0, 0.0, 0.0

# model.txt
model_txt_soft = os.path.join(SOFTMAX_DIR, 'model.txt')
with open(model_txt_soft, 'w', encoding='utf-8') as f:
    f.write("SOFTMAX EĞİTİM GEÇMİŞİ\n" + "=" * 70 + "\n\n")

for epoch in range(epochs):
    print(f"\n[SOFTMAX] Epoch {epoch + 1}/{epochs}")
    print("-" * 70)
    
    train_loss, train_acc = train_epoch_softmax(model_softmax, train_loader_soft, criterion_softmax, optimizer_softmax, device, steps_per_epoch)
    val_loss, val_acc, _, _ = validate_epoch_softmax(model_softmax, val_loader_soft, criterion_softmax, device)
    
    current_lr = optimizer_softmax.param_groups[0]['lr']
    scheduler_softmax.step(val_loss)
    
    history_softmax['epoch'].append(epoch + 1)
    history_softmax['loss'].append(train_loss)
    history_softmax['accuracy'].append(train_acc)
    history_softmax['val_loss'].append(val_loss)
    history_softmax['val_accuracy'].append(val_acc)
    history_softmax['learning_rate'].append(current_lr)
    
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    with open(model_txt_soft, 'a', encoding='utf-8') as f:
        f.write(f"Epoch {epoch + 1}/{epochs}\n")
        f.write(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}\n")
        f.write(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}\n")
        f.write("-" * 70 + "\n\n")
    
    # Checkpoint kaydet
    torch.save(model_softmax.state_dict(), os.path.join(SOFTMAX_DIR, "ckp", f"{MODEL_NAME}_epoch{epoch + 1}.pth"))
    
    # Best model kontrolü
    if val_acc > best_val_acc_soft:
        best_val_acc_soft = val_acc
        best_epoch_soft = epoch + 1
        best_train_loss_soft, best_train_acc_soft, best_val_loss_soft = train_loss, train_acc, val_loss
        print(f"\n🏆 [SOFTMAX] NEW BEST MODEL! Val Acc: {val_acc:.4f} (Epoch {best_epoch_soft})")
    
    early_stopping_softmax(val_loss)
    if early_stopping_softmax.early_stop:
        print("\n❌ [SOFTMAX] Early stopping triggered!")
        break

# Best model kaydet
best_model_soft = torch.load(os.path.join(SOFTMAX_DIR, "ckp", f"{MODEL_NAME}_epoch{best_epoch_soft}.pth"))
model_softmax.load_state_dict(best_model_soft)
torch.save(model_softmax.state_dict(), os.path.join(SOFTMAX_DIR, "best_model", f"{MODEL_NAME}_best_epoch{best_epoch_soft}.pth"))

# Test (Softmax)
print("\n🧪 [SOFTMAX] TEST SETİ DEĞERLENDİRME")
model_softmax.eval()
all_soft_preds, all_soft_labels = [], []
test_loss_soft, test_correct_soft, test_total_soft = 0.0, 0, 0

with torch.no_grad():
    for images, labels in tqdm(test_loader_soft, desc="Test (Softmax)"):
        images, labels = images.to(device), labels.to(device)
        outputs = model_softmax(images)
        loss = criterion_softmax(outputs, labels)
        test_loss_soft += loss.item()
        
        _, predicted = torch.max(outputs, 1)
        test_total_soft += labels.size(0)
        test_correct_soft += (predicted == labels).sum().item()
        
        all_soft_preds.extend(predicted.cpu().numpy())
        all_soft_labels.extend(labels.cpu().numpy())

test_acc_soft = test_correct_soft / test_total_soft
test_loss_soft = test_loss_soft / len(test_loader_soft)

print(f"\n📊 [SOFTMAX] Test Loss: {test_loss_soft:.4f}, Test Acc: {test_acc_soft:.4f}")
save_classification_report_and_cm(np.array(all_soft_labels), np.array(all_soft_preds), f"SOFTMAX_TEST_Epoch{best_epoch_soft}", SOFTMAX_DIR)

# History kaydet
pd.DataFrame(history_softmax).to_csv(os.path.join(SOFTMAX_DIR, 'training_history.csv'), index=False)


# ========================
# KARŞILAŞTIRMA SONUÇLARI
# ========================

print("\n" + "=" * 80)
print("📊 KARŞILAŞTIRMA SONUÇLARI")
print("=" * 80)

comparison_data = {
    'Metric': ['Best Epoch', 'Best Val Acc', 'Test Loss', 'Test Acc', 'Test Class Acc (from report)'],
    'ORDINAL': [
        best_epoch_ord, 
        f"{best_val_acc_ord:.4f}", 
        f"{test_loss_ord:.4f}", 
        f"{test_acc_ord:.4f} (Ordinal)",
        f"{accuracy_score(y_true_ord, y_pred_ord):.4f} (Class)"
    ],
    'SOFTMAX': [
        best_epoch_soft, 
        f"{best_val_acc_soft:.4f}", 
        f"{test_loss_soft:.4f}", 
        f"{test_acc_soft:.4f}",
        f"{test_acc_soft:.4f}"
    ]
}

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# Karşılaştırma tablosu kaydet
comparison_df.to_csv(os.path.join(OUTPUT_DIR, 'comparison_ordinal_vs_softmax.csv'), index=False)

# Karşılaştırma grafiği
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Val Accuracy karşılaştırma
ax1 = axes[0]
epochs_ord = history_ordinal['epoch']
epochs_soft = history_softmax['epoch']
ax1.plot(epochs_ord, history_ordinal['val_accuracy'], label='Ordinal Val Acc', marker='o', linewidth=2)
ax1.plot(epochs_soft, history_softmax['val_accuracy'], label='Softmax Val Acc', marker='s', linewidth=2)
ax1.set_title('Validation Accuracy Karşılaştırma', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Val Loss karşılaştırma
ax2 = axes[1]
ax2.plot(epochs_ord, history_ordinal['val_loss'], label='Ordinal Val Loss', marker='o', linewidth=2)
ax2.plot(epochs_soft, history_softmax['val_loss'], label='Softmax Val Loss', marker='s', linewidth=2)
ax2.set_title('Validation Loss Karşılaştırma', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'comparison_ordinal_vs_softmax.png'), dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ Karşılaştırma grafiği kaydedildi: {os.path.join(OUTPUT_DIR, 'comparison_ordinal_vs_softmax.png')}")

print("\n" + "=" * 80)
print("🎉 V5 PROGRAM BAŞARIYLA TAMAMLANDI!")
print("=" * 80)
print(f"\n📁 Çıktı klasörü: {OUTPUT_DIR}")
print(f"📁 Ordinal sonuçlar: {ORDINAL_DIR}")
print(f"📁 Softmax sonuçlar: {SOFTMAX_DIR}")
