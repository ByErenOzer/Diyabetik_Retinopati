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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns

# EfficientNet için: pip install efficientnet_pytorch
from efficientnet_pytorch import EfficientNet

# ========================
# AYARLAR
# ========================

# Dosya yolları
CSV_PATH = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\train.csv"
IMAGE_DIR = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\train_images"

# V2 klasörü ve alt klasörler oluştur
OUTPUT_DIR = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\v2"
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "ckp")
BEST_MODEL_DIR = os.path.join(OUTPUT_DIR, "best_model")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(BEST_MODEL_DIR, exist_ok=True)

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
# VERİ YÜKLEME - TRAIN
# ========================

print("CSV dosyası okunuyor...")
df = pd.read_csv(CSV_PATH, sep=',')
files = os.listdir(IMAGE_DIR)

print(f"Toplam eğitim görüntü sayısı: {len(files)}")

# Tüm görselleri ön işle
print("Eğitim görselleri işleniyor...")
img_list = []
for i in tqdm(files):
    img_path = os.path.join(IMAGE_DIR, i)
    try:
        processed_img = preprocess_image(img_path)
        img_list.append(processed_img)
    except Exception as e:
        print(f"Hata: {i} - {e}")
        continue

x_train = np.array(img_list)
print(f"İşlenen görüntü boyutu: {x_train.shape}")

# ========================
# ORDINAL ENCODING (One-hot DEĞİL!)
# ========================

y_train = pd.get_dummies(df['diagnosis']).values
y_train_son = np.ones(y_train.shape, dtype='uint8')
y_train_son[:, 4] = y_train[:, 4]

# Geriye doğru logical_or uygula
for i in range(3, -1, -1):
    y_train_son[:, i] = np.logical_or(y_train[:, i], y_train_son[:, i + 1])

print(f"Label boyutu: {y_train_son.shape}")

# ========================
# TRAIN/VALIDATION AYIRMA
# ========================

x_train, x_val, y_train_labels, y_val_labels = train_test_split(
    x_train,
    y_train_son,
    test_size=0.15,
    random_state=2019,
    shuffle=True
)

print(f"Train boyutu: {x_train.shape}")
print(f"Validation boyutu: {x_val.shape}")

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
train_dataset = RetinaDataset(x_train, y_train_labels, transform=train_transform)
val_dataset = RetinaDataset(x_val, y_val_labels, transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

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
print("Model oluşturuldu!")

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
# ORDINAL DECODING FUNCTION
# ========================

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
# CLASSIFICATION REPORT & CONFUSION MATRIX VISUALIZATION
# ========================

def save_classification_report_and_cm(y_true, y_pred, epoch, output_dir):
    """Classification report ve confusion matrix'i hem terminale bas hem PNG olarak kaydet"""
    
    class_names = ['No DR (0)', 'Mild (1)', 'Moderate (2)', 'Severe (3)', 'Proliferative (4)']
    
    # ========================
    # CLASSIFICATION REPORT
    # ========================
    print("\n" + "=" * 70)
    print(f"VALIDATION SET - CLASSIFICATION REPORT (Epoch {epoch})")
    print("=" * 70)
    
    class_report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(class_report)
    
    # Text dosyasına kaydet
    report_txt_path = os.path.join(output_dir, f'classification_report_epoch{epoch}.txt')
    with open(report_txt_path, 'w', encoding='utf-8') as f:
        f.write(f"VALIDATION SET - CLASSIFICATION REPORT (Epoch {epoch})\n")
        f.write("=" * 70 + "\n\n")
        f.write(class_report)
    
    # Dict olarak al ve PNG'ye dönüştür
    class_report_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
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
    ax.set_title(f'Classification Report - Epoch {epoch}', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    report_png_path = os.path.join(output_dir, f'classification_report_epoch{epoch}.png')
    plt.savefig(report_png_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Classification report PNG kaydedildi: {report_png_path}")
    
    # ========================
    # CONFUSION MATRIX
    # ========================
    print("\n" + "=" * 70)
    print(f"VALIDATION SET - CONFUSION MATRIX (Epoch {epoch})")
    print("=" * 70)
    
    # Sayısal confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\n📊 Sayısal Confusion Matrix:")
    print(cm)
    
    # Yüzdesel confusion matrix
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    print("\n📊 Yüzdesel Confusion Matrix (%):")
    print(np.round(cm_percent, 2))
    
    # Görselleştirme
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Sayısal CM
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], cbar_kws={'label': 'Sayı'}, annot_kws={'size': 11})
    axes[0].set_title(f'Confusion Matrix - Sayısal (Epoch {epoch})', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Tahmin Edilen', fontsize=12)
    axes[0].set_ylabel('Gerçek', fontsize=12)
    
    # Yüzdesel CM
    sns.heatmap(cm_percent, annot=True, fmt='.2f', cmap='Greens',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], cbar_kws={'label': 'Yüzde (%)'}, annot_kws={'size': 11})
    axes[1].set_title(f'Confusion Matrix - Yüzdesel % (Epoch {epoch})', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Tahmin Edilen', fontsize=12)
    axes[1].set_ylabel('Gerçek', fontsize=12)
    
    plt.tight_layout()
    cm_png_path = os.path.join(output_dir, f'confusion_matrix_epoch{epoch}.png')
    plt.savefig(cm_png_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Confusion matrix PNG kaydedildi: {cm_png_path}")
    
    # CSV olarak kaydet
    cm_df = pd.DataFrame(cm, columns=class_names, index=class_names)
    cm_csv_path = os.path.join(output_dir, f'confusion_matrix_numerical_epoch{epoch}.csv')
    cm_df.to_csv(cm_csv_path)
    
    cm_percent_df = pd.DataFrame(cm_percent, columns=class_names, index=class_names)
    cm_percent_csv_path = os.path.join(output_dir, f'confusion_matrix_percentage_epoch{epoch}.csv')
    cm_percent_df.to_csv(cm_percent_csv_path)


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
best_model_name = ""

# model.txt dosyası
model_txt_path = os.path.join(OUTPUT_DIR, 'model.txt')

print("\n" + "=" * 70)
print("EĞİTİM BAŞLIYOR")
print("=" * 70)

with open(model_txt_path, 'w', encoding='utf-8') as model_file:
    model_file.write("EĞİTİM GEÇMİŞİ\n")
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
    
    # model.txt'ye kaydet
    with open(model_txt_path, 'a', encoding='utf-8') as model_file:
        model_file.write(f"Epoch {epoch + 1}/{epochs}\n")
        model_file.write(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}\n")
        model_file.write(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}\n")
        model_file.write(f"Learning Rate: {current_lr:.8f}\n")
        model_file.write("-" * 70 + "\n\n")
    
    # Her epoch'u checkpoint olarak kaydet
    checkpoint_name = f"efficientnet_b5_epoch{epoch + 1}.pth"
    checkpoint_path = os.path.join(CHECKPOINT_DIR, checkpoint_name)
    torch.save(model.state_dict(), checkpoint_path)
    
    # Best model kontrolü (VAL_ACC'ye göre)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch = epoch + 1
        best_model_name = f"efficientnet_b5_epoch{best_epoch}.pth"
        best_model_path = os.path.join(BEST_MODEL_DIR, best_model_name)
        torch.save(model.state_dict(), best_model_path)
        
        print(f"\n🏆 NEW BEST MODEL! Val Acc: {val_acc:.4f} -> Saved: {best_model_name}")
        
        # Best model için classification report ve confusion matrix
        y_true_classes = decode_ordinal(val_true_labels)
        y_pred_classes = decode_ordinal(val_predictions)
        save_classification_report_and_cm(y_true_classes, y_pred_classes, best_epoch, OUTPUT_DIR)
    
    # Early stopping kontrolü (val_loss için)
    early_stopping(val_loss)
    
    if early_stopping.early_stop:
        print("\n❌ Early stopping triggered!")
        break

print("\n" + "=" * 70)
print("EĞİTİM TAMAMLANDI!")
print("=" * 70)

# ========================
# BEST MODEL BİLGİSİ
# ========================

print("\n" + "=" * 70)
print("🏆 BEST MODEL BİLGİSİ")
print("=" * 70)
print(f"📌 Best Epoch: {best_epoch}")
print(f"📌 Model İsmi: {best_model_name}")
print(f"📌 Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"📌 Kayıt Yolu: {os.path.join(BEST_MODEL_DIR, best_model_name)}")

# model.txt'ye de kaydet
with open(model_txt_path, 'a', encoding='utf-8') as model_file:
    model_file.write("\n" + "=" * 70 + "\n")
    model_file.write("🏆 BEST MODEL BİLGİSİ\n")
    model_file.write("=" * 70 + "\n")
    model_file.write(f"Best Epoch: {best_epoch}\n")
    model_file.write(f"Model İsmi: {best_model_name}\n")
    model_file.write(f"Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)\n")
    model_file.write(f"Kayıt Yolu: {os.path.join(BEST_MODEL_DIR, best_model_name)}\n")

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
print(f"\n📁 Çıktı klasörü: {OUTPUT_DIR}")
print(f"📁 Checkpoint klasörü: {CHECKPOINT_DIR} ({len(history['epoch'])} model)")
print(f"📁 Best model klasörü: {BEST_MODEL_DIR}")
print(f"\n📋 Kaydedilen dosyalar:")
print(f"  ✅ Eğitim geçmişi: training_history.csv, training_history.json")
print(f"  ✅ Eğitim grafikleri: training_history.png")
print(f"  ✅ Model log: model.txt")
print(f"  ✅ Classification report: classification_report_epoch{best_epoch}.txt & .png")
print(f"  ✅ Confusion matrix: confusion_matrix_epoch{best_epoch}.png & .csv")
print(f"  ✅ Tüm epochlar: {CHECKPOINT_DIR}/efficientnet_b5_epoch*.pth")
print(f"  ✅ En iyi model: {best_model_name} (Val Acc: {best_val_acc:.4f})")

print("\n" + "=" * 70)
print("🎉 PROGRAM BAŞARIYLA TAMAMLANDI!")
print("=" * 70)
