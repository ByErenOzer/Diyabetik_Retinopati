import pandas as pd
import numpy as np
import os
import cv2 as cv
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

# EfficientNet için: pip install efficientnet_pytorch
from efficientnet_pytorch import EfficientNet

# ========================
# AYARLAR
# ========================

# Dosya yolları
CSV_PATH = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\train.csv"
IMAGE_DIR = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\train_images"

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
# VERİ YÜKLEME
# ========================

print("CSV dosyası okunuyor...")
df = pd.read_csv(CSV_PATH, sep=',')
files = os.listdir(IMAGE_DIR)

print(f"Toplam görüntü sayısı: {len(files)}")

# Tüm görselleri ön işle
print("Görseller işleniyor...")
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
# Açıklama: id 4 olan bir fotoğrafın aslında diğer bulguların da bulunduğu bilinmektedir
# Bu yüzden model daha iyi eğitmek için şu şekilde çevrilmesi gerekmektedir:
# Seviye 0: [1,0,0,0,0]
# Seviye 1: [1,1,0,0,0]
# Seviye 2: [1,1,1,0,0]
# Seviye 3: [1,1,1,1,0]
# Seviye 4: [1,1,1,1,1]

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
# Orijinal kodda: horizontal_flip=True, vertical_flip=True
# Normalize YOK - EfficientNet kendi içinde yapıyor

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

# batch_size=2 (orijinal kodda olduğu gibi)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

# ========================
# MODEL (EfficientNet-B5)
# ========================

class RetinaModel(nn.Module):
    def __init__(self, num_classes=5):
        super(RetinaModel, self).__init__()
        
        # EfficientNet-B5 (ImageNet ağırlıkları ile)
        # Orijinal Keras kodunda: EfficientNetB5(weights='imagenet', include_top=False, input_shape=(400,400,3))
        self.efficientnet = EfficientNet.from_pretrained('efficientnet-b5')
        
        # Son FC katmanını kaldır (include_top=False gibi)
        in_features = self.efficientnet._fc.in_features
        self.efficientnet._fc = nn.Identity()
        
        # Orijinal kodda: GlobalAveragePooling2D() -> Dropout(0.5) -> Dense(5, activation='sigmoid')
        # EfficientNet zaten Global Average Pooling içeriyor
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

# Orijinal kodda: loss='binary_crossentropy', optimizer=Adam(learning_rate=0.00005)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.00005)

# ReduceLROnPlateau
# Orijinal kodda: monitor='val_loss', patience=3, factor=0.25, min_lr=0.000001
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
        
        # Accuracy hesaplama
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
    
    epoch_loss = running_loss / len(val_loader) if len(val_loader) > 0 else 0
    epoch_acc = correct / total if total > 0 else 0
    return epoch_loss, epoch_acc


# ========================
# EĞİTİM
# ========================

epochs = 5
steps_per_epoch = 1000  # Orijinal kodda steps_per_epoch=1000

history = {
    'loss': [],
    'accuracy': [],
    'val_loss': [],
    'val_accuracy': []
}

print("\n" + "=" * 50)
print("EĞİTİM BAŞLIYOR")
print("=" * 50)

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")
    print("-" * 30)
    
    train_loss, train_acc = train_epoch(
        model, train_loader, criterion, optimizer, device, steps_per_epoch
    )
    val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
    
    # ReduceLROnPlateau güncelle
    scheduler.step(val_loss)
    
    # History kaydet
    history['loss'].append(train_loss)
    history['accuracy'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_acc)
    
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

print("\n" + "=" * 50)
print("EĞİTİM TAMAMLANDI!")
print("=" * 50)

# ========================
# MODELİ KAYDET
# ========================

model_save_path = r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\model_efficientnet_b5.pth"
torch.save(model.state_dict(), model_save_path)
print(f"\nModel kaydedildi: {model_save_path}")

# ========================
# EĞİTİM GRAFİĞİ
# ========================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss grafiği
axes[0].plot(history['loss'], label='Train Loss')
axes[0].plot(history['val_loss'], label='Val Loss')
axes[0].set_title('Model Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()

# Accuracy grafiği
axes[1].plot(history['accuracy'], label='Train Accuracy')
axes[1].plot(history['val_accuracy'], label='Val Accuracy')
axes[1].set_title('Model Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()

plt.tight_layout()
plt.savefig(r"c:\Users\doganeren.ozer\Desktop\diyabetik_retinopati\training_history.png")
plt.show()

print("\nEğitim grafiği kaydedildi: training_history.png")
