import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import time
import os
import copy

# --- AYARLAR ---
# CPU ile çalışacağımız için Batch Size'ı düşürdüm, daha seri akar.
BATCH_SIZE = 16  
NUM_EPOCHS = 5   # Şimdilik 5 tur yapalım, çalıştığını gör yeter.
LEARNING_RATE = 0.001

# BURAYA KENDİ KLASÖR YOLUNU YAPIŞTIR
TRAIN_DIR = r"C:\Users\efsun\Desktop\1.modül\dataset\Train"
VAL_DIR = r"C:\Users\efsun\Desktop\1.modül\dataset\Test"

def main():
    # --- KRİTİK DEĞİŞİKLİK ---
    # Dayı senin RTX 5050 çok yeni olduğu için şimdilik CPU'ya zorluyoruz.
    # Yoksa hata verip duracak.
    device = torch.device("cpu")
    print(f"⚠️ RTX 5050 (Blackwell) çok yeni olduğu için PyTorch henüz desteklemiyor.")
    print(f"💪 Mecburen İŞLEMCİ (CPU) gücüyle devam ediyoruz! Merak etme, çalışır.")

    # 2. Veri Dönüşümleri
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((128, 128)), # Resmi biraz küçülttüm ki CPU'da HIZLI aksın (224 yerine 128)
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    print("📂 Veriler yükleniyor...")
    
    # Veri Setlerini Yükle
    image_datasets = {
        'train': datasets.ImageFolder(TRAIN_DIR, data_transforms['train']),
        'val': datasets.ImageFolder(VAL_DIR, data_transforms['val'])
    }

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        'val': DataLoader(image_datasets['val'], batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    
    print(f"✅ Toplam Eğitim Resmi: {dataset_sizes['train']}")
    print(f"🏷️ Sınıflar: {class_names}")

    # 3. Modeli Hazırla (ResNet18)
    print("🧠 Model hazırlanıyor...")
    model_ft = models.resnet18(weights='IMAGENET1K_V1')

    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(num_ftrs, len(class_names))

    model_ft = model_ft.to(device)

    # 4. Hata ve Optimizasyon
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model_ft.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # 5. EĞİTİM DÖNGÜSÜ
    since = time.time()
    best_model_wts = copy.deepcopy(model_ft.state_dict())
    best_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f'\nEpoch {epoch + 1}/{NUM_EPOCHS}')
        print('-' * 20)

        for phase in ['train', 'val']:
            if phase == 'train':
                model_ft.train()
            else:
                model_ft.eval()

            running_loss = 0.0
            running_corrects = 0

            # İlerleme çubuğu gibi yazdıralım
            batch_count = 0
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model_ft(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Ekrana hareket gelsin diye her 50 adımda bir nokta koyalım
                batch_count += 1
                if batch_count % 50 == 0:
                    print(".", end="", flush=True)

            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'\n{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model_ft.state_dict())
                torch.save(model_ft.state_dict(), 'en_iyi_duygu_modelim.pth')
                print("💾 Kaydedildi!")

    time_elapsed = time.time() - since
    print(f'\n🏁 BİTTİ! Süre: {time_elapsed // 60:.0f}dk {time_elapsed % 60:.0f}sn')

if __name__ == '__main__':
    main()