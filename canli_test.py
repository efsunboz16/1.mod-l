import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2
from PIL import Image
import numpy as np
import os
import urllib.request # Dosyayı internetten indirmek için

# --- AYARLAR ---
MODEL_PATH = 'en_iyi_duygu_modelim.pth'
# Eğer sınıfların farklıysa burayı güncelle (Klasör isimlerine göre alfabetik)
CLASS_NAMES = ['anger', 'contempt', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def main():
    device = torch.device("cpu")
    print(f"Test cihazı: {device}")

    # 1. Modeli Yükle
    print("🧠 Model yükleniyor...")
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
    
    # Hata yakalama ekledik
    if not os.path.exists(MODEL_PATH):
        print(f"HATA: '{MODEL_PATH}' dosyası bulunamadı! Eğitimi tamamladın mı?")
        return

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    except Exception as e:
        print(f"Model yükleme hatası: {e}")
        return

    model = model.to(device)
    model.eval()
    print("✅ Model hazır!")

    test_transforms = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 2. Yüz Tanıma Dosyasını İndir (Türkçe karakter sorununu çözen kısım)
    face_xml = 'haarcascade_frontalface_default.xml'
    
    if not os.path.exists(face_xml):
        print("📥 Yüz tanıma dosyası indiriliyor (Bir kerelik)...")
        url = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
        try:
            urllib.request.urlretrieve(url, face_xml)
            print("✅ İndirme tamamlandı!")
        except:
            print("❌ İnternet hatası! Dosya indirilemedi.")
            return

    # Şimdi dosyayı direkt yanından okuyor, klasör ismindeki 'ü' harfi bozamıyor
    face_cascade = cv2.CascadeClassifier(face_xml)
    
    # Dosya bozuk mu kontrol et
    if face_cascade.empty():
        print("❌ HATA: XML dosyası yüklenemedi. Klasör yolunda Türkçe karakter sorunu devam ediyor olabilir.")
        return

    cap = cv2.VideoCapture(0)

    print("🎥 Kamera açılıyor... Çıkmak için 'q' tuşuna bas.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Kameradan görüntü alınamıyor!")
            break

        # Ayna etkisi (Kamerayı ters çevir ki saçmalanmasın)
        frame = cv2.flip(frame, 1)

        # Griye çevir (Yüz tespiti için)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Yüzleri bul
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        for (x, y, w, h) in faces:
            # Yüzü kes
            face_img = frame[y:y+h, x:x+w]
            
            if face_img.size == 0: continue

            # Modele ver (PIL formatına çevirip)
            try:
                face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
                face_tensor = test_transforms(face_pil).unsqueeze(0).to(device)

                with torch.no_grad():
                    outputs = model(face_tensor)
                    _, preds = torch.max(outputs, 1)
                    prediction = CLASS_NAMES[preds.item()]
                    
                    # Olasılık skoru
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                    score = probs[0][preds.item()].item()

                # Çizim
                # Kutucuk rengi: Skora göre değişsin (Yeşil güvenli, Sarı şüpheli)
                color = (0, 255, 0) if score > 0.6 else (0, 255, 255)
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                label = f"{prediction} ({score:.2f})"
                # Yazının arka planına siyah bant çekelim ki okunsun
                cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
                cv2.putText(frame, label, (x + 5, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            
            except Exception as e:
                pass # Hata olursa program çökmesin, devam etsin

        cv2.imshow('Polgrai - Dayi Edition', frame)

        # 'q' tuşu ile çıkış
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()