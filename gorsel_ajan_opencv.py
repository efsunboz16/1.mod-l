import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import os
import urllib.request

# --- 1. AYARLAR ---
MODEL_PATH = 'en_iyi_duygu_modelim.pth' 
# Klasör isimlerine göre alfabetik sıra (Eğitimdekiyle aynı olmalı)
CLASS_NAMES = ['anger', 'contempt', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
# Türkçeleri (Ekrana basmak için)
TR_CLASSES = {
    'anger': 'KIZGIN', 'contempt': 'KUCUMSEME', 'disgust': 'IGRENME', 
    'fear': 'KORKU', 'happy': 'MUTLU', 'neutral': 'NOTR', 
    'sad': 'UZGUN', 'surprise': 'SASKIN'
}

def download_files():
    """Gerekli XML dosyalarını indirir"""
    files = {
        'face': ('haarcascade_frontalface_default.xml', 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'),
        'eye': ('haarcascade_eye.xml', 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml')
    }
    for name, (filename, url) in files.items():
        if not os.path.exists(filename):
            print(f"📥 İndiriliyor: {filename}...")
            try:
                urllib.request.urlretrieve(url, filename)
            except:
                print(f"❌ HATA: {filename} indirilemedi!")

def load_emotion_model():
    """PyTorch Modelini Yükler"""
    device = torch.device("cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    
    if not os.path.exists(MODEL_PATH):
        print(f"❌ HATA: Model dosyası ({MODEL_PATH}) bulunamadı!")
        return None, None, None

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("✅ Duygu Modeli Yüklendi!")
    except Exception as e:
        print(f"❌ Model yükleme hatası: {e}")
        return None, None, None

    model.eval()
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return model, transform, device

def detect_pupil_direction(eye_img):
    """Gözün içindeki karanlık noktaya göre yön tayini"""
    gray_eye = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    gray_eye = cv2.GaussianBlur(gray_eye, (7, 7), 0)
    _, _, min_loc, _ = cv2.minMaxLoc(gray_eye) # En karanlık nokta
    
    h, w = gray_eye.shape
    pupil_x = min_loc[0]
    
    # Basit eşik değerleri (Gözün sağı solu)
    if pupil_x < w * 0.4:
        return "SAG", min_loc # (Ayna etkisinden dolayı ters olabilir)
    elif pupil_x > w * 0.6:
        return "SOL", min_loc
    else:
        return "MERKEZ", min_loc

def get_psychology(emotion, gaze):
    """Duygu ve Bakışı birleştirip yorum yapar"""
    text = "ANALIZ EDILIYOR..."
    color = (200, 200, 200) # Gri

    # 1. Göz Teması VAR (Merkez)
    if gaze == "MERKEZ":
        if emotion == 'happy':
            text = "OZGUVENLI & POZITIF"; color = (0, 255, 0) # Yeşil
        elif emotion == 'neutral':
            text = "ODAKLI & SAKIN"; color = (0, 255, 255) # Sarı
        elif emotion == 'anger':
            text = "AGRESIF / TEHDITKAR"; color = (0, 0, 255) # Kırmızı
        elif emotion == 'contempt':
            text = "KIBIRLI / SUPHELI"; color = (0, 0, 255)

    # 2. Göz Teması YOK (Sağa/Sola Bakıyor)
    else:
        if emotion in ['fear', 'sad', 'surprise']:
            text = "KAYGILI / CEKINGEN"; color = (0, 128, 255) # Turuncu
        elif emotion == 'happy':
            text = "DIKKAT DAGINIKLIGI"; color = (0, 255, 255)
        elif emotion == 'neutral':
            text = "DUSUNCELI / SIKILMIS"; color = (100, 100, 100)
        else:
            text = "GOZ KACIRIYOR"; color = (0, 0, 255)
            
    return text, color

# --- ANA PROGRAM ---
def main():
    download_files()
    model, transform, device = load_emotion_model()
    if model is None: return

    # Haar Cascades
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')

    cap = cv2.VideoCapture(0)
    print("🕵️ OPENCV AJANI DEVREDE! Çıkış için 'q' basın.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1) # Ayna etkisi
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            # --- 1. DUYGU ANALİZİ ---
            face_img = frame[y:y+h, x:x+w]
            try:
                pil_img = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
                input_tensor = transform(pil_img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(input_tensor)
                    probs = torch.nn.functional.softmax(output, dim=1)
                    score, idx = torch.max(probs, 1)
                    emotion_eng = CLASS_NAMES[idx.item()]
                    emotion_tr = TR_CLASSES.get(emotion_eng, emotion_eng)
            except:
                emotion_eng = "neutral"
                emotion_tr = "NOTR"

            # --- 2. GÖZ ANALİZİ (Sadece yüz bölgesinde ara) ---
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10, minSize=(20, 20))
            
            gaze_status = "MERKEZ" # Varsayılan (Göz bulamazsa merkez saymasın diye aşağıda değiştirilebilir)
            eye_count = 0
            
            for (ex, ey, ew, eh) in eyes:
                eye_count += 1
                # Göz bölgesini kes
                eye_roi_color = face_img[ey:ey+eh, ex:ex+ew]
                direction, pupil_loc = detect_pupil_direction(eye_roi_color)
                
                # Sadece 1 gözün bile sağa/sola bakması yeterli
                if direction != "MERKEZ":
                    gaze_status = direction
                
                # Göz bebeğini işaretle
                cv2.circle(frame, (x+ex+pupil_loc[0], y+ey+pupil_loc[1]), 3, (0, 255, 255), -1)
                cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), (0, 255, 0), 1)

            if eye_count < 2:
                gaze_status = "BELIRSIZ"

            # --- 3. BÜYÜK YORUM ---
            inference_text, box_color = get_psychology(emotion_eng, gaze_status)

            # --- 4. ÇİZİM ---
            cv2.rectangle(frame, (x, y), (x+w, y+h), box_color, 2)
            
            # Bilgi Kutusu (Kafanın Üstü)
            cv2.rectangle(frame, (x, y-70), (x+w, y), box_color, -1)
            cv2.putText(frame, f"Duygu: {emotion_tr}", (x+5, y-50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(frame, f"Goz: {gaze_status}", (x+5, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            
            # Büyük Sonuç Yazısı (Resmin Altına)
            cv2.putText(frame, inference_text, (50, frame.shape[0]-50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, box_color, 3)

        cv2.imshow('Polgrai - OpenCV Ajan', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()