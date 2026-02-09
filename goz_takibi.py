import cv2
import numpy as np
import os
import urllib.request

def download_cascades():
    """Gerekli yapay zeka dosyalarını indirir"""
    files = {
        'face': ('haarcascade_frontalface_default.xml', 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml'),
        'eye': ('haarcascade_eye.xml', 'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml')
    }
    
    for name, (filename, url) in files.items():
        if not os.path.exists(filename):
            print(f"📥 İndiriliyor: {filename}...")
            try:
                urllib.request.urlretrieve(url, filename)
                print("✅ Tamam.")
            except:
                print(f"❌ HATA: {filename} indirilemedi. İnternetini kontrol et.")

def detect_pupil(eye_img):
    """Gözün içindeki en karanlık noktayı (göz bebeği) bulur"""
    # Gözü gri yap ve bulanıklaştır (Gürültüyü azaltmak için)
    gray_eye = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    gray_eye = cv2.GaussianBlur(gray_eye, (7, 7), 0)
    
    # En karanlık noktayı bul (MinMaxLoc fonksiyonu)
    _, _, min_loc, _ = cv2.minMaxLoc(gray_eye)
    return min_loc

def main():
    # 1. Dosyaları Hazırla
    download_cascades()
    
    # Sınıflandırıcıları Yükle
    face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')
    
    if face_cascade.empty() or eye_cascade.empty():
        print("❌ XML dosyaları bozuk veya bulunamadı!")
        return

    cap = cv2.VideoCapture(0)
    print("👀 Göz Takibi (OpenCV Versiyonu) Başlatıldı... Çıkış için 'q'.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1) # Ayna etkisi
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Yüzleri Bul
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Varsayılan durum: Odak Yok
        status_text = "ODAK KAYBI"
        status_color = (0, 0, 255) # Kırmızı

        for (x, y, w, h) in faces:
            # Yüzü Çiz
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            # Sadece yüzün olduğu bölgede (ROI) göz ara (Daha hızlı çalışır)
            roi_gray = gray[y:y+h, x:x+w]
            roi_color = frame[y:y+h, x:x+w]
            
            # Gözleri Bul
            eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 10, minSize=(30, 30))
            
            # Eğer en az 2 göz bulduysa "Odaklandı" sayalım
            if len(eyes) >= 2:
                status_text = "ODAKLANDI"
                status_color = (0, 255, 0) # Yeşil

            for (ex, ey, ew, eh) in eyes:
                # Göz Çerçevesi
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 1)
                
                # --- Göz Bebeği Takibi (Basit Versiyon) ---
                try:
                    eye_section = roi_color[ey:ey+eh, ex:ex+ew]
                    pupil_center = detect_pupil(eye_section)
                    
                    # Göz bebeğine nokta koy (Koordinatları ana resme göre ayarla)
                    global_pupil_x = x + ex + pupil_center[0]
                    global_pupil_y = y + ey + pupil_center[1]
                    
                    cv2.circle(frame, (global_pupil_x, global_pupil_y), 4, (0, 255, 255), -1)
                    
                    # Göz bebeği sağda mı solda mı? (Basit mantık)
                    # Göz kutusunun ortasına göre kıyasla
                    if pupil_center[0] < ew / 2 - 5:
                        cv2.putText(frame, "<", (x + ex, y + ey - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                    elif pupil_center[0] > ew / 2 + 5:
                        cv2.putText(frame, ">", (x + ex + ew, y + ey - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
                        
                except Exception as e:
                    pass

        # Durum Yazısı (Sol Üst Köşe)
        cv2.rectangle(frame, (0, 0), (200, 50), (0, 0, 0), -1)
        cv2.putText(frame, status_text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        cv2.imshow('Polgrai - Goz Takibi v2', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()