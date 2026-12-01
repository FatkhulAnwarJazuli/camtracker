import cv2
import mediapipe as mp

print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Webcam tidak terbaca!")
    raise SystemExit

print("Webcam OK. Tekan Q untuk keluar.")
while True:
    ok, frame = cap.read()
    if not ok:
        print("Gagal membaca frame")
        break
    frame = cv2.flip(frame, 1)
    cv2.imshow("Tes Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()