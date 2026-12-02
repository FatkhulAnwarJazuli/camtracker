import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")

# Download model tangan (sekali saja)
if not os.path.exists(MODEL_PATH):
    print("Download model tangan...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
    os.replace(MODEL_PATH + ".part", MODEL_PATH)  # baru dipakai kalau download selesai
    print("Model selesai di-download.")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,  # maksimal tangan yang dideteksi
)

# Garis penghubung antar titik jari
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # jempol
    (0, 5), (5, 6), (6, 7), (7, 8),          # telunjuk
    (5, 9), (9, 10), (10, 11), (11, 12),     # jari tengah
    (9, 13), (13, 14), (14, 15), (15, 16),   # jari manis
    (13, 17), (17, 18), (18, 19), (19, 20),  # kelingking
    (0, 17),
]

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("Webcam tidak terbaca! Tutup aplikasi lain yang sedang memakai kamera.")
    raise SystemExit
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
start = time.time()
prev = start
last_ts = -1
fps = 0

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.time() - start) * 1000), last_ts + 1)
        last_ts = ts
        result = landmarker.detect_for_video(mp_image, ts)

        for hand in result.hand_landmarks:
            pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
            for a, b in CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (255, 255, 255), 2)
            for i, p in enumerate(pts):
                # merah = ujung jempol (4) & telunjuk (8), nanti jadi sudut kotak
                color = (0, 0, 255) if i in (4, 8) else (0, 255, 0)
                cv2.circle(frame, p, 6 if i in (4, 8) else 4, color, -1)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
        prev = now
        cv2.putText(frame, f"Tangan: {len(result.hand_landmarks)}  FPS: {fps:.0f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Deteksi Tangan", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()