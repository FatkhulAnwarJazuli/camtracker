import os
import random
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("Download model tangan...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH + ".part")
    os.replace(MODEL_PATH + ".part", MODEL_PATH)  # baru dipakai kalau download selesai
    print("Model selesai di-download.")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
)

MIN_SIZE = 40  # kotak lebih kecil dari ini (pixel) tidak diberi efek


# ================= EFEK =================

def efek_bw(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.4, beta=-30)  # kontras lebih tajam
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def efek_glitch(roi):
    out = roi.copy()
    h, w = out.shape[:2]

    # 1. geser kanal warna merah & biru (efek RGB split)
    shift = max(3, w // 25)
    b, g, r = cv2.split(out)
    r = np.roll(r, shift, axis=1)
    b = np.roll(b, -shift, axis=1)
    out = cv2.merge([b, g, r])

    # 2. potongan horizontal yang bergeser acak
    for _ in range(random.randint(2, 6)):
        y = random.randint(0, h - 1)
        tebal = random.randint(2, max(3, h // 8))
        dx = random.randint(-w // 6, w // 6)
        out[y:y + tebal] = np.roll(out[y:y + tebal], dx, axis=1)

    # 3. garis-garis gelap ala layar TV jadul
    out[::3] = (out[::3] * 0.6).astype(np.uint8)
    return out


def efek_pixel(roi):
    h, w = roi.shape[:2]
    kecil = cv2.resize(roi, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(kecil, (w, h), interpolation=cv2.INTER_NEAREST)


def efek_negatif(roi):
    return cv2.bitwise_not(roi)


EFEK = {
    "1": ("Hitam-Putih", efek_bw),
    "2": ("Glitch", efek_glitch),
    "3": ("Pixel", efek_pixel),
    "4": ("Negatif", efek_negatif),
}


def gambar_sudut(img, x1, y1, x2, y2, warna=(255, 255, 255)):
    """Bingkai gaya HUD: hanya sudut-sudutnya + garis tipis."""
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 1)
    p = max(10, min(x2 - x1, y2 - y1) // 5)
    t = 3
    cv2.line(img, (x1, y1), (x1 + p, y1), warna, t); cv2.line(img, (x1, y1), (x1, y1 + p), warna, t)
    cv2.line(img, (x2, y1), (x2 - p, y1), warna, t); cv2.line(img, (x2, y1), (x2, y1 + p), warna, t)
    cv2.line(img, (x1, y2), (x1 + p, y2), warna, t); cv2.line(img, (x1, y2), (x1, y2 - p), warna, t)
    cv2.line(img, (x2, y2), (x2 - p, y2), warna, t); cv2.line(img, (x2, y2), (x2, y2 - p), warna, t)


# ================= PROGRAM UTAMA =================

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
mode = "0"  # 0 = campur (tiap tangan beda efek)

print("Tombol: 0 = campur, 1 = hitam-putih, 2 = glitch, 3 = pixel, 4 = negatif, Q = keluar")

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

        for i, hand in enumerate(result.hand_landmarks):
            jempol = (int(hand[4].x * w), int(hand[4].y * h))
            telunjuk = (int(hand[8].x * w), int(hand[8].y * h))

            x1, x2 = sorted((jempol[0], telunjuk[0]))
            y1, y2 = sorted((jempol[1], telunjuk[1]))
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)

            if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
                continue  # jari terlalu rapat, kotak terlalu kecil

            # pilih efek
            if mode == "0":
                sisi = result.handedness[i][0].category_name  # "Left" / "Right"
                nama, fungsi = EFEK["1"] if sisi == "Left" else EFEK["2"]
            else:
                nama, fungsi = EFEK[mode]

            roi = frame[y1:y2, x1:x2]
            frame[y1:y2, x1:x2] = fungsi(roi)

            gambar_sudut(frame, x1, y1, x2, y2)
            cv2.circle(frame, jempol, 5, (0, 0, 255), -1)
            cv2.circle(frame, telunjuk, 5, (0, 0, 255), -1)
            cv2.putText(frame, nama.upper(), (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
        prev = now
        cv2.putText(frame, f"FPS: {fps:.0f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.imshow("Tegoer Sapa - Cam Tracker", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if chr(key) in "01234":
            mode = chr(key)

cap.release()
cv2.destroyAllWindows()