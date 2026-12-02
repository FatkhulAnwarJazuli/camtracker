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

# ================= PENGATURAN =================
NUM_HANDS = 4        # maksimal tangan yang dideteksi
CONFIDENCE = 0.3     # makin kecil = makin sensitif (default MediaPipe 0.5)
HOLD = 0.3           # detik: kotak tetap tampil walau tangan sempat "hilang"
SMOOTH = 0.5         # 0..1: makin kecil makin halus, tapi makin telat mengikuti
MATCH_DIST = 0.2     # jarak maks (proporsi lebar layar) untuk dianggap tangan yang sama
MIN_SIZE = 40        # mode L: kotak lebih kecil dari ini tidak ditampilkan
UJUNG_JARI = [4, 8, 12, 16, 20]  # jempol, telunjuk, tengah, manis, kelingking

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=CONFIDENCE,
    min_hand_presence_confidence=CONFIDENCE,
    min_tracking_confidence=CONFIDENCE,
)


# ================= EFEK =================

def efek_bw(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.4, beta=-30)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def efek_glitch(roi):
    out = roi.copy()
    h, w = out.shape[:2]
    shift = max(3, w // 25)
    b, g, r = cv2.split(out)
    r = np.roll(r, shift, axis=1)
    b = np.roll(b, -shift, axis=1)
    out = cv2.merge([b, g, r])
    for _ in range(random.randint(2, 6)):
        y = random.randint(0, h - 1)
        tebal = random.randint(2, max(3, h // 8))
        dx = random.randint(-max(1, w // 6), max(1, w // 6))
        out[y:y + tebal] = np.roll(out[y:y + tebal], dx, axis=1)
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

BENTUK = {"j": "Ujung Jari", "t": "Tangan", "l": "Bingkai L"}


# ================= TRACKING (biar stabil & tidak kedip) =================

tracks = []  # tiap tangan: {"pts": 21 titik, "sisi": Left/Right, "seen": waktu terakhir terlihat}


def update_tracks(result, w, h, now):
    deteksi = []
    for i, hand in enumerate(result.hand_landmarks):
        pts = np.array([[lm.x * w, lm.y * h] for lm in hand], dtype=np.float32)
        sisi = result.handedness[i][0].category_name if result.handedness else "Left"
        deteksi.append((pts, sisi))

    dipakai = set()
    for pts, sisi in deteksi:
        # cari tangan lama yang posisinya paling dekat
        best, best_d = None, MATCH_DIST * w
        for t in tracks:
            if id(t) in dipakai:
                continue
            d = np.linalg.norm(t["pts"][0] - pts[0])
            if d < best_d:
                best, best_d = t, d
        if best is None:
            t = {"pts": pts, "sisi": sisi, "seen": now}
            tracks.append(t)
            dipakai.add(id(t))
        else:
            best["pts"] = SMOOTH * pts + (1 - SMOOTH) * best["pts"]  # haluskan gerakan
            best["sisi"] = sisi
            best["seen"] = now
            dipakai.add(id(best))

    # hapus tangan yang sudah terlalu lama tidak terlihat
    tracks[:] = [t for t in tracks if now - t["seen"] <= HOLD]


def kotak_untuk(track, bentuk, w, h):
    pts = track["pts"]
    boxes = []
    if bentuk == "j":
        skala = np.linalg.norm(pts[0] - pts[9])  # ukuran tangan (pergelangan -> pangkal jari tengah)
        s = float(np.clip(skala * 0.3, 18, 60))
        for i in UJUNG_JARI:
            cx, cy = pts[i]
            boxes.append((cx - s, cy - s, cx + s, cy + s))
    elif bentuk == "t":
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad = 0.15 * max(x2 - x1, y2 - y1)
        boxes.append((x1 - pad, y1 - pad, x2 + pad, y2 + pad))
    else:  # "l"
        (ax, ay), (bx, by) = pts[4], pts[8]
        x1, x2 = sorted((ax, bx))
        y1, y2 = sorted((ay, by))
        if x2 - x1 >= MIN_SIZE and y2 - y1 >= MIN_SIZE:
            boxes.append((x1, y1, x2, y2))

    hasil = []
    for x1, y1, x2, y2 in boxes:
        x1, y1 = int(max(0, x1)), int(max(0, y1))
        x2, y2 = int(min(w - 1, x2)), int(min(h - 1, y2))
        if x2 - x1 > 4 and y2 - y1 > 4:
            hasil.append((x1, y1, x2, y2))
    return hasil


def gambar_sudut(img, x1, y1, x2, y2, warna=(255, 255, 255)):
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 1)
    p = max(6, min(x2 - x1, y2 - y1) // 5)
    t = 2
    cv2.line(img, (x1, y1), (x1 + p, y1), warna, t); cv2.line(img, (x1, y1), (x1, y1 + p), warna, t)
    cv2.line(img, (x2, y1), (x2 - p, y1), warna, t); cv2.line(img, (x2, y1), (x2, y1 + p), warna, t)
    cv2.line(img, (x1, y2), (x1 + p, y2), warna, t); cv2.line(img, (x1, y2), (x1, y2 - p), warna, t)
    cv2.line(img, (x2, y2), (x2 - p, y2), warna, t); cv2.line(img, (x2, y2), (x2, y2 - p), warna, t)


def terapkan_efek(frame, tracks, bentuk, mode_efek):
    h, w = frame.shape[:2]
    masks = {}   # nama efek -> (fungsi, mask area yang kena efek)
    semua = []   # untuk menggambar bingkai setelahnya

    for t in tracks:
        if mode_efek == "0":
            nama, fungsi = EFEK["1"] if t["sisi"] == "Left" else EFEK["2"]
        else:
            nama, fungsi = EFEK[mode_efek]
        for (x1, y1, x2, y2) in kotak_untuk(t, bentuk, w, h):
            if nama not in masks:
                masks[nama] = (fungsi, np.zeros((h, w), np.uint8))
            cv2.rectangle(masks[nama][1], (x1, y1), (x2, y2), 255, -1)
            semua.append((x1, y1, x2, y2, nama))

    # efek dihitung sekali per jenis, jadi kotak yang tumpang-tindih tidak "dobel"
    asli = frame.copy()
    for nama, (fungsi, mask) in masks.items():
        x, y, bw, bh = cv2.boundingRect(mask)
        if bw == 0 or bh == 0:
            continue
        hasil = fungsi(asli[y:y + bh, x:x + bw])
        m = mask[y:y + bh, x:x + bw] > 0
        frame[y:y + bh, x:x + bw][m] = hasil[m]

    for x1, y1, x2, y2, nama in semua:
        gambar_sudut(frame, x1, y1, x2, y2)
        if bentuk != "j":
            cv2.putText(frame, nama.upper(), (x1, max(15, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# ================= PROGRAM UTAMA =================

if __name__ == "__main__":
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
    mode_efek = "0"
    bentuk = "j"

    print("Efek : 0 = campur, 1 = hitam-putih, 2 = glitch, 3 = pixel, 4 = negatif")
    print("Kotak: J = ujung jari, T = seluruh tangan, L = bingkai jempol-telunjuk")
    print("Q = keluar")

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

            now = time.time()
            update_tracks(result, w, h, now)
            terapkan_efek(frame, tracks, bentuk, mode_efek)

            fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
            prev = now
            info = f"FPS: {fps:.0f} | Kotak: {BENTUK[bentuk]} | Efek: " + \
                   ("Campur" if mode_efek == "0" else EFEK[mode_efek][0])
            cv2.putText(frame, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("Tegoer Sapa - Cam Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            k = chr(key).lower()
            if k in "01234":
                mode_efek = k
            elif k in BENTUK:
                bentuk = k

    cap.release()
    cv2.destroyAllWindows()