import math
import os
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
NUM_HANDS = 4
CONFIDENCE = 0.3
HOLD = 0.3           # detik: tangan tetap "dianggap ada" walau sempat tidak terbaca
SMOOTH = 0.5         # 0..1: makin kecil makin halus, tapi makin telat
MATCH_DIST = 0.2
PAIR_DIST = 0.7      # jarak maks dua tangan (proporsi lebar layar) untuk berbagi 1 objek
TUTUP_DIST = 0.12    # dua tangan lebih dekat dari ini (proporsi lebar layar) = objek disembunyikan
JEDA_GANTI = 0.4     # objek harus tersembunyi minimal sekian detik untuk ganti objek
MELAYANG = 0.08      # seberapa jauh objek naik-turun saat melayang di atas telapak
PUTAR = 1.0          # kecepatan objek berputar (radian per detik)
MIRING = 0.35        # kemiringan kamera (radian) biar bagian atas objek kelihatan

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=CONFIDENCE,
    min_hand_presence_confidence=CONFIDENCE,
    min_tracking_confidence=CONFIDENCE,
)


# ================= MESIN 3D MINI =================
# Objek 3D = kumpulan segitiga. Tiap frame: putar -> urutkan dari yang terjauh -> gambar.

CAHAYA = np.array([-0.5, 0.7, -0.6], np.float32)
CAHAYA /= np.linalg.norm(CAHAYA)


class Mesh:
    def __init__(self, v, f, c, glow=False):
        self.v = np.asarray(v, np.float32).reshape(-1, 3)
        self.f = np.asarray(f, np.int32).reshape(-1, 3)
        self.c = np.asarray(c, np.float32).reshape(-1, 3)
        self.glow = glow

    def geser(self, dx=0, dy=0, dz=0, skala=1.0):
        return Mesh(self.v * skala + np.array([dx, dy, dz], np.float32), self.f, self.c, self.glow)

    def putar_x(self, a):
        R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]], np.float32)
        return Mesh(self.v @ R.T, self.f, self.c, self.glow)


def gabung(*meshes):
    v, f, c, n = [], [], [], 0
    for m in meshes:
        v.append(m.v); f.append(m.f + n); c.append(m.c); n += len(m.v)
    return Mesh(np.vstack(v), np.vstack(f), np.vstack(c), any(m.glow for m in meshes))


def bubut(profil, n, warna, acak=0.0, seed=0):
    """Bikin benda bulat (seperti dibubut): profil = daftar (jari-jari, tinggi) dari bawah ke atas."""
    rng = np.random.default_rng(seed)
    v = []
    for i, (r, y) in enumerate(profil):
        for k in range(n):
            a = 2 * math.pi * k / n
            rr = r * (1 + rng.uniform(-acak, acak)) if r > 0 else 0
            v.append((rr * math.cos(a), y, rr * math.sin(a)))
    f, c = [], []
    for i in range(len(profil) - 1):
        for k in range(n):
            a, b = i * n + k, i * n + (k + 1) % n
            cc, d = (i + 1) * n + k, (i + 1) * n + (k + 1) % n
            f += [(a, b, d), (a, d, cc)]
            col = warna(i, k)
            c += [col, col]
    return Mesh(v, f, c)


def torus(cx, cy, R, r, n1, n2, warna, u0=0.0, u1=2 * math.pi):
    v = []
    for i in range(n1 + 1):
        u = u0 + (u1 - u0) * i / n1
        for j in range(n2):
            t = 2 * math.pi * j / n2
            v.append((cx + (R + r * math.cos(t)) * math.cos(u), cy + (R + r * math.cos(t)) * math.sin(u), r * math.sin(t)))
    f, c = [], []
    for i in range(n1):
        for j in range(n2):
            a, b = i * n2 + j, i * n2 + (j + 1) % n2
            cc, d = (i + 1) * n2 + j, (i + 1) * n2 + (j + 1) % n2
            f += [(a, b, d), (a, d, cc)]
            c += [warna, warna]
    return Mesh(v, f, c)


def rotasi(yaw, pitch, roll):
    cy_, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    Ry = np.array([[cy_, 0, sy], [0, 1, 0], [-sy, 0, cy_]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], np.float32)
    return Rz @ Rx @ Ry


def proyeksi(V, cx, cy, s, jarak=4.0):
    persp = jarak / (jarak + V[:, 2])
    return np.stack([cx + s * V[:, 0] * persp, cy - s * V[:, 1] * persp], 1)


def render(img, mesh, cx, cy, s, R, glow_layer=None):
    V = mesh.v @ R.T
    P = proyeksi(V, cx, cy, s)
    tri = V[mesh.f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    panjang = np.linalg.norm(n, axis=1, keepdims=True)
    valid = panjang[:, 0] > 1e-9
    n = n / np.maximum(panjang, 1e-9)
    n[n[:, 2] > 0] *= -1                      # selalu hadap kamera (dua sisi)
    diff = np.clip(n @ CAHAYA, 0, 1)
    warna = mesh.c * (0.35 + 0.75 * diff[:, None]) + 90 * (diff[:, None] ** 12)  # + kilap
    warna = np.clip(warna, 0, 255).astype(np.uint8)
    urutan = np.argsort(-tri[:, :, 2].mean(1))  # terjauh dulu
    P2 = np.round(P[mesh.f] * 4).astype(np.int32)  # *4 = presisi sub-pixel (shift=2)
    for i in urutan:
        if not valid[i]:
            continue
        col = (int(warna[i, 0]), int(warna[i, 1]), int(warna[i, 2]))
        cv2.fillConvexPoly(img, P2[i], col, cv2.LINE_AA, 2)
        if glow_layer is not None and mesh.glow:
            cv2.fillConvexPoly(glow_layer, P2[i], col, cv2.LINE_AA, 2)


def gambar_kubus(img, cx, cy, s, R, k=1.05):
    sudut = np.array([[x, y, z] for x in (-k, k) for y in (-k, k) for z in (-k, k)], np.float32)
    P = proyeksi(sudut @ R.T, cx, cy, s).astype(int)
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:  # dua sudut yang bertetangga
                cv2.line(img, tuple(P[i]), tuple(P[j]), (255, 255, 255), 1, cv2.LINE_AA)
    for p in P:
        cv2.circle(img, tuple(p), 4, (255, 255, 255), -1, cv2.LINE_AA)


# ================= OBJEK-OBJEK 3D =================
# warna dalam format BGR

def buat_kristal():
    profil = [(0, -1.2), (0.8, 0.15), (0.5, 0.6), (0, 0.6)]
    pal = [((255, 220, 80), (230, 120, 160)), ((255, 240, 140), (250, 150, 200)), ((255, 255, 210), (255, 220, 240))]
    m = bubut(profil, 8, lambda i, k: pal[i][k % 2])
    m.glow = True
    return m


def buat_planet():
    profil = [(math.sin(t), -math.cos(t)) for t in np.linspace(0, math.pi, 11)]
    pita = [(40, 90, 170), (60, 130, 210), (90, 170, 230), (50, 110, 190), (120, 190, 240)]
    bola = bubut(profil, 18, lambda i, k: pita[i % len(pita)])
    cincin = bubut([(1.35, 0), (1.55, 0), (1.95, 0)], 36,
                   lambda i, k: (150, 200, 220) if i == 0 else (110, 160, 190))
    return gabung(bola, cincin.putar_x(0.45)).putar_x(-0.2).geser(skala=0.75)


def buat_pulau():
    profil = [(0, -1.3), (0.45, -0.85), (0.75, -0.4), (1.0, 0.05), (1.0, 0.25), (0, 0.3)]
    batu = [(60, 80, 110), (75, 95, 125), (90, 110, 140), (70, 150, 90), (80, 190, 100)]
    tanah = bubut(profil, 10, lambda i, k: batu[i], acak=0.12, seed=3)
    pohon = []
    for x, z, sk in [(0.45, 0.15, 1.0), (-0.35, -0.3, 1.25), (-0.15, 0.5, 0.8), (0.1, -0.55, 0.9)]:
        p = bubut([(0, 0), (0.22, 0), (0.15, 0.3), (0, 0.7)], 6, lambda i, k: (40, 110, 30))
        pohon.append(p.geser(skala=sk).geser(x, 0.27, z))
    air = bubut([(0, 0.31), (0.28, 0.31)], 10, lambda i, k: (220, 160, 60)).geser(0.35, 0.0, -0.3)
    return gabung(tanah, air, *pohon).geser(dy=0.3, skala=0.9)


def buat_kopi():
    profil = [(0, -0.8), (0.5, -0.8), (0.6, -0.7), (0.72, 0.6), (0.65, 0.6), (0.62, 0.45), (0.28, 0.452), (0, 0.452)]

    def warna(i, k):
        if i == 5:
            return (40, 75, 130)        # kopi
        if i == 6:
            return (150, 200, 235)      # buih latte
        return (235, 240, 245)          # cangkir putih
    cangkir = bubut(profil, 16, warna)
    gagang = torus(0.68, 0.0, 0.3, 0.07, 8, 6, (235, 240, 245), -math.pi / 2, math.pi / 2)
    piring = bubut([(0, -0.86), (1.0, -0.86), (1.08, -0.76)], 20, lambda i, k: (225, 230, 238))
    return gabung(cangkir, gagang, piring).geser(dy=0.1)


OBJEK = [
    ("Kristal", buat_kristal()),
    ("Planet", buat_planet()),
    ("Pulau", buat_pulau()),
    ("Kopi", buat_kopi()),
]


# ================= TRACKING TANGAN =================

tracks = []


def update_tracks(result, w, h, now):
    deteksi = []
    dunia_semua = getattr(result, "hand_world_landmarks", None) or []
    for i, hand in enumerate(result.hand_landmarks):
        pts = np.array([[lm.x * w, lm.y * h] for lm in hand], dtype=np.float32)
        # titik 3D (z = kedalaman relatif) -> ukuran tangan tidak "menyusut" saat telapak menghadap atas
        pts3 = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in hand], dtype=np.float32)
        if i < len(dunia_semua):
            dunia = np.array([[lm.x, lm.y, lm.z] for lm in dunia_semua[i]], dtype=np.float32)
        else:
            dunia = pts3
        sisi = result.handedness[i][0].category_name if result.handedness else "Left"
        deteksi.append((pts, pts3, dunia, sisi))
    dipakai = set()
    for pts, pts3, dunia, sisi in deteksi:
        best, best_d = None, MATCH_DIST * w
        for t in tracks:
            if id(t) in dipakai:
                continue
            d = np.linalg.norm(t["pts"][0] - pts[0])
            if d < best_d:
                best, best_d = t, d
        if best is None:
            t = {"pts": pts, "pts3": pts3, "dunia": dunia, "sisi": sisi, "seen": now}
            tracks.append(t)
            dipakai.add(id(t))
        else:
            best["pts"] = SMOOTH * pts + (1 - SMOOTH) * best["pts"]
            best["pts3"] = SMOOTH * pts3 + (1 - SMOOTH) * best["pts3"]
            best["dunia"] = dunia
            best["sisi"] = sisi
            best["seen"] = now
            dipakai.add(id(best))
    tracks[:] = [t for t in tracks if now - t["seen"] <= HOLD]


def pasangkan_tangan(tracks, w):
    """Cari kombinasi pasangan terbanyak dengan total jarak terkecil (kiri+kanan diutamakan)."""
    maks = PAIR_DIST * w

    def biaya(i, j):
        a, b = tracks[i], tracks[j]
        d = float(np.linalg.norm(a["pts"][9] - b["pts"][9]))
        if d > maks:
            return None
        return d + (0 if a["sisi"] != b["sisi"] else 0.5 * w)

    terbaik = [0, 0.0, []]

    def cari(sisa, pasangan, total):
        if len(pasangan) > terbaik[0] or (len(pasangan) == terbaik[0] and total < terbaik[1]):
            terbaik[:] = [len(pasangan), total, list(pasangan)]
        if len(sisa) < 2:
            return
        i, lain = sisa[0], sisa[1:]
        cari(lain, pasangan, total)
        for j in lain:
            c = biaya(i, j)
            if c is not None:
                cari([k for k in lain if k != j], pasangan + [(i, j)], total + c)

    cari(list(range(len(tracks))), [], 0.0)
    return terbaik[2]


def telapak(t):
    return t["pts"][[0, 5, 9, 13, 17]].mean(0)


def tangan_menggenggam(t):
    """Cek genggaman pakai koordinat 3D, jadi tetap akurat walau telapak menghadap atas/kamera."""
    d = t["dunia"]
    panjang = float(np.linalg.norm(d[9] - d[0]))
    ujung = np.linalg.norm(d[[8, 12, 16, 20]] - d[0], axis=1).mean()
    return ujung < 1.35 * panjang


def posisi_objek(tracks, w):
    """Daftar (cx, cy, skala, roll, telapak) untuk tiap objek yang harus tampil.
    telapak = posisi telapak (untuk bayangan), atau None kalau objeknya di antara dua tangan."""
    hasil = []
    pasangan = pasangkan_tangan(tracks, w)
    terpasang = set()
    for i, j in pasangan:
        terpasang.update((i, j))
        pa, pb = telapak(tracks[i]), telapak(tracks[j])
        if pa[0] > pb[0]:
            pa, pb = pb, pa
        d = float(np.linalg.norm(pb - pa))
        if d < TUTUP_DIST * w:
            continue  # dua tangan dirapatkan = objek disembunyikan
        tengah = (pa + pb) / 2
        roll = -math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        hasil.append((tengah[0], tengah[1], d * 0.32, roll, None))

    for i, t in enumerate(tracks):
        if i in terpasang:
            continue
        if tangan_menggenggam(t):
            continue  # tangan menggenggam = objek disembunyikan
        p3 = t["pts3"]
        # ukuran tangan dalam 3D: pergelangan -> pangkal jari tengah, dan lebar telapak
        ukuran = max(float(np.linalg.norm(p3[9] - p3[0])), 1.3 * float(np.linalg.norm(p3[5] - p3[17])))
        s = ukuran * 0.7
        tp = telapak(t)
        # miring sedikit mengikuti garis telapak (pangkal telunjuk -> pangkal kelingking), maks ~10 derajat
        v = t["pts"][17] - t["pts"][5]
        if v[0] < 0:
            v = -v
        roll = -float(np.clip(math.atan2(v[1], v[0]), -0.2, 0.2))
        # objek tepat di atas tengah telapak (lurus ke atas layar, bukan ke arah jari)
        hasil.append((tp[0], tp[1] - s * 1.35, s, roll, (tp[0], tp[1])))
    return hasil


def ease_out_back(k):
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (k - 1) ** 3 + c1 * (k - 1) ** 2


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
    idx = len(OBJEK) - 1
    terakhir_tampil = 0.0
    sedang_tampil = False
    pilih_manual = False   # True = objek baru dipilih lewat keyboard, jangan diganti otomatis
    muncul_sejak = 0.0
    pakai_kubus = True
    pakai_titik = True

    print("Objek: 1 kristal, 2 planet, 3 pulau, 4 kopi")
    print("Ganti objek pakai gerakan: genggam tangan / rapatkan dua tangan, lalu buka lagi")
    print("B = kubus on/off, H = titik tangan on/off, Q = keluar")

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
            posisi = posisi_objek(tracks, w)

            tampil = len(posisi) > 0
            if tampil and not sedang_tampil and now - terakhir_tampil > JEDA_GANTI:
                if pilih_manual:
                    pilih_manual = False  # pakai objek pilihan keyboard
                else:
                    idx = (idx + 1) % len(OBJEK)
                muncul_sejak = now
            if tampil:
                terakhir_tampil = now
            sedang_tampil = tampil

            if pakai_titik:
                for t in tracks:
                    for p in t["pts"]:
                        cv2.circle(frame, (int(p[0]), int(p[1])), 3, (60, 60, 255), -1, cv2.LINE_AA)

            nama, mesh = OBJEK[idx]
            pop = ease_out_back(min(1.0, (now - muncul_sejak) / 0.35))
            glow = np.zeros_like(frame) if mesh.glow else None
            for cx, cy, s, roll, tlp in posisi:
                s = s * pop
                if tlp is not None:
                    # efek melayang naik-turun + bayangan lembut di telapak
                    naik = math.sin((now - start) * 2.5)
                    cy = cy - naik * MELAYANG * s
                    lapisan = frame.copy()
                    lebar = max(1, int(s * (0.9 - 0.15 * naik)))
                    cv2.ellipse(lapisan, (int(tlp[0]), int(tlp[1])), (lebar, max(1, lebar // 3)),
                                0, 0, 360, (20, 20, 20), -1, cv2.LINE_AA)
                    frame = cv2.addWeighted(lapisan, 0.35, frame, 0.65, 0)
                R = rotasi((now - start) * PUTAR, -MIRING, roll)
                render(frame, mesh, cx, cy, s, R, glow)
                if pakai_kubus:
                    gambar_kubus(frame, cx, cy, s, R)
            if glow is not None and posisi:
                kecil = cv2.resize(glow, (w // 4, h // 4))
                kecil = cv2.GaussianBlur(kecil, (0, 0), 4)
                frame = cv2.add(frame, cv2.resize(kecil, (w, h)))

            fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
            prev = now
            cv2.putText(frame, f"FPS: {fps:.0f} | Objek: {nama}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("Tegoer Sapa - 3D", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            k = chr(key).lower()
            if k in "1234":
                idx = int(k) - 1
                pilih_manual = not sedang_tampil  # objek tersembunyi -> tahan pilihan ini
                muncul_sejak = now
            elif k == "b":
                pakai_kubus = not pakai_kubus
            elif k == "h":
                pakai_titik = not pakai_titik

    cap.release()
    cv2.destroyAllWindows()