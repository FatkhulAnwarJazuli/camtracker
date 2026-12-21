"""
AR PHOTOBOOTH - PROGRAM KAMERA (tahap 1)
=========================================
Dijalankan di laptop depan (yang menghadap tamu).

Pengaturan acara ada di file  acara.json  (dibuat otomatis saat pertama dijalankan).
Visual ada di folder          tema/<nama tema>/  (lihat tema/default/tema.json).

Alur tamu:
  layar sambutan -> angkat tangan -> main efek -> acungkan JEMPOL (atau SPASI)
  -> hitung mundur -> 3 foto -> review -> tersimpan -> ambil cetakan di meja cetak

Tombol operator:
  SPASI  mulai sesi foto              R      foto ulang (saat review)
  ENTER  simpan sekarang (saat review) F      layar penuh on/off
  M      ganti mode PORTAL / 3D        1-9    pilih efek / objek
  B      kubus kawat 3D on/off         H      titik merah tangan on/off
         (bawaannya diatur di acara.json: kubus_3d, titik_tangan)
  S      suara on/off                  D      info debug (FPS)
  Q/ESC  keluar
"""
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
import wave
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

try:
    from PIL import Image, ImageDraw, ImageFont
    ADA_PIL = True
except ImportError:  # tanpa Pillow tetap jalan, hanya hurufnya lebih sederhana
    ADA_PIL = False

DI_WINDOWS = sys.platform.startswith("win")
if DI_WINDOWS:
    import winsound


# ===================================================================
#                  PENGATURAN ACARA  (acara.json)
# ===================================================================
PENGATURAN_BAWAAN = {
    "nama_acara": "NAMA ACARA",
    "nama_brand": "NAMA BRAND",
    "tema": "default",
    "link_drive": "",
    "folder_hasil": "hasil_foto",
    "hitung_mundur": 8,
    "jumlah_foto": 3,
    "lama_review": 6,
    "suara": True,
    "simpan_cermin": False,
    "kubus_3d": False,       # kotak kawat putih di sekitar objek 3D (ikut tercetak)
    "titik_tangan": True,    # titik merah sendi tangan di mode 3D (hanya di layar)
}


def muat_pengaturan(path="acara.json"):
    data = dict(PENGATURAN_BAWAAN)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data.update(json.load(fh))
        except (OSError, ValueError) as e:
            print(f"[!] acara.json tidak bisa dibaca ({e}). Memakai pengaturan bawaan.")
    else:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(PENGATURAN_BAWAAN, fh, indent=2, ensure_ascii=False)
        print("[i] acara.json dibuat. Ubah nama acara dll. di file itu, lalu jalankan ulang.")
    return data


# ===================================================================
#            PENGATURAN KHUSUS LAPTOP INI  (laptop.json, tidak ikut Git)
# ===================================================================
# Beda tiap laptop (Axioo / laptop gaming), tidak berubah tiap acara.
PENGATURAN_LAPTOP = {
    "kamera_index": 0,          # 0 = kamera pertama. Kalau yang muncul kamera bawaan laptop, coba 1
    "resolusi": [1920, 1080],
    "printer": "",              # nama printer persis seperti di Windows. Kosong = printer bawaan Windows
}
KUNCI_PINDAHAN = ("kamera_index", "resolusi")  # dulu ada di acara.json


def muat_laptop(acara=None, path="laptop.json"):
    """Baca laptop.json. Kalau belum ada, dibuat (nilai kamera lama dari acara.json ikut dipindah).
    Kalau ada kunci yang belum tertulis di file, ditambahkan supaya terlihat."""
    data = dict(PENGATURAN_LAPTOP)
    isi = {}
    sudah_ada = os.path.exists(path)
    if sudah_ada:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                isi = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"[!] laptop.json tidak bisa dibaca ({e}). Memakai pengaturan bawaan.")
            return data  # jangan ditimpa: biar pemilik bisa memperbaiki isinya
        if acara and any(k in acara for k in KUNCI_PINDAHAN):
            print("[i] kamera_index / resolusi di acara.json TIDAK dipakai lagi. Atur di laptop.json.")
    else:
        isi = {k: acara[k] for k in KUNCI_PINDAHAN if acara and k in acara}
        if isi:
            print(f"[i] {', '.join(isi)} dipindah dari acara.json ke laptop.json.")
    data.update(isi)
    if set(data) - set(isi):
        _tulis_json(path, data)
        print(f"[i] laptop.json {'diperbarui' if sudah_ada else 'dibuat'}: {os.path.abspath(path)}")
    return data


# ===================================================================
#                  PENGATURAN TEKNIS (jarang diubah)
# ===================================================================
# --- tracking tangan ---
NUM_HANDS = 4
CONFIDENCE = 0.3
HOLD = 0.3           # detik: tangan tetap "dianggap ada" walau sempat tidak terbaca
SMOOTH = 0.5         # 0..1: makin kecil makin halus, tapi makin telat
MATCH_DIST = 0.2
PAIR_DIST = 0.7      # jarak maks dua tangan (proporsi lebar layar) untuk jadi pasangan
JEDA_GANTI = 0.4     # portal/objek harus tertutup minimal sekian detik untuk ganti efek/objek
KUNCI_EFEK = 2.0     # detik terakhir hitung mundur: efek/objek tidak bisa diganti lagi
TAHAN_JEMPOL = 0.8   # detik jempol ditahan untuk mulai sesi
JEDA_SAMBUTAN = 2.5  # detik tanpa tangan sebelum kembali ke layar sambutan

# --- mode portal ---
MIN_AREA_FRAKSI = 0.008  # luas portal minimal (proporsi luas layar). Di bawah ini = portal tertutup

# --- mode 3D ---
TUTUP_DIST = 0.12    # dua tangan lebih dekat dari ini (proporsi lebar layar) = objek disembunyikan
MELAYANG = 0.08
PUTAR = 1.0
MIRING = 0.35

# --- ukuran strip ---
# Canon E410 di kertas A4: area cetak sekitar 203,2 x 277,3 mm = 4 kolom x 2 baris strip.
# Satu strip = 50,8 x 138,6 mm. Pada 300 dpi = 600 x 1636 piksel.
STRIP_W, STRIP_H = 600, 1636

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")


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


# ================= EFEK =================

def efek_thermal(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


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


def efek_ungu(roi):
    ungu = np.full_like(roi, (170, 20, 120))  # warna dalam format BGR
    return cv2.addWeighted(roi, 0.4, ungu, 0.6, 0)


def efek_negatif(roi):
    return cv2.bitwise_not(roi)


def efek_pixel(roi):
    h, w = roi.shape[:2]
    kecil = cv2.resize(roi, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(kecil, (w, h), interpolation=cv2.INTER_NEAREST)


EFEK = [
    ("Thermal", efek_thermal),
    ("Hitam-Putih", efek_bw),
    ("Glitch", efek_glitch),
    ("Ungu", efek_ungu),
    ("Negatif", efek_negatif),
    ("Pixel", efek_pixel),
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


def luas_portal(poly):
    # pakai convex hull supaya portal "silang" (bentuk pita) tetap terhitung luasnya
    return cv2.contourArea(cv2.convexHull(poly.astype(np.float32)))


def polygon_portal(a, b):
    # urutan sudut: jempol kiri -> telunjuk kiri -> telunjuk kanan -> jempol kanan
    return np.array([a["pts"][4], a["pts"][8], b["pts"][8], b["pts"][4]], dtype=np.int32)


# ================= MENGGAMBAR =================

def tempel_efek(frame, asli, mask, fungsi):
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        return
    hasil = fungsi(asli[y:y + bh, x:x + bw])
    m = mask[y:y + bh, x:x + bw] > 0
    frame[y:y + bh, x:x + bw][m] = hasil[m]


def gambar_sudut(img, x1, y1, x2, y2, warna=(255, 255, 255)):
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, 1)
    p = max(6, min(x2 - x1, y2 - y1) // 5)
    t = 2
    cv2.line(img, (x1, y1), (x1 + p, y1), warna, t); cv2.line(img, (x1, y1), (x1, y1 + p), warna, t)
    cv2.line(img, (x2, y1), (x2 - p, y1), warna, t); cv2.line(img, (x2, y1), (x2, y1 + p), warna, t)
    cv2.line(img, (x1, y2), (x1 + p, y2), warna, t); cv2.line(img, (x1, y2), (x1, y2 - p), warna, t)
    cv2.line(img, (x2, y2), (x2 - p, y2), warna, t); cv2.line(img, (x2, y2), (x2, y2 - p), warna, t)


def pasangan_portal(tracks, w):
    """Pasangan tangan (a, b) dengan a = tangan di kiri layar."""
    hasil = []
    for i, j in pasangkan_tangan(tracks, w):
        a, b = tracks[i], tracks[j]
        if a["pts"][0][0] > b["pts"][0][0]:
            a, b = b, a
        hasil.append((a, b))
    return hasil


def gambar_portal(frame, tracks, idx_efek, daftar_efek=None, label=None):
    """Gambar portal efek. Return True kalau ada minimal 1 portal yang terbuka.
    Nama efek tidak digambar di sini, tapi dititipkan ke list `label` supaya tidak ikut ke foto."""
    h, w = frame.shape[:2]
    sk = w / 640.0  # skala garis & tulisan mengikuti resolusi
    nama, fungsi = (daftar_efek or EFEK)[idx_efek]
    asli = frame.copy()
    mask = np.zeros((h, w), np.uint8)
    polys = []
    min_area = MIN_AREA_FRAKSI * w * h

    for a, b in pasangan_portal(tracks, w):
        poly = polygon_portal(a, b)
        if luas_portal(poly) < min_area:
            continue  # jari dirapatkan = portal tertutup
        cv2.fillPoly(mask, [poly], 255)
        polys.append(poly)

    tempel_efek(frame, asli, mask, fungsi)

    tebal = max(1, int(round(sk)))
    for poly in polys:
        cv2.polylines(frame, [poly], True, (255, 255, 255), tebal, cv2.LINE_AA)
        for p in poly:
            cv2.circle(frame, tuple(int(v) for v in p), int(4 * sk), (255, 255, 255), -1, cv2.LINE_AA)
        atas = poly[np.argmin(poly[:, 1])]
        if label is not None:
            label.append((f"PORTAL: {nama.upper()}",
                          (int(atas[0] - 40 * sk), max(int(15 * sk), int(atas[1] - 12 * sk)))))

    # titik ujung jari untuk tangan yang belum punya pasangan
    for t in tracks:
        for i in (4, 8):
            cv2.circle(frame, tuple(int(v) for v in t["pts"][i]), int(4 * sk), (255, 255, 255), -1, cv2.LINE_AA)

    return len(polys) > 0



# ===================================================================
#                         TULISAN (huruf rapi)
# ===================================================================
_font_cache = {}
_teks_cache = {}


def _font(ukuran):
    if ukuran in _font_cache:
        return _font_cache[ukuran]
    f = None
    for nama in ["arialbd.ttf", "arial.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]:
        try:
            f = ImageFont.truetype(nama, ukuran)
            break
        except OSError:
            continue
    if f is None:
        f = ImageFont.load_default()
    _font_cache[ukuran] = f
    return f


def _render_teks(teks, ukuran, warna, garis, warna_garis):
    kunci = (teks, ukuran, warna, garis, warna_garis)
    if kunci in _teks_cache:
        return _teks_cache[kunci]
    if len(_teks_cache) > 300:
        _teks_cache.clear()
    f = _font(ukuran)
    kotak = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), teks, font=f, stroke_width=garis)
    lw, lh = kotak[2] - kotak[0] + 4, kotak[3] - kotak[1] + 4
    im = Image.new("RGBA", (max(1, lw), max(1, lh)), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((2 - kotak[0], 2 - kotak[1]), teks, font=f,
                            fill=(warna[2], warna[1], warna[0], 255),
                            stroke_width=garis,
                            stroke_fill=(warna_garis[2], warna_garis[1], warna_garis[0], 255))
    arr = np.array(im)
    hasil = (arr[..., [2, 1, 0]].copy(), arr[..., 3:4].astype(np.float32) / 255.0)
    _teks_cache[kunci] = hasil
    return hasil


def tulis(img, teks, x, y, ukuran, warna=(255, 255, 255), posisi="kiri", garis=0, warna_garis=(0, 0, 0)):
    """Tulis teks di img. (x, y) = pojok kiri atas (posisi='kiri'), tengah atas ('tengah'), kanan atas ('kanan')."""
    ukuran = max(8, int(ukuran))
    if not ADA_PIL:
        skala = ukuran / 30.0
        (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_DUPLEX, skala, max(1, garis))
        if posisi == "tengah":
            x -= tw // 2
        elif posisi == "kanan":
            x -= tw
        if garis:
            cv2.putText(img, teks, (int(x), int(y + th)), cv2.FONT_HERSHEY_DUPLEX, skala, warna_garis, garis * 3, cv2.LINE_AA)
        cv2.putText(img, teks, (int(x), int(y + th)), cv2.FONT_HERSHEY_DUPLEX, skala, warna, max(1, garis), cv2.LINE_AA)
        return
    bgr, a = _render_teks(teks, ukuran, tuple(int(c) for c in warna), int(garis), tuple(int(c) for c in warna_garis))
    th, tw = bgr.shape[:2]
    if posisi == "tengah":
        x -= tw // 2
    elif posisi == "kanan":
        x -= tw
    x, y = int(x), int(y)
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + tw), min(H, y + th)
    if x1 <= x0 or y1 <= y0:
        return
    sx, sy = x0 - x, y0 - y
    potong_bgr = bgr[sy:sy + (y1 - y0), sx:sx + (x1 - x0)].astype(np.float32)
    potong_a = a[sy:sy + (y1 - y0), sx:sx + (x1 - x0)]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (potong_bgr * potong_a + roi * (1 - potong_a)).astype(np.uint8)


def panel_gelap(img, x0, y0, x1, y1, alpha=0.45):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha)).astype(np.uint8)


# ===================================================================
#                       GESTUR "JEMPOL KE ATAS"
# ===================================================================

def jempol_ke_atas(t):
    """True kalau tangan sedang mengacungkan jempol ke atas (4 jari lain menggenggam)."""
    d = t["dunia"]
    p = t["pts"]
    panjang = float(np.linalg.norm(d[9] - d[0]))
    if panjang < 1e-6:
        return False
    # 4 jari menekuk: ujung jari lebih dekat ke pergelangan daripada ruas tengahnya
    for ujung, ruas in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if np.linalg.norm(d[ujung] - d[0]) > np.linalg.norm(d[ruas] - d[0]) * 1.1:
            return False
    # jempol terbuka (jauh dari pangkal telunjuk)
    if np.linalg.norm(d[4] - d[5]) < 0.55 * panjang:
        return False
    # jempol mengarah ke atas layar
    ukuran = float(np.linalg.norm(p[9] - p[0]))
    if not (p[4][1] < p[3][1] < p[2][1]):
        return False
    if p[4][1] > p[[5, 9, 13, 17], 1].min() - 0.25 * ukuran:
        return False
    return True



# ===================================================================
#                         UTILITAS GAMBAR
# ===================================================================

def potong_pas(img, w, h):
    """Potong bagian tengah foto supaya rasionya w:h, lalu ubah ukuran dan sedikit dipertajam."""
    ih, iw = img.shape[:2]
    target = w / h
    if iw / ih > target:
        nw = int(ih * target)
        x0 = (iw - nw) // 2
        img = img[:, x0:x0 + nw]
    else:
        nh = int(iw / target)
        y0 = (ih - nh) // 2
        img = img[y0:y0 + nh]
    interp = cv2.INTER_AREA if img.shape[1] > w else cv2.INTER_CUBIC
    img = cv2.resize(img, (w, h), interpolation=interp)
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1.4, blur, -0.4, 0)  # penajaman ringan untuk cetak


def _tulis_jpg(path, img):
    """Simpan dengan aman: tulis ke file sementara dulu, baru diganti nama.
    Jadi program cetak tidak akan membaca file yang belum selesai ditulis."""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise IOError("gagal encode JPG")
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(buf.tobytes())
    os.replace(tmp, path)



def lebar_teks(teks, ukuran):
    ukuran = max(8, int(ukuran))
    if ADA_PIL:
        kotak = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), teks, font=_font(ukuran))
        return kotak[2] - kotak[0]
    (tw, _), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_DUPLEX, ukuran / 30.0, 1)
    return tw


def tulis_pas(img, teks, x, y, ukuran, lebar_maks, warna, posisi="kiri"):
    """Seperti tulis(), tapi huruf dikecilkan otomatis kalau teks terlalu panjang."""
    while ukuran > 12 and lebar_teks(teks, ukuran) > lebar_maks:
        ukuran -= 2
    tulis(img, teks, x, y, ukuran, warna, posisi)


# ===================================================================
#                              TEMA
# ===================================================================
SEMUA_EFEK = {nama: fungsi for nama, fungsi in EFEK}
SEMUA_OBJEK = {nama: mesh for nama, mesh in OBJEK}

TEMA_BAWAAN = {
    "nama": "Default",
    "mode_awal": "portal",
    "efek_portal": list(SEMUA_EFEK.keys()),
    "objek_3d": list(SEMUA_OBJEK.keys()),
    "teks_sambutan": "Angkat tangan untuk mulai!",
    "warna_latar_strip": "#FFFFFF",
    "warna_teks_strip": "#282828",
    "slot_foto": [[24, 24, 552, 414], [24, 454, 552, 414], [24, 884, 552, 414]],
    "catatan": ("Ukuran strip 600 x 1636 piksel. bingkai_strip.png (opsional) = PNG transparan "
                "seukuran strip, ditumpuk di atas foto. sambutan.png (opsional) = latar layar sambutan. "
                "slot_foto = [x, y, lebar, tinggi] tiap foto di strip."),
}


def hex_ke_bgr(teks, bawaan=(255, 255, 255)):
    try:
        t = teks.lstrip("#")
        r, g, b = int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)
        return (b, g, r)
    except (ValueError, IndexError, AttributeError):
        return bawaan


class Tema:
    def __init__(self, nama):
        self.folder = os.path.join("tema", nama)
        path = os.path.join(self.folder, "tema.json")
        cfg = dict(TEMA_BAWAAN)
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    cfg.update(json.load(fh))
            except (OSError, ValueError) as e:
                print(f"[!] {path} tidak bisa dibaca ({e}). Memakai tema bawaan.")
        else:
            os.makedirs(self.folder, exist_ok=True)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(TEMA_BAWAAN, fh, indent=2, ensure_ascii=False)
            print(f"[i] {path} dibuat.")
        self.nama = cfg["nama"]
        self.mode_awal = cfg["mode_awal"] if cfg["mode_awal"] in ("portal", "3d") else "portal"
        self.efek = [(n, SEMUA_EFEK[n]) for n in cfg["efek_portal"] if n in SEMUA_EFEK] or EFEK
        self.objek = [(n, SEMUA_OBJEK[n]) for n in cfg["objek_3d"] if n in SEMUA_OBJEK] or OBJEK
        self.teks_sambutan = cfg["teks_sambutan"]
        self.latar = hex_ke_bgr(cfg["warna_latar_strip"], (255, 255, 255))
        self.warna_teks = hex_ke_bgr(cfg["warna_teks_strip"], (40, 40, 40))
        self.slot = [tuple(int(v) for v in s) for s in cfg["slot_foto"]]
        self.bingkai = self._gambar("bingkai_strip.png", alpha=True)
        if self.bingkai is not None and self.bingkai.shape[:2] != (STRIP_H, STRIP_W):
            self.bingkai = cv2.resize(self.bingkai, (STRIP_W, STRIP_H), interpolation=cv2.INTER_AREA)
        self.sambutan = self._gambar("sambutan.png")

    def _gambar(self, nama, alpha=False):
        path = os.path.join(self.folder, nama)
        if not os.path.exists(path):
            return None
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED if alpha else cv2.IMREAD_COLOR)
        if img is None:
            print(f"[!] {path} tidak bisa dibuka.")
            return None
        if alpha and img.ndim == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        return img


# ===================================================================
#                              SUARA
# ===================================================================
FOLDER_SUARA = "suara"


def _tulis_wav(path, sampel, rate=22050):
    data = (np.clip(sampel, -1, 1) * 32000).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def _nada(freq, detik, rate=22050):
    t = np.arange(int(rate * detik)) / rate
    amp = np.minimum(1.0, np.minimum(t / 0.005, (detik - t) / 0.03))  # tanpa bunyi "klik"
    return 0.5 * np.sin(2 * np.pi * freq * t) * amp


def siapkan_suara():
    """Buat file suara sederhana sekali saja (bisa diganti file .wav sendiri dengan nama yang sama)."""
    os.makedirs(FOLDER_SUARA, exist_ok=True)
    rate = 22050
    file = {
        "bip.wav": _nada(880, 0.12),
        "bip_akhir.wav": _nada(1320, 0.25),
        "sukses.wav": np.concatenate([_nada(660, 0.12), _nada(990, 0.2)]),
    }
    rng = np.random.default_rng(1)
    n = int(rate * 0.22)
    t = np.arange(n) / rate
    jepret = rng.uniform(-1, 1, n) * np.exp(-t * 28) * 0.8
    jepret[int(rate * 0.09):] += rng.uniform(-1, 1, n - int(rate * 0.09)) * np.exp(-t[:n - int(rate * 0.09)] * 40) * 0.6
    file["jepret.wav"] = jepret
    for nama, sampel in file.items():
        path = os.path.join(FOLDER_SUARA, nama)
        if not os.path.exists(path):
            _tulis_wav(path, sampel, rate)


def bunyi(nama, aktif=True):
    if not (aktif and DI_WINDOWS):
        return
    path = os.path.join(FOLDER_SUARA, nama)
    if os.path.exists(path):
        try:
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        except RuntimeError:
            pass


# ===================================================================
#                         STRIP, QR, SIMPAN
# ===================================================================

def buat_qr(link, ukuran):
    if not link:
        return None
    try:
        q = cv2.QRCodeEncoder.create().encode(link)
    except (AttributeError, cv2.error):
        return None
    q = cv2.copyMakeBorder(q, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    q = cv2.resize(q, (ukuran, ukuran), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(q, cv2.COLOR_GRAY2BGR)


def tempel_bingkai(kanvas, bingkai):
    if bingkai is None:
        return
    a = bingkai[..., 3:4].astype(np.float32) / 255.0
    kanvas[:] = (bingkai[..., :3].astype(np.float32) * a + kanvas.astype(np.float32) * (1 - a)).astype(np.uint8)


def bagi_baris(teks, ukuran, lebar_maks, maks_baris=2):
    """Pecah teks jadi beberapa baris yang muat. Huruf dikecilkan kalau tetap tidak muat."""
    while True:
        baris, sekarang = [], ""
        for kata in teks.split():
            coba = (sekarang + " " + kata).strip()
            if lebar_teks(coba, ukuran) <= lebar_maks or not sekarang:
                sekarang = coba
            else:
                baris.append(sekarang)
                sekarang = kata
        baris.append(sekarang)
        if (len(baris) <= maks_baris and all(lebar_teks(b, ukuran) <= lebar_maks for b in baris)) or ukuran <= 14:
            return baris[:maks_baris], ukuran
        ukuran -= 2


def susun_strip(fotos, tema, acara, nomor, tanggal):
    kanvas = np.full((STRIP_H, STRIP_W, 3), tema.latar, np.uint8)
    for f, (x, y, w, h) in zip(fotos, tema.slot):
        kanvas[y:y + h, x:x + w] = potong_pas(f, w, h)
    tempel_bingkai(kanvas, tema.bingkai)

    # area bawah: nama acara selebar strip (maks 2 baris), lalu tanggal + nomor & brand di kiri, QR di kanan
    m = 24
    y = max(sy + sh for (sx, sy, sw, sh) in tema.slot) + 24
    baris, ukuran = bagi_baris(acara["nama_acara"], 40, STRIP_W - 2 * m)
    for b in baris:
        tulis(kanvas, b, m, y, ukuran, tema.warna_teks)
        y += int(ukuran * 1.25)
    qr = buat_qr(acara["link_drive"], 150)
    lebar_kiri = STRIP_W - 2 * m - (166 if qr is not None else 0)
    tulis_pas(kanvas, f"{tanggal}   #{nomor:03d}", m, y + 12, 30, lebar_kiri, tema.warna_teks)
    tulis_pas(kanvas, acara["nama_brand"], m, STRIP_H - m - 28, 22, lebar_kiri, tema.warna_teks)
    if qr is not None:
        qx, qy = STRIP_W - m - 150, STRIP_H - m - 150 - 24
        kanvas[qy:qy + 150, qx:qx + 150] = qr
        tulis(kanvas, "soft file", qx + 75, qy + 154, 18, tema.warna_teks, "tengah")
    return kanvas


def slug(teks):
    s = re.sub(r"[^A-Za-z0-9]+", "_", teks).strip("_")
    return s[:60] or "acara"


def folder_acara(acara):
    return os.path.join(acara["folder_hasil"], slug(acara["nama_acara"]))


def nomor_berikutnya(folder):
    if not os.path.isdir(folder):
        return 1
    angka = [int(m.group(1)) for f in os.listdir(folder) if (m := re.match(r"sesi_(\d+)\.json$", f))]
    return max(angka, default=0) + 1


def _tulis_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def simpan_sesi(acara, tema, nomor, strip, fotos):
    """Simpan strip + foto mentah, lalu sesi_NNN.json PALING AKHIR (tanda sesi lengkap untuk meja cetak).
    Return (folder, pesan_peringatan_atau_None)."""
    nama = f"sesi_{nomor:03d}"
    peringatan = None
    for folder in (folder_acara(acara), os.path.join("hasil_foto_cadangan", slug(acara["nama_acara"]))):
        try:
            os.makedirs(os.path.join(folder, "mentah"), exist_ok=True)
            for i, f in enumerate(fotos, 1):
                _tulis_jpg(os.path.join(folder, "mentah", f"{nama}_{i}.jpg"), f)
            _tulis_jpg(os.path.join(folder, nama + ".jpg"), strip)
            _tulis_json(os.path.join(folder, nama + ".json"), {
                "nomor": nomor,
                "strip": nama + ".jpg",
                "acara": acara["nama_acara"],
                "tema": tema.nama,
                "waktu": datetime.now().isoformat(timespec="seconds"),
            })
            return folder, peringatan
        except OSError as e:
            print(f"[!] Gagal menyimpan ke '{folder}': {e}")
            peringatan = "Folder hasil tidak bisa diakses, foto disimpan di folder cadangan"
    return None, "GAGAL MENYIMPAN FOTO! Cek folder / disk"


def isi_layar(img, w, h):
    """Ubah ukuran gambar supaya memenuhi layar w x h (dipotong di tengah, tidak gepeng)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    besar = cv2.resize(img, (int(iw * s + 0.5), int(ih * s + 0.5)))
    y0 = (besar.shape[0] - h) // 2
    x0 = (besar.shape[1] - w) // 2
    return besar[y0:y0 + h, x0:x0 + w].copy()


# ===================================================================
#                         APLIKASI KAMERA
# ===================================================================

class Photobooth:
    def __init__(self, acara, tema):
        self.acara = acara
        self.tema = tema
        self.start = time.time()
        self.mode = tema.mode_awal
        self.idx_efek = 0
        self.idx_objek = 0
        self.sudah_tampil = False            # portal/objek pertama tidak langsung mengganti efek
        self.pakai_kubus = bool(acara["kubus_3d"])
        self.pakai_titik = bool(acara["titik_tangan"])
        self.suara = bool(acara["suara"])
        self.debug = False
        # ganti efek/objek dengan buka-tutup
        self.terakhir_tampil = 0.0
        self.sedang_tampil = False
        self.muncul_sejak = 0.0
        self.kunci_ganti = 0.0
        # alur
        self.state = "sambutan"   # sambutan -> main -> hitung <-> flash -> review -> selesai -> main
        self.t_state = 0.0
        self.terakhir_ada_tangan = -99.0
        self.fotos = []
        self.jempol_sejak = None
        self.detik_bunyi = None
        self.strip = None
        self.nomor = 0
        self.pesan = None
        self.label_portal = []    # nama efek: hanya untuk layar, tidak ikut ke foto
        self.fps = 0.0
        self.prev = time.time()

    # ---------------------------------------------------------------
    def ganti_state(self, state, now):
        self.state = state
        self.t_state = now

    def mulai_sesi(self, now):
        if self.state not in ("main", "sambutan"):
            return
        self.fotos = []
        self.jempol_sejak = None
        self.mulai_hitung(now)

    def mulai_hitung(self, now):
        """Mulai hitung mundur satu foto. Kalau portal/objek sedang tidak tampil, kemunculan
        berikutnya tidak mengganti efek (tamu hanya kembali berpose, bukan mau ganti)."""
        if self.state != "flash" or not self.sedang_tampil:
            self.sudah_tampil = False
        self.detik_bunyi = None
        self.ganti_state("hitung", now)

    def tampilkan_pesan(self, teks, now, lama=3.0):
        self.pesan = (teks, now + lama)

    def simpan(self, now):
        folder, peringatan = simpan_sesi(self.acara, self.tema, self.nomor, self.strip, self.fotos)
        if folder:
            print(f"[OK] Sesi #{self.nomor:03d} tersimpan di {folder}")
        if peringatan:
            self.tampilkan_pesan(peringatan, now, 6.0)
        bunyi("sukses.wav", self.suara)
        self.ganti_state("selesai", now)

    # ---------------------------------------------------------------
    def _efek_portal(self, frame, now):
        tampil = gambar_portal(frame, tracks, self.idx_efek, self.tema.efek, self.label_portal)
        self._cek_ganti(tampil, now, "efek")

    def _efek_3d(self, frame, now):
        h, w = frame.shape[:2]
        posisi = posisi_objek(tracks, w)
        self._cek_ganti(len(posisi) > 0, now, "objek")
        nama, mesh = self.tema.objek[self.idx_objek]
        pop = ease_out_back(min(1.0, (now - self.muncul_sejak) / 0.35))
        glow = np.zeros_like(frame) if mesh.glow else None
        for cx, cy, s, roll, tlp in posisi:
            s = s * pop
            if tlp is not None:
                naik = math.sin((now - self.start) * 2.5)
                cy = cy - naik * MELAYANG * s
                lapisan = frame.copy()
                lebar = max(1, int(s * (0.9 - 0.15 * naik)))
                cv2.ellipse(lapisan, (int(tlp[0]), int(tlp[1])), (lebar, max(1, lebar // 3)),
                            0, 0, 360, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.addWeighted(lapisan, 0.35, frame, 0.65, 0, dst=frame)
            R = rotasi((now - self.start) * PUTAR, -MIRING, roll)
            render(frame, mesh, cx, cy, s, R, glow)
            if self.pakai_kubus:
                gambar_kubus(frame, cx, cy, s, R)
        if glow is not None and posisi:
            kecil = cv2.GaussianBlur(cv2.resize(glow, (w // 4, h // 4)), (0, 0), 4)
            cv2.add(frame, cv2.resize(kecil, (w, h)), dst=frame)

    def _cek_ganti(self, tampil, now, jenis):
        sisa = float(self.acara["hitung_mundur"]) - (now - self.t_state)
        boleh = (self.state == "main" or (self.state == "hitung" and sisa > KUNCI_EFEK)) and now > self.kunci_ganti
        if tampil and not self.sedang_tampil and now - self.terakhir_tampil > JEDA_GANTI and boleh \
                and self.sudah_tampil:
            if jenis == "efek":
                self.idx_efek = (self.idx_efek + 1) % len(self.tema.efek)
            else:
                self.idx_objek = (self.idx_objek + 1) % len(self.tema.objek)
                self.muncul_sejak = now
        if tampil:
            self.terakhir_tampil = now
            if jenis == "objek" and not self.sudah_tampil:
                self.muncul_sejak = now
            self.sudah_tampil = True
        self.sedang_tampil = tampil

    def _titik_tangan(self, img):
        r = max(2, int(3 * img.shape[1] / 640))
        for t in tracks:
            for p in t["pts"]:
                cv2.circle(img, (int(p[0]), int(p[1])), r, (60, 60, 255), -1, cv2.LINE_AA)

    # ---------------------------------------------------------------
    def _layar_sambutan(self, frame, w, h, sk):
        if self.tema.sambutan is not None:
            layar = isi_layar(self.tema.sambutan, w, h)
        else:
            kecil = cv2.resize(frame, (w // 8, h // 8))
            layar = cv2.resize(cv2.GaussianBlur(kecil, (0, 0), 3), (w, h))
            layar = (layar * 0.45).astype(np.uint8)
        denyut = 0.5 + 0.5 * math.sin((time.time() - self.start) * 3)
        tulis(layar, self.tema.teks_sambutan, w // 2, int(h * 0.38), int(72 * sk), (255, 255, 255), "tengah",
              garis=max(1, int(4 * sk)), warna_garis=(0, 0, 0))
        tulis(layar, "Acungkan jempol untuk berfoto", w // 2, int(h * 0.52), int(36 * sk),
              (int(200 + 55 * denyut),) * 3, "tengah")
        tulis(layar, self.acara["nama_brand"], w // 2, int(h * 0.88), int(28 * sk), (220, 220, 220), "tengah")
        return layar

    def _layar_review(self, w, h, sk):
        layar = np.full((h, w, 3), 25, np.uint8)
        kh, kw = self.strip.shape[:2]
        s = (h * 0.86) / kh
        kecil = cv2.resize(self.strip, (int(kw * s), int(kh * s)), interpolation=cv2.INTER_AREA)
        x0 = int(w * 0.18)
        y0 = int(h * 0.07)
        layar[y0:y0 + kecil.shape[0], x0:x0 + kecil.shape[1]] = kecil
        tx = x0 + kecil.shape[1] + int(60 * sk)
        tulis(layar, "Ini hasilmu!", tx, int(h * 0.30), int(64 * sk), (255, 255, 255))
        tulis(layar, f"Sesi #{self.nomor:03d}", tx, int(h * 0.42), int(40 * sk), (200, 200, 200))
        sisa = max(0.0, float(self.acara["lama_review"]) - (time.time() - self.t_state))
        lebar = int((w - tx - 60 * sk) * sisa / max(1e-6, float(self.acara["lama_review"])))
        cv2.rectangle(layar, (tx, int(h * 0.52)), (tx + max(0, lebar), int(h * 0.52 + 8 * sk)), (80, 220, 80), -1)
        tulis(layar, "Operator: R = foto ulang, ENTER = simpan", tx, int(h * 0.90), int(22 * sk), (140, 140, 140))
        return layar

    # ---------------------------------------------------------------
    def proses(self, frame, result, now):
        """frame = gambar kamera (sudah dicerminkan). Return gambar untuk ditampilkan."""
        h, w = frame.shape[:2]
        sk = w / 1280.0
        update_tracks(result, w, h, now)
        if tracks:
            self.terakhir_ada_tangan = now

        # --- pindah sambutan <-> main
        if self.state == "sambutan" and tracks:
            self.ganti_state("main", now)
        elif self.state == "main" and now - self.terakhir_ada_tangan > JEDA_SAMBUTAN:
            self.ganti_state("sambutan", now)

        # --- efek AR (ikut masuk ke foto)
        self.label_portal.clear()
        if self.state in ("main", "hitung", "flash"):
            if self.mode == "portal":
                self._efek_portal(frame, now)
            else:
                self._efek_3d(frame, now)
        bersih = frame.copy()
        tampil = frame
        for teks, pos in self.label_portal:
            cv2.putText(tampil, teks, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * w / 640.0, (255, 255, 255),
                        max(1, int(round(w / 640.0))), cv2.LINE_AA)
        if self.pakai_titik and self.mode == "3d" and self.state in ("main", "hitung"):
            self._titik_tangan(tampil)

        # --- gestur jempol
        tangan_jempol = [t for t in tracks if jempol_ke_atas(t)]
        if tangan_jempol or self.state not in ("main", "hitung"):
            self.kunci_ganti = now + 1.5

        if self.state == "main":
            if tangan_jempol:
                if self.jempol_sejak is None:
                    self.jempol_sejak = now
                prog = min(1.0, (now - self.jempol_sejak) / TAHAN_JEMPOL)
                ujung = tangan_jempol[0]["pts"][4]
                r = int(38 * sk)
                c = (int(ujung[0]), int(ujung[1]))
                cv2.circle(tampil, c, r, (255, 255, 255), max(1, int(2 * sk)), cv2.LINE_AA)
                cv2.ellipse(tampil, c, (r, r), -90, 0, 360 * prog, (80, 220, 80), max(2, int(6 * sk)), cv2.LINE_AA)
                if prog >= 1.0:
                    self.mulai_sesi(now)
            else:
                self.jempol_sejak = None

        # --- hitung mundur & foto
        if self.state == "hitung":
            sisa = float(self.acara["hitung_mundur"]) - (now - self.t_state)
            if sisa <= 0:
                self.fotos.append(bersih if self.acara["simpan_cermin"] else cv2.flip(bersih, 1))
                bunyi("jepret.wav", self.suara)
                self.ganti_state("flash", now)
            else:
                angka = int(math.ceil(sisa))
                if angka != self.detik_bunyi:
                    self.detik_bunyi = angka
                    bunyi("bip_akhir.wav" if angka == 1 else "bip.wav", self.suara)
                tulis(tampil, str(angka), w // 2, int(h * 0.26), int(h * 0.38), (255, 255, 255), "tengah",
                      garis=max(2, int(8 * sk)), warna_garis=(0, 0, 0))
                tulis(tampil, f"Foto {len(self.fotos) + 1} dari {self.acara['jumlah_foto']}", w // 2,
                      int(h * 0.1), int(40 * sk), (255, 255, 255), "tengah", garis=max(1, int(3 * sk)))

        if self.state == "flash":
            dt = now - self.t_state
            if dt < 0.3:
                putih = np.full_like(tampil, 255)
                cv2.addWeighted(putih, 1.0 - dt / 0.3, tampil, dt / 0.3, 0, dst=tampil)
            if dt > 0.7:
                if len(self.fotos) < int(self.acara["jumlah_foto"]):
                    self.mulai_hitung(now)
                else:
                    self.nomor = nomor_berikutnya(folder_acara(self.acara))
                    self.strip = susun_strip(self.fotos, self.tema, self.acara, self.nomor,
                                             datetime.now().strftime("%d.%m.%Y"))
                    self.ganti_state("review", now)

        if self.state == "review":
            if now - self.t_state > float(self.acara["lama_review"]):
                self.simpan(now)
            else:
                tampil = self._layar_review(w, h, sk)

        if self.state == "selesai":
            if now - self.t_state > 3.0:
                self.ganti_state("main", now)
                self.terakhir_ada_tangan = now
            else:
                tampil = np.full((h, w, 3), 25, np.uint8)
                tulis(tampil, "Terima kasih!", w // 2, int(h * 0.30), int(80 * sk), (255, 255, 255), "tengah")
                tulis(tampil, f"Ambil fotomu di meja cetak  -  sesi #{self.nomor:03d}", w // 2, int(h * 0.48),
                      int(40 * sk), (200, 200, 200), "tengah")

        if self.state == "sambutan":
            tampil = self._layar_sambutan(frame, w, h, sk)

        # --- petunjuk saat main (tidak ikut ke foto)
        if self.state == "main":
            y = h - int(70 * sk)
            panel_gelap(tampil, 0, y - int(12 * sk), w, h, 0.45)
            if self.mode == "portal":
                petunjuk = "Bentuk bingkai dengan 2 tangan  \u2022  Tutup-buka untuk ganti efek  \u2022  Acungkan JEMPOL untuk foto"
            else:
                petunjuk = "Buka telapak tangan  \u2022  Genggam lalu buka untuk ganti objek  \u2022  Acungkan JEMPOL untuk foto"
            tulis_pas(tampil, petunjuk, w // 2, y, int(30 * sk), w - int(40 * sk), (255, 255, 255), "tengah")

        if self.pesan and now < self.pesan[1]:
            tulis(tampil, self.pesan[0], w // 2, int(h * 0.62), int(32 * sk), (80, 80, 255), "tengah",
                  garis=max(1, int(3 * sk)))

        self.fps = 0.9 * self.fps + 0.1 * (1 / max(now - self.prev, 1e-6))
        self.prev = now
        if self.debug:
            nama = self.tema.efek[self.idx_efek][0] if self.mode == "portal" else self.tema.objek[self.idx_objek][0]
            info = (f"FPS {self.fps:.0f} | {self.state} | {self.mode.upper()} {nama} | tema {self.tema.nama} | "
                    f"tangan {len(tracks)} | suara {'on' if self.suara else 'off'}")
            tulis(tampil, info, 10, 10, int(22 * sk), (0, 255, 255), "kiri", garis=1)
        return tampil

    # ---------------------------------------------------------------
    def tombol(self, key, now):
        """Return False kalau program harus berhenti."""
        if key in (ord("q"), 27):
            return False
        if key == 255 or key < 0:
            return True
        if key == 13 and self.state == "review":  # ENTER
            self.simpan(now)
            return True
        k = chr(key).lower()
        if k == " ":
            self.mulai_sesi(now)
        elif k == "r" and self.state == "review":
            self.fotos = []
            self.mulai_hitung(now)
        elif k == "m":
            self.mode = "3d" if self.mode == "portal" else "portal"
            self.tampilkan_pesan(f"Mode {self.mode.upper()}", now, 1.5)
        elif k.isdigit() and k != "0":
            n = int(k) - 1
            if self.mode == "portal" and n < len(self.tema.efek):
                self.idx_efek = n
            elif self.mode == "3d" and n < len(self.tema.objek):
                self.idx_objek = n
                self.muncul_sejak = now
        elif k == "b":
            self.pakai_kubus = not self.pakai_kubus
            self.tampilkan_pesan(f"Kubus kawat {'ON' if self.pakai_kubus else 'OFF'}", now, 1.5)
        elif k == "h":
            self.pakai_titik = not self.pakai_titik
            self.tampilkan_pesan(f"Titik tangan {'ON' if self.pakai_titik else 'OFF'}", now, 1.5)
        elif k == "s":
            self.suara = not self.suara
            self.tampilkan_pesan(f"Suara {'ON' if self.suara else 'OFF'}", now, 1.5)
        elif k == "d":
            self.debug = not self.debug
        return True


# ===================================================================
#                              MAIN
# ===================================================================

def main():
    acara = muat_pengaturan()
    laptop = muat_laptop(acara)
    tema = Tema(acara["tema"])
    siapkan_suara()

    if not os.path.exists(MODEL_PATH):
        print("Download model tangan...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model selesai di-download.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=CONFIDENCE,
        min_hand_presence_confidence=CONFIDENCE,
        min_tracking_confidence=CONFIDENCE,
    )

    cap = cv2.VideoCapture(int(laptop["kamera_index"]), cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(laptop["resolusi"][0]))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(laptop["resolusi"][1]))
    if not cap.isOpened():
        print("Kamera tidak terbaca! Cek kabel atau ganti kamera_index di laptop.json.")
        return
    print(__doc__)
    print(f"Acara      : {acara['nama_acara']}  |  tema: {tema.nama}")
    print(f"Kamera     : {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"Hasil foto : {os.path.abspath(folder_acara(acara))}")

    app = Photobooth(acara, tema)
    jendela = "AR Photobooth"
    cv2.namedWindow(jendela, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(jendela, 1280, 720)
    layar_penuh = False
    last_ts = -1

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Gagal membaca kamera.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int((time.time() - app.start) * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)

            now = time.time()
            tampil = app.proses(frame, result, now)
            cv2.imshow(jendela, tampil)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("f"):
                layar_penuh = not layar_penuh
                cv2.setWindowProperty(jendela, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if layar_penuh else cv2.WINDOW_NORMAL)
            elif not app.tombol(key, now):
                break
            if cv2.getWindowProperty(jendela, cv2.WND_PROP_VISIBLE) < 1:
                break  # jendela ditutup pakai tombol X

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
