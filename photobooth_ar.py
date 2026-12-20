"""
AR PHOTOBOOTH - program stasiun kamera
=====================================
Mode efek  : PORTAL (efek di antara dua tangan)  |  3D (objek melayang di tangan)
Ambil foto : acungkan JEMPOL ke atas ~1 detik (atau tekan SPASI)
Hasil      : template cetak (strip ganda 4R / 4R tunggal) otomatis disimpan ke FOLDER_HASIL

Tombol operator:
  SPASI  mulai sesi foto          F  layar penuh on/off
  M      ganti mode PORTAL / 3D    L  ganti layout STRIP / 4R
  1-6    pilih efek / objek        B  kubus 3D on/off
  H      titik sendi tangan on/off D  info debug (FPS)
  Q/ESC  keluar
"""
import math
import os
import random
import time
import urllib.request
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


# ===================================================================
#                         PENGATURAN UTAMA
# ===================================================================
# --- kamera ---
KAMERA_INDEX = 0            # ganti ke 1, 2, ... kalau kamera yang dipakai bukan kamera pertama
RESOLUSI = (1280, 720)      # webcam 720p. Kalau webcam 1080p: (1920, 1080)

# --- hasil foto ---
FOLDER_HASIL = "hasil_foto"  # nanti bisa diganti folder bersama, mis. r"\\NAMA-LAPTOP\hasil_foto"
NAMA_ACARA = "NAMA ACARA"    # ditulis di template cetak
TEKS_KECIL = "AR PHOTOBOOTH" # tulisan kecil di bawah (nama brand kalian)
LAYOUT_AWAL = "strip"        # "strip" = 2 strip x 3 foto di kertas 4R, "4r" = 1 foto besar
WARNA_TEMPLATE = (255, 255, 255)   # latar template (BGR). Hitam: (20, 20, 20)
WARNA_TEKS_TEMPLATE = (40, 40, 40) # warna tulisan template. Untuk latar hitam: (240, 240, 240)
SIMPAN_CERMIN = True         # True = foto sama seperti yang dilihat tamu di layar (seperti cermin)
TITIK_TANGAN_DI_FOTO = False # True = titik sendi tangan ikut tercetak

# --- alur sesi foto ---
JUMLAH_FOTO_STRIP = 3        # foto per sesi untuk layout strip
HITUNG_MUNDUR = 3            # detik hitung mundur sebelum tiap foto
TAHAN_JEMPOL = 0.8           # detik jempol harus ditahan untuk mulai
LAMA_REVIEW = 4.0            # detik hasil ditampilkan di layar setelah sesi

# --- tracking tangan ---
NUM_HANDS = 4
CONFIDENCE = 0.3
HOLD = 0.3           # detik: tangan tetap "dianggap ada" walau sempat tidak terbaca
SMOOTH = 0.5         # 0..1: makin kecil makin halus, tapi makin telat
MATCH_DIST = 0.2
PAIR_DIST = 0.7      # jarak maks dua tangan (proporsi lebar layar) untuk jadi pasangan
JEDA_GANTI = 0.4     # portal/objek harus tertutup minimal sekian detik untuk ganti efek/objek

# --- mode portal ---
MIN_AREA_FRAKSI = 0.008  # luas portal minimal (proporsi luas layar). Di bawah ini = portal tertutup

# --- mode 3D ---
TUTUP_DIST = 0.12    # dua tangan lebih dekat dari ini (proporsi lebar layar) = objek disembunyikan
MELAYANG = 0.08      # seberapa jauh objek naik-turun saat melayang di atas telapak
PUTAR = 1.0          # kecepatan objek berputar (radian per detik)
MIRING = 0.35        # kemiringan kamera (radian) biar bagian atas objek kelihatan
# ===================================================================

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


def gambar_portal(frame, tracks, idx_efek):
    """Gambar portal efek. Return True kalau ada minimal 1 portal yang terbuka."""
    h, w = frame.shape[:2]
    sk = w / 640.0  # skala garis & tulisan mengikuti resolusi
    nama, fungsi = EFEK[idx_efek]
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
        cv2.putText(frame, f"PORTAL: {nama.upper()}", (int(atas[0] - 40 * sk), max(int(15 * sk), int(atas[1] - 12 * sk))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sk, (255, 255, 255), tebal, cv2.LINE_AA)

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
#                       TEMPLATE CETAK & SIMPAN
# ===================================================================
# Kertas 4R = 4 x 6 inci. Pada 300 dpi = 1200 x 1800 piksel.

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


def susun_strip(fotos, tanggal):
    """Kertas 4R tegak berisi 2 strip identik (masing-masing 3 foto). Potong di garis tengah."""
    W, H = 1200, 1800
    kanvas = np.full((H, W, 3), WARNA_TEMPLATE, np.uint8)
    m, gap = 36, 24
    lebar = 600 - 2 * m
    tinggi = int(lebar * 3 / 4)
    for s in range(2):
        x0 = s * 600
        y = m
        for f in fotos[:JUMLAH_FOTO_STRIP]:
            kanvas[y:y + tinggi, x0 + m:x0 + m + lebar] = potong_pas(f, lebar, tinggi)
            y += tinggi + gap
        sisa_atas = y
        tengah_x = x0 + 300
        tulis(kanvas, NAMA_ACARA, tengah_x, sisa_atas + 60, 52, WARNA_TEKS_TEMPLATE, "tengah")
        tulis(kanvas, tanggal, tengah_x, sisa_atas + 135, 32, WARNA_TEKS_TEMPLATE, "tengah")
        tulis(kanvas, TEKS_KECIL, tengah_x, H - m - 40, 24, WARNA_TEKS_TEMPLATE, "tengah")
    # garis potong putus-putus di tengah
    abu = (170, 170, 170)
    for y in range(0, H, 24):
        cv2.line(kanvas, (600, y), (600, min(H, y + 12)), abu, 1)
    return kanvas


def susun_4r(foto, tanggal):
    """Kertas 4R mendatar: 1 foto besar + nama acara di bawah."""
    W, H = 1800, 1200
    kanvas = np.full((H, W, 3), WARNA_TEMPLATE, np.uint8)
    m = 40
    lebar = W - 2 * m
    tinggi = int(lebar * 9 / 16)
    kanvas[m:m + tinggi, m:m + lebar] = potong_pas(foto, lebar, tinggi)
    y = m + tinggi + 30
    tulis(kanvas, NAMA_ACARA, m, y, 56, WARNA_TEKS_TEMPLATE, "kiri")
    tulis(kanvas, tanggal, W - m, y + 8, 34, WARNA_TEKS_TEMPLATE, "kanan")
    tulis(kanvas, TEKS_KECIL, W - m, y + 60, 24, WARNA_TEKS_TEMPLATE, "kanan")
    return kanvas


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


def simpan_sesi(kanvas, fotos):
    """Return (path_template, pesan_peringatan_atau_None)."""
    nama = datetime.now().strftime("sesi_%Y%m%d_%H%M%S")
    peringatan = None
    for folder in (FOLDER_HASIL, "hasil_foto_cadangan"):
        try:
            os.makedirs(os.path.join(folder, "mentah"), exist_ok=True)
            for i, f in enumerate(fotos, 1):
                _tulis_jpg(os.path.join(folder, "mentah", f"{nama}_{i}.jpg"), f)
            path = os.path.join(folder, nama + ".jpg")
            _tulis_jpg(path, kanvas)  # template ditulis terakhir: tanda sesi lengkap
            return path, peringatan
        except OSError as e:
            print(f"[!] Gagal menyimpan ke '{folder}': {e}")
            peringatan = f"Folder '{folder}' tidak bisa diakses, disimpan di cadangan"
    return None, "GAGAL MENYIMPAN FOTO! Cek folder / disk"


# ===================================================================
#                         APLIKASI PHOTOBOOTH
# ===================================================================

class Photobooth:
    def __init__(self):
        self.start = time.time()
        self.mode = "portal"          # "portal" atau "3d"
        self.layout = LAYOUT_AWAL
        self.idx_efek = len(EFEK) - 1  # efek pertama yang muncul = nomor 1
        self.idx_objek = len(OBJEK) - 1
        self.pakai_kubus = True
        self.pakai_titik = True
        self.debug = False
        # ganti efek/objek dengan buka-tutup
        self.terakhir_tampil = 0.0
        self.sedang_tampil = False
        self.muncul_sejak = 0.0
        self.kunci_ganti = 0.0
        # sesi foto
        self.state = "siap"            # siap -> hitung -> flash -> ... -> review -> siap
        self.t_state = 0.0
        self.fotos = []
        self.jempol_sejak = None
        self.hasil = None
        self.pesan = None              # (teks, sampai_kapan)
        self.fps = 0.0
        self.prev = time.time()

    # ---------------------------------------------------------------
    def jumlah_foto(self):
        return JUMLAH_FOTO_STRIP if self.layout == "strip" else 1

    def mulai_sesi(self, now):
        if self.state != "siap":
            return
        self.state = "hitung"
        self.t_state = now
        self.fotos = []
        self.jempol_sejak = None

    def tampilkan_pesan(self, teks, now, lama=3.0):
        self.pesan = (teks, now + lama)

    # ---------------------------------------------------------------
    def _efek_portal(self, frame, now):
        tampil = gambar_portal(frame, tracks, self.idx_efek)
        self._cek_ganti(tampil, now, "efek")
        return tampil

    def _efek_3d(self, frame, now):
        h, w = frame.shape[:2]
        posisi = posisi_objek(tracks, w)
        tampil = len(posisi) > 0
        self._cek_ganti(tampil, now, "objek")

        nama, mesh = OBJEK[self.idx_objek]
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
            kecil = cv2.resize(glow, (w // 4, h // 4))
            kecil = cv2.GaussianBlur(kecil, (0, 0), 4)
            cv2.add(frame, cv2.resize(kecil, (w, h)), dst=frame)
        return tampil

    def _cek_ganti(self, tampil, now, jenis):
        boleh = self.state == "siap" and now > self.kunci_ganti
        if tampil and not self.sedang_tampil and now - self.terakhir_tampil > JEDA_GANTI and boleh:
            if jenis == "efek":
                self.idx_efek = (self.idx_efek + 1) % len(EFEK)
            else:
                self.idx_objek = (self.idx_objek + 1) % len(OBJEK)
                self.muncul_sejak = now
        if tampil:
            self.terakhir_tampil = now
        self.sedang_tampil = tampil

    def _titik_tangan(self, img):
        h, w = img.shape[:2]
        r = max(2, int(3 * w / 640))
        for t in tracks:
            for p in t["pts"]:
                cv2.circle(img, (int(p[0]), int(p[1])), r, (60, 60, 255), -1, cv2.LINE_AA)

    # ---------------------------------------------------------------
    def proses(self, frame, result, now):
        """frame = gambar kamera (sudah dicerminkan). Return gambar untuk ditampilkan."""
        h, w = frame.shape[:2]
        sk = w / 1280.0
        update_tracks(result, w, h, now)

        # 1) efek AR (bagian ini ikut masuk ke foto)
        if self.pakai_titik and TITIK_TANGAN_DI_FOTO and self.mode == "3d":
            self._titik_tangan(frame)
        if self.mode == "portal":
            self._efek_portal(frame, now)
        else:
            self._efek_3d(frame, now)
        bersih = frame.copy()          # foto yang akan disimpan (tanpa tulisan petunjuk)

        tampil = frame
        if self.pakai_titik and not TITIK_TANGAN_DI_FOTO and self.mode == "3d":
            self._titik_tangan(tampil)

        # 2) gestur jempol
        tangan_jempol = [t for t in tracks if jempol_ke_atas(t)]
        if tangan_jempol or self.state != "siap":
            self.kunci_ganti = now + 1.5   # jangan ganti efek gara-gara gestur foto

        # 3) alur sesi foto
        if self.state == "siap":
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

        if self.state == "hitung":
            sisa = HITUNG_MUNDUR - (now - self.t_state)
            if sisa <= 0:
                self.fotos.append(bersih if SIMPAN_CERMIN else cv2.flip(bersih, 1))
                self.state = "flash"
                self.t_state = now
            else:
                angka = str(int(math.ceil(sisa)))
                tulis(tampil, angka, w // 2, int(h * 0.28), int(h * 0.35), (255, 255, 255), "tengah",
                      garis=max(2, int(8 * sk)), warna_garis=(0, 0, 0))
                tulis(tampil, f"Foto {len(self.fotos) + 1} dari {self.jumlah_foto()}", w // 2, int(h * 0.12),
                      int(40 * sk), (255, 255, 255), "tengah", garis=max(1, int(3 * sk)))

        if self.state == "flash":
            dt = now - self.t_state
            if dt < 0.3:
                putih = np.full_like(tampil, 255)
                cv2.addWeighted(putih, 1.0 - dt / 0.3, tampil, dt / 0.3, 0, dst=tampil)
            if dt > 0.7:
                if len(self.fotos) < self.jumlah_foto():
                    self.state = "hitung"
                    self.t_state = now
                else:
                    tanggal = datetime.now().strftime("%d.%m.%Y")
                    if self.layout == "strip":
                        kanvas = susun_strip(self.fotos, tanggal)
                    else:
                        kanvas = susun_4r(self.fotos[0], tanggal)
                    path, peringatan = simpan_sesi(kanvas, self.fotos)
                    if path:
                        print(f"[OK] Tersimpan: {path}")
                    if peringatan:
                        self.tampilkan_pesan(peringatan, now, 6.0)
                    self.hasil = kanvas
                    self.state = "review"
                    self.t_state = now

        if self.state == "review":
            if now - self.t_state > LAMA_REVIEW:
                self.state = "siap"
                self.hasil = None
            else:
                layar = np.full_like(tampil, 25)
                kh, kw = self.hasil.shape[:2]
                skala = min((w * 0.9) / kw, (h * 0.78) / kh)
                kecil = cv2.resize(self.hasil, (int(kw * skala), int(kh * skala)), interpolation=cv2.INTER_AREA)
                y0 = int(h * 0.15)
                x0 = (w - kecil.shape[1]) // 2
                layar[y0:y0 + kecil.shape[0], x0:x0 + kecil.shape[1]] = kecil
                tulis(layar, "Foto tersimpan! Silakan ambil di meja cetak", w // 2, int(h * 0.04),
                      int(36 * sk), (255, 255, 255), "tengah")
                tampil = layar

        # 4) petunjuk di layar (tidak ikut ke foto)
        if self.state == "siap":
            y = h - int(70 * sk)
            panel_gelap(tampil, 0, y - int(12 * sk), w, h, 0.45)
            if self.mode == "portal":
                petunjuk = "Bentuk bingkai dengan 2 tangan   |   Acungkan JEMPOL untuk foto"
            else:
                petunjuk = "Buka telapak tangan   |   Acungkan JEMPOL untuk foto"
            tulis(tampil, petunjuk, w // 2, y, int(34 * sk), (255, 255, 255), "tengah")

        if self.pesan and now < self.pesan[1]:
            tulis(tampil, self.pesan[0], w // 2, int(h * 0.5), int(32 * sk), (80, 80, 255), "tengah",
                  garis=max(1, int(3 * sk)))

        self.fps = 0.9 * self.fps + 0.1 * (1 / max(now - self.prev, 1e-6))
        self.prev = now
        if self.debug:
            info = (f"FPS {self.fps:.0f} | mode {self.mode.upper()} | "
                    f"{EFEK[self.idx_efek][0] if self.mode == 'portal' else OBJEK[self.idx_objek][0]} | "
                    f"layout {self.layout.upper()} | tangan {len(tracks)}")
            tulis(tampil, info, 10, 10, int(24 * sk), (0, 255, 255), "kiri", garis=1)
        return tampil

    # ---------------------------------------------------------------
    def tombol(self, key, now):
        """Return False kalau program harus berhenti."""
        if key in (ord("q"), 27):
            return False
        if key == 255 or key < 0:
            return True
        k = chr(key).lower()
        if k == " ":
            self.mulai_sesi(now)
        elif k == "m":
            self.mode = "3d" if self.mode == "portal" else "portal"
            self.tampilkan_pesan(f"Mode {self.mode.upper()}", now, 1.5)
        elif k == "l":
            self.layout = "4r" if self.layout == "strip" else "strip"
            self.tampilkan_pesan(f"Layout {self.layout.upper()}", now, 1.5)
        elif k.isdigit() and k != "0":
            n = int(k) - 1
            if self.mode == "portal" and n < len(EFEK):
                self.idx_efek = n
            elif self.mode == "3d" and n < len(OBJEK):
                self.idx_objek = n
                self.muncul_sejak = now
        elif k == "b":
            self.pakai_kubus = not self.pakai_kubus
        elif k == "h":
            self.pakai_titik = not self.pakai_titik
        elif k == "d":
            self.debug = not self.debug
        return True


# ===================================================================
#                              MAIN
# ===================================================================

def main():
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

    cap = cv2.VideoCapture(KAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUSI[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUSI[1])
    if not cap.isOpened():
        print("Kamera tidak terbaca! Cek kabel atau ganti KAMERA_INDEX.")
        return
    print(f"Kamera aktif: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    print(f"Hasil foto disimpan ke: {os.path.abspath(FOLDER_HASIL)}")
    print(__doc__)

    app = Photobooth()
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
