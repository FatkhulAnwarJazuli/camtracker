import itertools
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

SEG_PATH = "selfie_segmenter_landscape.tflite"
SEG_URL = ("https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape/"
           "resolve/main/selfie_segmenter_landscape.tflite")

if not os.path.exists(SEG_PATH):
    print("Download model pemisah badan...")
    urllib.request.urlretrieve(SEG_URL, SEG_PATH + ".part")
    os.replace(SEG_PATH + ".part", SEG_PATH)  # baru dipakai kalau download selesai
    print("Model selesai di-download.")

# ================= PENGATURAN =================
NUM_HANDS = 4        # maksimal tangan (4 = 2 orang bikin portal bareng)
CONFIDENCE = 0.3     # makin kecil = makin sensitif
HOLD = 0.3           # detik: tangan tetap "dianggap ada" walau sempat tidak terbaca
SMOOTH = 0.5         # 0..1: makin kecil makin halus, tapi makin telat mengikuti
MATCH_DIST = 0.2     # jarak maks (proporsi lebar layar) untuk dianggap tangan yang sama
PAIR_DIST = 0.7      # jarak maks dua tangan (proporsi lebar layar) untuk jadi 1 portal
MIN_AREA = 2500      # luas portal minimal (pixel^2). Di bawah ini = portal "tertutup"
JEDA_GANTI = 0.4     # portal harus tertutup minimal sekian detik untuk ganti efek (per portal)
PORTAL_MATCH = 0.3   # jarak maks titik tengah portal (proporsi lebar layar) untuk dianggap portal yang sama
PORTAL_HOLD = 1.0    # detik: portal tetap diingat walau tangannya sempat hilang (harus > JEDA_GANTI)
LENGKET = 0.15       # bonus (proporsi lebar layar) supaya pasangan tangan lama tidak gampang bertukar
UJUNG_JARI = [4, 8, 12, 16, 20]
JUMLAH_BINTANG = 350 # efek galaxy

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=NUM_HANDS,
    min_hand_detection_confidence=CONFIDENCE,
    min_hand_presence_confidence=CONFIDENCE,
    min_tracking_confidence=CONFIDENCE,
)

seg_options = vision.ImageSegmenterOptions(
    base_options=mp_python.BaseOptions(model_asset_path=SEG_PATH),
    running_mode=vision.RunningMode.VIDEO,
    output_category_mask=True,
    output_confidence_masks=True,
)


# ================= EFEK =================

def efek_thermal(roi, area=None):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def efek_bw(roi, area=None):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=1.4, beta=-30)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def efek_glitch(roi, area=None):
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


def efek_ungu(roi, area=None):
    ungu = np.full_like(roi, (170, 20, 120))  # warna dalam format BGR
    return cv2.addWeighted(roi, 0.4, ungu, 0.6, 0)


def efek_negatif(roi, area=None):
    return cv2.bitwise_not(roi)


def efek_pixel(roi, area=None):
    h, w = roi.shape[:2]
    kecil = cv2.resize(roi, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(kecil, (w, h), interpolation=cv2.INTER_NEAREST)


# ---------- GALAXY ----------
# diisi tiap frame oleh program utama: peta "badan orang" (0..1) dan gambar galaksi
GALAXY = {"orang": None, "langit": None}
BALIK_MASK = False  # tekan I: galaksi di badan <-> galaksi di latar belakang


class Galaksi:
    def __init__(self, w, h, n=JUMLAH_BINTANG, seed=7):
        rng = np.random.default_rng(seed)
        self.w, self.h = w, h

        # latar: ungu-biru gelap dengan "awan" nebula
        dasar = np.zeros((h, w, 3), np.float32)
        dasar[:] = (25, 5, 12)  # BGR: hitam keunguan
        for warna, kuat in [((140, 30, 110), 0.9), ((160, 70, 20), 0.6), ((90, 20, 160), 0.5)]:
            awan = rng.random((h // 16 + 1, w // 16 + 1)).astype(np.float32)
            awan = cv2.resize(awan, (w, h), interpolation=cv2.INTER_CUBIC)
            awan = cv2.GaussianBlur(awan, (0, 0), 25)
            awan = np.clip((awan - awan.mean()) * 4, 0, 1) * kuat
            dasar += awan[..., None] * np.array(warna, np.float32)
        self.dasar = np.clip(dasar, 0, 255).astype(np.uint8)

        # bintang: posisi, ukuran, kecepatan kedip, kecepatan geser
        self.x = rng.random(n) * w
        self.y = rng.random(n) * h
        self.ukuran = rng.choice([1, 1, 1, 1, 2, 2, 3], n)
        self.fase = rng.random(n) * 6.28
        self.kedip = rng.uniform(1.5, 5.0, n)
        self.geser = self.ukuran * rng.uniform(4, 10, n)  # bintang besar bergerak lebih cepat

    def render(self, t):
        img = self.dasar.copy()
        terang = 0.45 + 0.55 * np.sin(t * self.kedip + self.fase) ** 2
        xs = (self.x - t * self.geser) % self.w
        for x, y, u, b in zip(xs.astype(int), self.y.astype(int), self.ukuran, terang):
            c = int(255 * b)
            if u >= 3:
                cv2.circle(img, (x, y), u + 2, (c // 3, c // 4, c // 3), -1, cv2.LINE_AA)  # glow
            cv2.circle(img, (x, y), max(1, u - 1), (c, c, c), -1, cv2.LINE_AA)
        return img


def ambil_mask_orang(hasil, w, h):
    """Ambil peta 'badan orang' 0..1 dari hasil segmentasi."""
    cm = hasil.confidence_masks
    if cm and len(cm) >= 2:
        p = cm[1].numpy_view()           # indeks 1 = orang
    elif cm:
        p = cm[0].numpy_view()
    else:
        p = (hasil.category_mask.numpy_view() == 1).astype(np.float32)
    p = np.squeeze(np.asarray(p, dtype=np.float32))
    if p.shape != (h, w):
        p = cv2.resize(p, (w, h))
    p = cv2.GaussianBlur(p, (7, 7), 0)    # pinggiran badan lebih halus
    return 1.0 - p if BALIK_MASK else p


def efek_galaxy(roi, area=None):
    if GALAXY["orang"] is None or GALAXY["langit"] is None or area is None:
        return roi
    x, y, bw, bh = area
    p = GALAXY["orang"][y:y + bh, x:x + bw][..., None]
    langit = GALAXY["langit"][y:y + bh, x:x + bw].astype(np.float32)
    return (langit * p + roi.astype(np.float32) * (1 - p)).astype(np.uint8)


EFEK = [
    ("Thermal", efek_thermal),
    ("Hitam-Putih", efek_bw),
    ("Glitch", efek_glitch),
    ("Ungu", efek_ungu),
    ("Negatif", efek_negatif),
    ("Pixel", efek_pixel),
    ("Galaxy", efek_galaxy),
]

BENTUK = {"p": "Portal 2 Tangan", "j": "Ujung Jari"}


# ================= TRACKING =================

tracks = []  # tiap tangan: {"id", "pts": 21 titik, "sisi": Left/Right, "seen": waktu terakhir terlihat}
_nomor_tangan = itertools.count(1)


def update_tracks(result, w, h, now):
    deteksi = []
    for i, hand in enumerate(result.hand_landmarks):
        pts = np.array([[lm.x * w, lm.y * h] for lm in hand], dtype=np.float32)
        sisi = result.handedness[i][0].category_name if result.handedness else "Left"
        deteksi.append((pts, sisi))

    dipakai = set()
    for pts, sisi in deteksi:
        best, best_d = None, MATCH_DIST * w
        for t in tracks:
            if id(t) in dipakai:
                continue
            d = np.linalg.norm(t["pts"][0] - pts[0])
            if d < best_d:
                best, best_d = t, d
        if best is None:
            t = {"id": next(_nomor_tangan), "pts": pts, "sisi": sisi, "seen": now}
            tracks.append(t)
            dipakai.add(id(t))
        else:
            best["pts"] = SMOOTH * pts + (1 - SMOOTH) * best["pts"]
            best["sisi"] = sisi
            best["seen"] = now
            dipakai.add(id(best))

    tracks[:] = [t for t in tracks if now - t["seen"] <= HOLD]


def pasangkan_tangan(tracks, w, pasangan_lama=()):
    """Pasangkan tangan jadi portal.
    Cari kombinasi dengan jumlah portal terbanyak, lalu yang total jaraknya paling kecil.
    Pasangan kiri+kanan lebih diutamakan daripada kiri+kiri / kanan+kanan.
    pasangan_lama: kumpulan frozenset id tangan yang sebelumnya sudah jadi portal (diutamakan)."""
    n = len(tracks)
    maks = PAIR_DIST * w

    def biaya(i, j):
        a, b = tracks[i], tracks[j]
        d = float(np.linalg.norm(a["pts"][9] - b["pts"][9]))
        if d > maks:
            return None
        c = d + (0 if a["sisi"] != b["sisi"] else 0.5 * w)
        if frozenset((a["id"], b["id"])) in pasangan_lama:
            c -= LENGKET * w  # pasangan lama dipertahankan
        return c

    terbaik = [0, 0.0, []]  # jumlah pasangan, total biaya, daftar pasangan

    def cari(sisa, pasangan, total):
        if (len(pasangan) > terbaik[0]) or (len(pasangan) == terbaik[0] and total < terbaik[1]):
            terbaik[:] = [len(pasangan), total, list(pasangan)]
        if len(sisa) < 2:
            return
        i, lain = sisa[0], sisa[1:]
        cari(lain, pasangan, total)  # tangan i tidak dipasangkan
        for j in lain:
            c = biaya(i, j)
            if c is not None:
                cari([k for k in lain if k != j], pasangan + [(i, j)], total + c)

    cari(list(range(n)), [], 0.0)

    hasil = []
    for i, j in terbaik[2]:
        a, b = tracks[i], tracks[j]
        if a["pts"][0][0] > b["pts"][0][0]:  # a = tangan yang di kiri layar
            a, b = b, a
        hasil.append((a, b))
    return hasil


def luas_portal(poly):
    # pakai convex hull supaya portal "silang" (bentuk pita) tetap terhitung luasnya
    return cv2.contourArea(cv2.convexHull(poly.astype(np.float32)))


def polygon_portal(a, b):
    # urutan sudut: jempol kiri -> telunjuk kiri -> telunjuk kanan -> jempol kanan
    return np.array([a["pts"][4], a["pts"][8], b["pts"][8], b["pts"][4]], dtype=np.int32)


# ================= PORTAL (efek per portal) =================

portals = []  # tiap portal: lihat buat_portal()
_nomor_portal = itertools.count(1)


def efek_awal_baru(mulai):
    """Efek untuk portal baru: yang belum dipakai portal lain, dicari mulai dari `mulai`.
    Kalau semua sudah terpakai, ambil yang paling sedikit dipakai."""
    jumlah = [0] * len(EFEK)
    for p in portals:
        jumlah[p["efek"]] += 1
    urutan = [(mulai + k) % len(EFEK) for k in range(len(EFEK))]
    return min(urutan, key=lambda i: jumlah[i])  # min() ambil yang pertama kalau seri


def buat_portal(kunci, pusat, now, mulai):
    p = {
        "id": next(_nomor_portal),
        "efek": efek_awal_baru(mulai),
        "tangan": kunci,            # frozenset id 2 tangan pembentuknya
        "pusat": pusat,
        "terbuka": False,           # status frame sebelumnya
        "pernah_terbuka": False,    # buka pertama kali tidak mengganti efek
        "terakhir_terbuka": 0.0,
        "pilih_manual": False,      # efek dipilih lewat keyboard saat portal tertutup
        "seen": now,
    }
    portals.append(p)
    return p


def update_portals(tracks, w, now, mulai):
    """Cocokkan pasangan tangan frame ini dengan portal yang sudah ada, lalu atur ganti efek
    per portal. Return daftar (portal, poly, terbuka) untuk portal yang terlihat frame ini."""
    pasangan_lama = {p["tangan"] for p in portals}
    calon = []
    for a, b in pasangkan_tangan(tracks, w, pasangan_lama):
        poly = polygon_portal(a, b)
        calon.append({
            "kunci": frozenset((a["id"], b["id"])),
            "pusat": (a["pts"][9] + b["pts"][9]) / 2,
            "poly": poly,
            "terbuka": luas_portal(poly) >= MIN_AREA,
            "portal": None,
        })

    # 1) cocok lewat pasangan tangan yang sama
    dipakai = set()
    for c in calon:
        for p in portals:
            if p["id"] not in dipakai and p["tangan"] == c["kunci"]:
                c["portal"] = p
                dipakai.add(p["id"])
                break

    # 2) cadangan: cocok lewat titik tengah terdekat (tangan sempat hilang lalu dapat id baru)
    jarak = []
    for ci, c in enumerate(calon):
        if c["portal"] is not None:
            continue
        for p in portals:
            if p["id"] in dipakai:
                continue
            d = float(np.linalg.norm(p["pusat"] - c["pusat"]))
            if d < PORTAL_MATCH * w:
                jarak.append((d, ci, p))
    for d, ci, p in sorted(jarak, key=lambda x: x[0]):
        c = calon[ci]
        if c["portal"] is None and p["id"] not in dipakai:
            c["portal"] = p
            dipakai.add(p["id"])

    # 3) sisanya = portal baru
    for c in calon:
        if c["portal"] is None:
            c["portal"] = buat_portal(c["kunci"], c["pusat"], now, mulai)
            dipakai.add(c["portal"]["id"])

    # atur ganti efek per portal
    hasil = []
    for c in calon:
        p = c["portal"]
        p["tangan"] = c["kunci"]
        p["pusat"] = c["pusat"]
        p["seen"] = now
        if c["terbuka"] and not p["terbuka"]:  # portal ini baru dibuka
            if p["pilih_manual"]:
                p["pilih_manual"] = False      # pakai efek pilihan keyboard
            elif p["pernah_terbuka"] and now - p["terakhir_terbuka"] > JEDA_GANTI:
                p["efek"] = (p["efek"] + 1) % len(EFEK)
            p["pernah_terbuka"] = True
        if c["terbuka"]:
            p["terakhir_terbuka"] = now
        p["terbuka"] = c["terbuka"]
        hasil.append((p, c["poly"], c["terbuka"]))

    # portal yang tidak terlihat dianggap tertutup; lupakan kalau sudah terlalu lama
    for p in portals:
        if p["id"] not in dipakai:
            p["terbuka"] = False
    portals[:] = [p for p in portals if now - p["seen"] <= PORTAL_HOLD]
    return hasil


# ================= MENGGAMBAR =================

def tempel_efek(frame, asli, mask, fungsi):
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        return
    hasil = fungsi(asli[y:y + bh, x:x + bw], (x, y, bw, bh))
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


def gambar_portal(frame, tracks, aktif):
    """aktif = hasil update_portals(). Tiap portal terbuka memakai efeknya sendiri."""
    h, w = frame.shape[:2]
    asli = frame.copy()
    terbuka_semua = [(p, poly) for p, poly, terbuka in aktif if terbuka]  # tertutup = tidak digambar

    for p, poly in terbuka_semua:
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        tempel_efek(frame, asli, mask, EFEK[p["efek"]][1])

    for p, poly in terbuka_semua:
        cv2.polylines(frame, [poly], True, (255, 255, 255), 1, cv2.LINE_AA)
        for titik in poly:
            cv2.circle(frame, tuple(int(v) for v in titik), 4, (255, 255, 255), -1, cv2.LINE_AA)
        atas = poly[np.argmin(poly[:, 1])]
        label = f"P{p['id']}: {EFEK[p['efek']][0].upper()}"
        cv2.putText(frame, label, (int(atas[0]) - 40, max(15, int(atas[1]) - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # titik ujung jari untuk tangan yang belum punya pasangan
    for t in tracks:
        for i in (4, 8):
            cv2.circle(frame, tuple(int(v) for v in t["pts"][i]), 4, (255, 255, 255), -1, cv2.LINE_AA)

    return len(terbuka_semua) > 0


def gambar_ujung_jari(frame, tracks, idx_efek):
    h, w = frame.shape[:2]
    nama, fungsi = EFEK[idx_efek]
    asli = frame.copy()
    mask = np.zeros((h, w), np.uint8)
    kotak = []
    for t in tracks:
        pts = t["pts"]
        s = float(np.clip(np.linalg.norm(pts[0] - pts[9]) * 0.3, 18, 60))
        for i in UJUNG_JARI:
            cx, cy = pts[i]
            x1, y1 = int(max(0, cx - s)), int(max(0, cy - s))
            x2, y2 = int(min(w - 1, cx + s)), int(min(h - 1, cy + s))
            if x2 - x1 > 4 and y2 - y1 > 4:
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
                kotak.append((x1, y1, x2, y2))
    tempel_efek(frame, asli, mask, fungsi)
    for k in kotak:
        gambar_sudut(frame, *k)
    return len(kotak) > 0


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
    idx_efek = 0   # efek mode ujung jari, sekaligus titik mulai efek untuk portal baru
    bentuk = "p"

    print("Kotak: P = portal 2 tangan, J = ujung jari")
    print("Efek : 1 thermal, 2 hitam-putih, 3 glitch, 4 ungu, 5 negatif, 6 pixel, 7 galaxy")
    print("I = galaxy di badan <-> galaxy di latar belakang")
    print("Mode portal: rapatkan jari (tutup portal) lalu buka lagi = ganti efek portal itu saja")
    print("Tombol 1-7 di mode portal mengganti efek semua portal")
    print("Q = keluar")

    galaksi = None
    segmenter = vision.ImageSegmenter.create_from_options(seg_options)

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

            # mode portal: cocokkan portal & atur ganti efek per portal
            aktif = update_portals(tracks, w, now, idx_efek) if bentuk == "p" else []

            # efek galaxy: pisahkan badan dari latar (hanya kalau sedang dipakai, biar hemat)
            if bentuk == "p":
                pakai_galaxy = any(EFEK[p["efek"]][0] == "Galaxy" and terbuka for p, _, terbuka in aktif)
            else:
                pakai_galaxy = EFEK[idx_efek][0] == "Galaxy" and bool(tracks)
            GALAXY["orang"] = None
            if pakai_galaxy:
                if galaksi is None or (galaksi.w, galaksi.h) != (w, h):
                    galaksi = Galaksi(w, h)
                seg = segmenter.segment_for_video(mp_image, ts)
                GALAXY["orang"] = ambil_mask_orang(seg, w, h)
                GALAXY["langit"] = galaksi.render(now - start)

            if bentuk == "p":
                gambar_portal(frame, tracks, aktif)
            else:
                gambar_ujung_jari(frame, tracks, idx_efek)

            fps = 0.9 * fps + 0.1 * (1 / max(now - prev, 1e-6))
            prev = now
            if bentuk == "p" and aktif:
                daftar = " | ".join(f"P{p['id']}: {EFEK[p['efek']][0]}"
                                    for p, _, _ in sorted(aktif, key=lambda x: x[0]["id"]))
            else:
                daftar = f"Efek: {EFEK[idx_efek][0]}"
            info = f"FPS: {fps:.0f} | {BENTUK[bentuk]} | {daftar}"
            cv2.putText(frame, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("Tegoer Sapa - Cam Tracker", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            k = chr(key).lower()
            if k in "1234567":
                idx_efek = int(k) - 1
                for p in portals:
                    p["efek"] = idx_efek
                    p["pilih_manual"] = not p["terbuka"]  # portal tertutup -> tahan pilihan ini
            elif k == "i":
                BALIK_MASK = not BALIK_MASK
            elif k in BENTUK:
                bentuk = k

    segmenter.close()
    cap.release()
    cv2.destroyAllWindows()