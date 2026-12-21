"""
MEJA CETAK (tahap 3) - langkah 1: susun strip ke satu lembar A4
================================================================
Dijalankan di laptop meja cetak. Membaca sesi dari folder hasil acara (lihat acara.json),
lalu menyusun maksimal 4 sesi ke satu lembar A4:

    satu sesi = satu kolom (strip yang sama di atas dan di bawah)

    +------+------+------+------+
    | #001 | #002 | #003 | #004 |
    +------+------+------+------+   <- potong di sini
    | #001 | #002 | #003 | #004 |
    +------+------+------+------+

Hasilnya disimpan sebagai gambar di  <folder acara>/lembar/  (belum dikirim ke printer),
dan dicatat di  <folder acara>/catatan_cetak.json  (dasar antrean dan rekap).

Cara pakai:
    python meja_cetak.py            -> 4 sesi tertua yang belum dicetak (menunggu kalau belum ada 4)
    python meja_cetak.py sekarang   -> sesi yang menunggu, walau belum 4
    python meja_cetak.py 2 5        -> sesi tertentu (cetak ulang / tambahan)
    python meja_cetak.py rekap      -> ringkasan acara
"""
import json
import os
import re
import sys
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

from photobooth import STRIP_H, STRIP_W, _tulis_json, folder_acara, muat_pengaturan

# ===================================================================
#        UKURAN KERTAS & PRINTER (Canon PIXMA E410, kertas A4)
# ===================================================================
DPI = 300


def mm(x):
    """Ubah milimeter ke piksel (pada 300 dpi)."""
    return round(x / 25.4 * DPI)


A4_W, A4_H = mm(210), mm(297)          # 2480 x 3508 piksel
MARGIN_KIRI, MARGIN_KANAN = mm(3.4), mm(3.4)
MARGIN_ATAS, MARGIN_BAWAH = mm(3.0), mm(16.7)
KOLOM, BARIS = 4, 2                     # 4 sesi per lembar, tiap sesi 2 strip

# Pastikan semua strip masuk ke area yang bisa dicetak printer
assert MARGIN_KIRI + KOLOM * STRIP_W <= A4_W - MARGIN_KANAN, "strip terlalu lebar untuk A4"
assert MARGIN_ATAS + BARIS * STRIP_H <= A4_H - MARGIN_BAWAH, "strip terlalu tinggi untuk A4"


# ===================================================================
#                         BACA SESI
# ===================================================================

def daftar_sesi(folder):
    """Return {nomor: path strip} untuk semua sesi yang LENGKAP (punya sesi_NNN.json)."""
    hasil = {}
    if not os.path.isdir(folder):
        return hasil
    for nama in os.listdir(folder):
        m = re.match(r"sesi_(\d+)\.json$", nama)
        if not m:
            continue
        nomor = int(m.group(1))
        try:
            with open(os.path.join(folder, nama), "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError) as e:
            print(f"[!] {nama} tidak bisa dibaca ({e}), dilewati.")
            continue
        hasil[nomor] = os.path.join(folder, data.get("strip", f"sesi_{nomor:03d}.jpg"))
    return hasil


# ===================================================================
#                         SUSUN & SIMPAN
# ===================================================================

def susun_a4(daftar_path):
    """Tempel strip-strip ke kanvas A4 putih. Maksimal 4 strip (1 per kolom)."""
    if not 1 <= len(daftar_path) <= KOLOM:
        raise ValueError(f"satu lembar berisi 1 sampai {KOLOM} sesi, bukan {len(daftar_path)}")
    lembar = np.full((A4_H, A4_W, 3), 255, np.uint8)
    for kolom, path in enumerate(daftar_path):
        strip = cv2.imread(path)
        if strip is None:
            raise IOError(f"tidak bisa membuka {path}")
        if strip.shape[:2] != (STRIP_H, STRIP_W):
            print(f"[!] {os.path.basename(path)} ukurannya {strip.shape[1]}x{strip.shape[0]}, "
                  f"disesuaikan ke {STRIP_W}x{STRIP_H}.")
            strip = cv2.resize(strip, (STRIP_W, STRIP_H), interpolation=cv2.INTER_AREA)
        x = MARGIN_KIRI + kolom * STRIP_W
        for baris in range(BARIS):
            y = MARGIN_ATAS + baris * STRIP_H
            lembar[y:y + STRIP_H, x:x + STRIP_W] = strip
    return lembar


def simpan_lembar(path, lembar):
    """Simpan JPG dengan info 300 dpi (supaya ukurannya pas saat dicetak). Ditulis aman lewat file .tmp."""
    tmp = path + ".tmp"
    Image.fromarray(cv2.cvtColor(lembar, cv2.COLOR_BGR2RGB)).save(tmp, "JPEG", quality=95, dpi=(DPI, DPI))
    os.replace(tmp, path)


# ===================================================================
#                    CATATAN CETAK (antrean & rekap)
# ===================================================================
# catatan_cetak.json = daftar semua lembar yang pernah dibuat untuk acara ini:
#   {"lembar": [{"no": 1, "file": "...", "sesi": [1, 2, 3, 4], "ulang": [], "waktu": "..."}, ...]}
#   "ulang" = sesi di lembar itu yang sebelumnya SUDAH pernah dicetak (cetak ulang / tambahan).

def baca_catatan(folder):
    path = os.path.join(folder, "catatan_cetak.json")
    if not os.path.exists(path):
        return {"lembar": []}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)  # sengaja tidak ditangkap: catatan rusak harus ketahuan, jangan dianggap kosong


def sudah_dicetak(catatan):
    return {n for lb in catatan["lembar"] for n in lb["sesi"]}


def daftar_nomor(nomor):
    return ", ".join(f"#{n:03d}" for n in nomor) or "-"


def buat_lembar(folder, sesi, nomor, catatan):
    """Susun, simpan, lalu catat. Return path lembar."""
    lembar = susun_a4([sesi[n] for n in nomor])
    no = len(catatan["lembar"]) + 1
    os.makedirs(os.path.join(folder, "lembar"), exist_ok=True)
    nama = f"lembar_{no:03d}_sesi_" + "-".join(f"{n:03d}" for n in nomor) + ".jpg"
    path = os.path.join(folder, "lembar", nama)
    simpan_lembar(path, lembar)
    lama = sudah_dicetak(catatan)
    catatan["lembar"].append({
        "no": no,
        "file": nama,
        "sesi": list(nomor),
        "ulang": [n for n in nomor if n in lama],
        "waktu": datetime.now().isoformat(timespec="seconds"),
    })
    _tulis_json(os.path.join(folder, "catatan_cetak.json"), catatan)  # ditulis setelah gambar jadi
    return path


def rekap(acara, sesi, catatan):
    dicetak = sudah_dicetak(catatan)
    menunggu = sorted(set(sesi) - dicetak)
    semua = catatan["lembar"]
    print(f"REKAP ACARA : {acara['nama_acara']}")
    print(f"  Sesi selesai     : {len(sesi)}")
    print(f"  Sudah dicetak    : {len(dicetak & set(sesi))} sesi")
    print(f"  Menunggu cetak   : {len(menunggu)} sesi  ({daftar_nomor(menunggu)})")
    print(f"  Lembar A4 dipakai: {len(semua)}")
    print(f"  Cetak ulang      : {sum(len(lb['ulang']) for lb in semua)} sesi")
    print(f"  Kolom kosong     : {sum(KOLOM - len(lb['sesi']) for lb in semua)} "
          f"(lembar yang dicetak sebelum penuh 4 sesi)")


# ===================================================================
#                              MAIN
# ===================================================================

def main():
    acara = muat_pengaturan()
    folder = folder_acara(acara)
    sesi = daftar_sesi(folder)
    try:
        catatan = baca_catatan(folder)
    except (OSError, ValueError) as e:
        print(f"[!] catatan_cetak.json rusak ({e}). Perbaiki dulu supaya tidak ada sesi yang tercetak dobel.")
        return
    perintah = sys.argv[1:]

    if perintah == ["rekap"]:
        rekap(acara, sesi, catatan)
        return
    if not sesi:
        print(f"Belum ada sesi di {os.path.abspath(folder)}")
        return

    menunggu = sorted(set(sesi) - sudah_dicetak(catatan))
    if not perintah or perintah == ["sekarang"]:
        if not menunggu:
            print("Semua sesi sudah dicetak. Tidak ada yang menunggu.")
            return
        if len(menunggu) < KOLOM and not perintah:
            print(f"Baru {len(menunggu)} sesi menunggu ({daftar_nomor(menunggu)}). "
                  f"Tunggu sampai {KOLOM} supaya kertas tidak terbuang,")
            print("atau cetak sekarang juga:  python meja_cetak.py sekarang")
            return
        nomor = menunggu[:KOLOM]  # yang paling lama menunggu didahulukan
    else:
        try:
            nomor = [int(a) for a in perintah]
        except ValueError:
            print("Perintah tidak dikenal. Pilihan: (kosong), sekarang, rekap, atau nomor sesi (contoh: 2 5)")
            return
        hilang = [n for n in nomor if n not in sesi]
        if hilang:
            print(f"Sesi tidak ditemukan: {daftar_nomor(hilang)}")
            return

    try:
        path = buat_lembar(folder, sesi, nomor, catatan)
    except (ValueError, OSError) as e:
        print(f"Gagal membuat lembar: {e}")
        return
    ulang = catatan["lembar"][-1]["ulang"]
    print(f"Acara  : {acara['nama_acara']}")
    print(f"Sesi   : {daftar_nomor(nomor)}" + (f"   (cetak ulang: {daftar_nomor(ulang)})" if ulang else ""))
    print(f"Lembar : {os.path.abspath(path)}")
    sisa = sorted(set(sesi) - sudah_dicetak(catatan))
    if sisa:
        print(f"Masih menunggu: {daftar_nomor(sisa)}")


if __name__ == "__main__":
    main()
