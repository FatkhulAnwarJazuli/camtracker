"""
MEJA CETAK (tahap 3): susun strip ke lembar A4, cetak, catat
============================================================
Dijalankan di laptop meja cetak. Membaca sesi dari folder hasil acara (lihat acara.json),
lalu menyusun maksimal 4 sesi ke satu lembar A4:

    satu sesi = satu kolom (strip yang sama di atas dan di bawah)

    +------+------+------+------+
    | #001 | #002 | #003 | #004 |
    +------+------+------+------+   <- potong di sini
    | #001 | #002 | #003 | #004 |
    +------+------+------+------+

Lembar disimpan sebagai gambar di  <folder acara>/lembar/ , dikirim ke printer dengan ukuran asli,
lalu (kalau printer menerimanya) dicatat di  <folder acara>/catatan_cetak.json  (dasar antrean dan rekap).

Cara pakai:
    python meja_cetak.py            -> 4 sesi tertua yang belum dicetak (menunggu kalau belum ada 4)
    python meja_cetak.py sekarang   -> sesi yang menunggu, walau belum 4
    python meja_cetak.py 2 5        -> sesi tertentu (cetak ulang / tambahan)
    python meja_cetak.py rekap      -> ringkasan acara
    python meja_cetak.py printer    -> daftar printer (pilihan printer ada di laptop.json)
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
    """Susun dan simpan gambar lembar (BELUM dicatat). Return path lembar."""
    lembar = susun_a4([sesi[n] for n in nomor])
    no = len(catatan["lembar"]) + 1
    os.makedirs(os.path.join(folder, "lembar"), exist_ok=True)
    nama = f"lembar_{no:03d}_sesi_" + "-".join(f"{n:03d}" for n in nomor) + ".jpg"
    path = os.path.join(folder, "lembar", nama)
    simpan_lembar(path, lembar)
    return path


def catat_lembar(folder, catatan, path, nomor, printer):
    """Catat lembar yang SUDAH diterima printer."""
    lama = sudah_dicetak(catatan)
    catatan["lembar"].append({
        "no": len(catatan["lembar"]) + 1,
        "file": os.path.basename(path),
        "sesi": list(nomor),
        "ulang": [n for n in nomor if n in lama],
        "printer": printer,
        "waktu": datetime.now().isoformat(timespec="seconds"),
    })
    _tulis_json(os.path.join(folder, "catatan_cetak.json"), catatan)


# ===================================================================
#                    PRINTER (Windows, lewat pywin32)
# ===================================================================
# Pengaturan khusus laptop ini (beda tiap laptop, tidak ikut Git): laptop.json
PENGATURAN_LAPTOP = {
    "printer": "",  # nama printer persis seperti di Windows. Kosong = printer bawaan Windows
}


def muat_laptop(path="laptop.json"):
    data = dict(PENGATURAN_LAPTOP)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data.update(json.load(fh))
        except (OSError, ValueError) as e:
            print(f"[!] laptop.json tidak bisa dibaca ({e}). Memakai printer bawaan Windows.")
    else:
        _tulis_json(path, PENGATURAN_LAPTOP)
        print("[i] laptop.json dibuat. Isi nama printer di situ (lihat: python meja_cetak.py printer).")
    return data


def daftar_printer():
    import win32print
    jenis = win32print.PRINTER_ENUM_LOCAL | win32print.PRINTER_ENUM_CONNECTIONS
    return [p[2] for p in win32print.EnumPrinters(jenis)], win32print.GetDefaultPrinter()


def cetak(path_gambar, nama_printer, judul, simpan_pdf=None):
    """Kirim lembar ke printer dengan UKURAN ASLI (tidak diperbesar/diperkecil). Return nama printer.
    simpan_pdf: khusus printer PDF, langsung simpan ke file ini tanpa jendela 'Save As'."""
    import win32con
    import win32gui
    import win32print
    import win32ui
    from PIL import ImageWin

    nama = nama_printer or win32print.GetDefaultPrinter()
    h = win32print.OpenPrinter(nama)
    try:
        dm = win32print.GetPrinter(h, 2)["pDevMode"]
    finally:
        win32print.ClosePrinter(h)
    dm.PaperSize = win32con.DMPAPER_A4
    dm.Orientation = win32con.DMORIENT_PORTRAIT
    dm.Fields |= win32con.DM_PAPERSIZE | win32con.DM_ORIENTATION

    dc = win32ui.CreateDCFromHandle(win32gui.CreateDC("WINSPOOL", nama, dm))
    try:
        dpi_x, dpi_y = dc.GetDeviceCaps(win32con.LOGPIXELSX), dc.GetDeviceCaps(win32con.LOGPIXELSY)
        kertas_w = dc.GetDeviceCaps(win32con.PHYSICALWIDTH) / dpi_x * 25.4
        kertas_h = dc.GetDeviceCaps(win32con.PHYSICALHEIGHT) / dpi_y * 25.4
        if abs(kertas_w - 210) > 2 or abs(kertas_h - 297) > 2:
            raise ValueError(f"printer memakai kertas {kertas_w:.0f} x {kertas_h:.0f} mm, bukan A4")
        # titik (0,0) printer = pojok area cetak, BUKAN pojok kertas. Geser gambar sebesar margin printer.
        off_x = dc.GetDeviceCaps(win32con.PHYSICALOFFSETX)
        off_y = dc.GetDeviceCaps(win32con.PHYSICALOFFSETY)
        if off_x > MARGIN_KIRI * dpi_x / DPI + 2 or off_y > MARGIN_ATAS * dpi_y / DPI + 2:
            print(f"[!] Margin printer ({off_x / dpi_x * 25.4:.1f} x {off_y / dpi_y * 25.4:.1f} mm) lebih besar "
                  f"dari perkiraan. Pinggir strip bisa terpotong.")

        gambar = Image.open(path_gambar).convert("RGB")
        lebar = round(gambar.width * dpi_x / DPI)
        tinggi = round(gambar.height * dpi_y / DPI)
        dc.StartDoc(judul, simpan_pdf) if simpan_pdf else dc.StartDoc(judul)
        try:
            dc.StartPage()
            ImageWin.Dib(gambar).draw(dc.GetHandleOutput(), (-off_x, -off_y, lebar - off_x, tinggi - off_y))
            dc.EndPage()
            dc.EndDoc()
        except Exception:
            dc.AbortDoc()
            raise
    finally:
        dc.DeleteDC()
    return nama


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
    if perintah == ["printer"]:
        semua, bawaan = daftar_printer()
        print("Printer yang terpasang di laptop ini:")
        for p in semua:
            print(f"  - {p}" + ("   (bawaan Windows)" if p == bawaan else ""))
        print(f'Printer yang dipakai sekarang: {muat_laptop()["printer"] or bawaan}')
        print('Untuk mengganti, salin namanya ke laptop.json, contoh:  "printer": "Canon E410 series"')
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

    printer = muat_laptop()["printer"]
    pdf = os.path.abspath(path[:-4] + ".pdf") if "pdf" in (printer or "").lower() else None
    print(f"Mencetak {daftar_nomor(nomor)} ke printer {printer or '(bawaan Windows)'} ...")
    try:
        printer = cetak(path, printer, f"{acara['nama_acara']} - {os.path.basename(path)}", pdf)
    except Exception as e:  # error printer bisa bermacam-macam (pywin32, driver, kertas)
        print(f"[!] GAGAL MENCETAK: {e}")
        print("    Sesi ini TIDAK dicatat dan tetap di antrean. Cek printer, lalu jalankan lagi.")
        return
    catat_lembar(folder, catatan, path, nomor, printer)

    ulang = catatan["lembar"][-1]["ulang"]
    print(f"Acara  : {acara['nama_acara']}")
    print(f"Sesi   : {daftar_nomor(nomor)}" + (f"   (cetak ulang: {daftar_nomor(ulang)})" if ulang else ""))
    print(f"Lembar : {os.path.abspath(path)}")
    if pdf:
        print(f"PDF    : {pdf}")
    sisa = sorted(set(sesi) - sudah_dicetak(catatan))
    if sisa:
        print(f"Masih menunggu: {daftar_nomor(sisa)}")


if __name__ == "__main__":
    main()
