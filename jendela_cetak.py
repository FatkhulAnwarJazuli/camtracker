"""
JENDELA MEJA CETAK (tahap 3) - langkah 1: lihat antrean sesi
=============================================================
Jendela untuk operator cetak (tamu tidak melihat ini).
Menampilkan semua sesi acara (dari acara.json) bergambar kecil:
  - yang MENUNGGU cetak di depan (paling lama menunggu = paling kiri atas)
  - yang SUDAH DICETAK di belakang
Daftar diperbarui sendiri tiap 2 detik, jadi sesi baru dari kamera langsung muncul.
Tombol cetak menyusul di langkah berikutnya (sementara pakai: python meja_cetak.py).

Cara pakai:
    python jendela_cetak.py
"""
import json
import os
import tkinter as tk
from collections import Counter
from tkinter import ttk

from PIL import Image, ImageTk

from meja_cetak import KOLOM, baca_catatan, daftar_sesi
from photobooth import folder_acara, muat_pengaturan

LEBAR_GAMBAR = 110   # lebar gambar kecil tiap strip (piksel)
PER_BARIS = 6        # jumlah sesi per baris
SEGAR_MS = 2000      # cek sesi baru tiap 2 detik
WARNA_MENUNGGU = "#D35400"
WARNA_DICETAK = "#1E8449"
HURUF = "Segoe UI"


class JendelaCetak:
    def __init__(self, root, acara):
        self.root = root
        self.acara = acara
        self.folder = folder_acara(acara)
        self._gambar = {}    # path -> (waktu ubah file, gambar kecil), supaya tidak dibaca ulang terus
        self._tanda = None   # ringkasan isi terakhir: kalau tidak berubah, layar tidak digambar ulang

        root.title(f"Meja Cetak - {acara['nama_acara']}")
        root.geometry("960x720")
        tk.Label(root, text=acara["nama_acara"], font=(HURUF, 18, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(12, 0))
        self.rekap = tk.Label(root, font=(HURUF, 11), anchor="w", justify="left")
        self.rekap.pack(fill="x", padx=16)
        self.saran = tk.Label(root, font=(HURUF, 11, "bold"), anchor="w")
        self.saran.pack(fill="x", padx=16, pady=(0, 8))

        # area daftar sesi yang bisa digulir
        wadah = tk.Frame(root)
        wadah.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self.kanvas = tk.Canvas(wadah, highlightthickness=0)
        gulir = ttk.Scrollbar(wadah, orient="vertical", command=self.kanvas.yview)
        self.isi = tk.Frame(self.kanvas)
        self.isi.bind("<Configure>", lambda e: self.kanvas.configure(scrollregion=self.kanvas.bbox("all")))
        self.kanvas.create_window((0, 0), window=self.isi, anchor="nw")
        self.kanvas.configure(yscrollcommand=gulir.set)
        self.kanvas.pack(side="left", fill="both", expand=True)
        gulir.pack(side="right", fill="y")
        root.bind_all("<MouseWheel>", lambda e: self.kanvas.yview_scroll(int(-e.delta / 120), "units"))

        self.segarkan()

    # ---------------------------------------------------------------
    def gambar_kecil(self, path):
        try:
            waktu = os.path.getmtime(path)
        except OSError:
            return None
        simpanan = self._gambar.get(path)
        if simpanan and simpanan[0] == waktu:
            return simpanan[1]
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                tinggi = round(im.height * LEBAR_GAMBAR / im.width)
                gambar = ImageTk.PhotoImage(im.resize((LEBAR_GAMBAR, tinggi), Image.LANCZOS))
        except OSError:
            return None
        self._gambar[path] = (waktu, gambar)
        return gambar

    def segarkan(self):
        galat = None
        try:
            sesi = daftar_sesi(self.folder)
            catatan = baca_catatan(self.folder)
        except (OSError, ValueError) as e:
            sesi, catatan, galat = {}, {"lembar": []}, e
        tanda = (sorted(sesi.items()), json.dumps(catatan, sort_keys=True), str(galat))
        if tanda != self._tanda:
            self._tanda = tanda
            self.tampilkan(sesi, catatan, galat)
        self.root.after(SEGAR_MS, self.segarkan)

    def tampilkan(self, sesi, catatan, galat):
        for anak in self.isi.winfo_children():
            anak.destroy()

        jumlah_cetak = Counter(n for lb in catatan["lembar"] for n in lb["sesi"])
        menunggu = sorted(n for n in sesi if n not in jumlah_cetak)
        dicetak = sorted((n for n in sesi if n in jumlah_cetak), reverse=True)

        self.rekap.config(text=(f"Sesi: {len(sesi)}    Menunggu: {len(menunggu)}    "
                                f"Sudah dicetak: {len(dicetak)}    Lembar A4: {len(catatan['lembar'])}"))
        if galat:
            self.saran.config(text=f"catatan_cetak.json RUSAK ({galat}). Perbaiki dulu sebelum mencetak!",
                              fg="red")
        elif len(menunggu) >= KOLOM:
            self.saran.config(text=f"Siap cetak: {len(menunggu) // KOLOM} lembar penuh", fg=WARNA_DICETAK)
        elif menunggu:
            self.saran.config(text=f"Tunggu {KOLOM - len(menunggu)} sesi lagi untuk 1 lembar penuh",
                              fg=WARNA_MENUNGGU)
        else:
            self.saran.config(text="Tidak ada yang menunggu", fg="gray")

        if not sesi:
            tk.Label(self.isi, text="Belum ada sesi foto.", font=(HURUF, 12), fg="gray").grid(padx=8, pady=8)
            return
        for i, n in enumerate(menunggu + dicetak):
            kartu = tk.Frame(self.isi, padx=6, pady=6)
            kartu.grid(row=i // PER_BARIS, column=i % PER_BARIS, padx=4, pady=4, sticky="n")
            gambar = self.gambar_kecil(sesi[n])
            if gambar is not None:
                tk.Label(kartu, image=gambar, bd=1, relief="solid").pack()
            else:
                tk.Label(kartu, text="(gambar\ntidak terbaca)", width=14, height=10, fg="red").pack()
            tk.Label(kartu, text=f"#{n:03d}", font=(HURUF, 12, "bold")).pack()
            if n in jumlah_cetak:
                kali = jumlah_cetak[n]
                teks = "Dicetak" + (f" {kali}x" if kali > 1 else "")
                tk.Label(kartu, text=teks, fg=WARNA_DICETAK, font=(HURUF, 10, "bold")).pack()
            else:
                tk.Label(kartu, text="Menunggu", fg=WARNA_MENUNGGU, font=(HURUF, 10, "bold")).pack()


def main():
    try:  # huruf tajam di layar dengan skala Windows 125%/150%
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    acara = muat_pengaturan()
    root = tk.Tk()
    JendelaCetak(root, acara)
    root.mainloop()


if __name__ == "__main__":
    main()
