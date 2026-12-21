"""
JENDELA MEJA CETAK (tahap 3)
============================
Jendela untuk operator cetak (tamu tidak melihat ini).
Menampilkan semua sesi acara (dari acara.json) bergambar kecil:
  - yang MENUNGGU cetak di depan (paling lama menunggu = paling kiri atas)
  - yang SUDAH DICETAK di belakang
Daftar diperbarui sendiri tiap 2 detik, jadi sesi baru dari kamera langsung muncul.

Tombol:
  Cetak 4 sesi     -> 4 sesi yang paling lama menunggu (aktif kalau sudah ada 4)
  Cetak sekarang   -> sesi yang menunggu walau belum 4 (kertas tidak penuh)
  Cetak terpilih   -> sesi yang diklik (maks 4), untuk cetak ulang / tambahan
Printer diatur di laptop.json.

Cara pakai:
    python jendela_cetak.py
"""
import json
import os
import tkinter as tk
from collections import Counter
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from meja_cetak import KOLOM, GagalCetak, baca_catatan, cetak_sesi, daftar_nomor, daftar_sesi
from photobooth import folder_acara, muat_pengaturan

LEBAR_GAMBAR = 110   # lebar gambar kecil tiap strip (piksel)
PER_BARIS = 6        # jumlah sesi per baris
SEGAR_MS = 2000      # cek sesi baru tiap 2 detik
WARNA_MENUNGGU = "#D35400"
WARNA_DICETAK = "#1E8449"
WARNA_PILIH = "#1F6FEB"
HURUF = "Segoe UI"


class JendelaCetak:
    def __init__(self, root, acara):
        self.root = root
        self.acara = acara
        self.folder = folder_acara(acara)
        self._gambar = {}    # path -> (waktu ubah file, gambar kecil), supaya tidak dibaca ulang terus
        self._tanda = None   # ringkasan isi terakhir: kalau tidak berubah, layar tidak digambar ulang
        self.data = ({}, {"lembar": []}, None)  # (sesi, catatan, galat) terakhir
        self.pilihan = []    # nomor sesi yang diklik, urut sesuai klik
        self.sibuk = False   # sedang mencetak

        root.title(f"Meja Cetak - {acara['nama_acara']}")
        root.geometry("960x760")
        tk.Label(root, text=acara["nama_acara"], font=(HURUF, 18, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(12, 0))
        self.rekap = tk.Label(root, font=(HURUF, 11), anchor="w", justify="left")
        self.rekap.pack(fill="x", padx=16)
        self.saran = tk.Label(root, font=(HURUF, 11, "bold"), anchor="w")
        self.saran.pack(fill="x", padx=16)

        # tombol
        baris = tk.Frame(root)
        baris.pack(fill="x", padx=16, pady=8)
        gaya = dict(font=(HURUF, 11, "bold"), padx=14, pady=6)
        self.tombol_cetak = tk.Button(baris, text="Cetak 4 sesi", command=self.cetak_antrean, **gaya)
        self.tombol_sekarang = tk.Button(baris, text="Cetak sekarang", command=self.cetak_sekarang, **gaya)
        self.tombol_pilih = tk.Button(baris, text="Cetak terpilih", command=self.cetak_terpilih, **gaya)
        for t in (self.tombol_cetak, self.tombol_sekarang, self.tombol_pilih):
            t.pack(side="left", padx=(0, 8))
        self.status = tk.Label(root, font=(HURUF, 10), anchor="w", fg="gray",
                               text="Klik gambar sesi untuk memilih (cetak ulang / tambahan).")
        self.status.pack(fill="x", padx=16, pady=(0, 6))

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

    def baca(self):
        try:
            return daftar_sesi(self.folder), baca_catatan(self.folder), None
        except (OSError, ValueError) as e:
            return {}, {"lembar": []}, e

    def segarkan(self, paksa=False):
        """Baca ulang folder. Dipanggil sendiri tiap 2 detik (paksa=False) atau setelah mencetak."""
        self.data = self.baca()
        sesi, catatan, galat = self.data
        tanda = (sorted(sesi.items()), json.dumps(catatan, sort_keys=True), str(galat))
        if paksa or tanda != self._tanda:
            self._tanda = tanda
            self.pilihan = [n for n in self.pilihan if n in sesi]
            self.tampilkan()
        if not paksa:
            self.root.after(SEGAR_MS, self.segarkan)

    def antrean(self):
        sesi, catatan, _ = self.data
        jumlah_cetak = Counter(n for lb in catatan["lembar"] for n in lb["sesi"])
        menunggu = sorted(n for n in sesi if n not in jumlah_cetak)
        dicetak = sorted((n for n in sesi if n in jumlah_cetak), reverse=True)
        return menunggu, dicetak, jumlah_cetak

    # ---------------------------------------------------------------
    def tampilkan(self):
        sesi, catatan, galat = self.data
        menunggu, dicetak, jumlah_cetak = self.antrean()
        for anak in self.isi.winfo_children():
            anak.destroy()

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

        # tombol aktif / mati
        boleh = not galat and not self.sibuk
        self.tombol_cetak.config(state="normal" if boleh and len(menunggu) >= KOLOM else "disabled")
        self.tombol_sekarang.config(
            text=f"Cetak sekarang ({len(menunggu)} sesi)" if 0 < len(menunggu) < KOLOM else "Cetak sekarang",
            state="normal" if boleh and 0 < len(menunggu) < KOLOM else "disabled")
        self.tombol_pilih.config(
            text=f"Cetak terpilih ({len(self.pilihan)})" if self.pilihan else "Cetak terpilih",
            state="normal" if boleh and self.pilihan else "disabled")

        if not sesi:
            tk.Label(self.isi, text="Belum ada sesi foto.", font=(HURUF, 12), fg="gray").grid(padx=8, pady=8)
            return
        for i, n in enumerate(menunggu + dicetak):
            dipilih = n in self.pilihan
            kartu = tk.Frame(self.isi, padx=4, pady=4, cursor="hand2",
                             highlightthickness=3,
                             highlightbackground=WARNA_PILIH if dipilih else self.isi.cget("bg"))
            kartu.grid(row=i // PER_BARIS, column=i % PER_BARIS, padx=4, pady=4, sticky="n")
            gambar = self.gambar_kecil(sesi[n])
            if gambar is not None:
                tk.Label(kartu, image=gambar, bd=1, relief="solid").pack()
            else:
                tk.Label(kartu, text="(gambar\ntidak terbaca)", width=14, height=10, fg="red").pack()
            tk.Label(kartu, text=f"#{n:03d}", font=(HURUF, 12, "bold"),
                     fg=WARNA_PILIH if dipilih else "black").pack()
            if n in jumlah_cetak:
                kali = jumlah_cetak[n]
                teks = "Dicetak" + (f" {kali}x" if kali > 1 else "")
                tk.Label(kartu, text=teks, fg=WARNA_DICETAK, font=(HURUF, 10, "bold")).pack()
            else:
                tk.Label(kartu, text="Menunggu", fg=WARNA_MENUNGGU, font=(HURUF, 10, "bold")).pack()
            for w in (kartu, *kartu.winfo_children()):
                w.bind("<Button-1>", lambda e, n=n: self.klik(n))

    def klik(self, n):
        if n in self.pilihan:
            self.pilihan.remove(n)
        elif len(self.pilihan) >= KOLOM:
            self.tulis_status(f"Maksimal {KOLOM} sesi per lembar.", "red")
            return
        else:
            self.pilihan.append(n)
        self.tampilkan()

    def tulis_status(self, teks, warna="gray"):
        self.status.config(text=teks, fg=warna)

    # ---------------------------------------------------------------
    def cetak_antrean(self):
        menunggu = self.antrean()[0]
        if len(menunggu) >= KOLOM:
            self.cetak(menunggu[:KOLOM])

    def cetak_sekarang(self):
        menunggu = self.antrean()[0][:KOLOM]
        if menunggu and messagebox.askyesno(
                "Cetak sekarang?",
                f"Cetak {daftar_nomor(menunggu)} sekarang?\n\n"
                f"Lembar A4 hanya terisi {len(menunggu)} dari {KOLOM} kolom.", parent=self.root):
            self.cetak(menunggu)

    def cetak_terpilih(self):
        nomor = sorted(self.pilihan)  # urut nomor: lebih mudah dicari saat memotong
        _, _, jumlah_cetak = self.antrean()
        ulang = [n for n in nomor if n in jumlah_cetak]
        pesan = f"Cetak {daftar_nomor(nomor)}?"
        if ulang:
            pesan += f"\n\nCetak ulang (sudah pernah dicetak): {daftar_nomor(ulang)}"
        if nomor and messagebox.askyesno("Cetak terpilih?", pesan, parent=self.root):
            self.cetak(nomor, kosongkan_pilihan=True)

    def cetak(self, nomor, kosongkan_pilihan=False):
        self.sibuk = True
        self.tampilkan()  # matikan tombol supaya tidak terklik dua kali
        self.tulis_status(f"Mencetak {daftar_nomor(nomor)} ...", "black")
        self.root.update_idletasks()
        # baca ulang tepat sebelum mencetak: jangan pakai data yang mungkin sudah basi
        sesi, catatan, galat = self.baca()
        try:
            if galat:
                raise GagalCetak(f"catatan_cetak.json rusak: {galat}")
            hilang = [n for n in nomor if n not in sesi]
            if hilang:
                raise GagalCetak(f"sesi tidak ditemukan: {daftar_nomor(hilang)}")
            path, pdf = cetak_sesi(self.acara, self.folder, sesi, nomor, catatan)
        except GagalCetak as e:
            self.tulis_status(f"GAGAL: {e}", "red")
            messagebox.showerror("Gagal mencetak",
                                 f"{e}\n\nSesi TIDAK dicatat dan tetap di antrean.\nCek printer, lalu coba lagi.",
                                 parent=self.root)
        else:
            if kosongkan_pilihan:
                self.pilihan = []
            self.tulis_status(f"Terkirim: {daftar_nomor(nomor)}  ->  {os.path.basename(pdf or path)}",
                              WARNA_DICETAK)
        finally:
            self.sibuk = False
            self.segarkan(paksa=True)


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
