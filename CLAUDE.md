# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Proyek webcam hand tracking: tangan dideteksi dengan MediaPipe, lalu efek visual (thermal, glitch, galaxy, dll.) ditempel ke area tangan secara real-time dengan OpenCV. Nama jendela: "Tegoer Sapa - Cam Tracker".

## Menjalankan

```
venv\Scripts\python cam_tracker_v4.py      # program utama
venv\Scripts\python test_webcam.py         # cek webcam & versi library
```

- Python 3.12, dependensi di `requirements.txt` (`mediapipe`, `numpy`, `opencv-contrib-python`).
- Model (`hand_landmarker.task`, `selfie_segmenter_landscape.tflite`) di-download otomatis saat program pertama jalan, dan tidak masuk git (`.gitignore`).
- Windows: webcam dibuka dengan `cv2.CAP_DSHOW`.

## File

| File | Isi |
|---|---|
| `cam_tracker_v4.py` | **Versi aktif.** Mode portal 2 tangan (P) & ujung jari (J), 7 efek, efek per portal |
| `cam_3d.py` | Program terpisah: objek 3D mini (kristal, planet, dll.) yang dikendalikan tangan |
| `cam_tracker_v2.py`, `cam_tracker_v3.py`, `efek_kotak.py`, `deteksi_tangan.py` | Versi lama / latihan. Jangan diubah kecuali diminta |

Setiap skrip berdiri sendiri (tidak saling import), jadi kode download model & tracking memang terduplikasi.

## Struktur `cam_tracker_v4.py`

Dibagi per bagian dengan komentar `# ===== ... =====`:
PENGATURAN (konstanta yang bisa diubah) → EFEK → TRACKING → PORTAL → MENGGAMBAR → PROGRAM UTAMA.

- **Tracking tangan**: `update_tracks()` menyimpan tiap tangan sebagai dict dengan `id` tetap; tangan dianggap masih ada selama `HOLD` detik.
- **Portal**: `pasangkan_tangan()` memasangkan tangan; `update_portals()` mencocokkan portal antar frame (lewat id tangan, cadangan lewat titik tengah) dan mengatur ganti efek per portal (`JEDA_GANTI`, `PORTAL_HOLD`).
- **Efek**: fungsi `efek_xxx(roi, area=None)` yang menerima potongan gambar BGR dan mengembalikan gambar berukuran sama.

Alur satu frame di loop utama:
`cap.read` → `flip` → `landmarker.detect_for_video` → `update_tracks` → `update_portals` (mode P) → segmentasi badan (hanya kalau Galaxy sedang dipakai) → `gambar_portal` / `gambar_ujung_jari` → teks info → baca tombol.

State bersama disimpan di variabel global modul: `tracks`, `portals`, `GALAXY` (diisi loop utama, dibaca `efek_galaxy`), dan `BALIK_MASK`. Karena itu `efek_galaxy` hanya bekerja kalau loop utama sudah mengisi `GALAXY` di frame yang sama.

Mengimpor `cam_tracker_v4` dari skrip lain aman (loop utama ada di `if __name__ == "__main__"`), tapi kode download model di bagian atas tetap ikut jalan.

## Aturan penting

- **Menambah efek** harus mengubah 4 tempat sekaligus: fungsi `efek_xxx`, daftar `EFEK`, tombol angka di loop utama (`if k in "1234567"`), dan teks bantuan `print("Efek : ...")`.
- Warna OpenCV dalam format **BGR**, bukan RGB.
- Frame di-flip (`cv2.flip(frame, 1)`) supaya seperti cermin, jadi "kiri layar" = kiri dari sudut pandang pengguna.
- MediaPipe mode VIDEO butuh timestamp yang selalu naik (`ts = max(..., last_ts + 1)`), jangan dihapus.
- Ini program real-time: hindari pekerjaan berat per frame (loop Python per piksel, alokasi besar berulang). Perhatikan FPS.
- Konstanta baru taruh di bagian PENGATURAN dengan komentar penjelasan.

## Gaya

- Nama variabel, komentar, teks di layar, dan pesan commit memakai **bahasa Indonesia** (contoh: `tangan`, `terbuka`, `efek_awal_baru`).
- Pengguna masih belajar: jelaskan perubahan dengan bahasa sederhana.
- Pesan commit: huruf kecil, singkat, bahasa Indonesia (contoh: `perbaiki 3 bug: ...`).

## Pengujian

Tidak ada test suite, dan Claude tidak bisa memakai webcam pengguna.
- Selalu cek sintaks: `venv\Scripts\python -m py_compile cam_tracker_v4.py`.
- Logika tracking/portal diuji dengan tangan simulasi: `import cam_tracker_v4 as m`, buat dict tangan (`id`, `pts` 21×2 float32, `sisi`, `seen`), lalu panggil `m.update_portals(tracks, 640, waktu, 0)` berulang dengan waktu yang dinaikkan. Jalankan dengan `venv\Scripts\python -I skrip.py` setelah menambahkan `C:\camtracker` ke `sys.path`. Simpan skrip uji di scratchpad, bukan di repo.
- Uji visual (efek, FPS) hanya bisa dilakukan pengguna dengan webcam — minta pengguna mencoba.
