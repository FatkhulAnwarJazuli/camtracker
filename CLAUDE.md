# AR Photobooth (camtracker)

Jasa photobooth AR untuk acara: tamu memunculkan efek dan objek 3D dengan gerakan tangan, berfoto tanpa
menyentuh apa pun, lalu membawa pulang strip cetak + soft file. Dijalankan berdua dengan dua laptop,
tanpa bilik (open-air). Nama brand BELUM ditentukan: selalu pakai teks pengganti "NAMA BRAND" dan ambil
dari pengaturan, jangan ditulis mati di kode.

## Cara bekerja dengan pemilik project
- Selalu pakai **Bahasa Indonesia** yang sederhana. Pemilik masih belajar Python: jelaskan pelan-pelan,
  satu langkah per waktu, sertakan perintah yang bisa langsung disalin.
- Jangan merombak banyak hal sekaligus. Ubah sedikit, jalankan, cek, lalu lanjut.
- Kamera/webcam dan gestur tangan TIDAK bisa kamu lihat. Untuk bagian itu, minta pemilik mencoba lalu
  menceritakan hasilnya. Logika non-kamera (template, simpan file, antrean) boleh dites dengan data simulasi.
- Pengaturan yang sering berubah taruh di file JSON (acara.json, tema.json), bukan di kode.
- Jangan menghapus file eksperimen lama tanpa izin.

## Lingkungan
- Windows 11, PowerShell di terminal VS Code. Folder project: `D:\OmniPlus\camtracker`.
- Python 3.12 di venv: `venv\Scripts\activate` (kalau error "running scripts is disabled":
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`).
- Library: opencv-python, mediapipe (1.5.x, **Tasks API**: `mediapipe.tasks.python.vision.HandLandmarker`,
  tidak ada `mp.solutions`), pillow. Python 3.15 juga terpasang di laptop tapi TIDAK dipakai (MediaPipe
  belum mendukung).
- Model: `hand_landmarker.task` (ada di folder, di-download otomatis kalau hilang).

## Peralatan
- Laptop gaming (milik teman): stasiun kamera, layar menghadap tamu.
- Laptop Axioo (milik pemilik): stasiun meja cetak, tersambung ke printer.
- **Peran laptop fleksibel** (keputusan 21-12-2026): KEDUA laptop harus bisa menjadi stasiun kamera MAUPUN
  meja cetak (cadangan kalau satu bermasalah). Jangan menulis mati nama laptop, printer, atau path; pengaturan
  khusus laptop dipisah dari acara.json.
- Webcam EMEET SmartCam C60E 4K, dipakai di 1920x1080. Sudut pandang ~73 derajat: rombongan berdiri 1,5-2 m.
- Printer Canon PIXMA E410 (cartridge PG-47 + CL-57/CL-57S), TIDAK bisa borderless.
  Margin cetak: atas 3 mm, bawah 16,7 mm, kiri/kanan 3,4 mm. Kertas foto glossy **A4**. Paper cutter.
- Dua laptop tersambung lewat hotspot HP (folder bersama Windows), tanpa butuh internet.
- Ring light wajib: deteksi tangan sangat bergantung pada cahaya.

## File
- `photobooth.py` : program kamera utama (TAHAP 1, versi terbaru). Pakai ini.
- `acara.json` : pengaturan per acara (dibuat otomatis): nama_acara, nama_brand, tema, link_drive,
  folder_hasil, hitung_mundur, jumlah_foto, lama_review, suara, simpan_cermin, kubus_3d, titik_tangan.
- `laptop.json` : pengaturan khusus tiap laptop, TIDAK ikut Git (dibuat otomatis): kamera_index,
  resolusi, printer. Dibaca photobooth.py dan meja_cetak.py.
- `meja_cetak.py` : meja cetak (tahap 3): susun A4, antrean, cetak ke printer, rekap (`catatan_cetak.json`).
- `tema/<nama>/tema.json` (+ opsional `bingkai_strip.png` 600x1636 transparan, `sambutan.png`).
- `suara/*.wav` : bip, bip_akhir, jepret, sukses (dibuat otomatis, bisa diganti).
- Eksperimen lama (referensi saja): `test_webcam.py`, `deteksi_tangan.py`, `efek_kotak.py`,
  `cam_tracker_v2/v3/v4.py`, `cam_3d.py`.

## Rancangan yang sudah disepakati
**Alur tamu:** bayar ke pemandu -> layar sambutan ("Angkat tangan untuk mulai!") -> main efek ->
acungkan JEMPOL ~0,8 dtk (atau operator tekan SPASI) -> hitung mundur 8 dtk (bunyi bip; efek bisa diganti sampai 2 dtk terakhir) x 3 foto ->
review strip (operator: R = foto ulang, ENTER = simpan, otomatis simpan setelah 6 dtk) -> "Terima kasih,
ambil di meja cetak" -> kembali.
**Rencana berikutnya:** setelah 3 foto, tamu memilih bingkai dengan mengayunkan tangan kiri/kanan,
jempol untuk memilih, timeout -> bingkai bawaan.

**Efek & tema:** semua visual dalam folder tema (default, natal, ...). Mode PORTAL (bingkai di antara
jempol & telunjuk dua tangan, isi filter: Thermal, Hitam-Putih, Glitch, Ungu, Negatif, Pixel) dan mode 3D
(objek melayang di atas telapak / di antara dua tangan: Kristal, Planet, Pulau, Kopi; mesin 3D buatan
sendiri dengan numpy + OpenCV). Tamu ganti efek dengan tutup-buka portal / genggam-buka tangan;
operator lewat tombol angka. Versi tema berikutnya: objek 2D PNG di tangan, gambar latar di dalam portal,
objek 3D dari file .obj, efek salju.

**Layar tamu:** Bahasa Indonesia, pakai suara, TIDAK ada slideshow foto tamu lain. Petunjuk di layar tidak
ikut tercetak.

**Cetak:** strip 50,8 x 138,6 mm = **600 x 1636 px (300 dpi)**. Satu A4 = 4 kolom x 2 baris = 8 strip =
4 sesi (tiap sesi 2 strip identik). Satu lembar hanya masuk printer sekali. Isi strip: 3 foto, nama acara
(maks 2 baris), tanggal + nomor sesi (#023), nama brand, QR soft file.

**Output program kamera:** `<folder_hasil>/<slug nama acara>/sesi_NNN.jpg` (strip), `mentah/sesi_NNN_k.jpg`,
dan `sesi_NNN.json` yang ditulis PALING AKHIR (tanda sesi lengkap). Semua ditulis atomik (file .tmp lalu
os.replace). Gagal tulis -> folder `hasil_foto_cadangan`.

**Meja cetak (laptop Axioo):** antrean sesi bergambar kecil; Cetak / Gabung dengan sesi berikutnya /
Cetak ulang / Cetak sekarang walau A4 belum penuh. Laporan otomatis per acara (jumlah sesi, lembar,
cetak ulang/tambahan).

**Soft file:** Google Drive for Desktop di Axioo menyinkronkan folder hasil; satu folder per acara,
"siapa pun yang punya link bisa melihat"; QR link folder di strip + papan meja; tamu cari nomor sesinya.

**Peran:** pemandu (teman, depan, laptop gaming): bayaran, jelaskan cara main, antrean, keputusan foto
ulang. Operator cetak (pemilik, belakang, Axioo): cetak, potong, soft file, laporan.

## Tahap pengerjaan
1. Program kamera versi baru (acara.json, tema, sambutan, hitung mundur 8 dtk, suara, strip A4, nomor
   sesi, QR, foto ulang). **Status (21-12-2026): jalan di kamera laptop.** Sisa: tes EMEET + ring light +
   laptop gaming. Belum diputuskan: petunjuk "pegang objek di depan dada" (objek 3D menutupi wajah).
2. Pilih bingkai dengan ayunan tangan + tema Natal (bingkai, sambutan, objek, latar portal).
3. Program meja cetak di Axioo (antrean, susun A4 sesuai margin E410, cetak, laporan).
   **Status (21-12-2026):** `jendela_cetak.py` (antrean bergambar, tombol cetak/sekarang/terpilih) dan
   `meja_cetak.py` (CLI + rekap) jalan, dites ke "Microsoft Print to PDF". Sisa: tes Canon E410 sungguhan
   (HVS dulu: cek posisi/margin, lalu kertas foto: warna & kualitas driver), tombol laporan akhir acara.
4. Sambungan dua laptop (folder bersama via hotspot), Google Drive for Desktop, QR.
5. Kemas program kamera jadi .exe (PyInstaller) + gladi bersih satu acara penuh.
