# Panduan foto HP berlabel (data uji lapangan)

Folder ini (`foto_hp_lapangan/`) adalah **data uji lapangan**: foto HP asli yang
diberi label, dipakai HANYA untuk mengukur akurasi lewat `diagnose_model.py`.
Jangan pernah dimasukkan ke `train/` atau `valid/`, supaya angka akurasinya jujur.

## Target
20–30 foto per kelas, total sekitar 120–180 foto. Nama subfolder harus persis
sama dengan `backend/models/class_names.json`:

| Subfolder | Isi |
|---|---|
| `bercak ungu` | daun bawang dengan bercak ungu (Alternaria porri) |
| `embun bulu` | daun bawang dengan embun bulu (Peronospora destructor) |
| `hawar daun` | daun bawang dengan hawar daun (ujung daun mengering/hangus) |
| `moler` | tanaman bawang moler (layu Fusarium, daun melengkung/menguning) |
| `sehat` | daun bawang sehat |
| `bukan_daun_bawang` | apa saja yang bukan daun bawang: rumput, daun lain, tanah, tangan, benda |

## Cara memotret
- Pakai HP biasa, jangan diedit, jangan di-crop, jangan pakai filter. Biarkan HP menyimpan rotasi seperti biasa (diagnose_model.py dan aplikasi sudah membaca tag rotasi EXIF).
- Satu foto berisi satu gejala yang jelas. Kalau satu tanaman punya dua penyakit, jangan dipakai (labelnya ambigu).
- Variasikan: pagi/siang/sore, teduh/terik, jarak dekat/sedang, latar tanah/latar tangan, beberapa HP berbeda bila bisa.
- Ambil dari banyak tanaman dan banyak lahan. 30 foto dari 30 tanaman jauh lebih berguna daripada 30 foto dari 1 tanaman.
- Prioritaskan bercak ungu, embun bulu dan hawar daun: tiga kelas ini paling sering tertukar oleh model.

## Pelabelan
- Label sebaiknya dicek oleh orang yang paham (penyuluh pertanian, petani berpengalaman, dosen). Tulis siapa pelabelnya di `sumber_foto.csv`.
- Ragu-ragu? Jangan dimasukkan. Satu foto berlabel salah merusak angka akurasi.

## Catat sumber setiap foto di `sumber_foto.csv`
Satu baris per foto:

| kolom | contoh |
|---|---|
| file | `bercak ungu/IMG_0001.jpg` |
| kelas | `bercak ungu` |
| sumber | `foto sendiri` / `teman: Budi` / `penyuluh BPP Brebes` / URL bila dari internet |
| lokasi | `Desa X, Brebes` |
| tanggal | `2026-12-12` |
| hp | `Redmi Note 12` |
| pelabel | siapa yang menentukan labelnya |
| catatan | bebas |

Baris contoh di file itu boleh dihapus setelah ada foto asli.

## Istilah dataset (untuk laporan/skripsi)
- **Data primer**: data yang kamu kumpulkan sendiri, misalnya foto HP dari lahan. Folder ini adalah data primer.
- **Data sekunder**: data yang diambil dari pihak lain, misalnya dataset dari Kaggle, Roboflow Universe atau internet.
- **Dataset gabungan** (*compiled / aggregated dataset*, kadang disebut *multi-source dataset*): bila gambar dikumpulkan dari berbagai tempat (beberapa dataset publik, internet, foto sendiri) lalu disatukan dalam satu folder/file. Contoh kalimat laporan: *"Dataset yang digunakan merupakan dataset gabungan (multi-source) yang dihimpun dari beberapa sumber, yaitu ... , kemudian diseragamkan labelnya ke enam kelas."*
- **Data uji lapangan / data uji independen** (*field test set / independent hold-out set*): data yang tidak pernah dipakai training dan diambil dari kondisi nyata. Inilah peran folder ini.

Dataset training yang sekarang (`dataset_berkelompok/`, asalnya `D:\Dataset_Daun_Bawang_Final`)
nama filenya berpola `nama_jpg.rf.<kode>.jpg`. Pola `.rf.` adalah tanda file hasil
ekspor **Roboflow**, jadi kemungkinan besar dataset itu (setidaknya sebagian) data
sekunder dari Roboflow Universe yang sudah diaugmentasi. Cari halaman proyek
Roboflow aslinya dan catat nama, pembuat, URL dan lisensinya di laporan.

## Menjalankan uji
```
.venv\Scripts\python.exe diagnose_model.py foto_hp_lapangan
```
Kelas yang foldernya masih kosong dilewati, tapi akurasi baru bermakna bila tiap
kelas punya minimal 20 foto.
