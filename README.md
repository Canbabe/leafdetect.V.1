# LeafDetect

Deteksi penyakit daun bawang berbasis citra menggunakan **Django** dan model
**MobileNetV2** (TensorFlow/Keras). Pengguna dapat mengunggah gambar, mengambil
foto, atau memakai kamera secara langsung; hasil prediksi ditampilkan beserta
tingkat kepercayaan dan riwayat deteksi di sisi klien.

> **Peringatan:** konfigurasi pada repository ini adalah konfigurasi
> **development**, bukan untuk produksi. Lihat bagian
> [Konfigurasi development vs produksi](#konfigurasi-development-vs-produksi).

## Arsitektur

- **Backend utama:** Django (`leafdetect_project` + aplikasi `detector`).
- **Model:** `backend/models/daunai_mobilenetv2.keras` (MobileNetV2, 6 kelas).
- **Label kelas:** `backend/models/class_names.json` — urutan indeks harus
  selalu berpasangan dengan model di atas.
- **Frontend aktif:** `templates/index.html` + `static/script.js` +
  `static/style.css`, disajikan langsung oleh Django pada origin yang sama.
- **Endpoint:** `/` (UI), `/health` (status model), `/detect` (prediksi).
- `backend/main.py` adalah server FastAPI lama dan **bukan** bagian arsitektur
  utama. Berkas tersebut tidak wajib dipakai dan tidak termasuk dependensi.
- Folder `frontend/` adalah salinan frontend standalone (Live Server) dan juga
  bukan UI yang dipakai Django.

### Struktur folder

```
leafdetect_project/   Konfigurasi Django (settings, urls, wsgi, asgi)
detector/             View, URL, dan pemuatan model MobileNetV2
templates/            Template HTML yang disajikan Django
static/               CSS dan JavaScript yang disajikan Django
backend/models/       Model .keras dan daftar label kelas
train_model.py        Skrip training model
requirements.txt      Dependensi development
https/, certs/        Sertifikat lokal (tidak di-commit)
```

## Kelas

| Indeks | Kelas |
| --- | --- |
| 0 | `bercak ungu` |
| 1 | `bukan_daun_bawang` |
| 2 | `embun bulu` |
| 3 | `hawar daun` |
| 4 | `moler` |
| 5 | `sehat` |

Model memprediksi 6 kelas, sehingga `class_names.json` **wajib** berisi 6 entri
dengan urutan yang sama. Aplikasi akan menolak memuat model bila jumlah output
model tidak sama dengan jumlah label.

## Instalasi

Prasyarat: Python 3.10–3.12 (TensorFlow 2.16 belum mendukung versi di atasnya).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` mencakup Django, `django-cors-headers`, `django-extensions`
beserta **Werkzeug** dan **pyOpenSSL** untuk `runserver_plus` dengan HTTPS,
TensorFlow, NumPy, Pillow, serta scikit-learn dan Matplotlib untuk training.
FastAPI dan Ultralytics sengaja tidak disertakan.

## Menjalankan aplikasi

```powershell
python manage.py migrate
python manage.py runserver
```

Buka <http://127.0.0.1:8000/>. Model dimuat sekali saat server mulai; halaman
`/health` menampilkan status model dan daftar kelas.

## Akses dari HP melalui HTTPS (development)

Akses kamera browser memerlukan HTTPS saat dibuka dari perangkat lain. Konfigurasi
HTTPS tidak disimpan di repository; sertifikat dibuat lokal dengan
[mkcert](https://github.com/FiloSottile/mkcert) dan **tidak** boleh di-commit.

1. Buat folder tujuan dan sertifikat yang memuat IP komputer Anda:

   ```powershell
   # Jalankan dari root repository
   New-Item -ItemType Directory -Force -Path https | Out-Null
   mkcert -install
   mkcert -cert-file https\leafdetect-cert.crt -key-file https\leafdetect-key.key localhost 127.0.0.1 192.168.1.28
   ```

   mkcert tidak membuat folder tujuan secara otomatis, sehingga folder `https\`
   harus dibuat lebih dahulu dan perintah di atas dijalankan dari root
   repository.

2. Isi `ALLOWED_HOSTS` lewat environment (tanpa wildcard `*`):

   ```powershell
   $env:DJANGO_ALLOWED_HOSTS = "127.0.0.1,localhost,192.168.1.28"
   ```

3. Jalankan server HTTPS dan dengarkan semua interface:

   ```powershell
   python manage.py runserver_plus 0.0.0.0:8000 `
     --cert-file https\leafdetect-cert.crt `
     --key-file https\leafdetect-key.key
   ```

4. Buka `https://192.168.1.28:8000/` dari HP. Perangkat juga perlu mempercayai
   root CA mkcert (`mkcert -CAROOT`) agar sertifikat dianggap valid.

Karena `static/script.js` memakai `API_URL` relatif, tidak ada IP yang
di-hardcode di source code.

### Environment variable

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `DJANGO_SECRET_KEY` | `django-insecure-local-development-only` | Wajib diganti di produksi |
| `DJANGO_DEBUG` | `1` | Set `0` untuk menonaktifkan debug |
| `DJANGO_ALLOWED_HOSTS` | `127.0.0.1,localhost` | Dipisah koma |
| `DJANGO_CORS_ORIGINS` | `http://127.0.0.1:5500,http://localhost:5500` | Hanya untuk frontend standalone `frontend/` melalui Live Server (port 5500). UI Django disajikan pada origin yang sama sehingga tidak memerlukan CORS. |
| `LEAFDETECT_DATASET_DIR` | `D:\Dataset_Daun_Bawang_Final` | Lokasi dataset training |

## Training

Dataset harus memiliki struktur `train/`, `valid/`, dan `test/`, masing-masing
berisi subfolder per kelas.

```powershell
# Memakai lokasi default pengembang
python train_model.py

# Memakai environment variable
$env:LEAFDETECT_DATASET_DIR = "D:\Dataset_Daun_Bawang_Final"
python train_model.py

# Memakai argumen (prioritas tertinggi)
python train_model.py --dataset-dir "E:\dataset_daun_bawang"
```

Urutan prioritas lokasi dataset: `--dataset-dir` → `LEAFDETECT_DATASET_DIR` →
default `D:\Dataset_Daun_Bawang_Final`.

Training akan memperbarui `daunai_mobilenetv2.keras` dan `class_names.json`
sebagai satu pasangan, lalu menulis `training_history.csv`,
`classification_report.txt`, `confusion_matrix.csv`, dan `confusion_matrix.png`
di `backend/models/`. Akurasi test bukan jaminan akurasi pada kondisi kamera dan
lapangan sebenarnya.

Opsi tambahan: `--model-dir` (tulis ke folder eksperimen, bukan menimpa model
produksi), `--backbone` (default `EfficientNetV2B0`; nama file model tetap
`daunai_mobilenetv2.keras` agar aplikasi tidak berubah), `--epochs`,
`--fine-tune-epochs` dan `--fine-tune-layers` (tahap 2: sebagian akhir backbone
dibuka dengan learning rate 1e-5; `0` epoch untuk mematikan). Augmentasi (flip,
rotasi, zoom, kontras, kecerahan) selalu aktif untuk data train.
Model terpasang juga dilatih tanpa 79 gambar train/valid yang labelnya
meragukan (ditebak salah dengan keyakinan ≥ 0,9 oleh model sebelumnya);
`gabung_dataset.py` belum melakukan langkah ini.

Training juga menulis `ambang_kelas.json`: ambang keyakinan per kelas (presisi
≥ 95% di data valid). `detector/views.py` dan `diagnose_model.py` membacanya;
prediksi di bawah ambang ditandai "belum yakin". Keduanya juga merata-ratakan
prediksi foto asli dan versi cerminnya (flip TTA). Salin file ini bersama
model setiap kali model diganti.

### Dataset gabungan dan uji tanpa foto lapangan

`gabung_dataset.py` menggabungkan dataset publik di `unduhan_dataset/` (lihat
`unduhan_dataset/SUMBER.md`), memotong kotak label YOLO, dan menyimpan semua
gambar 224×224 BILINEAR, sama dengan resize di `detector/views.py`.
`--uji-sumber` menyisihkan sumber utuh dari training. Karena kamera, lahan, dan
negaranya berbeda, akurasi di sana adalah perkiraan akurasi di lapangan:

```powershell
python gabung_dataset.py unduhan_dataset --out dataset_v3_uji_mentah --uji-sumber A_bawang_merah,J_onion_yolov12
python cek_split_berkelompok.py dataset_v3_uji_mentah --out dataset_v3_uji
python train_model.py --dataset-dir dataset_v3_uji --model-dir backend\models\eksperimen_v3_uji
python diagnose_model.py dataset_v3_uji_mentah\uji_sumber --model backend\models\eksperimen_v3_uji\daunai_mobilenetv2.keras
```

## Data yang tidak di-commit

`.gitignore` mengecualikan data berikut agar tidak masuk repository publik:

- private key, sertifikat, dan root CA (`https/`, `certs/`, `*.key`, `*.pem`, `*.crt`);
- dataset dan backup dataset (`dataset_backup*/`, `dataset_bersih/`);
- backup model dan hasil eksperimen (`backups/`, `backup_model_*/`,
  `backend/models/eksperimen_*/`, `runs/`);
- hasil audit visual dataset;
- virtual environment, database SQLite lokal, dan arsip ZIP.

## Konfigurasi development vs produksi

Repository ini berisi konfigurasi **development** dan tidak boleh dipakai apa
adanya di produksi:

- `DEBUG` aktif secara default (`DJANGO_DEBUG=1`) sehingga detail error
  ditampilkan ke pengguna.
- `SECRET_KEY` memakai fallback `django-insecure-local-development-only`.
- `ALLOWED_HOSTS` default hanya `127.0.0.1` dan `localhost`.
- Server yang dipakai adalah `runserver`/`runserver_plus` (bukan WSGI/ASGI
  server produksi) dan sertifikat mkcert bersifat lokal.
- `CORS_ALLOWED_ORIGINS` masih terbuka untuk Live Server pada port 5500.

Checklist sebelum produksi:

1. Set `DJANGO_DEBUG=0` dan `DJANGO_SECRET_KEY` dengan nilai acak yang kuat.
2. Set `DJANGO_ALLOWED_HOSTS` hanya untuk domain yang benar-benar dipakai dan
   hapus origin CORS yang tidak diperlukan.
3. Sajikan aplikasi dengan server produksi (misalnya Gunicorn/Waitress di balik
   reverse proxy) dan sertifikat TLS yang valid.
4. Jalankan `python manage.py collectstatic` dan aktifkan pengaturan keamanan
   Django (`SECURE_SSL_REDIRECT`, `SESSION_COOKIE_SECURE`,
   `CSRF_COOKIE_SECURE`, HSTS) sesuai kebutuhan.
5. Pastikan model dan `class_names.json` yang dipakai sudah diverifikasi.
