# AGENTS.md — LeafDetect

## Gaya kerja
- Ponytail mode lite: bangun persis yang diminta, sebut opsi lebih kecil dalam satu baris.
- Jawab singkat, bahasa Indonesia, tanpa mengulang isi file di jawaban. Tunjuk `path:baris`.
- Kode seperlunya: cek stdlib / dependensi yang sudah ada dulu. Tanpa abstraksi atau paket baru yang tidak diminta.
- Ubah satu variabel per percobaan training; laporkan angka, bukan kesan.
- Akhiri setiap balasan dengan satu baris: yang dilewati / risiko.

## Proyek
- Stack: Django 5.2 + TensorFlow 2.16 (MobileNetV2), 224×224, 6 kelas.
- Lingkungan: `.venv` Python 3.12. Jalankan `python manage.py runserver`.
- Jangan pernah mengubah urutan `CLASS_NAMES` tanpa melatih ulang model.
- Preprocessing inference (`detector/views.py`) harus sama dengan training (`train_model.py`).
- Akurasi diukur dengan `diagnose_model.py` pada foto yang sumbernya tidak ikut training: foto kamera berlabel
  (`foto_hp_lapangan/`) bila ada, atau sumber dataset utuh yang disisihkan (`gabung_dataset.py --uji-sumber`).
  Angka test set biasa terlalu optimis karena sumbernya sama dengan train.
- `hawar daun` = Botrytis leaf blight (bintik putih). Stemphylium jangan dipetakan ke kelas mana pun: mirip bercak ungu.
