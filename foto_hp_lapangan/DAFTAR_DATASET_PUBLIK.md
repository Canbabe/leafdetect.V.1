# Daftar dataset publik per kelas (dicek 11 Des 2026)

Semua dataset di bawah ini **data sekunder**. Jumlah gambar dan kelas diambil dari
halaman datasetnya, belum saya unduh dan belum saya periksa isinya satu per satu.
Lisensi CC BY 4.0 artinya boleh dipakai, asal pembuatnya disebut di laporan.

## Ringkasan per kelas

| Kelas aplikasi | Dataset yang punya kelas ini | Nama kelas di dataset itu |
|---|---|---|
| bercak ungu | A, B, C, D, E | Bercak Ungu / Purple Blotch |
| embun bulu | C, D | Downy Mildew / Onion Downy Mildew |
| hawar daun | C, D, E | Botrytis / Stemphylium / Xanthomonas Leaf Blight, "Stemphylium leaf blight and collectrichum leaf blight" |
| moler | A, (B?), F? | Moler; "Layu" di B kemungkinan moler tapi harus dicek visual |
| sehat | A–F | Daun Sehat / Healthy / Sehat |
| bukan_daun_bawang | G, H | daun tanaman lain (bukan bawang) |

**Kelas paling langka: embun bulu dan moler.** Embun bulu hanya ada di dataset bawang
bombay India/luar negeri, moler hanya di dataset bawang merah Indonesia yang kecil.
Untuk dua kelas ini, foto HP sendiri paling berharga.

## Detail dataset

**A. bawang merah (dataset bawang merah)**, Roboflow, deteksi objek, Indonesia (bawang merah)
- Kelas: Antraknosa, Bercak Ungu, Daun Sehat, Lalat Penggorok dan Ulat, Moler
- 375 gambar (versi 2: 637 dengan augmentasi), CC BY 4.0
- https://universe.roboflow.com/dataset-bawang-merah/bawang-merah-vig13

**B. All New Daun Bawang (candra)**, Roboflow, klasifikasi
- Kelas: Bercak Ungu, Busuk Daun, Layu, Sehat
- 1.955 gambar (versi 4: 4.417 dengan augmentasi), CC BY 4.0
- https://universe.roboflow.com/candra-ehtks/all-new-daun-bawang

**C. penyakit-bawang 5 (skripsi)**, Roboflow, deteksi objek
- Kelas: Healthy, Rust, Botrytis Leaf Blight, Downy Mildew, Purple Blotch, Stemphylium Leaf Blight, Xanthomonas Leaf Blight
- 739 gambar, CC BY 4.0
- https://universe.roboflow.com/skripsi-lqyrv/penyakit-bawang-5

**D. onion-disease (npc)**, Roboflow, kelas sama dengan C (kemungkinan C adalah salinannya)
- Kelas: Onion Botrytis Leaf Blight, Onion Downy Mildew, Onion Healthy, Onion Purple Blotch, Onion Rust, Onion Stemphylium Leaf Blight, Onion Xanthomonas Leaf Blight
- Jumlah gambar tidak tertulis, CC BY 4.0
- https://universe.roboflow.com/npc-euhay/onion-disease-hmx1h-c3jrc

**E. COLD onion (Chilli and Onion Leaf)**, Mendeley Data + Hugging Face, klasifikasi, India
- Kelas: healthy (426), Iris yellow virus (281), Stemphylium/colletotrichum leaf blight (90), purple blotch (18) foto asli; 4.502 setelah augmentasi
- Foto lapangan desa Chilwadigi, Karnataka, India, kamera Canon. Ada makalah ilmiahnya, jadi enak dikutip.
- https://huggingface.co/datasets/Project-AgML/COLD_onion_leaf_disease_classification
- Makalah: https://pmc.ncbi.nlm.nih.gov/articles/PMC11170091/ (Mendeley doi 10.17632/7nxxn4gj5s)

**F. Shallot Disease Detection (master-research)**, Roboflow
- Menurut makalah ELITS kelasnya healthy, purple blotch, moler, sekitar 400 gambar. Halaman Roboflow-nya tidak menampilkan kelas, jadi belum pasti.
- https://universe.roboflow.com/master-research/shallot-disease-detection
- Makalah: https://journal.diginus.id/ELITS/article/view/769

**Untuk kelas bukan_daun_bawang** (daun tanaman lain, foto HP lapangan):
- **G.** Leaf Image Dataset for Plant disease Classification (Bangladesh, 7 tanaman, 1.545 foto HP OnePlus), CC BY 4.0: https://data.mendeley.com/datasets/hgshn2zg3t/1
- **H.** VegHealth14 (14 sayuran, 27.282 gambar), CC BY 4.0: https://data.mendeley.com/datasets/c93cpkfb5p/1
- Tambahkan juga foto acak sendiri: rumput, tanah, tangan, daun tanaman lain di sekitar lahan, meja.

## Ditemukan tapi tidak cocok
- Tanaman Bawang (onion-9kyco) dan bawang merah (s-0pvk5): kelas busuk bawah, jamur daun, ulat; tidak ada kelas yang sama dengan aplikasi.
- daun bawang (Sayur Naufal 2): hanya satu kelas "daun_bawang", tanpa penyakit.
- deteksi (johanes), Bawang Merah Classification (nothing-feol2): kosong, 0 gambar.
- Dataset ICAR India (arXiv 2509.05341): 9 kelas termasuk Twister (mirip moler), tapi tidak publik.
- Mendeley c34t55y9gj: labu/zucchini/pepaya, tidak ada bawang.

## Hal yang harus diperhatikan sebelum digabung
1. **Nama penyakit belum tentu sama artinya.** "Leaf blight" di dataset luar bisa Stemphylium, Botrytis atau Xanthomonas. Pilih yang gejalanya sama dengan "hawar daun" versi kamu, lalu cek gambarnya satu per satu.
2. **Dataset deteksi objek (A, C, D)** berisi kotak label. Potong gambar sesuai kotaknya, atau pakai gambar utuh hanya bila satu gambar berisi satu penyakit.
3. **Gambar augmentasi Roboflow** (nama file `.rf.<kode>`) berisi salinan yang diputar/diwarnai. Jalankan `cek_duplikat.py` setelah menggabung dan pisahkan train/valid/test per foto asli (`cek_split_berkelompok.py`), supaya tidak bocor.
4. Sebagian besar dataset ini bawang bombay India, bukan bawang merah Indonesia. Akurasi tetap diukur di `foto_hp_lapangan`, dan dataset publik **jangan** dimasukkan ke folder itu.
5. Catat setiap dataset yang dipakai (nama, pembuat, URL, lisensi) di laporan. Gabungannya disebut **dataset gabungan (multi-source)**.
