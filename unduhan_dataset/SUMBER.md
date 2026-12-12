# Sumber dataset gabungan

Diunduh 2026-12-11. Dataset seperti ini disebut **dataset gabungan / kompilasi
(aggregated / compiled dataset)**: gambar dari beberapa dataset publik berlisensi
terbuka, dipetakan ulang ke 6 kelas aplikasi lewat `SOURCES` di `gabung_dataset.py`.
Asal tiap berkas: `dataset_gabungan_mentah/sumber.csv`.

| Folder | Dataset | URL | Versi | Lisensi | Pembuat / workspace | Gambar diunduh | Masuk gabungan |
|---|---|---|---|---|---|---|---|
| utama | Dataset_Daun_Bawang_Final (dipakai lewat `dataset_berkelompok`, 5 kelas, tanpa bukan_daun_bawang) | lokal | - | milik proyek | proyek LeafDetect | 1320 | 1286 |
| A_bawang_merah | Bawang Merah (YOLOv8, deteksi) | https://universe.roboflow.com/dataset-bawang-merah/bawang-merah-vig13/dataset/22 | 22 | CC BY 4.0 | dataset-bawang-merah | 375 foto (potongan kotak) | 800 potongan |
| B_all_new_daun_bawang | All New Daun Bawang (folder, klasifikasi) | https://universe.roboflow.com/candra-ehtks/all-new-daun-bawang/dataset/4 | 4 | CC BY 4.0 | candra-ehtks | 1955 | 1539 (Bercak Ungu, Sehat) |
| E_cold_onion | COLD Onion Leaf Disease Classification (raw, tanpa augmentasi) | https://huggingface.co/datasets/Project-AgML/COLD_onion_leaf_disease_classification | main | CC BY 4.0 | Aishwarya & Reddy 2024, Data in Brief 54:110524; doi:10.17632/7nxxn4gj5s.2 | 815 | 534 (Iris yellow virus tidak dipakai) |

| G_mendeley_daun_lain | Leaf Image Dataset for Plant disease Classification (resize 1545, 7 tanaman non-bawang) | https://data.mendeley.com/datasets/hgshn2zg3t/1 | 1 | CC BY 4.0 | Mendeley Data, doi:10.17632/hgshn2zg3t.1 (diunduh pemilik lewat browser) | 1545 | 1469 (bukan_daun_bawang) |

### Tambahan kelas kecil (hanya Downy Mildew → embun bulu, Stemphylium/Botrytis → hawar daun)

Semua YOLOv8, CC BY 4.0, diunduh 2026-12-11. Angka = potongan kotak yang masuk / dibuang (duplikat, kotak < 48 px).

| Folder | URL | Versi | Embun bulu | Hawar daun | Dibuang dup / kecil |
|---|---|---|---|---|---|
| H_capstone_final_2 | https://universe.roboflow.com/school-0xa1n/onion-disease-capstone-final-2/dataset/18 | 18 | 109 | 447 | 0 / 20 |
| I_capstone_final | https://universe.roboflow.com/school-0xa1n/onion-disease-capstone-final/dataset/3 | 3 | 632 | 1143 | 8 / 48 |
| J_onion_yolov12 | https://universe.roboflow.com/vishnu-prasanth-a-pglit/ai-powered-detection-of-onion-plant-diseases-using-yolov12-with-edge-deployment-on-raspberry-pi/dataset/4 | 4 | 1786 | 2934 | 39 / 4107 |
| K_purple_blotch | https://universe.roboflow.com/mohamed-cfdzu/purple-blotch/dataset/1 | 1 | 0 | 4 | 0 / 2 |
| L_onionnet | https://universe.roboflow.com/onionnet/onionnet_disease_model-2-hdkxc/dataset/11 | 11 | 541 | 0 | 276 / 708 |
| M_school_onion_leaf | https://universe.roboflow.com/school-0xa1n/onion-leaf-disease-eh38e/dataset/2 | 2 | 728 | 1014 | 566 / 1202 |

Cek visual 18 potongan acak per kelas: sebagian potongan "hawar daun" berlesi oval ungu (mirip bercak ungu), sebagian "embun bulu" berupa ujung daun kering cokelat atau bintik hitam; banyak potongan kecil.

## Gagal diunduh

| Folder | Dataset | Alasan |
|---|---|---|
| C_penyakit_bawang_5 | https://universe.roboflow.com/skripsi-lqyrv/penyakit-bawang-5 (CC BY 4.0, 739 gambar) | Proyek tidak punya versi yang diterbitkan (versions = 0), jadi tidak bisa diekspor lewat API |
| D_onion_disease | https://universe.roboflow.com/npc-euhay/onion-disease-hmx1h-c3jrc (CC BY 4.0, 1151 gambar) | Sama: versions = 0 |
