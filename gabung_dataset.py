"""Gabungkan dataset utama + dataset publik menjadi satu dataset 6 kelas.

Setiap sumber dipetakan ke kelas aplikasi lewat SOURCES. Ekspor Roboflow
format folder (split/kelas/*.jpg) dipakai utuh; ekspor YOLO (split/images +
split/labels + data.yaml) dipotong per kotak label. Gambar yang identik
(dHash sama) dengan gambar yang sudah masuk dibuang.

Hasilnya masuk ke OUT/train/<kelas>/ (atau OUT/uji_sumber/<kelas>/ untuk --uji-sumber) dengan nama "<foto asal>_jpg.rf.<kode>.jpg",
supaya cek_split_berkelompok.py mengelompokkan semua augmentasi dan potongan dari
satu foto asal ke split yang sama, juga bila foto yang sama muncul di dua sumber.
Asal tiap berkas dicatat di OUT/sumber.csv.

    .venv\\Scripts\\python.exe gabung_dataset.py unduhan_dataset --out dataset_gabungan_mentah
    .venv\\Scripts\\python.exe cek_split_berkelompok.py dataset_gabungan_mentah --out dataset_gabungan

Uji tanpa foto lapangan: sisihkan sumber utuh (kamera, lahan, negara lain) dari training,
lalu ukur model di sana dengan diagnose_model.py:

    .venv\\Scripts\\python.exe gabung_dataset.py unduhan_dataset --out dataset_v3_uji_mentah --uji-sumber A_bawang_merah,J_onion_yolov12
    .venv\\Scripts\\python.exe diagnose_model.py dataset_v3_uji_mentah\\uji_sumber --model ...
"""

import argparse
import ast
import csv
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

from cek_duplikat import dhash
from cek_split_berkelompok import group_key

SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
APP_CLASSES = {"bercak ungu", "bukan_daun_bawang", "embun bulu", "hawar daun", "moler", "sehat"}
MARGIN = 0.10   # tambahan tepi di sekitar kotak label
# Kotak lebih kecil dari ini (piksel) dibuang: setelah diperbesar ke 224 hasilnya buram/pecah,
# dan melatih dengannya menurunkan recall embun bulu (73% vs 56% di test yang sama).
MIN_SIDE = 112

# Nama subfolder di folder unduhan -> {kelas di sumber: kelas aplikasi}.
# Kelas sumber yang tidak tercantum dilewati. "*" = semua kelas sumber.
# hawar daun = Botrytis leaf blight (bintik putih kecil), sama dengan foto "hawar daun" di dataset utama.
# Stemphylium TIDAK dipakai: lesinya lonjong cokelat-ungu persis bercak ungu (dicek visual), dan itulah
# penyebab utama bercak ungu <-> hawar daun tertukar. Setiap sumber penyakit juga diambil kelas
# Healthy / Purple Blotch-nya, supaya model tidak bisa menebak kelas dari gaya foto sumbernya.
ONION_7 = {"Purple Blotch": "bercak ungu", "Downy Mildew": "embun bulu", "Healthy": "sehat", "Botrytis Leaf Blight": "hawar daun"}
SOURCES = {
    "utama": {c: c for c in APP_CLASSES},                     # D:\Dataset_Daun_Bawang_Final
    "A_bawang_merah": {"Bercak Ungu": "bercak ungu", "Daun Sehat": "sehat", "Moler": "moler"},
    "B_all_new_daun_bawang": {"Bercak Ungu": "bercak ungu", "Sehat": "sehat"},  # "Layu" belum, cek visual dulu
    "C_penyakit_bawang_5": ONION_7,
    "D_onion_disease": {"Onion " + k: v for k, v in ONION_7.items()},
    "E_cold_onion": {"purple blotch": "bercak ungu", "healthy": "sehat"},
    "G_mendeley_daun_lain": {"*": "bukan_daun_bawang"},
    "H_capstone_final_2": ONION_7,   # hanya punya Downy Mildew dan Botrytis dari daftar ini
    "I_capstone_final": ONION_7,
    "J_onion_yolov12": ONION_7,
    "K_purple_blotch": {"Onion Healthy": "sehat", "Onion Purple Blotch": "bercak ungu"},
    # Downy Mildew di L banyak berupa lesi cokelat bertepi (cek visual), jadi tidak dipakai.
    "L_onionnet": {"Healthy": "sehat", "Purple Blotch": "bercak ungu"},
    "M_school_onion_leaf": ONION_7,
}


def yolo_names(folder):
    for line in (folder / "data.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("names:"):
            return ast.literal_eval(line.split(":", 1)[1].strip())
    raise ValueError(f"'names:' tidak ada di {folder / 'data.yaml'}")


def items(folder, mapping):
    """Hasilkan (path, kelas aplikasi, kotak atau None) untuk satu sumber."""
    if (folder / "data.yaml").exists():
        names = yolo_names(folder)
        for label_file in folder.rglob("labels/*.txt"):
            image_dir = label_file.parent.parent / "images"
            image = next((p for p in image_dir.glob(label_file.stem + ".*") if p.suffix.lower() in SUFFIXES), None)
            if image is None:
                continue
            for line in label_file.read_text().split("\n"):
                parts = line.split()
                if len(parts) != 5:  # baris kosong atau poligon segmentasi
                    continue
                target = mapping.get(names[int(parts[0])], mapping.get("*"))
                if target:
                    yield image, target, tuple(map(float, parts[1:]))
    else:
        for path in folder.rglob("*"):
            if path.suffix.lower() in SUFFIXES:
                target = mapping.get(path.parent.name, mapping.get("*"))
                if target:
                    yield path, target, None


def load(path, box):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if box is None:
        return image
    cx, cy, w, h = box
    W, H = image.size
    w, h = w * (1 + 2 * MARGIN), h * (1 + 2 * MARGIN)
    left, top = max(0, (cx - w / 2) * W), max(0, (cy - h / 2) * H)
    right, bottom = min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H)
    if min(right - left, bottom - top) < MIN_SIDE:
        return None
    return image.crop((round(left), round(top), round(right), round(bottom)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path, help="folder berisi subfolder bernama seperti kunci SOURCES")
    parser.add_argument("--out", type=Path, default=Path("dataset_gabungan_mentah"))
    parser.add_argument(
        "--uji-sumber", default="",
        help="sumber (dipisah koma) yang TIDAK ikut training, ditaruh di OUT/uji_sumber/<kelas>/ "
             "sebagai pengganti foto lapangan: model diuji pada foto dari kamera/lahan yang belum pernah dilihat",
    )
    args = parser.parse_args()
    held = {s for s in args.uji_sumber.split(",") if s}
    assert held <= set(SOURCES), f"sumber tidak dikenal: {held - set(SOURCES)}"

    assert len(SOURCES) <= 16
    for mapping in SOURCES.values():
        assert set(mapping.values()) <= APP_CLASSES, mapping

    if args.out.exists():
        shutil.rmtree(args.out)

    seen, counted, skipped, log = set(), Counter(), Counter(), []
    train_groups = set()
    # Sumber uji diproses terakhir, supaya fotonya yang juga ada di sumber training ikut dibuang.
    for source in sorted(SOURCES, key=lambda s: s in held):
        index, mapping = list(SOURCES).index(source), SOURCES[source]
        split = "uji_sumber" if source in held else "train"
        folder = args.downloads / source
        if not folder.is_dir():
            print(f"lewati (tidak ada): {folder}")
            continue
        for n, (path, target, box) in enumerate(items(folder, mapping)):
            # foto embun bulu di sumber A berlabel "Bercak Ungu": buang agar kedua kelas tidak tertukar
            if source == "A_bawang_merah" and path.name.lower().replace("-", "_").startswith("downy_mildew"):
                skipped[(source, "foto downy_mildew")] += 1
                continue
            group = group_key(path)
            if source in held and group in train_groups:
                skipped[(source, "foto juga ada di training")] += 1
                continue
            image = load(path, box)
            if image is None:
                skipped[(source, "kotak kecil")] += 1
                continue
            out_dir = args.out / split / target
            out_dir.mkdir(parents=True, exist_ok=True)
            # index satu digit hex (sumber < 16) + "0" + n membuat nama unik
            out_path = out_dir / f"{group}_jpg.rf.{index:x}0{n:x}.jpg"
            # Disimpan 224x224 dengan BILINEAR PIL, sama persis dengan resize di detector/views.py,
            # sehingga resize di training (tf, 224 -> 224) tidak mengubah apa pun.
            image.resize((224, 224), Image.BILINEAR).save(out_path, quality=95)
            key = dhash(out_path)
            if key in seen:
                out_path.unlink()
                skipped[(source, "duplikat")] += 1
                continue
            seen.add(key)
            if source not in held:
                train_groups.add(group)
            log.append([out_path.relative_to(args.out), source, path, box or ""])
            counted[(source, target)] += 1

    with open(args.out / "sumber.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["berkas", "sumber", "berkas_asal", "kotak_yolo"], *log])

    for (source, target), count in sorted(counted.items()):
        print(f"{source:<24}{target:<20}{count:>6}")
    for (source, why), count in sorted(skipped.items()):
        print(f"{source:<24}dibuang ({why}){count:>10}")
    total = Counter()
    for (source, target), count in counted.items():
        total[("uji_sumber" if source in held else "train", target)] += count
    for split in ("train", "uji_sumber"):
        print(f"\nTotal per kelas ({split}):", {t: c for (s, t), c in sorted(total.items()) if s == split})


if __name__ == "__main__":
    main()
