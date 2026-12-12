"""Fine-tune model produksi supaya tahan foto webcam / live cam.

Model hanya pernah melihat foto dataset yang rapi; frame webcam (daun kecil di tengah, tangan/kamar/bingkai HP
di tepi, buram, warna pudar, JPEG) menggeser tebakan ke bercak ungu. Augmentasi di sini meniru kondisi itu.
Preprocessing tetap mobilenet_v2.preprocess_input seperti detector/views.py.

Contoh: .venv\\Scripts\\python.exe finetune_kamera.py --dataset-dir dataset_v3_uji --out backend\\models\\kamera
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from train_model import CLASS_NAMES, IMAGE_SIZE, BATCH_SIZE, SEED, TARGET_PRECISION

BASE_DIR = Path(__file__).resolve().parent


def webcam(img):
    """Satu gambar 0-255 -> versi 'frame webcam'."""
    img = img / 255.0
    side = tf.cast(224 * tf.random.uniform([], 0.45, 1.0), tf.int32)
    oy = tf.random.uniform([], 0, 224 - side + 1, tf.int32)
    ox = tf.random.uniform([], 0, 224 - side + 1, tf.int32)
    leaf = tf.image.pad_to_bounding_box(tf.image.resize(img, [side, side]), oy, ox, 224, 224)
    mask = tf.image.pad_to_bounding_box(tf.ones([side, side, 1]), oy, ox, 224, 224)
    # Latar: separuh gelap (bingkai HP), separuh warna acak (kamar, kulit), diberi noise.
    dark = tf.random.uniform([]) < 0.5
    color = tf.where(dark, tf.random.uniform([1, 1, 3], 0, 0.15), tf.random.uniform([1, 1, 3], 0, 1))
    bg = tf.clip_by_value(color + tf.random.normal([224, 224, 3], 0, 0.05), 0, 1)
    img = leaf + bg * (1 - mask)
    blur = tf.cast(224 * tf.random.uniform([], 0.3, 1.0), tf.int32)
    img = tf.image.resize(tf.image.resize(img, [blur, blur]), [224, 224])
    img = tf.image.random_saturation(img, 0.5, 1.3)
    img = tf.image.random_hue(img, 0.04)
    img = tf.image.random_brightness(img, 0.25)
    img = tf.image.random_contrast(img, 0.6, 1.3)
    img = tf.image.random_jpeg_quality(tf.clip_by_value(img, 0, 1), 25, 90)
    return img * 255.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--model", type=Path, default=BASE_DIR / "backend/models/daunai_mobilenetv2.keras")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--webcam-prob", type=float, default=0.6)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(SEED)

    def load(split, shuffle):
        return keras.utils.image_dataset_from_directory(
            args.dataset_dir / split, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE, shuffle=shuffle,
            seed=SEED, label_mode="int", class_names=CLASS_NAMES, interpolation="bilinear")

    prep = keras.applications.mobilenet_v2.preprocess_input
    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomContrast(0.25, seed=SEED),
        layers.RandomBrightness(0.25, value_range=(0, 255), seed=SEED),
    ])

    def maybe_webcam(img, label):
        return tf.cond(tf.random.uniform([]) < args.webcam_prob, lambda: webcam(img), lambda: img), label

    train = (load("train", True)
             .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
             .unbatch().map(maybe_webcam, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
             .map(lambda x, y: (prep(x), y)).prefetch(tf.data.AUTOTUNE))
    # Valid = versi bersih + versi webcam (tetap, di-cache) supaya model terbaik dipilih untuk keduanya.
    valid_raw = load("valid", False)
    valid_cam = valid_raw.unbatch().map(lambda x, y: (webcam(x), y)).batch(BATCH_SIZE).cache()
    valid = valid_raw.concatenate(valid_cam).map(lambda x, y: (prep(x), y)).cache().prefetch(tf.data.AUTOTUNE)

    counts = [len(list((args.dataset_dir / "train" / c).iterdir())) for c in CLASS_NAMES]
    class_weight = {i: sum(counts) / (len(counts) * n) for i, n in enumerate(counts)}

    model = keras.models.load_model(args.model)
    assert model.output_shape[-1] == len(CLASS_NAMES)
    model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    print("Sebelum fine-tune [loss, akurasi] valid bersih+webcam:", model.evaluate(valid, verbose=0))
    out_model = args.out / "daunai_mobilenetv2.keras"
    model.fit(train, validation_data=valid, epochs=args.epochs, class_weight=class_weight, callbacks=[
        keras.callbacks.ModelCheckpoint(str(out_model), monitor="val_loss", save_best_only=True, verbose=1)])

    # Ambang per kelas seperti train_model.py, tapi dihitung di valid bersih + webcam, dengan flip TTA.
    best = keras.models.load_model(out_model)
    v_true = np.concatenate([y.numpy() for _, y in valid])
    flipped = valid.map(lambda x, y: (tf.reverse(x, axis=[2]), y))
    scores = (best.predict(valid, verbose=0) + best.predict(flipped, verbose=0)) / 2
    v_pred, v_conf = scores.argmax(1), scores.max(1)
    print("Akurasi valid (bersih+webcam):", round(float(np.mean(v_pred == v_true)), 4))
    thresholds = {}
    for i, name in enumerate(CLASS_NAMES):
        thresholds[name] = 0.99
        for limit in np.arange(0.30, 0.991, 0.01):
            m = (v_pred == i) & (v_conf >= limit)
            if m.sum() >= 5 and np.mean(v_true[m] == i) >= TARGET_PRECISION:
                thresholds[name] = round(float(limit), 2)
                break
    (args.out / "ambang_kelas.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=4), encoding="utf-8")
    (args.out / "class_names.json").write_text(json.dumps(CLASS_NAMES, ensure_ascii=False, indent=4), encoding="utf-8")
    print("Ambang:", thresholds)


if __name__ == "__main__":
    main()
