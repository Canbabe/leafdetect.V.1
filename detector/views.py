
import json
import io
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST
from django.views.decorators.csrf import csrf_exempt
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "backend" / "models" / "daunai_mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "backend" / "models" / "class_names.json"
# Ambang "belum yakin" per kelas, ditulis train_model.py untuk model yang sama
# (keyakinan terkecil yang presisinya >= 95% di data valid).
THRESHOLD_PATH = BASE_DIR / "backend" / "models" / "ambang_kelas.json"
# shortcut: semua frame kamera disimpan tanpa batas, hapus blok ini setelah analisis live cam selesai.
LIVE_LOG_DIR = BASE_DIR / "live_log"
CAMERA_FILENAMES = {"kamera-live.jpg", "foto-daun.jpg"}
IMAGE_SIZE = (224, 224)
DEFAULT_MIN_CONFIDENCE = 0.60
MIN_CONFIDENCE = {}

# Memuat model satu kali ketika Django memulai proses server.
model = None
CLASS_NAMES = []
MODEL_ERROR = None

try:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    if not CLASS_PATH.is_file():
        raise FileNotFoundError(
            f"Label kelas tidak ditemukan: {CLASS_PATH}"
        )

    model = keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        CLASS_NAMES = json.load(file)

    if THRESHOLD_PATH.is_file():
        MIN_CONFIDENCE = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))

    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(
            "Jumlah output model tidak cocok dengan jumlah label kelas."
        )

    print("Model berhasil dimuat:", MODEL_PATH.name)
    print("Kelas:", CLASS_NAMES)

except Exception as exc:
    MODEL_ERROR = str(exc)
    print(f"Gagal memuat model: {MODEL_ERROR}")


def home(request):
    return render(request, "index.html")


@require_GET
def health(request):
    if model is None:
        return JsonResponse({
            "status": "error",
            "model": "not_loaded",
            "message": MODEL_ERROR or "Model belum tersedia.",
        }, status=503)

    return JsonResponse({
        "status": "ok",
        "model": "LeafDetect CNN",
        "classes": CLASS_NAMES,
    })


@csrf_exempt
@require_POST
def detect(request):
    if model is None:
        return JsonResponse({
            "status": "error",
            "message": MODEL_ERROR or "Model AI belum tersedia.",
        }, status=503)

    uploaded_file = request.FILES.get("file")

    if uploaded_file is None:
        return JsonResponse({
            "status": "error",
            "message": "File gambar tidak ditemukan.",
        }, status=400)

    if uploaded_file.size > 10 * 1024 * 1024:
        return JsonResponse({
            "status": "error",
            "message": "Ukuran gambar maksimal 10 MB.",
        }, status=413)

    try:
        with Image.open(io.BytesIO(uploaded_file.read())) as source:
            # Foto ponsel menyimpan rotasi di tag EXIF; tanpa ini daun terbaca miring.
            image = ImageOps.exif_transpose(source).convert("RGB")

        width, height = image.size
        camera_frame = image.copy() if uploaded_file.name in CAMERA_FILENAMES else None
        # BILINEAR: sama dengan resize saat dataset training dibuat (gabung_dataset.py).
        image = image.resize(IMAGE_SIZE, Image.BILINEAR)

        image_array = np.asarray(image, dtype=np.float32)
        image_array = keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )
        # Rata-rata dengan versi cermin (flip TTA): +0,4-1% akurasi di test, hasil lebih stabil.
        batch = np.stack([image_array, image_array[:, ::-1]])
        predictions = model.predict(batch, verbose=0).mean(axis=0)

        if len(predictions) != len(CLASS_NAMES):
            return JsonResponse({
                "status": "error",
                "message": "Jumlah prediksi tidak cocok dengan label kelas.",
            }, status=500)

        predicted_index = int(np.argmax(predictions))
        disease = CLASS_NAMES[predicted_index]
        confidence = float(predictions[predicted_index])

        if camera_frame is not None:
            # Simpan frame kamera apa adanya untuk dianalisis (live_log/), nama berisi tebakan model.
            LIVE_LOG_DIR.mkdir(exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            camera_frame.save(LIVE_LOG_DIR / f"{stamp}_{disease.replace(' ', '_')}_{round(confidence * 100)}.jpg", quality=90)

        return JsonResponse({
            "status": "success",
            "model": "LeafDetect CNN",
            "disease": disease,
            "confidence": round(confidence, 4),
            "confidence_percent": round(confidence * 100, 2),
            "uncertain": confidence < MIN_CONFIDENCE.get(disease, DEFAULT_MIN_CONFIDENCE),
            "image_size": {
                "width": width,
                "height": height,
            },
            "predictions": {
                name: round(float(score), 4)
                for name, score in zip(CLASS_NAMES, predictions)
            },
        })

    except (UnidentifiedImageError, OSError, ValueError):
        return JsonResponse({
            "status": "error",
            "message": "File bukan gambar yang valid.",
        }, status=400)

    except Exception as exc:
        print(f"Error deteksi: {exc}")
        return JsonResponse({
            "status": "error",
            "message": "Terjadi kesalahan saat menganalisis gambar.",
        }, status=500)
