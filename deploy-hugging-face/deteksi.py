import os
import cv2
import time
import base64
import uuid
import threading
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import insightface
from insightface.app.common import Face

# SALINAN backend lokal (proyek/backend/main.py) untuk Hugging Face Space (cadangan online).
# Logika deteksi SAMA PERSIS dengan backend lokal: model Xception rata-rata ciri 30 frame (model 04 kompre),
# kalibrasi Platt dari data validation, dan ambang rasio likelihood > 1.
# Perbedaan hanya: lokasi berkas model (folder ini), berkas sementara di folder temp sistem,
# dan pemrosesan video dipisah ke fungsi proses_video() supaya bisa dipakai API dan tampilan Gradio.

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
import tempfile
SCRFD_PATH = os.path.join(BASE_DIR, "Face-Detection", "scrfd_10g_bnkps.onnx")
LANDMARK_PATH = os.path.join(BASE_DIR, "models", "2d106det.onnx")   # landmark 106 titik InsightFace, sama dengan notebook model 04
AMBANG_DETEKSI_WAJAH = 0.5                 # skor deteksi SCRFD minimal agar wajah dianggap terdeteksi (sama dengan ekstraksi dataset, bawaan InsightFace)
MODEL_PATH = os.path.join(BASE_DIR, "models",
                          "hasil_model_xception-avgpool(80,10,10)-fc0-aug3-fm30-uniform-kompre-finetune27-es7.keras")

NUM_FRAMES = 30
IMAGE_SIZE = 299
PLATT_A, PLATT_B = 1.0530, 4.1053          # kalibrasi_platt.json model 04 (fit di 461 video validation)
AMBANG = 360 / 461                         # rasio likelihood > 1  <=>  skor Platt > proporsi palsu validation (0,7809)
CLIP_MIN, CLIP_MAX = 1e-6, 1 - 1e-6
FORMAT_VIDEO = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
KETERANGAN = ("Hasil ini merupakan pemeriksaan awal dari model, bukan bukti forensik. "
              "Keputusan akhir tetap perlu diperiksa lebih lanjut.")

print("Memuat detektor wajah SCRFD dan model deteksi...")
face_app = insightface.model_zoo.get_model(SCRFD_PATH)
face_app.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=AMBANG_DETEKSI_WAJAH)
landmark_model = insightface.model_zoo.get_model(LANDMARK_PATH)
landmark_model.prepare(ctx_id=-1)

model_error_msg = ""
deepfake_model = None
xception_sub = conv_model = pool_model = None
try:
    deepfake_model = tf.keras.models.load_model(MODEL_PATH)
    print("[OK] Model berhasil dimuat:", os.path.basename(MODEL_PATH))
except Exception as e:
    model_error_msg = str(e)
    print(f"[ERROR] Gagal memuat model: {model_error_msg}")


# ---------------- Grad-CAM (sama dengan notebook model 04) ----------------
def build_gradcam_submodels(model, target_layer_name='td_xception'):
    """Bangun sub-model Xception: masukan -> lapisan spasial terakhir, dan lapisan spasial terakhir -> ciri GAP."""
    xception = model.get_layer(target_layer_name).layer
    last_spatial_layer = next(layer for layer in reversed(xception.layers) if len(layer.output.shape) == 4)
    conv = tf.keras.Model(inputs=xception.input, outputs=last_spatial_layer.output)
    pool_input = tf.keras.Input(shape=last_spatial_layer.output.shape[1:])
    x, found = pool_input, False
    for layer in xception.layers:
        if layer == last_spatial_layer:
            found = True
            continue
        if found:
            x = layer(x)
    return xception, conv, tf.keras.Model(inputs=pool_input, outputs=x), last_spatial_layer.name


def get_all_gradcam_heatmaps(model, video_input, xception, conv, pool, target_layer_name='td_xception', lapor=None):
    """Peta panas Grad-CAM untuk seluruh frame terhadap skor palsu; ciri frame lain dihitung sekali.
    lapor(i, persiapan) dipanggil setiap selesai satu frame (persiapan=True saat ciri frame dihitung)
    supaya aplikasi bisa menampilkan kemajuan sebenarnya."""
    n_frames = video_input.shape[1]
    pooled_const = []
    for i in range(n_frames):
        pooled_const.append(xception(video_input[0, i:i + 1], training=False))
        if lapor:
            lapor(i + 1, persiapan=True)
    heatmaps = []
    for frame_idx in range(n_frames):
        with tf.GradientTape() as tape:
            conv_output = conv(video_input[0, frame_idx:frame_idx + 1], training=False)
            tape.watch(conv_output)
            pooled_target = pool(conv_output, training=False)
            seq = tf.stack([pooled_target if i == frame_idx else pooled_const[i] for i in range(n_frames)], axis=1)
            x, passed = seq, False
            for layer in model.layers:
                if layer.name == target_layer_name:
                    passed = True
                    continue
                if passed:
                    x = layer(x, training=False)
            target_score = x[0, 0]
        grads = tape.gradient(target_score, conv_output)
        weights = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
        hm = np.maximum(np.mean(conv_output.numpy()[0] * weights, axis=-1), 0)
        if hm.max() > 0:
            hm /= hm.max()
        heatmaps.append(hm)
        if lapor:
            lapor(frame_idx + 1, persiapan=False)
    return heatmaps


def overlay_heatmap(frame, heatmap, alpha=0.5):
    """Tumpuk peta panas Grad-CAM (skala 0-1) berwarna JET di atas potongan wajah RGB; alpha = bobot peta panas."""
    heatmap_resized = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
    colormap = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(np.uint8(frame), 1 - alpha, colormap, alpha, 0)


def create_face_mask(face_rgb):
    """Mask wajah dari convex hull 106 landmark pada potongan wajah (sama dengan create_face_masks notebook model 04).
    Mengembalikan (mask float32 seukuran potongan, titik hull)."""
    height, width = face_rgb.shape[:2]
    face = Face(bbox=np.array([0, 0, width, height], dtype=np.float32))   # Masukan sudah berupa potongan wajah
    points = landmark_model.get(cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR), face).astype(np.int32)
    hull = cv2.convexHull(points)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    return mask.astype(np.float32), hull


def compute_attention_coverage(heatmap, face_mask, threshold=0.5):
    """Cakupan perhatian (%): bagian area wajah (mask landmark) yang berisi piksel aktif (peta panas >= ambang)."""
    active = (cv2.resize(heatmap, face_mask.shape[::-1]) >= threshold).astype(np.float32)
    return (active * face_mask).sum() / face_mask.sum() * 100 if face_mask.sum() else 0.0


def compute_false_region_attention(heatmap, face_mask, threshold=0.5):
    """Area salah (%): bagian piksel aktif (peta panas >= ambang) yang jatuh di luar area wajah."""
    active = (cv2.resize(heatmap, face_mask.shape[::-1]) >= threshold).astype(np.float32)
    total = active.sum()
    return (active * (1.0 - face_mask)).sum() / total * 100 if total else 0.0


def compute_avg_activation_intensity(heatmap, face_mask):
    """Intensitas aktivasi rata-rata: rata-rata nilai peta panas di dalam area wajah (0-1)."""
    return (cv2.resize(heatmap, face_mask.shape[::-1]) * face_mask).sum() / face_mask.sum() if face_mask.sum() else 0.0


if deepfake_model is not None:
    try:
        xception_sub, conv_model, pool_model, target_layer = build_gradcam_submodels(deepfake_model)
        print("[OK] Sub-model Grad-CAM siap, lapisan target:", target_layer)
    except Exception as e:
        print(f"[ERROR] Gagal membangun sub-model Grad-CAM: {e}")


def gagal(pesan):
    """Bentuk respons JSON penolakan yang dikirim ke aplikasi (status error dan pesan alasannya)."""
    return {"status": "error", "message": pesan}


@app.get("/health")
def read_root():
    """Cek status server: nama model yang dipakai dan apakah model berhasil dimuat."""
    return {"message": "Server Deepfake Detection API berjalan.", "model": os.path.basename(MODEL_PATH),
            "model_siap": deepfake_model is not None}


@app.post("/predict")
async def predict_video(video: UploadFile = File(...)):
    """Endpoint utama: terima satu berkas video dari aplikasi, proses, lalu kembalikan hasil deteksi dalam JSON."""
    nama = video.filename or "video"
    temp_path = os.path.join(tempfile.gettempdir(), f"temp_{int(time.time() * 1000)}_{os.path.basename(nama)}")
    with open(temp_path, "wb") as buffer:
        buffer.write(await video.read())
    try:
        return proses_video(temp_path, nama)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


# ---------------- Kemajuan real-time ----------------
# Aplikasi memakai /predict_async lalu menanyakan /progress/{job_id} setiap detik, sehingga tahap dan
# persentase yang tampil berasal dari proses sebenarnya. Hasil akhirnya sama dengan /predict.
JOBS = {}
JOBS_LOCK = threading.Lock()
PROSES_LOCK = threading.Lock()      # satu video diproses pada satu waktu (RAM laptop terbatas)
# Rentang persentase tiap tahap, sebanding dengan waktu terukur di laptop (sekitar 7, 9, 13, dan 20 detik)
RENTANG = {"antre": (0, 0), "deteksi": (0, 14), "klasifikasi": (14, 32), "ciri": (32, 58), "gradcam": (58, 98), "akhir": (98, 100)}


def _jalankan_job(job_id, temp_path, nama):
    """Proses video di thread terpisah sambil mencatat tahap dan kemajuannya ke JOBS."""
    def lapor(tahap, selesai=0, total=1):
        with JOBS_LOCK:
            JOBS[job_id].update(tahap=tahap, selesai=selesai, total=total)
    try:
        with PROSES_LOCK:
            with JOBS_LOCK:
                JOBS[job_id]["mulai"] = time.time()
            hasil = proses_video(temp_path, nama, lapor)
    except Exception as e:
        hasil = gagal(f"Terjadi kesalahan saat memproses video: {e}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
    with JOBS_LOCK:
        JOBS[job_id].update(status="done", hasil=hasil)


@app.post("/predict_async")
async def predict_video_async(video: UploadFile = File(...)):
    """Terima video, mulai proses di belakang, lalu langsung kembalikan nomor tugas (job_id)."""
    nama = video.filename or "video"
    temp_path = os.path.join(tempfile.gettempdir(), f"temp_{int(time.time() * 1000)}_{os.path.basename(nama)}")
    with open(temp_path, "wb") as buffer:
        buffer.write(await video.read())
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"status": "running", "tahap": "antre", "selesai": 0, "total": 1, "mulai": time.time()}
    threading.Thread(target=_jalankan_job, args=(job_id, temp_path, nama), daemon=True).start()
    return {"status": "accepted", "job_id": job_id}


@app.get("/progress/{job_id}")
def progress(job_id: str):
    """Kemajuan sebenarnya satu tugas: tahap, persentase, waktu berjalan, perkiraan sisa waktu; hasil bila selesai."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return gagal("Tugas tidak ditemukan.")
        if job["status"] == "done":
            JOBS.pop(job_id, None)
            return {"status": "done", "persen": 100, "hasil": job["hasil"]}
        tahap, selesai, total, mulai = job["tahap"], job["selesai"], job["total"], job["mulai"]
    a, b = RENTANG.get(tahap, (0, 0))
    persen = a + (b - a) * (selesai / total if total else 0)
    berjalan = time.time() - mulai
    sisa = berjalan * (100 - persen) / persen if persen >= 3 else None
    return {"status": "running", "tahap": tahap, "selesai": selesai, "total": total,
            "persen": round(persen, 1), "berjalan": round(berjalan, 1),
            "sisa": round(sisa) if sisa is not None else None}


def proses_video(temp_path, nama, lapor=lambda tahap, selesai=0, total=1: None):
    """Proses satu berkas video di disk; isi sama dengan endpoint /predict backend lokal.
    lapor(tahap, selesai, total) mencatat kemajuan untuk /progress."""
    if deepfake_model is None:
        return gagal(f"Model gagal dimuat. Detail: {model_error_msg}")
    if not nama.lower().endswith(FORMAT_VIDEO):
        return gagal(f"Format berkas tidak didukung ({os.path.splitext(nama)[1] or 'tanpa ekstensi'}). "
                     f"Gunakan berkas video {', '.join(FORMAT_VIDEO)}.")
    start_time = time.time()
    print(f"Menerima video: {nama}")

    # 1. Ambil 30 frame secara merata dari frame pertama sampai terakhir
    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        return gagal("Berkas tidak dapat dibaca sebagai video.")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        return gagal(f"Video terlalu pendek: hanya {total_frames} frame, minimal {NUM_FRAMES} frame.")
    faces = []
    for posisi, idx in enumerate(np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int), start=1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            cap.release()
            return gagal(f"Frame ke-{posisi} tidak dapat dibaca.")
        # 2. Deteksi wajah SCRFD, pilih skor tertinggi, potong tanpa margin, ubah ukuran 299x299
        boxes, _ = face_app.detect(frame, max_num=0)
        if boxes is None or len(boxes) == 0:
            cap.release()
            return gagal(f"Wajah tidak terdeteksi pada frame ke-{posisi} dari {NUM_FRAMES} frame. "
                         "Video tidak dapat dianalisis.")
        x1, y1, x2, y2 = boxes[np.argmax(boxes[:, 4])][:4].astype(int)
        h, w = frame.shape[:2]
        crop = cv2.resize(frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)], (IMAGE_SIZE, IMAGE_SIZE))
        # 3. Kompresi JPG di memori, sama dengan dataset pelatihan (cv2.imwrite kualitas bawaan 95):
        #    tanpa langkah ini logit bergeser rata-rata 2,8 dari hasil notebook
        crop = cv2.imdecode(cv2.imencode('.jpg', crop)[1], cv2.IMREAD_COLOR)
        faces.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        lapor("deteksi", posisi, NUM_FRAMES)
    cap.release()

    faces_np = np.array(faces, dtype=np.float32)
    input_data = tf.keras.applications.xception.preprocess_input(faces_np.copy())[None]

    lapor("klasifikasi", 0, 1)
    # 4. Prediksi, kalibrasi Platt, dan keputusan pada ambang rasio likelihood > 1
    skor_mentah = float(np.clip(deepfake_model(input_data, training=False).numpy()[0, 0], CLIP_MIN, CLIP_MAX))
    logit = float(np.log(skor_mentah / (1 - skor_mentah)))
    skor_platt = float(1 / (1 + np.exp(-(PLATT_A * logit + PLATT_B))))
    label = "FAKE" if skor_platt > AMBANG else "REAL"
    # Rasio likelihood = odds skor Platt / odds proporsi palsu validation (rumus 2.9-2.10); > 1 mendukung palsu
    skor_lr = float(np.clip(skor_platt, CLIP_MIN, CLIP_MAX))
    rasio_likelihood = (skor_lr / (1 - skor_lr)) / (AMBANG / (1 - AMBANG))
    # Keyakinan dari rasio likelihood dengan peluang awal 50:50 (odds akhir = 1 x LR), searah dengan keputusan LR > 1
    peluang_palsu_lr = rasio_likelihood / (1 + rasio_likelihood)
    confidence = peluang_palsu_lr if label == "FAKE" else 1 - peluang_palsu_lr
    waktu_prediksi = round(time.time() - start_time, 2)

    # 5. Grad-CAM untuk ke-30 frame dan metrik kuantitatifnya
    gradcam_frames, gradcam_metrics = [], None
    if conv_model is not None:
        try:
            lapor("ciri", 0, NUM_FRAMES)
            heatmaps = get_all_gradcam_heatmaps(deepfake_model, input_data, xception_sub, conv_model, pool_model,
                                                lapor=lambda i, persiapan: lapor("ciri" if persiapan else "gradcam", i, NUM_FRAMES))
            # Mask wajah per frame dari 106 landmark, seperti notebook model 04
            masks_hulls = [create_face_mask(face) for face in faces]
            coverages = [compute_attention_coverage(hm, m) for hm, (m, _) in zip(heatmaps, masks_hulls)]
            gradcam_metrics = {
                "avg_attention_coverage": float(np.mean(coverages)),
                "avg_fra": float(np.mean([compute_false_region_attention(hm, m) for hm, (m, _) in zip(heatmaps, masks_hulls)])),
                "avg_activation_intensity": float(np.mean([compute_avg_activation_intensity(hm, m) for hm, (m, _) in zip(heatmaps, masks_hulls)])),
                "mdr": float(np.mean([c > 5.0 for c in coverages]) * 100),
                "mask": "landmark 106 titik",
            }
            for face, hm, (_, hull) in zip(faces, heatmaps, masks_hulls):
                overlay = overlay_heatmap(face, hm)
                cv2.polylines(overlay, [hull], True, (0, 255, 0), 2)   # batas mask wajah, sama dengan gambar notebook
                _, buf = cv2.imencode('.jpg', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                gradcam_frames.append(base64.b64encode(buf).decode('utf-8'))
        except Exception as e:
            print(f"[ERROR] Grad-CAM gagal: {e}")

    lapor("akhir", 0, 1)
    encoded_frames = []
    for face in faces:
        _, buf = cv2.imencode('.jpg', cv2.cvtColor(face, cv2.COLOR_RGB2BGR))
        encoded_frames.append(base64.b64encode(buf).decode('utf-8'))

    waktu_total = round(time.time() - start_time, 2)
    print(f"Selesai: {label} | skor Platt {skor_platt:.4f} | {waktu_total} detik")
    return {
        "status": "success",
        "filename": nama,
        "prediction": label,
        "confidence": confidence,
        "calibrated_probability": skor_platt,
        "raw_probability": skor_mentah,
        "threshold": AMBANG,
        "likelihood_ratio": rasio_likelihood,
        "log10_likelihood_ratio": float(np.log10(rasio_likelihood)),
        "keterangan": KETERANGAN,
        "processing_time": waktu_total,
        "prediction_time": waktu_prediksi,
        "message": f"Video diproses dalam {waktu_total} detik ({waktu_prediksi} detik tanpa Grad-CAM).",
        "frames": encoded_frames,
        "gradcam_frames": gradcam_frames,
        "gradcam_metrics": gradcam_metrics,
    }
