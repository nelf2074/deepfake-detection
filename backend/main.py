import os
import cv2
import time
import base64
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import insightface

app = FastAPI()

# Mengizinkan akses dari website (React/Expo) ke API ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Inisialisasi Model AI secara global saat server menyala
print("Membuka mata AI... (Loading RetinaFace & Keras Model)")

# Inisialisasi Pendeteksi Wajah (InsightFace lokal ONNX)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRFD_PATH = os.path.join(BASE_DIR, "scrfd_10g_bnkps.onnx")
face_app = insightface.model_zoo.get_model(SCRFD_PATH)
face_app.prepare(ctx_id=-1, input_size=(640, 640)) # Gunakan CPU (ctx_id=-1) untuk kemudahan

# Inisialisasi Model Deepfake Anda
MODEL_PATH = os.path.join(BASE_DIR, "models", "hasil_model_xception-lstm(80,10,10)-fcm10-lstm128-aug-fm25-v4.keras")
model_error_msg = ""
deepfake_model = None
xception_sub = None
conv_model = None
pool_model = None

try:
    deepfake_model = tf.keras.models.load_model(MODEL_PATH)
    print("Model Deepfake berhasil dimuat!")
except Exception as e:
    model_error_msg = str(e)
    print(f"GAGAL memuat model: {model_error_msg}")


# ============================================================
# FUNGSI GRAD-CAM (Diadaptasi dari notebook training)
# ============================================================

def build_gradcam_submodels(model, target_layer_name='td_xception'):
    """Bangun sub-model Xception (conv -> pooled) sekali saja, dipakai ulang untuk semua video."""
    td_layer = model.get_layer(target_layer_name)
    xception = td_layer.layer

    last_spatial_layer = next(
        layer for layer in reversed(xception.layers) if len(layer.output.shape) == 4
    )

    conv_model = tf.keras.Model(inputs=xception.input, outputs=last_spatial_layer.output)

    pool_input = tf.keras.Input(shape=last_spatial_layer.output.shape[1:])
    x = pool_input
    found = False
    for layer in xception.layers:
        if layer == last_spatial_layer:
            found = True
            continue
        if found:
            x = layer(x)
    pool_model = tf.keras.Model(inputs=pool_input, outputs=x)

    return xception, conv_model, pool_model


def get_all_gradcam_heatmaps(model, video_input, xception, conv_model, pool_model,
                               target_layer_name='td_xception'):
    """
    Hitung Grad-CAM untuk SEMUA 30 frame dalam satu video, dengan fitur
    frame non-target dihitung sekali saja (bukan diulang per frame target).
    """
    n_frames = video_input.shape[1]

    # Fitur pooled tiap frame dihitung sekali (tanpa gradient tracking dulu)
    pooled_features_const = [
        xception(video_input[0, i:i + 1]) for i in range(n_frames)
    ]

    heatmaps = []
    for frame_idx in range(n_frames):
        with tf.GradientTape() as tape:
            target_frame = video_input[0, frame_idx:frame_idx + 1]
            conv_output = conv_model(target_frame, training=False)
            tape.watch(conv_output)
            pooled_target = pool_model(conv_output, training=False)

            # Susun ulang sequence: frame target pakai versi yang di-watch,
            # frame lain pakai fitur yang sudah dihitung sebelumnya (cache)
            seq = [
                pooled_target if i == frame_idx else pooled_features_const[i]
                for i in range(n_frames)
            ]
            seq_features = tf.stack(seq, axis=1)

            x = seq_features
            passed_td = False
            for layer in model.layers:
                if layer.name == target_layer_name:
                    passed_td = True
                    continue
                if passed_td:
                    x = layer(x, training=False)

            target_score = x[0, 0]

        grads = tape.gradient(target_score, conv_output)
        if grads is None:
            raise ValueError(f'Gradien None di frame {frame_idx} — cek struktur graph.')

        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_val = conv_output.numpy()[0]
        for c in range(pooled_grads.shape[0]):
            conv_val[:, :, c] *= pooled_grads[c].numpy()

        hm = np.maximum(np.mean(conv_val, axis=-1), 0)
        if hm.max() > 0:
            hm /= hm.max()
        heatmaps.append(hm)

    return heatmaps


def overlay_heatmap(frame, heatmap, alpha=0.5):
    """Overlay heatmap di atas frame asli."""
    heatmap_resized = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colormap = cv2.cvtColor(cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    frame_uint8 = np.uint8(255 * frame) if frame.max() <= 1.0 else np.uint8(frame)
    return cv2.addWeighted(frame_uint8, 1 - alpha, colormap, alpha, 0)


def create_face_roi_mask(img_size, center_ratio=0.5, radius_ratio=0.5):
    mask = np.zeros((img_size, img_size), dtype=np.float32)
    center = (int(img_size * center_ratio), int(img_size * center_ratio))
    cv2.circle(mask, center, int(img_size * radius_ratio), 1.0, -1)
    return mask

def compute_attention_coverage(heatmap, face_mask, threshold=0.5):
    hm = cv2.resize(heatmap, (face_mask.shape[1], face_mask.shape[0]))
    active = (hm >= threshold).astype(np.float32)
    return (active * face_mask).sum() / face_mask.sum() * 100 if face_mask.sum() else 0.0

def compute_false_region_attention(heatmap, face_mask, threshold=0.5):
    hm = cv2.resize(heatmap, (face_mask.shape[1], face_mask.shape[0]))
    active = (hm >= threshold).astype(np.float32)
    total = active.sum()
    return (active * (1.0 - face_mask)).sum() / total * 100 if total else 0.0

def compute_avg_activation_intensity(heatmap, face_mask):
    hm = cv2.resize(heatmap, (face_mask.shape[1], face_mask.shape[0]))
    return (hm * face_mask).sum() / face_mask.sum() if face_mask.sum() else 0.0

def compute_manipulation_detection_rate(heatmaps, face_mask, threshold=0.5):
    n = len(heatmaps)
    if n == 0:
        return 0.0
    return sum(compute_attention_coverage(hm, face_mask, threshold) > 5.0 for hm in heatmaps) / n * 100



# Bangun sub-model Grad-CAM SEKALI saat server menyala
if deepfake_model is not None:
    try:
        xception_sub, conv_model, pool_model = build_gradcam_submodels(deepfake_model)
        print("Sub-model Grad-CAM berhasil dibangun!")
    except Exception as e:
        print(f"GAGAL membangun sub-model Grad-CAM: {e}")


@app.get("/")
def read_root():
    return {"message": "Server Deepfake Detection API Berjalan Sukses!"}

@app.post("/predict")
async def predict_video(video: UploadFile = File(...)):
    if deepfake_model is None:
        return {"status": "error", "message": f"Model gagal dimuat. Detail Error: {model_error_msg}"}

    # 1. Simpan video sementara
    temp_video_path = f"temp_{video.filename}"
    with open(temp_video_path, "wb") as buffer:
        buffer.write(await video.read())
    
    print(f"Menerima video: {video.filename}, mulai memproses...")
    start_time = time.time()

    # 2. Ekstraksi 30 Frame
    cap = cv2.VideoCapture(temp_video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames < 30:
        cap.release()
        os.remove(temp_video_path)
        return {"status": "error", "message": f"Video terlalu pendek. Hanya punya {total_frames} frame."}

    interval = total_frames // 30
    frames_to_process = []
    
    # Ambil 30 frame secara merata
    for i in range(30):
        frame_id = i * interval
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if ret:
            # OpenCV menggunakan BGR, kita ubah ke RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames_to_process.append(frame_rgb)
    
    cap.release()
    os.remove(temp_video_path) # Hapus video sementara
    
    # 3. Deteksi dan Pemotongan Wajah (Dengan Mekanisme Backfill)
    face_sequence = []
    last_valid_face = None
    pending_frames = 0
    total_score = 0.0
    valid_frames_count = 0
    
    for idx, frame in enumerate(frames_to_process):
        bboxes, kpss = face_app.detect(frame, max_num=1)
        
        has_face = bboxes is not None and len(bboxes) > 0
        if has_face:
            score = float(bboxes[0][4])
            total_score += score
            valid_frames_count += 1
            print(f"[DEBUG] Wajah terdeteksi dengan skor: {score:.4f}")
            
        if has_face and float(bboxes[0][4]) >= 0.75:
            # Ambil wajah dengan confidence tertinggi yang memenuhi threshold
            # Threshold individu 75% aman untuk wajah manusia, sedangkan filter hewan diatasi oleh Average Score
            bbox = bboxes[0][:4].astype(int)
            x1, y1, x2, y2 = bbox
            
            # Tambahkan margin 10% sesuai dengan preprocessing training (fcm10)
            margin_x = int((x2 - x1) * 0.10)
            margin_y = int((y2 - y1) * 0.10)
            
            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(frame.shape[1], x2 + margin_x)
            y2 = min(frame.shape[0], y2 + margin_y)
            
            # Potong wajah dengan margin 10%
            cropped_face = frame[y1:y2, x1:x2]
            
            # Normalisasi ukuran ke 299x299
            resized_face = cv2.resize(cropped_face, (299, 299))
            
            last_valid_face = resized_face
            
            # Jika ada frame sebelumnya yang gagal, kita isi dengan wajah ini (Backfill)
            while pending_frames > 0:
                face_sequence.append(resized_face)
                pending_frames -= 1
                
            face_sequence.append(resized_face)
        else:
            if last_valid_face is not None:
                # Jika gagal tapi sudah punya wajah sebelumnya, gunakan wajah sebelumnya
                face_sequence.append(last_valid_face)
            else:
                # Jika gagal dari frame awal, biarkan pending
                pending_frames += 1
                
    # Jika seluruh 30 frame gagal mendeteksi wajah sama sekali
    if len(face_sequence) < 30:
        return {"status": "error", "message": "Gagal menemukan wajah di dalam video."}
        
    # [OOC FILTER] Cek Konsistensi Skor (Average Score)
    if valid_frames_count > 0:
        avg_score = total_score / valid_frames_count
        print(f"[DEBUG] Rata-rata skor wajah di video ini: {avg_score:.4f}")
        # Monyet memiliki rata-rata skor ~0.68. Manusia asli rata-rata >0.90.
        if avg_score < 0.75:
            return {"status": "error", "message": "Sistem OOC Aktif: Objek menyerupai hewan atau tidak valid (Skor rata-rata gagal mencapai standar)."}
        
    # Encode face sequence to base64 JPEGs for frontend visualization
    encoded_frames = []
    for face in face_sequence:
        # Convert RGB to BGR for cv2.imencode
        face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', face_bgr)
        jpg_as_text = base64.b64encode(buffer).decode('utf-8')
        encoded_frames.append(jpg_as_text)

    # 4. Preprocessing ke format Xception ([-1, 1])
    face_sequence_np = np.array(face_sequence, dtype=np.float32)
    face_sequence_preprocessed = (face_sequence_np / 127.5) - 1.0 # Sama dengan keras.applications.xception.preprocess_input
    
    # Bentuk dimensi menjadi (1, 25, 299, 299, 3)
    input_data = np.expand_dims(face_sequence_preprocessed, axis=0)
    
    print("Mulai Prediksi AI...")
    # 5. Prediksi menggunakan Model Deep Learning
    prediction = deepfake_model.predict(input_data)[0][0]
    
    # 6. Menentukan hasil
    if prediction >= 0.5:
        hasil_label = "FAKE"
        akurasi = float(prediction)
    else:
        hasil_label = "REAL"
        akurasi = float(1.0 - prediction)

    # 7. Grad-CAM Heatmap (jika sub-model tersedia)
    encoded_gradcam_frames = []
    gradcam_metrics_dict = None
    if conv_model is not None and pool_model is not None:
        try:
            print("Menghitung Grad-CAM heatmap...")
            heatmaps = get_all_gradcam_heatmaps(
                deepfake_model, input_data, xception_sub, conv_model, pool_model
            )
            
            # Hitung metrik kuantitatif
            face_mask = create_face_roi_mask(299)
            coverages = [compute_attention_coverage(hm, face_mask) for hm in heatmaps]
            fras = [compute_false_region_attention(hm, face_mask) for hm in heatmaps]
            intensities = [compute_avg_activation_intensity(hm, face_mask) for hm in heatmaps]
            mdr = compute_manipulation_detection_rate(heatmaps, face_mask)
            
            gradcam_metrics_dict = {
                'avg_attention_coverage': float(np.mean(coverages)),
                'avg_fra': float(np.mean(fras)),
                'avg_activation_intensity': float(np.mean(intensities)),
                'mdr': float(mdr)
            }

            # Overlay heatmap di atas frame wajah asli (belum dipreprocess)
            for i in range(len(heatmaps)):
                overlay = overlay_heatmap(face_sequence[i], heatmaps[i])
                # Encode overlay ke base64
                overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
                _, buf = cv2.imencode('.jpg', overlay_bgr)
                encoded_gradcam_frames.append(base64.b64encode(buf).decode('utf-8'))
            print("Grad-CAM beserta metrik berhasil dihitung!")
        except Exception as e:
            print(f"Grad-CAM gagal: {e}")
        
    waktu_proses = round(time.time() - start_time, 2)
    print(f"Selesai! Hasil: {hasil_label} ({akurasi:.2%}) dalam {waktu_proses} detik")
    
    return {
        "status": "success",
        "filename": video.filename,
        "prediction": hasil_label,
        "confidence": akurasi,
        "raw_probability": float(prediction),
        "message": f"Video diproses dalam {waktu_proses} detik.",
        "frames": encoded_frames,
        "gradcam_frames": encoded_gradcam_frames,
        "gradcam_metrics": gradcam_metrics_dict
    }
