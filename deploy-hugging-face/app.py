# Hugging Face Space (cadangan online) untuk aplikasi deteksi deepfake skripsi.
# - API /predict sama dengan backend lokal (dipanggil aplikasi mobile / APK).
# - Halaman utama hanya teks status server (Space bertipe Gradio wajib punya aplikasi Gradio di halaman utama).
# Model dijalankan di CPU; GPU ZeroGPU tidak dipakai karena model memakai TensorFlow.
try:
    import spaces  # tersedia di Space ZeroGPU; harus diimpor paling awal

    @spaces.GPU
    def _gpu_tidak_dipakai():
        """Fungsi kosong: Space ZeroGPU mensyaratkan minimal satu fungsi @spaces.GPU."""
        return None
except ImportError:  # dijalankan di laptop tanpa paket spaces
    spaces = None

import os

import gradio as gr

from deteksi import app as api, deepfake_model, MODEL_PATH

STATUS = "aktif, model siap" if deepfake_model is not None else "aktif, tetapi model GAGAL dimuat"

with gr.Blocks(title="Server API Deteksi Deepfake") as demo:
    gr.Markdown(
        "# Server API Deteksi Deepfake\n"
        f"**Status:** {STATUS}  \n"
        f"**Model:** `{os.path.basename(MODEL_PATH)}`\n\n"
        "Server ini hanya melayani API untuk aplikasi mobile.\n\n"
        "| Endpoint | Metode | Keterangan |\n"
        "|---|---|---|\n"
        "| `/predict` | POST (multipart, field `video`) | Deteksi satu video |\n"
        "| `/predict_async` | POST (multipart, field `video`) | Mulai deteksi, kembalikan `job_id` |\n"
        "| `/progress/{job_id}` | GET | Kemajuan sebenarnya dan hasil bila selesai |\n"
        "| `/health` | GET | Status server dan model |\n"
    )

if __name__ == "__main__":
    # Server dijalankan oleh Gradio (di Space ZeroGPU port 7860 dikelola Gradio/spaces),
    # lalu rute API /predict dan /health dari deteksi.py ditempelkan di depan rute Gradio.
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), prevent_thread_lock=True, ssr_mode=False)
    rute_api = [r for r in api.routes if getattr(r, "path", "") in ("/predict", "/health", "/predict_async", "/progress/{job_id}")]
    for rute in reversed(rute_api):
        demo.app.router.routes.insert(0, rute)
    print("[OK] Rute API ditambahkan:", [r.path for r in rute_api])
    demo.block_thread()
