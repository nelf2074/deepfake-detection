# Deteksi Awal Deepfake Face-Swap

Kode aplikasi untuk skripsi saya di Teknik Informatika UIR: *Implementasi Deteksi Manipulasi Wajah pada Video Deepfake Menggunakan Arsitektur Xception dengan Fitur Grad-CAM*.

Aplikasinya menerima satu video, mengambil 30 frame, lalu memberi tahu apakah video itu kemungkinan asli atau hasil penukaran wajah. Hasilnya disertai peta panas Grad-CAM supaya terlihat bagian wajah mana yang membuat model curiga. Ini alat bantu deteksi awal, bukan bukti forensik. Modelnya hanya dilatih dan diuji pada penukaran wajah dari dataset Celeb-DF++.

## Cara kerjanya

1. 30 frame diambil merata dari video.
2. Wajah dideteksi dan dipotong dengan SCRFD (InsightFace), ukuran 299 x 299.
3. Xception pre-trained ImageNet (27 lapisan teratas dilatih ulang) mengekstrak ciri tiap frame. Ke-30 ciri dirata-ratakan jadi satu vektor, lalu satu lapisan Dense memberi skor.
4. Skor dikalibrasi dengan Platt scaling, lalu diubah menjadi rasio likelihood (LR). Video dinilai palsu kalau LR > 1, yaitu skor terkalibrasi di atas 0,7809.
5. Grad-CAM dihitung untuk tiap frame dan dibatasi pada area wajah (mask dari 106 titik landmark).

Hasil pada data testing (461 video): AUC 0,9685, akurasi seimbang 0,9217 pada ambang LR > 1. Model paling sulit pada metode Celeb-DF-v2 dan hanya diuji pada delapan metode penukaran wajah di dataset itu. Hasil pada dataset atau jenis manipulasi lain tidak dijamin.

## Isi folder

| Folder | Isi |
|---|---|
| `backend/` | Server FastAPI. Endpoint utama `POST /predict` (field `video`). |
| `frontend/` | Aplikasi React Native (Expo). |
| `models/` | Model Xception hasil pelatihan (`.keras`) dan model landmark `2d106det.onnx`. |
| `Face-Detection/` | Model SCRFD (`scrfd_10g_bnkps.onnx`). |
| `deploy-hugging-face/` | Salinan backend untuk Hugging Face Space, plus `frontend_apk/` untuk build APK yang memanggil Space itu. |

File model besar disimpan dengan Git LFS, jadi jalankan `git lfs install` sebelum clone.

## Menjalankan

Backend (Python 3.12, TensorFlow jalan di CPU):

```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Satu video sekitar satu menit di laptop tanpa GPU, sebagian besar waktunya untuk Grad-CAM.

Frontend:

```powershell
cd frontend
npm install
```

Buat file `.env` di folder `frontend` berisi alamat backend, lalu jalankan Expo:

```
EXPO_PUBLIC_API_URL=http://IP-LAPTOP:8000
```

```powershell
npx expo start
```

Buka lewat Expo Go di HP yang satu jaringan dengan laptop. Kalau HP tersambung lewat kabel USB, `adb reverse tcp:8000 tcp:8000` dan `adb reverse tcp:8081 tcp:8081` lalu pakai `http://127.0.0.1:8000` sebagai alamat backend.

## Catatan

- Video ditolak kalau kurang dari 30 frame atau ada frame yang wajahnya tidak terdeteksi.
- Tampilan LR memakai skala empat tingkat (lemah, sedang, cukup kuat, kuat) mengikuti Aggadi dkk. (2025). Angka di atas 10.000 ditampilkan sebagai "> 10.000".
- Dataset dan notebook pelatihan tidak ada di repo ini.
