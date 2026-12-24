---
title: Deep Fake Detection
emoji: 📚
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: '3.12'
app_file: app.py
pinned: false
---

Deteksi awal deepfake penukaran wajah (face swap) pada video: Xception, rata-rata ciri 30 frame,
kalibrasi Platt, ambang rasio likelihood > 1, dan Grad-CAM. Salinan cadangan dari backend lokal skripsi.

- Halaman utama: teks status server (tanpa form unggah).
- `POST /predict` (multipart, field `video`): API yang dipanggil aplikasi mobile.
- `GET /health`: status server dan model.
