# Pose Detection Web App

Aplikasi web deteksi gerakan pose olahraga secara real-time di browser menggunakan **MediaPipe Pose Landmarker Lite** (`models/pose_landmarker_lite.task`) dan model klasifikasi **KNN** (`k = 5`, 110 fitur) yang dimuat dari `model/acuan.bin`, `model/label.bin`, dan `model/meta.json`.

## Fitur Utama

- Deteksi landmark tubuh real-time langsung di browser tanpa server backend.
- Klasifikasi 10 gerakan olahraga menggunakan KNN berbasis fitur pose.
- Tampilan antarmuka responsif untuk webcam desktop maupun perangkat mobile.

## Kelas Gerakan yang Didukung (10 Kelas)

- `chest_expansions`
- `dance_brazil`
- `high_knees`
- `jumping_jack`
- `knee_to_elbow_jump`
- `side_jump`
- `skater_jump`
- `squat_jump`
- `squat_to_punch`
- `torso_twist`

## Struktur Proyek

```text
Pose-Detection/
├── index.html                        # Antarmuka utama kamera & canvas
├── app.js                            # Kontrol UI dan aliran kamera
├── engine.js                         # Ekstraksi landmark MediaPipe & inferensi KNN
├── model/
│   ├── acuan.bin                     # Data vektor acuan KNN
│   ├── label.bin                     # Label kelas acuan
│   └── meta.json                     # Parameter normalisasi & daftar kelas
└── models/
    └── pose_landmarker_lite.task     # Model MediaPipe Pose Landmarker Lite
```

## Cara Menjalankan

1. Jalankan local HTTP server di direktori proyek (misalnya menggunakan `npx serve .`, `python -m http.server`, atau ekstensi Live Server di VS Code).
2. Buka `index.html` melalui browser dan izinkan akses kamera.
3. Berdiri sekitar 2–3 meter dari kamera hingga seluruh tubuh terlihat di layar.