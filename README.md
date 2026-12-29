# LaundryVision

Deteksi simbol perawatan pakaian menggunakan YOLO11. Model menerima foto label dan menampilkan bounding box, jenis simbol, serta confidence. Antarmuka Gradio dapat dibuka melalui browser HP untuk mengambil foto dari kamera atau galeri.

## Dataset

Dataset berasal dari pengumpulan kelas PML 2026. Sebanyak 21 ZIP digabung, kemudian ID lokal dipetakan ke 28 kelas referensi (ID YOLO 0–27). Foto RGB disimpan dengan sisi terpanjang maksimal 1600 px. File anotasi menggunakan format `class_id x_center y_center width height` ternormalisasi.

| Split | Citra |
|---|---:|
| Train | 150 |
| Validation | 38 |
| Test | 31 |
| Total | 219 |

Pemisahan berdasarkan sumber mahasiswa, bukan acak per citra, agar data satu peserta tidak muncul pada lebih dari satu split. Eksperimen menggunakan holdout validation (tanpa K-fold). Dataset v1 memiliki 677 box. Pada v2, satu anotasi setrika tiga titik diperbaiki dan satu anotasi dry-clean P dihapus (gambar dipertahankan sebagai background); totalnya 676 box.

Dataset kelas tidak disertakan dalam repository. Letakkan ZIP atau folder dataset yang telah dipersiapkan secara lokal di `data/`.

## Eksperimen

| Model | Dataset | Epoch maksimum | Batch | Ukuran input |
|---|---|---:|---:|---:|
| YOLO11n | v1 | 80 | 8 | 960 |
| YOLO11s | v2 | 80 (berhenti pada 73; terbaik 53) | 4 | 960 |

Kedua model diinisialisasi dengan bobot pretrained COCO dan fine-tune seluruh layer menggunakan AdamW, LR 0.001, early stopping 20, augmentasi warna, rotasi ringan, translasi, scale dan mosaic. Flip dinonaktifkan. Training dilakukan pada Tesla T4 dengan Ultralytics 8.4.265.

### Hasil

| Model | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| YOLO11n | Val | 0.5699 | 0.3206 | 0.3513 | 0.1688 |
| YOLO11s | Val | 0.6308 | 0.3826 | 0.3872 | 0.1953 |
| YOLO11n | Test | 0.8300 | 0.5591 | 0.5286 | 0.3309 |
| YOLO11s | Test | 0.8942 | 0.4886 | 0.4970 | 0.3070 |

YOLO11s dipilih berdasarkan validation mAP50-95. Precision pada test lebih tinggi, tetapi recall dan mAP test lebih rendah daripada YOLO11n. Perubahan arsitektur, batch, dan anotasi terjadi bersamaan; pengaruh tiap faktor tidak dapat diisolasi. Test yang sudah diperiksa sebelum eksperimen kedua merupakan keterbatasan protokol eksperimen, bukan estimasi independen yang benar-benar tak tersentuh.

Hasil pada lima foto eksternal tersedia di `results/external/`. Confidence 0.25, class-agnostic NMS dengan IoU 0.40 dipakai dalam demo setelah pengamatan duplikasi pada foto eksternal, sehingga pengujian tersebut bersifat kualitatif. Model belum konsisten membedakan suhu dan titik pada setrika; kedua model gagal pada salah satu foto label miring gelap. Lima dari 28 kelas tidak memiliki contoh, dan hanya 12 kelas hadir pada test. Jangan gunakan prediksi sebagai pengganti membaca label asli.

## Cara menjalankan

Python 3.11+ dan GPU CUDA disarankan untuk training. Inferensi dapat dijalankan pada CPU.

```bash
pip install -r requirements.txt
python -m src.app
```

Buka URL lokal yang tercetak. Untuk uji kamera dari HP (link sementara yang dapat diakses pihak yang mengetahui URL):

```bash
python -m src.app --share
```

Prediksi foto tanpa membuka interface:

```bash
python -m src.predict --source foto.jpg
```

### Reproduksi training

Dari ZIP mentah kelas:

```bash
python -m src.prepare_dataset "path/to/Dataset MLL" data/v1
python -m src.data data/v1 data/v2
python -m src.train --dataset data/v1 --output runs/yolo11n --model yolo11n
python -m src.train --dataset data/v2 --output runs/yolo11s --model yolo11s
python -m src.evaluate --weights runs/yolo11s/best.pt --dataset data/v2 --output runs/yolo11s_eval
```

Alternatif: ekstrak ZIP dataset yang sudah dipersiapkan ke data/v1, lalu mulai dari perintah kedua. Notebook di `notebooks/laundry_detection.ipynb` berisi alur Colab yang lebih singkat. Hasil numerik asli disimpan pada `results/metrics.csv`; reproduksi dapat menghasilkan nilai sedikit berbeda karena lingkungan pelatihan.

## Struktur

```text
src/        preprocessing, training, evaluation, prediction, interface
notebooks/  notebook untuk reproduksi dan demo
models/     bobot YOLO11s final
results/    metrik, grafik baseline dan contoh eksternal
```

Referensi: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [Ultralytics detection datasets](https://docs.ultralytics.com/datasets/detect/), [Gradio](https://www.gradio.app/). Bobot dan dependensi Ultralytics mengikuti ketentuan lisensi upstream. Foto eksternal digunakan untuk evaluasi pembelajaran; repository ditujukan kepada dosen.
