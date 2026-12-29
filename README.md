# LaundryVision

Tugas Machine Learning: object detection simbol perawatan pakaian menggunakan YOLO11. Sistem menampilkan bounding box, nama simbol, dan nilai confidence dari foto label pakaian. Hasil deteksi juga bisa dicoba lewat kamera HP menggunakan Gradio.

## Dataset

Data berasal dari pengumpulan kelas (21 ZIP). Setelah digabung dan dicek, terdapat 219 gambar dengan 28 kelas referensi. Penomoran kelas disesuaikan ke format YOLO (0–27).

| Split | Gambar |
|---|---:|
| Train | 150 |
| Validation | 38 |
| Test | 31 |
| Total | 219 |

Data dibagi berdasarkan peserta agar gambar dari peserta yang sama tidak masuk ke split yang berbeda. Validasi menggunakan holdout, bukan K-Fold.

[Download dataset v1 (73,8 MB)](https://github.com/Sereivyne/LaundryVision/releases/tag/dataset-v1)

### Preprocessing

- Menggabungkan ZIP dan mencocokkan gambar dengan anotasinya.
- Menyamakan ID kelas sesuai referensi dosen.
- Mengubah gambar ke RGB, memperbaiki orientasi EXIF, dan resize maksimal 1600 piksel pada sisi terpanjang tanpa mengubah rasio gambar.
- Mengubah anotasi polygon menjadi bounding box dan membuang anotasi yang rusak atau duplikat.
- Membagi data train, validation, dan test berdasarkan peserta.

Kode preprocessing: [prepare_dataset.py](src/prepare_dataset.py).

Pada dataset v2, satu anotasi setrika tiga titik dikoreksi dan satu anotasi dry clean P yang tidak ada dalam daftar kelas dihapus. Gambar tetap dipakai sebagai background. Jumlah bounding box berubah dari 677 menjadi 676. Pembagian data tetap sama.

### Struktur dataset

```text
dataset_laundry_yolo/
├── images/
├── labels/
├── train.txt
├── val.txt
├── test.txt
├── data.yaml
├── class_mapping.csv
├── class_counts.csv
├── manifest.csv
├── source_mapping.csv
├── audit_issues.csv
└── summary.json
```

Nama file gambar dan label dibuat sama. Daftar gambar tiap split disimpan dalam file TXT supaya gambar tidak perlu digandakan. Format label: `class_id x_center y_center width height` (koordinat 0–1).

## Training

| Model | Dataset | Max epoch | Batch | Image size |
|---|---|---:|---:|---:|
| YOLO11n V1 | v1 | 80 | 8 | 960 |
| YOLO11s V2 | v2 | 80 | 4 | 960 |
| YOLO11s V3 | v2 + 40 gambar augmentasi training | 80 | 4 | 960 |

Model dilatih melalui transfer learning dari pretrained COCO, optimizer AdamW, learning rate 0.001, patience 20, seed 42 dan fine-tuning seluruh layer. V1 dan V2 memakai rotasi ±12°, HSV value 0.30, translasi, scale dan mosaic. Flip dinonaktifkan.

### Percobaan V3

V2 masih kesulitan mendeteksi simbol pada label hitam dan miring. Pada V3, rotasi ditingkatkan menjadi ±45°, HSV value menjadi 0.45, dan ditambahkan 40 gambar training dengan grayscale inversion. Anotasinya tetap sama karena hanya warna yang berubah. Validation dan test tidak diubah.

## Hasil evaluasi

| Model | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| YOLO11n V1 | Validation | 0.5699 | 0.3206 | 0.3513 | 0.1688 |
| YOLO11s V2 | Validation | 0.6308 | 0.3826 | 0.3872 | 0.1953 |
| YOLO11s V3 | Validation | 0.6728 | 0.3911 | 0.4367 | 0.2013 |
| YOLO11n V1 | Test | 0.8300 | 0.5591 | 0.5286 | 0.3309 |
| YOLO11s V2 | Test | 0.8942 | 0.4886 | 0.4970 | 0.3070 |
| YOLO11s V3 | Test | 0.6881 | 0.5087 | 0.5403 | 0.3681 |

V3 dipilih untuk interface karena seluruh metrik validation meningkat dan mAP test lebih tinggi. Precision test V3 turun dibandingkan V2, sehingga V3 bukan model yang unggul pada setiap metrik. V2 tetap disimpan sebagai pembanding. Data test telah dilihat pada percobaan sebelumnya sehingga hasilnya bukan evaluasi independen yang sepenuhnya belum pernah dilihat.

### Uji gambar di luar dataset

Pada 12 gambar eksternal, V2 menghasilkan 39 deteksi dan V3 menghasilkan 43 deteksi. Pada foto label hitam miring yang sebelumnya tidak terdeteksi, V3 berhasil mendeteksi tiga simbol. Masih terdapat kesalahan klasifikasi suhu dan titik setrika. Jumlah bounding box bukan jumlah prediksi benar; uji ini bersifat kualitatif. Beberapa foto memperlihatkan label yang sama dengan jarak berbeda.

- [Metrik evaluasi](results/metrics.csv)
- [Confusion matrix dan grafik baseline](results/baseline)
- [Uji eksternal V1–V2](results/external)
- [Ringkasan uji eksternal V2–V3](results/external_v3_summary.csv)
- [Hasil lengkap uji eksternal V2–V3](results/external_v3.zip)

Interface memakai confidence 0.25 dan class-agnostic NMS IoU 0.40. Suhu pada simbol titik ditampilkan sebagai padanan sekitar 30°C, 40°C dan 50°C berdasarkan [tabel ASTM/FTC](https://www.ftc.gov/system/files/documents/rules/care-labeling-textile-wearing-apparel-certain-piece-goods/astm_care_symbols_chart.pdf). ID kelas tidak berubah. Prediksi perlu diperiksa kembali pada label asli.

## Cara menjalankan

- Notebook: [laundry_detection.ipynb](notebooks/laundry_detection.ipynb)
- Model final: [best_v3.pt](models/best_v3.pt); V2: [best.pt](models/best.pt)
- Python: 3.11+

**Interface Gradio**

```bash
pip install -r requirements.txt
python -m src.app
```

**Akses dari HP** (link sementara)

```bash
python -m src.app --share
```

**Prediksi gambar**

```bash
python -m src.predict --source foto.jpg
```

### Training ulang

Dari ZIP mentah kelas:

```bash
python -m src.prepare_dataset "path/to/Dataset MLL" data/v1
```

Jika memakai ZIP dataset dari Releases, ekstrak folder dataset sebagai `data/v1`, lalu jalankan:

```bash
python -m src.data data/v1 data/v2
python -m src.train --dataset data/v1 --output runs/yolo11n --model yolo11n
python -m src.train --dataset data/v2 --output runs/yolo11s --model yolo11s
python -m src.train_v3 --dataset data/v2 --output runs/yolo11s_v3
```

GPU CUDA disarankan untuk training. Hasil training ulang mungkin berbeda sedikit.

## Struktur folder project

```text
LaundryVision/
├── models/       # Bobot model
├── notebooks/    # Notebook Colab
├── results/      # Hasil evaluasi
├── src/          # Source code
├── README.md
└── requirements.txt
```

Dataset kelas disimpan pada Release privat untuk tugas kuliah. Referensi: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [format dataset YOLO](https://docs.ultralytics.com/datasets/detect/), [Gradio](https://www.gradio.app/). Bobot dan dependensi mengikuti lisensi Ultralytics.
