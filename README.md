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
| YOLO11n | v1 | 80 | 8 | 960 |
| YOLO11s | v2 | 80 | 4 | 960 |

YOLO11n digunakan sebagai percobaan awal karena lebih ringan. Setelah itu dicoba YOLO11s karena kapasitas model lebih besar, terutama untuk membedakan simbol yang mirip.

Training di Google Colab menggunakan GPU Tesla T4, Ultralytics 8.4.265, pretrained COCO, optimizer AdamW, learning rate 0.001, dan patience 20. Seluruh layer di-fine-tune. Augmentasi: warna, rotasi ringan, translasi, scale, dan mosaic. Flip dinonaktifkan agar orientasi simbol tidak berubah. YOLO11s berhenti pada epoch 73 (best epoch 53).

## Hasil evaluasi

| Model | Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|
| YOLO11n | Validation | 0.5699 | 0.3206 | 0.3513 | 0.1688 |
| YOLO11s | Validation | 0.6308 | 0.3826 | 0.3872 | 0.1953 |
| YOLO11n | Test | 0.8300 | 0.5591 | 0.5286 | 0.3309 |
| YOLO11s | Test | 0.8942 | 0.4886 | 0.4970 | 0.3070 |

YOLO11s dipilih untuk demo karena mAP50-95 pada validation lebih tinggi. Pada test, precision meningkat tetapi recall dan mAP turun dibandingkan YOLO11n. Perubahan model, batch, dan anotasi dilakukan bersamaan, jadi belum bisa diketahui mana yang paling berpengaruh. Hasil test juga sudah dilihat sebelum percobaan kedua.

### Uji gambar di luar dataset

Dari lima foto yang dicoba, masih ada simbol yang salah kelas atau tidak terdeteksi. Contohnya suhu cuci 30°C dan 40°C, serta jumlah titik pada setrika. Kedua model gagal mendeteksi simbol pada satu foto label gelap yang miring.

Untuk demo digunakan confidence 0.25 dan class-agnostic NMS IoU 0.40. Uji eksternal bersifat kualitatif. Dari 28 kelas, lima kelas belum punya contoh, dan hanya 12 kelas muncul pada test. Hasil deteksi tetap perlu dibandingkan dengan label aslinya.

- [Metrik evaluasi](results/metrics.csv)
- [Confusion matrix dan grafik](results/baseline/)
- [Hasil uji eksternal](results/external/)

## Cara menjalankan

- Notebook: [laundry_detection.ipynb](notebooks/laundry_detection.ipynb)
- Model final: [best.pt](models/best.pt)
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
python -m src.evaluate --weights runs/yolo11s/best.pt --dataset data/v2 --output runs/yolo11s_eval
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
