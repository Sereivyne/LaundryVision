# LaundryVision

Project ini dibuat untuk tugas mata kuliah Machine Learning, dengan topik object detection pada simbol perawatan pakaian. Model yang digunakan adalah YOLO11. Dari foto label pakaian, sistem akan mendeteksi simbol dan menampilkan arti serta confidence hasil prediksinya.

Selain pengujian di Google Colab, ada juga interface Gradio yang bisa dibuka lewat HP untuk mengambil foto dari kamera atau memilih foto dari galeri.

## Dataset

Dataset yang digunakan berasal dari hasil pengumpulan data di kelas. Awalnya data masih terpisah dalam 21 file ZIP milik masing-masing mahasiswa. Data tersebut digabung, lalu penomoran kelas disesuaikan dengan referensi dosen menjadi ID 0–27 agar sesuai dengan format YOLO.

Gambar diubah ke RGB dan ukuran sisi terpanjang dibatasi 1600 piksel. Anotasi menggunakan format YOLO: `class_id x_center y_center width height` dengan koordinat yang dinormalisasi.

| Pembagian data | Jumlah gambar |
| --- | ---: |
| Train | 150 |
| Validation | 38 |
| Test | 31 |
| Total | 219 |

Pembagian data dilakukan berdasarkan sumber mahasiswa supaya foto dari mahasiswa yang sama tidak tersebar ke beberapa split. Pada project ini digunakan holdout validation, bukan K-Fold. Awalnya terdapat 677 bounding box. Setelah mengecek anotasi, satu kelas setrika tiga titik diperbaiki dan satu anotasi dry clean P yang tidak sesuai daftar kelas dihapus. Gambar tetap disimpan sebagai background, sehingga dataset v2 berisi 676 bounding box.

### File dataset

[Download dataset_laundry_yolo.zip](https://github.com/Sereivyne/LaundryVision/releases/tag/dataset-v1) (73,8 MB).

```text
dataset_laundry_yolo/
├── images/          # 219 foto
├── labels/          # Anotasi YOLO dengan nama yang sesuai gambar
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

Daftar train, val, dan test disimpan sebagai file TXT, jadi gambar tidak perlu digandakan ke tiga folder terpisah.

### Preprocessing

- Gabungkan 21 ZIP, cocokkan gambar dengan anotasi TXT atau NDJSON.
- Samakan ID kelas sesuai referensi dosen, lalu ubah ke indeks 0–27.
- Ubah gambar ke RGB, koreksi orientasi EXIF, dan resize sisi terpanjang maksimal 1600 piksel tanpa mengubah rasio.
- Ubah anotasi polygon menjadi bounding box dan bersihkan anotasi kosong, duplikat, atau bermasalah.
- Pisahkan data menurut peserta (150/38/31 gambar), lalu buat file daftar split dan data.yaml.
- Buat dataset v2 dari v1 dengan memperbaiki dua anotasi training.

Kode: [prepare_dataset.py](src/prepare_dataset.py) dan [data.py](src/data.py).

Dataset di Release adalah v1; ekstrak dan letakkan sebagai data/v1 untuk menjalankan training ulang. Dataset mentah kelas tidak diunggah.

## Training model

Training pertama menggunakan YOLO11n sebagai baseline. Setelah melihat hasilnya, percobaan dilanjutkan menggunakan YOLO11s dengan dataset v2 karena model ini memiliki kapasitas lebih besar untuk mempelajari simbol yang bentuknya hampir sama.

| Model | Dataset | Epoch | Batch | Image size |
| --- | --- | ---: | ---: | ---: |
| YOLO11n | v1 | 80 | 8 | 960 |
| YOLO11s | v2 | 80 | 4 | 960 |

Kedua model menggunakan transfer learning dari bobot pretrained COCO, lalu seluruh layer dilatih kembali menggunakan AdamW, learning rate 0.001, dan patience 20. Augmentasi yang digunakan mencakup perubahan warna, rotasi ringan, translasi, scale, dan mosaic. Flip tidak digunakan karena dapat mengubah orientasi simbol. Training dilakukan di Google Colab dengan GPU Tesla T4 dan Ultralytics 8.4.265. YOLO11s berhenti pada epoch 73, dengan bobot terbaik pada epoch 53.

## Hasil evaluasi

| Model | Split | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: |
| YOLO11n | Validation | 0.5699 | 0.3206 | 0.3513 | 0.1688 |
| YOLO11s | Validation | 0.6308 | 0.3826 | 0.3872 | 0.1953 |
| YOLO11n | Test | 0.8300 | 0.5591 | 0.5286 | 0.3309 |
| YOLO11s | Test | 0.8942 | 0.4886 | 0.4970 | 0.3070 |

YOLO11s dipilih untuk interface karena hasil validation mAP50-95 lebih baik. Namun pada data test, YOLO11s memiliki precision yang lebih tinggi, sedangkan recall dan mAP masih lebih rendah dibandingkan YOLO11n. Karena model, batch, dan anotasi berubah bersamaan, belum bisa dipastikan faktor mana yang paling berpengaruh. Data test juga sudah diperiksa sebelum percobaan kedua, sehingga hasilnya perlu dibaca dengan batasan tersebut.

### Pengujian gambar di luar dataset

Kedua model juga dicoba pada lima gambar lain. Hasilnya masih bervariasi. Beberapa simbol berhasil terdeteksi, tetapi model masih sering tertukar antara suhu cuci 30°C dan 40°C serta simbol setrika dengan jumlah titik berbeda. Pada satu foto label berwarna gelap dan miring, keduanya tidak berhasil mendeteksi simbol.

Untuk demo, confidence threshold diatur ke 0.25 dan class-agnostic NMS menggunakan IoU 0.40 untuk mengurangi bounding box ganda. Pengujian eksternal ini bersifat kualitatif. Dari 28 kelas, lima kelas belum memiliki contoh dan hanya 12 kelas muncul pada data test. Jadi hasil prediksi masih perlu dibandingkan dengan label asli.

- [Grafik dan confusion matrix baseline](results/baseline/)
- [Hasil pengujian eksternal](results/external/)
- [Tabel metrik](results/metrics.csv)

## Cara menjalankan

- Notebook: [laundry_detection.ipynb](notebooks/laundry_detection.ipynb)
- Model: [best.pt](models/best.pt)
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

```bash
python -m src.prepare_dataset "path/to/Dataset MLL" data/v1
python -m src.data data/v1 data/v2
python -m src.train --dataset data/v1 --output runs/yolo11n --model yolo11n
python -m src.train --dataset data/v2 --output runs/yolo11s --model yolo11s
python -m src.evaluate --weights runs/yolo11s/best.pt --dataset data/v2 --output runs/yolo11s_eval
```

Dataset siap pakai: mulai dari perintah kedua. GPU CUDA disarankan.

## Struktur folder

```text
LaundryVision/
├── models/       # Bobot model final
├── notebooks/    # Notebook Colab
├── results/      # Hasil evaluasi
├── src/          # Kode preprocessing, training, evaluasi dan interface
├── README.md
└── requirements.txt
```

Referensi: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [format dataset YOLO](https://docs.ultralytics.com/datasets/detect/), dan [Gradio](https://www.gradio.app/). Bobot dan dependensi mengikuti lisensi Ultralytics. Foto eksternal digunakan untuk keperluan evaluasi tugas kuliah.
