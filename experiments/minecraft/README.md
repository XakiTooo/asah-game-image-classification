# Klasifikasi Mob Minecraft dengan Mask

Sumber gambar [dataset OlleOltorp/minecraft-mobs](https://huggingface.co/datasets/OlleOltorp/minecraft-mobs).
Split resmi memisahkan lokasi. Bounding box dan mask resmi dipakai untuk menutup latar. Input model memerlukan crop dan mask. Data CC BY-NC 4.0. Gambar sumber 1280×720.

| Data | Jumlah |
|---|---:|
| Gambar setelah penyaringan | 6425 |
| Kelas | 15 |
| Train | 3421 |
| Validation | 1517 |
| Test | 1487 |

| Metrik | Hasil |
|---|---:|
| Akurasi training | 100.00% |
| Akurasi validation | 87.01% |
| Akurasi testing | 86.08% |
| Gap training–validation | 12.99 poin |

Indikasi overfitting: gap train–validation minimal 5 poin persentase.

- Training dan testing minimal 85%: tercapai.
- Training dan testing minimal 95%: belum tercapai.
- Data setelah penyaringan minimal 10.000 gambar: belum tercapai.
- Resolusi gambar sumber beragam: tidak.

## Perbandingan eksperimen Minecraft

| Percobaan | Training | Validation | Testing |
|---|---:|---:|---:|
| Crop awal | 98.25% | 77.19% | 75.99% |
| Crop dengan fine-tuning | 100.00% | 80.69% | 80.56% |
| Crop dengan mask | 100.00% | 85.63% | 84.33% |
| Crop dengan mask dan fine-tuning | 100.00% | 87.01% | 86.08% |

Lokasi dan kelas sama pada empat percobaan. Konfigurasi dipilih dari validation. Test yang sama dipakai untuk perbandingan, sehingga hasil ini belum merupakan pengukuran pada kumpulan lokasi baru setelah seluruh eksperimen.

Notebook berisi riwayat pelatihan, plot, confusion matrix, contoh kesalahan,
dan prediksi TFLite. Bobot SavedModel, TFLite, dan TFJS diuji dengan input yang sama.
Input model berupa gambar RGB 96×96 dengan piksel float32 yang dinormalisasi
menjadi [-1, 1]. Urutan kelas ada di tflite/label.txt.

Untuk menjalankan ulang dengan Python 3.12, pasang requirements.txt dan
konverter Layers dengan `python -m pip install --no-deps tensorflowjs==4.22.0`.
Jalankan `python download.py minecraft` lalu `python prepare.py minecraft_masked` dari folder
ini. Notebook dapat dijalankan setelah data disiapkan. Unduhan bobot awal
MobileNetV2 mungkin diperlukan pada eksekusi pertama.
