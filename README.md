# Asah — Game Image Classification

Klasifikasi judul game dari screenshot menggunakan CNN/transfer learning. Proyek utama adalah **Gameplay Revisi** yang lulus review Dicoding. Eksperimen mob Minecraft disimpan terpisah. Penulis: **Dzaki Ghatfaan Abhipraya**.

## Dataset dan pembagian

Sumber: [Bingsu/Gameplay_Images](https://huggingface.co/datasets/Bingsu/Gameplay_Images), **10 kelas**, resolusi asli **640 × 360**. Empat shard dikumpulkan lalu dibagi sendiri setelah penanganan duplikat dan pengelompokan frame yang sangat mirip.

| Subset | Jumlah gambar |
|---|---:|
| Train | 7.027 |
| Validation | 1.480 |
| Test | 1.435 |
| Total unik | 9.942 |

`split_manifest.json` menyimpan pembagian aktual. ID video asal tidak tersedia, sehingga kemiripan antarvideo/sesi belum dapat dieliminasi sepenuhnya. Dataset tidak mencapai 10.000 gambar setelah deduplikasi dan resolusi sumbernya seragam.

## Model dan hasil

Model **Sequential** memuat backbone **MobileNetV2**, layer **Conv2D** dan **MaxPooling2D** secara eksplisit, GlobalAveragePooling2D, Dropout, serta Dense. Backbone dibekukan; checkpoint dipilih memakai validation. Callback dan grafik accuracy/loss tersedia di notebook.

| Subset | Accuracy |
|---|---:|
| Train | 99,99% |
| Validation | 95,68% |
| Test | 97,28% |

Sumber angka: `metrics.json`. Gap train–validation sekitar **4,31 poin persentase**; hasil tinggi tidak menjamin generalisasi ke semua gameplay baru.

## Format ekspor

```text
notebook.ipynb       # eksperimen dengan output
notebook.py          # kode notebook
download.py          # unduh dataset
saved_model/         # ekspor TensorFlow
tflite/              # model.tflite dan label.txt
tfjs_model/          # model.json dan bobot shard
metrics.json
split_manifest.json
inference_check.json
experiments/minecraft/
docs/catatan-reviewer.md
```

Input model: **RGB 96 × 96**, float32, normalisasi **[-1, 1]**. Urutan kelas mengikuti `tflite/label.txt`. Jangan memakai urutan alfabet buatan sendiri untuk membaca output.

SavedModel dan TFLite dibandingkan pada lima gambar; TFJS diuji pada dua gambar yang sama. Selisih probabilitas terbesar yang tercatat sekitar **1,2 × 10⁻⁷**. Ini pengujian sampel, bukan validasi semua input.

## Menjalankan ulang

Gunakan Python 3.12 dan environment terpisah:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps tensorflowjs==4.22.0
```

Buka `notebook.ipynb` dan jalankan dari awal. Dataset diunduh oleh `download.py` bila belum ada; bobot MobileNetV2 mungkin juga diunduh pada eksekusi pertama. Direktori `data/` dan `prepared/` tidak dimasukkan ke Git. Ekspor model kecil disertakan agar struktur dan inference dapat diperiksa.

## Eksperimen Minecraft

`experiments/minecraft/` berisi notebook crop+mask+fine-tuning dengan **6.425 gambar**, **15 kelas**, dan test accuracy **86,08%**. Data berasal dari [OlleOltorp/minecraft-mobs](https://huggingface.co/datasets/OlleOltorp/minecraft-mobs), menggunakan pembagian lokasi resmi; eksperimen ini bukan submission utama dengan split mandiri. Gap train–validation **12,99 poin** menunjukkan overfitting. Lihat README eksperimen untuk rincian dan keterbatasannya. Bobot eksperimen tidak disertakan; perlu training ulang.

## Review dan hak penggunaan

Catatan lokal reviewer tersedia di `docs/catatan-reviewer.md`; tidak mengklaim semua saran tambahan terpenuhi. Gambar game, dataset, dan backbone memiliki hak/lisensi masing-masing. Lisensi data Minecraft yang dicatat adalah **CC BY-NC 4.0**; jangan menganggap seluruh materi bebas dipakai komersial.

## Proses pengerjaan dan revisi

Dua tema dieksplorasi: pengenalan judul game dari screenshot dan pengenalan mob Minecraft. Gameplay dipilih sebagai submission utama karena hasil generalisasinya lebih baik. Eksperimen Minecraft tetap ditampilkan agar perkembangan metode crop, mask, dan fine-tuning dapat ditinjau dengan jujur.

Pada review awal, pembagian dataset bawaan dan struktur layer belum memenuhi interpretasi rubrik. Revisi utama menggabungkan data menjadi kumpulan yang dibagi sendiri, memperhatikan duplikat/frame serupa, serta menambahkan Conv2D dan pooling secara eksplisit dalam Sequential. Setelah training, hasil dievaluasi dan diekspor kembali ke tiga format, lalu inference diperiksa.

Submission Gameplay revisi dinyatakan lulus. Reviewer masih menyarankan dataset dengan lebih dari 10.000 gambar unik dan pembuktian variasi resolusi sumber. Kedua hal tersebut tidak diklaim terpenuhi oleh dataset ini. Arah berikutnya ialah evaluasi lintas video/sesi, audit kebocoran frame, dan dataset dengan variasi tampilan lebih luas.


## Penulis dan kontak

**Dzaki Ghatfaan Abhipraya**  
GitHub: [XakiTooo](https://github.com/XakiTooo)  
Email: [dghatfaan@gmail.com](mailto:dghatfaan@gmail.com)

Repositori ini mendokumentasikan proyek pembelajaran. Angka evaluasi, temuan visual, dan catatan review disajikan sesuai artefak tersimpan; materi pihak ketiga mengikuti ketentuan sumbernya.
