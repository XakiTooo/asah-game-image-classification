# Catatan reviewer Proyek Klasifikasi Gambar

Submission revisi Gameplay dinyatakan lulus. Reviewer mengakui penggunaan callback, akurasi training dan testing minimal 95%, lebih dari tiga kelas, dan bukti inferensi dari model ekspor. Hasil revisi adalah 99,99% training, 95,68% validation, dan 97,28% testing.

## Sebelum memilih dataset

- Untuk mengejar semua saran tambahan, pilih dataset dengan lebih dari 10.000 gambar unik yang benar-benar dipakai setelah penyaringan. Gameplay menyisakan 9.942 gambar setelah duplikat dibuang.
- Periksa ukuran gambar sumber sebelum resize. Tampilkan beberapa gambar beserta ukuran aslinya dan plot distribusi resolusi. Dataset Gameplay berukuran seragam 640 × 360 piksel.
- Periksa apakah beberapa gambar berasal dari video, sesi, atau objek yang sama. Bila identitas sumber tersedia, pisahkan berdasarkan kelompok itu agar hasil testing lebih representatif.

## Saat mengerjakan notebook

- Tampilkan pembagian train, validation, dan test yang dibuat sendiri langsung di notebook, beserta jumlah gambar per kelas dan pemeriksaan tumpang tindih.
- Tampilkan Conv2D dan MaxPooling2D atau AveragePooling2D langsung di model Sequential, termasuk ketika memakai backbone pretrained.
- Pisahkan tahap persiapan, training, evaluasi, ekspor, dan inferensi ke cell yang mudah dibaca. Jalankan ulang notebook secara berurutan setelah perubahan dan perbarui angka serta interpretasinya.
- Gunakan callback, plot akurasi dan loss, dan analisis salah klasifikasi. Coba MixUp, CutMix, atau Random Erasing hanya pada data training bila relevan. Gunakan validation untuk menilai dampaknya dan untuk tuning dengan Optuna atau Keras Tuner jika diperlukan.
- Ekspor checkpoint terpilih ke SavedModel, TFLite, dan TFJS. Uji format ekspor dan simpan contoh inferensi di notebook.
