# Implementasi Algoritma CatBoost untuk Prediksi Ketidakhadiran Pasien (No-Show) pada Layanan Janji Temu Klinik

Proyek Tugas Besar mata kuliah Artificial Intelligence. Permasalahan yang diangkat adalah klasifikasi biner: memprediksi apakah pasien yang sudah membuat janji temu akan hadir (label 0) atau tidak hadir tanpa pemberitahuan, yang biasa disebut no-show (label 1).

Ketidakhadiran pasien adalah masalah operasional yang nyata di klinik dan rumah sakit, karena membuat jadwal dokter kosong dan antrean jadi tidak efisien. Model prediksi semacam ini bisa dipakai untuk menata ulang jadwal atau memberi pengingat tambahan kepada pasien yang berisiko tidak hadir.

Algoritma yang dipakai adalah CatBoost (`CatBoostClassifier`). Alasannya, CatBoost menangani fitur kategorikal secara otomatis lewat ordered target statistics, relatif tahan terhadap overfitting, dan punya performa yang bagus di data tabular tanpa perlu banyak preprocessing.

## Tim Pengembang

| Nama | NPM | Peran |
| --- | --- | --- |
| Gita Hendaputri | 240611074 | Pemodelan CatBoost, testing, evaluasi metrik, dan perhitungan manual |
| Mochamad Erik Pirmana | 240611075 | Data collection, preprocessing, dan splitting dataset |
| Keisha Nazwa Effendi | 240611095 | Poster laporan, slide presentasi, dan kompilasi pengumpulan |

## Dataset dan Preprocessing

Dataset yang dipakai adalah Medical Appointment No Shows dari Kaggle, dengan total 110.527 baris yang digunakan utuh tanpa pemotongan. Setelah preprocessing, tersisa 12 atribut (11 fitur + 1 target `No-show`).

Alur preprocessing yang dilakukan:

1. Menghapus kolom identitas `PatientId` dan `AppointmentID` karena tidak punya pola prediktif.
2. Feature engineering: menghitung `WaitingDays` (selisih hari antara tanggal daftar dan tanggal periksa) serta mengekstrak `AppointmentDayOfWeek` (nama hari kunjungan).
3. Perbaikan anomali: nilai `Age < 0` dan `WaitingDays < 0` diubah menjadi 0, tanpa menghapus satu baris pun.
4. Encoding target: kolom `No-show` diubah menjadi 0 untuk No dan 1 untuk Yes.
5. Stratified split: data dibagi menjadi train dan test dengan rasio 75:25, 80:20, dan 90:10 menggunakan `stratify` agar proporsi kelas di kedua bagian tetap terjaga.

Jumlah baris tiap file di folder `processed_datasets/`:

| File | Jumlah Baris |
| --- | --- |
| dataset_clean.csv | 110.527 |
| data_train_75.csv | 82.895 |
| data_test_75.csv | 27.632 |
| data_train_80.csv | 88.421 |
| data_test_80.csv | 22.106 |
| data_train_90.csv | 99.474 |
| data_test_90.csv | 11.053 |

Fitur kategorikal yang dijadikan `cat_features` ada 9 kolom: `Gender`, `Neighbourhood`, `Scholarship`, `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap`, `SMS_received`, dan `AppointmentDayOfWeek`. Fitur numerik ada 2 kolom: `Age` dan `WaitingDays`.

## Struktur Repository

```text
tubes-ai-noshow/
├── .gitignore
├── README.md
├── processed_datasets/
│   ├── dataset_clean.csv
│   ├── data_train_75.csv
│   ├── data_test_75.csv
│   ├── data_train_80.csv
│   ├── data_test_80.csv
│   ├── data_train_90.csv
│   └── data_test_90.csv
└── program/
    ├── README.md
    ├── requirements.txt
    ├── src/
    │   ├── train.py
    │   ├── test.py
    │   └── manual_calc_sample.py
    ├── models/
    └── outputs/
        ├── plots/
        ├── predictions/
        └── contoh_hitungan_manual.txt
```

Folder `models/`, `outputs/plots/`, dan `outputs/predictions/` menyimpan hasil runtime (model `.cbm`, grafik `.png`, dan prediksi `.csv`) yang dibuat saat program dijalankan. File `.gitkeep` dipakai supaya folder-folder tersebut tetap ikut masuk repository.

## Cara Menjalankan Program

Persiapan sekali saja:

1. Buka terminal di folder utama proyek.
2. Buat dan aktifkan virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. Install seluruh dependensi:

   ```bash
   pip install -r program\requirements.txt
   ```

Menjalankan fase training (rasio 75, 80, atau 90):

```bash
python program\src\train.py 80
```

Menjalankan fase testing dan evaluasi:

```bash
python program\src\test.py 80
```

Menjalankan contoh perhitungan manual:

```bash
python program\src\manual_calc_sample.py
```

## Hasil Eksperimen dan Evaluasi

Model dilatih dengan `CatBoostClassifier` memakai `auto_class_weights='Balanced'`, `eval_metric='F1'`, `iterations=300`, `depth=6`, `learning_rate=0.1`, dan `l2_leaf_reg=3`. Hasil perbandingan ketiga rasio split terhadap data testing:

| Rasio | Accuracy Train | Accuracy Test | Gap | Precision Test | Recall Test | F1-Score Test |
| --- | --- | --- | --- | --- | --- | --- |
| 75:25 | 0.6059 | 0.5949 | 1.09% | 0.3095 | 0.8172 | 0.4490 |
| 80:20 | 0.6068 | 0.5985 | 0.83% | 0.3121 | 0.8203 | 0.4521 |
| 90:10 | 0.6054 | 0.5925 | 1.29% | 0.3091 | 0.8239 | 0.4495 |

Gap adalah selisih akurasi data training dan data testing. Rasio 80:20 dipilih sebagai yang terbaik karena punya F1-Score tertinggi (0.4521) sekaligus gap paling kecil (0.83%), yang berarti model paling stabil di antara ketiganya.

Catatan soal akurasi: karena `auto_class_weights='Balanced'` diaktifkan, model jadi lebih seimbang dalam memperlakukan kelas minoritas (no-show, sekitar 20%). Akibatnya Recall naik ke kisaran 0.82, tetapi Precision turun ke kisaran 0.31 dan akurasi berada di sekitar 0.60. Sebagai perbandingan, tanpa pembobotan akurasi bisa mencapai sekitar 0.799, tetapi F1-Score kelas no-show jatuh ke kisaran 0.035 karena model hampir selalu memprediksi hadir. Jadi ada trade-off antara akurasi mentah dan kemampuan model mendeteksi pasien no-show.

Grafik evaluasi hasil training dan testing:

Confusion matrix:

![Confusion Matrix 75:25](program/outputs/plots/confusion_matrix_75.png)

![Confusion Matrix 80:20](program/outputs/plots/confusion_matrix_80.png)

![Confusion Matrix 90:10](program/outputs/plots/confusion_matrix_90.png)

Feature importance untuk rasio terbaik:

![Feature Importance 80:20](program/outputs/plots/feature_importance_80.png)

## Output dan Dokumentasi Tambahan

- Hasil prediksi kelas data testing tersimpan di `program/outputs/predictions/` dengan nama `hasil_prediksi_test_<rasio>.csv`. File ini memuat seluruh fitur asli, label aktual `No-show`, dan kolom `Prediksi` hasil klasifikasi model.
- Contoh perhitungan manual CatBoost untuk satu sampel pasien tersimpan di `program/outputs/contoh_hitungan_manual.txt`. File ini memuat urutan perhitungan mulai dari data input, ilustrasi target encoding, nilai leaf dua pohon pertama, penjumlahan log-odds, hingga konversi Sigmoid dan penentuan kelas akhir.