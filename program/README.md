# Tugas Besar AI - Prediksi No-Show Pasien (CatBoost)

Program ini memprediksi ketidakhadiran pasien (no-show) pada janji temu klinik
memakai algoritma CatBoostClassifier. Fase training dan testing dipisah jadi dua
skrip supaya sesuai Spesifikasi Program.

## Persiapan (cukup sekali)

1. Buka terminal di folder utama proyek ini.
2. Aktifkan virtual environment:

   ```
   .venv\Scripts\activate
   ```

3. Install library yang dibutuhkan:

   ```
   pip install -r program\requirements.txt
   ```

## Menjalankan Fase Training

Ganti angka rasio dengan 75, 80, atau 90. Contoh rasio 80:

```
python program\src\train.py 80
```

Output: model tersimpan di `program/models/catboost_noshow_80.cbm`, plus skor
akurasi, precision, recall, dan F1-Score data training.

## Menjalankan Fase Testing

```
python program\src\test.py 80
```

Output:

- skor Accuracy, Precision, Recall, F1-Score data testing di terminal
- confusion matrix dan feature importance: `program/outputs/plots/`
- hasil prediksi: `program/outputs/predictions/hasil_prediksi_test_80.csv`

## Contoh perhitungan manual

```
python program\src\manual_calc_sample.py
```

Menampilkan langkah hitungan manual CatBoost untuk satu sampel pasien, hasilnya
juga disimpan di `program/outputs/contoh_hitungan_manual.txt`.

## Catatan

- Dataset di `processed_datasets/` tidak boleh diubah struktur, urutan, atau
  jumlah barisnya.
- Jalankan training dulu sebelum testing, karena testing memuat model `.cbm`.
