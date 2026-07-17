# Prediksi Kualitas Wine Menggunakan Machine Learning

Repositori ini dibuat untuk memenuhi tugas **Ujian Akhir Semester (UAS)** Mata Kuliah **Kecerdasan Buatan**. Proyek ini berfokus pada implementasi **Machine Learning** untuk memprediksi kualitas wine berdasarkan karakteristik fisikokimia yang dimiliki setiap sampel wine. Metode yang digunakan mengikuti tahapan **Machine Learning Life Cycle (MLLC)** mulai dari Business Understanding hingga Evaluation.

# Arsitektur & Struktur Direktori Repository

Penataan folder dan berkas pada repository disusun sebagai berikut.

| Nama Berkas / Folder | Jenis | Keterangan |
|----------------------|--------|------------|
| `data/` | Folder | Direktori penyimpanan dataset dan referensi penelitian |
| `├── dataset/` | Folder | Berisi dataset Wine Quality dalam format CSV |
| `└── Jurnal/` | Folder | Berisi jurnal ilmiah yang digunakan sebagai referensi |
| `Images/` | Folder | Berisi seluruh gambar hasil visualisasi EDA dan evaluasi model |
| `Laporan_uas.md` | Berkas | Laporan lengkap proyek Machine Learning |
| `README.md` | Berkas | Penjelasan repository dan langkah pengerjaan proyek |
| `uas-model.ipynb` | Berkas | Notebook Jupyter yang berisi seluruh proses Machine Learning |


# Alur dan Langkah Pengerjaan Proyek

Tahapan proyek mengikuti metode **Machine Learning Life Cycle (MLLC)**.

| Tahapan | Deskripsi Aktivitas | Output |
|----------|--------------------|--------|
| **Business Understanding** | Mengidentifikasi permasalahan prediksi kualitas wine serta menentukan tujuan penelitian. | Rumusan masalah dan tujuan proyek. |
| **Data Understanding** | Memahami karakteristik dataset Wine Quality, jumlah data, fitur, dan target. | Informasi dataset dan deskripsi fitur. |
| **Exploratory Data Analysis (EDA)** | Menganalisis distribusi data, hubungan antar fitur, serta korelasi terhadap kualitas wine. | Visualisasi histogram, boxplot, dan heatmap korelasi. |
| **Data Cleaning & Preparation** | Menghapus atribut yang tidak digunakan, melakukan encoding target, feature scaling, dan preprocessing data. | Dataset siap digunakan untuk pelatihan model. |
| **Modeling** | Melatih model Machine Learning menggunakan algoritma Random Forest. | Model prediksi kualitas wine. |
| **Evaluation** | Mengukur performa model menggunakan Accuracy, Precision, Recall, F1-Score, serta Feature Importance. | Hasil evaluasi dan analisis fitur penting. |


# Ringkasan Proyek

Penelitian ini bertujuan untuk membangun model Machine Learning yang mampu memprediksi kualitas wine berdasarkan karakteristik kimia yang dimiliki setiap sampel wine.

Model yang digunakan adalah **Random Forest Classifier**, karena mampu menangani data numerik dengan baik, memiliki performa yang tinggi pada proses klasifikasi, serta menyediakan informasi **Feature Importance** untuk mengetahui fitur yang paling berpengaruh terhadap prediksi.

---

# Dataset

**Nama Dataset**

Wine Quality Dataset

**Sumber Dataset**

https://www.kaggle.com/datasets/yasserh/wine-quality-dataset

**Informasi Dataset**

- Jumlah Data : 1.599
- Jumlah Fitur : 11
- Target : Quality
- Format : CSV

# Anggota Kelompok

| Nama | NPM |
|------|------|
| Adinda Rheina Salsabila | 2406075 |
| Ainun Naza Apriliani | 2406098 |


**Program Studi Teknik Informatika**  
**Fakultas Ilmu Komputer**  
**Institut Teknologi Garut**  
**Ujian Akhir Semester - Mata Kuliah Kecerdasan Buatan**