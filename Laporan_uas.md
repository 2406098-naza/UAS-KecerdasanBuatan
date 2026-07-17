# LAPORAN UJIAN AKHIR SEMESTER (UAS) KECERDASAN BUATAN MENGGUNAKAN MACHINE LEARNING LIFE CYCLE (MLLC)

### Anggota Kelompok
1. Adinda Rheina Salsabila (2406075)
2. Ainun Naza Apriliani (2406098)

# 1. Judul Projek

## Prediksi Kualitas Wine Menggunakan Machine Learning

### Deskripsi Proyek

Proyek ini bertujuan untuk membangun model machine learning yang mampu memprediksi kualitas wine berdasarkan karakteristik kimia yang dimiliki setiap sampel wine. Prediksi kualitas wine merupakan salah satu penerapan machine learning pada bidang industri pangan dan minuman yang dapat membantu proses penilaian kualitas secara lebih cepat, konsisten, dan efisien.

Dalam penelitian ini digunakan **Wine Quality Dataset** yang tersedia di Kaggle. Dataset tersebut berisi data hasil pengujian laboratorium terhadap wine merah maupun wine putih dengan beberapa atribut kimia seperti kadar alkohol, tingkat keasaman, kandungan sulfur dioksida, pH, density, chlorides, dan beberapa atribut lainnya. Nilai kualitas (quality) menjadi target yang akan diprediksi oleh model machine learning.

Metodologi yang digunakan pada proyek ini mengikuti tahapan **Machine Learning Life Cycle (MLLC)**, yaitu Business Understanding, Data Understanding, Exploratory Data Analysis, Data Preparation, Modeling, Evaluation, hingga penyusunan kesimpulan berdasarkan hasil evaluasi model.

# 2. Business Understanding

## 2.1 Latar Belakang

Kualitas wine merupakan salah satu faktor utama yang menentukan nilai jual suatu produk wine. Secara konvensional, penilaian kualitas wine dilakukan oleh tenaga ahli (sommelier atau wine taster) melalui uji sensorik yang bersifat subjektif, membutuhkan waktu cukup lama, dan biaya yang relatif tinggi karena metode evaluasi tradisional bergantung pada keahlian manusia, bersifat memakan waktu, subjektif, dan boros sumber daya.

Seiring berkembangnya teknologi Artificial Intelligence (AI), proses penilaian tersebut dapat dibantu dengan algoritma machine learning sehingga prediksi kualitas dapat dilakukan secara otomatis berdasarkan karakteristik kimia (fisikokimia) yang dimiliki wine, seperti kadar asam, gula sisa, klorida, kadar sulfur dioksida, densitas, pH, sulfat, dan kadar alkohol yang merupakan variabel input berbasis uji fisikokimia dalam dataset kualitas wine.

## 2.2 Tujuan

Tujuan dari proyek ini antara lain:

1. Membangun model machine learning yang bisa memprediksi kualitas wine.
2. Menyiapkan dataset melalui tahap preprocessing supaya layak dipakai saat pelatihan model.
3. Menguji performa model dengan metrik evaluasi yang tepat.
4. Mengetahui seberapa akurat model dalam memprediksi kualitas wine.

# 3. Data Understanding

## 3.1 Deskripsi Dataset

Dataset yang digunakan dalam proyek ini adalah **Wine Quality Dataset** yang diperoleh dari Kaggle.

**Sumber Dataset:**
https://www.kaggle.com/datasets/yasserh/wine-quality-dataset

Dataset ini berisi data karakteristik kimia dari sampel wine yang digunakan untuk memprediksi kualitas wine. Setiap sampel memiliki sejumlah atribut numerik hasil pengujian laboratorium, sedangkan target yang diprediksi adalah nilai kualitas (*quality*).

Dataset terdiri dari dua jenis data, yaitu:

- **Wine Quality Red**
- **Wine Quality White**

## 3.2 Informasi Dataset

| Informasi | Keterangan |
|-----------|------------|
| Nama Dataset | Wine Quality Dataset |
| Sumber | Kaggle |
| Format File | CSV |
| Jumlah Data | 1.599 data |
| Jumlah Fitur | 11 fitur |
| Jumlah Target | 1 kolom (quality) |
| Jenis Data | Numerik |

## 3.3 Deskripsi Fitur

Dataset memiliki 11 atribut sebagai fitur (*features*) dan 1 atribut sebagai target (*label*).

| No | Nama Fitur | Deskripsi |
|----|------------|-----------|
| 1 | fixed acidity | Tingkat keasaman tetap pada wine. |
| 2 | volatile acidity | Tingkat keasaman yang mudah menguap. |
| 3 | citric acid | Kandungan asam sitrat pada wine. |
| 4 | residual sugar | Kandungan gula yang tersisa setelah fermentasi. |
| 5 | chlorides | Kandungan garam (klorida) pada wine. |
| 6 | free sulfur dioxide | Jumlah sulfur dioksida bebas. |
| 7 | total sulfur dioxide | Total sulfur dioksida yang terkandung dalam wine. |
| 8 | density | Massa jenis wine. |
| 9 | pH | Tingkat keasaman (pH). |
| 10 | sulphates | Kandungan sulfat yang memengaruhi rasa dan stabilitas wine. |
| 11 | alcohol | Persentase kadar alkohol. |
| 12 | quality | Nilai kualitas wine (target). |

## 3.4 Target Prediksi

Target yang digunakan pada proyek ini adalah kolom **quality**.

Nilai **quality** menunjukkan tingkat kualitas wine berdasarkan hasil penilaian ahli. Pada proses pemodelan, nilai kualitas akan dikelompokkan menjadi dua kelas sebagai berikut:

| Nilai Quality | Kategori |
|---------------|----------|
| ≤ 5 | Low Quality |
| > 5 | High Quality |

Pengelompokan tersebut dilakukan agar proses klasifikasi menjadi **Binary Classification**, sehingga model machine learning dapat membedakan antara wine berkualitas rendah dan wine berkualitas tinggi.

# 4. Exploratory Data Analysis (EDA)

Proses Exploratory Data Analysis (EDA) dilakukan untuk memahami karakteristik data sebelum memasuki tahap pemodelan machine learning. Melalui EDA, dapat diketahui pola data, hubungan antar variabel, distribusi nilai, serta faktor-faktor yang memiliki pengaruh terhadap kualitas wine. Hasil analisis ini menjadi dasar dalam menentukan proses preprocessing dan pemilihan model yang sesuai.

## 4.1 Exploratory Data Analysis: Alcohol terhadap Quality

Analisis distribusi target dilakukan untuk mengetahui sebaran jumlah data pada setiap kategori kualitas (*quality*) dalam dataset Wine Quality. Visualisasi ini bertujuan untuk melihat apakah data memiliki distribusi yang seimbang atau terdapat kelas yang mendominasi, sehingga dapat menjadi pertimbangan pada tahap pemodelan machine learning.

![Distribusi Target Quality](Images/Distribusi_target_quality.png)

**Gambar 4.1** Distribusi Target Quality.

Berdasarkan grafik distribusi target, terlihat bahwa nilai **quality 5** merupakan kelas yang memiliki jumlah data paling banyak, diikuti oleh **quality 6**. Kedua kelas tersebut mendominasi sebagian besar data pada dataset Wine Quality.
Sementara itu, kelas **quality 3**, **quality 4**, dan **quality 8** memiliki jumlah data yang relatif sedikit dibandingkan kelas lainnya. Kondisi ini menunjukkan bahwa distribusi data belum sepenuhnya seimbang (*imbalanced dataset*), karena sebagian besar sampel terkonsentrasi pada kelas 5 dan 6.
Distribusi target seperti ini perlu diperhatikan pada tahap pemodelan, karena model machine learning berpotensi lebih mudah mempelajari kelas yang jumlah datanya lebih banyak dibandingkan kelas yang memiliki jumlah sampel sedikit. Oleh karena itu, hasil analisis ini menjadi dasar dalam menentukan strategi pelatihan model agar mampu melakukan prediksi dengan baik pada seluruh kelas kualitas wine.

## 4.2 Exploratory Data Analysis: Volatile Acidity terhadap Quality

Analisis ini dilakukan untuk mengetahui hubungan antara **Volatile Acidity** dengan **Quality** pada dataset Wine Quality. *Volatile Acidity* merupakan kadar asam yang mudah menguap pada wine. Nilai yang terlalu tinggi dapat menyebabkan aroma dan cita rasa wine menjadi kurang baik, sehingga diduga memiliki pengaruh terhadap kualitas wine.
Visualisasi dilakukan menggunakan **boxplot** untuk memperlihatkan distribusi nilai *Volatile Acidity* pada setiap kategori kualitas wine. Selain itu, boxplot juga membantu mengidentifikasi penyebaran data, nilai median, rentang data, dan keberadaan *outlier* pada masing-masing kelas.

![Distribusi Volatile Acidity Berdasarkan Quality](Images/volatile_acidity_quality.png)

**Gambar 4.2** Distribusi *Volatile Acidity* Berdasarkan *Quality*.

Berdasarkan Gambar 4.2, terlihat bahwa terdapat kecenderungan penurunan nilai **Volatile Acidity** seiring dengan meningkatnya nilai **Quality**. Wine dengan kualitas rendah (quality 3 dan 4) memiliki median *Volatile Acidity* yang relatif lebih tinggi dibandingkan wine dengan kualitas yang lebih baik.
Pada kategori **quality 5** dan **quality 6**, nilai *Volatile Acidity* mulai mengalami penurunan meskipun masih terdapat beberapa data yang berada di luar rentang utama (*outlier*). Sementara itu, kategori **quality 7** dan **quality 8** menunjukkan nilai median yang paling rendah dengan penyebaran data yang lebih sempit dibandingkan kategori lainnya.
Keberadaan beberapa *outlier* pada setiap kategori menunjukkan bahwa terdapat beberapa sampel wine yang memiliki kadar *Volatile Acidity* jauh di atas nilai umum. Namun, secara keseluruhan pola hubungan yang terbentuk tetap menunjukkan bahwa semakin rendah nilai *Volatile Acidity*, maka kualitas wine cenderung semakin tinggi.
Berdasarkan hasil analisis tersebut, dapat disimpulkan bahwa fitur **Volatile Acidity** memiliki hubungan negatif terhadap kualitas wine dan merupakan salah satu atribut yang berpengaruh dalam proses prediksi menggunakan model machine learning.

## 4.3 Exploratory Data Analysis: Distribusi Fitur Numerik

Analisis distribusi fitur numerik dilakukan untuk memahami pola penyebaran data pada setiap atribut dalam dataset Wine Quality. Visualisasi distribusi membantu mengidentifikasi bentuk distribusi data, rentang nilai, tingkat kemencengan (*skewness*), serta kemungkinan adanya nilai ekstrem (*outlier*). Informasi ini sangat penting sebagai dasar dalam menentukan teknik preprocessing yang akan diterapkan sebelum proses pemodelan machine learning.
Pada laporan ini ditampilkan distribusi salah satu fitur numerik, yaitu **Fixed Acidity**, menggunakan histogram yang dilengkapi dengan kurva kepadatan (*Kernel Density Estimation/KDE*).

![Distribusi Fixed Acidity](Images/distribusi_fixed_acidity.png)

**Gambar 4.3** Distribusi Fitur Numerik (*Fixed Acidity*).

Berdasarkan Gambar 4.3, terlihat bahwa distribusi nilai **Fixed Acidity** sebagian besar berada pada rentang **6 hingga 9**, dengan puncak distribusi berada di sekitar nilai **7 hingga 8**. Hal ini menunjukkan bahwa sebagian besar sampel wine memiliki tingkat keasaman tetap pada rentang tersebut.
Kurva kepadatan (*KDE*) memperlihatkan bahwa distribusi data cenderung menyerupai distribusi normal, meskipun terdapat sedikit kemencengan ke arah kanan (*right skewed*). Kondisi ini ditandai dengan adanya beberapa data yang memiliki nilai **Fixed Acidity** cukup tinggi hingga mencapai sekitar **16**, namun jumlahnya relatif sedikit dibandingkan dengan keseluruhan data.
Selain itu, histogram juga menunjukkan bahwa tidak terdapat lonjakan nilai yang terlalu ekstrem pada sebagian besar data, sehingga fitur **Fixed Acidity** memiliki penyebaran yang cukup baik untuk digunakan dalam proses pemodelan machine learning. Meskipun demikian, proses normalisasi atau standardisasi tetap diperlukan agar seluruh fitur memiliki skala yang seragam dan dapat meningkatkan performa model pada tahap pelatihan.

## 4.4 Analisis Korelasi

Analisis korelasi dilakukan untuk mengetahui hubungan antar fitur numerik pada dataset Wine Quality. Hubungan tersebut diukur menggunakan **koefisien korelasi Pearson** yang memiliki rentang nilai antara **-1 hingga 1**. Nilai yang mendekati **1** menunjukkan hubungan positif yang kuat, nilai yang mendekati **-1** menunjukkan hubungan negatif yang kuat, sedangkan nilai yang mendekati **0** menunjukkan hubungan yang lemah atau tidak terdapat hubungan yang signifikan.
Visualisasi korelasi ditampilkan dalam bentuk **heatmap** sehingga hubungan antar variabel dapat diamati dengan lebih mudah melalui perbedaan warna dan nilai koefisien korelasi.

![Heatmap Korelasi Fitur Numerik](Images/heatmap_korelasi.png)

**Gambar 4.4** Heatmap Korelasi Antar Fitur Numerik.

Berdasarkan Gambar 4.4, terlihat bahwa sebagian besar fitur memiliki tingkat korelasi yang rendah hingga sedang terhadap variabel **Quality**. Hal ini menunjukkan bahwa kualitas wine dipengaruhi oleh kombinasi beberapa karakteristik kimia, bukan hanya oleh satu atribut saja.
Fitur **Alcohol** memiliki korelasi positif tertinggi terhadap **Quality** dengan nilai sekitar **0,48**. Hal ini menunjukkan bahwa semakin tinggi kadar alkohol pada wine, maka kualitas wine cenderung semakin baik. Oleh karena itu, fitur **Alcohol** menjadi salah satu atribut yang paling berpengaruh dalam proses prediksi kualitas wine.
Sebaliknya, fitur **Volatile Acidity** memiliki korelasi negatif terhadap **Quality** dengan nilai sekitar **-0,41**. Nilai tersebut menunjukkan bahwa semakin tinggi kadar volatile acidity, maka kualitas wine cenderung menurun. Hasil ini sejalan dengan karakteristik wine, di mana kadar asam yang terlalu tinggi dapat menurunkan cita rasa dan kualitas produk.
Selain itu, fitur **Sulphates** dan **Citric Acid** juga menunjukkan korelasi positif terhadap kualitas wine, meskipun tidak sekuat fitur **Alcohol**. Sementara itu, fitur seperti **Density**, **Chlorides**, dan **Total Sulfur Dioxide** memiliki korelasi negatif yang relatif lemah terhadap variabel target.
Heatmap juga menunjukkan adanya hubungan antar fitur, misalnya **Fixed Acidity** memiliki korelasi positif yang cukup kuat dengan **Citric Acid** (0,67) dan **Density** (0,68), serta korelasi negatif yang kuat dengan **pH** (-0,69). Selain itu, **Free Sulfur Dioxide** memiliki hubungan positif dengan **Total Sulfur Dioxide** sebesar **0,66**. Hubungan antar fitur ini penting untuk dipahami karena dapat memengaruhi proses pembelajaran model machine learning.
Secara keseluruhan, hasil analisis korelasi menunjukkan bahwa **Alcohol** merupakan fitur yang paling berpengaruh positif terhadap kualitas wine, sedangkan **Volatile Acidity** merupakan fitur yang paling berpengaruh negatif. Informasi ini menjadi dasar dalam proses pemodelan machine learning karena membantu mengidentifikasi fitur-fitur yang memiliki kontribusi terbesar terhadap prediksi kualitas wine.

# 5. Data Cleaning

Tahap *Data Cleaning* dilakukan untuk mempersiapkan dataset sebelum proses pelatihan model machine learning. Proses ini bertujuan agar data memiliki kualitas yang baik, bebas dari atribut yang tidak diperlukan, serta memiliki format yang sesuai untuk digunakan oleh algoritma machine learning. Pada penelitian ini dilakukan beberapa tahapan, yaitu eksplorasi distribusi target, penghapusan atribut yang tidak digunakan, encoding target, feature engineering, feature scaling, evaluasi model, visualisasi perbandingan model, dan analisis korelasi.

1. **Exploratory Data Analysis: Distribusi Target**: Tahap awal dilakukan untuk mengetahui distribusi data pada setiap kelas target quality. Analisis ini bertujuan untuk melihat apakah dataset memiliki distribusi kelas yang seimbang sebelum dilakukan proses pelatihan model.
2. **Menghapus Kolom yang Tidak Digunakan**: Tahap berikutnya adalah menghapus atribut Id karena hanya berfungsi sebagai identitas setiap data dan tidak memiliki pengaruh terhadap proses prediksi kualitas wine.
3. **Encoding Target**: Pada tahap ini dilakukan proses **encoding** terhadap variabel target sehingga dapat dikenali oleh algoritma machine learning.
4. **Distribusi Setelah Feature Engineering**:Setelah dilakukan proses feature engineering, distribusi data kembali dianalisis untuk memastikan bahwa perubahan yang dilakukan tidak mengubah karakteristik utama dataset.
5. **Feature Scaling**: Tahap feature scaling dilakukan untuk menyamakan skala seluruh fitur numerik sehingga setiap atribut memiliki rentang nilai yang sebanding.
6. **Evaluasi Model**: Setelah proses pelatihan selesai, dilakukan evaluasi terhadap model menggunakan data pengujian. Evaluasi dilakukan untuk mengetahui kemampuan model dalam melakukan prediksi terhadap data yang belum pernah dipelajari sebelumnya.
7. **Visualisasi Perbandingan Model**
Untuk mengetahui model terbaik, dilakukan perbandingan performa beberapa algoritma machine learning.
8. **Analisis Korelasi**: Analisis korelasi dilakukan kembali setelah proses preprocessing untuk memastikan hubungan antar fitur tetap konsisten sebelum proses pemodelan.

# 6. Evaluasi Model

Tahap evaluasi model dilakukan untuk mengukur performa model machine learning dalam memprediksi kualitas wine. Selain menggunakan metrik evaluasi seperti **Accuracy**, **Precision**, **Recall**, dan **F1-Score**, pada penelitian ini juga dilakukan analisis **Feature Importance** untuk mengetahui tingkat kontribusi masing-masing fitur terhadap hasil prediksi model.

## 6.1 Feature Importance

Analisis **Feature Importance** bertujuan untuk mengidentifikasi fitur-fitur yang memiliki pengaruh paling besar terhadap proses prediksi kualitas wine. Informasi ini membantu memahami bagaimana model mengambil keputusan serta mengetahui atribut mana yang paling berkontribusi dalam menentukan kualitas wine.

![Feature Importance](Images/feature_importance.png)

**Gambar 6.1** Visualisasi Feature Importance.

Berdasarkan Gambar 6.1, Random Forest menunjukkan tingkat pengaruh setiap fitur terhadap prediksi kualitas wine. Semakin panjang batang pada diagram, semakin besar kontribusi fitur tersebut dalam menentukan hasil prediksi.
Berdasarkan diagram, alcohol merupakan fitur yang paling berpengaruh, diikuti oleh sulphates dan volatile acidity. Sementara itu, fitur seperti residual sugar, free sulfur dioxide, dan fixed acidity memiliki pengaruh yang lebih kecil dibandingkan fitur lainnya.


