## INFORMASI PROYEK

**Judul Proyek**:
["Klasifikasi Teks Promosi Judi Online Berbahasa Indonesia pada Media Sosial dan Komentar YouTube Menggunakan Machine Learning dan Deep Learning"]

**Identitas Kelompok:**

| Nama                      | NIM       | Program Studi                      |
| ------------------------- | --------- | ---------------------------------- |
| Alan Herva Ikhsan Saputra | 244311001 | Teknologi Rekayasa Perangkat Lunak |
| Davin Rafael Suryatmoko   | 244311007 | Teknologi Rekayasa Perangkat Lunak |

**Mata Kuliah:** Data Science  
**Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.  
**Tahun Akademik:** Tahun 2024 / Semester 5  
**Link GitHub Repository:**  
**Link Video Pembahasan:**  
**SDG yang Dipilih:**
| ID | Deskripsi |
| -- | --------- |
| SDG 3 | Good Health and Well-Being (Kehidupan Sehat dan Sejahtera) |
| SDG 16 | Peace, Justice and Strong Institutions (Perdamaian, Keadilan, dan Kelembagaan yang Tangguh) |

**Target SDG yang Relevan:** [misal: Target 3.4 – mengurangi kematian dini akibat penyakit tidak menular]
| Target | Deskripsi |
| -- | --------- |
| 3.4 | membantu mengidentifikasi promosi judi online yang berpotensi mendorong perilaku perjudian dan berdampak pada kesejahteraan masyarakat. |
| 16.6 | bentuk dukungan teknologi untuk membantu proses identifikasi konten promosi judi online. |

---

## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap                  | Singkatan | Inti Pertanyaan                                                               | Bagian Laporan        |
| ---------------------- | --------- | ----------------------------------------------------------------------------- | --------------------- |
| **Learning Problem**   | **L**     | Apa target, objective, dan datanya?                                           | Bab 2, 3, 4, 5        |
| **Model Design**       | **M**     | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization**       | **O**     | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi?  | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P**     | Seberapa baik prediksi model berdasarkan metrik evaluasi?                     | Bab 7                 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES

Pada proyek ini, mahasiswa diharapkan dapat:

1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW **[L]**

### 2.1 Latar Belakang

Judi online menjadi salah satu permasalahan serius di ruang digital Indonesia karena promosinya tersebar luas di media sosial dan kolom komentar YouTube dalam berbagai variasi teks. Banyaknya konten tersebut membuat proses penyaringan secara manual memakan waktu dan kurang efektif.

Penelitian sebelumnya oleh Riza et al. (2025) membuktikan bahwa pemrosesan teks seperti normalisasi karakter Unicode dan pembobotan TF-IDF yang dikombinasikan dengan algoritma Naive Bayes efektif menyaring komentar spam promosi judi online pada YouTube. Selain itu, studi oleh Pratama et al. (2026) juga menunjukkan bahwa pendekatan Natural Language Processing dengan algoritma berbasis pohon keputusan seperti Random Forest mampu mengklasifikasikan komentar promosi judi online secara otomatis dengan tingkat akurasi tinggi. Oleh karena itu, proyek ini membandingkan tiga pendekatan model—Naive Bayes, Random Forest, dan LSTM—untuk mengklasifikasikan teks promosi judi online pada media sosial dan komentar YouTube.

> Riza, F. J. M., Guntara, R. G., & Nugraha, M. R. (2025). Implementasi Algoritma Naive Bayes untuk Filtrasi Spam Komentar Judi Online pada YouTube. _Indonesian Journal of Digital Business_, 5(2), 411–423. https://doi.org/10.17509/ijdb.v5i2.88641

> Pratama, M. L. A., Yusuf, M. E., Ramdhani, M. R., Fathoni, & Ibrahim, A. (2026). Deteksi dan Klasifikasi Konten Promosi Judi Online pada Media Sosial YouTube Menggunakan Pendekatan Natural Language Processing dan Machine Learning. _JATI (Jurnal Mahasiswa Teknik Informatika)_, 10(3). https://doi.org/10.36040/jati.v10i3.18440

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen                 | Pertanyaan Panduan                                                             | Jawaban Anda                                                                                                            |
| ------------------------ | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| **SDG yang dipilih**     | Goal nomor berapa dan apa namanya?                                             | [ SDG 3 – Good Health and Well-Being (Kehidupan Sehat dan Sejahtera). ]                                                 |
| **Target SDG**           | Target (misal 3.4, 13.1) mana yang paling relevan?                             | [ Target 3.4 – Meningkatkan kesehatan mental dan kesejahteraan. ]                                                       |
| **Masalah nyata**        | Masalah konkret apa yang diangkat? Siapa yang terdampak?                       | [ Promosi judi online dapat mendorong masyarakat untuk mencoba perjudian dan berpotensi berdampak pada kesejahteraan. ] |
| **Peran ML**             | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu?                   | [ Membantu mengidentifikasi dan mengklasifikasikan konten promosi judi online secara otomatis. ]                        |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | [ Kemampuan model dalam mendeteksi konten promosi berdasarkan nilai F1-Score, Precision, dan Recall. ]                  |
| **Pertimbangan etika**   | Risiko bias, privasi, atau dampak salah prediksi?                              | [ Memperhatikan privasi, lisensi dataset, bias data, dan kesalahan klasifikasi. ]                                       |

**Sumber ide:** [Berasal dari permasalahan penyebaran promosi judi online di media sosial yang menjadi perhatian masyarakat Indonesia.]

### 2.3 Ringkasan Alur Lifecycle Proyek

Jelaskan dalam 1 paragraf pendek bagaimana proyek Anda melewati tahap L → M → O → P (dan iterasi apa yang direncanakan).

**[Proyek dimulai dengan menentukan masalah dan mengumpulkan dataset teks promosi judi online. Selanjutnya, data dibersihkan dan dipersiapkan sebelum digunakan untuk melatih tiga model, yaitu Naive Bayes, Random Forest, dan LSTM. Setelah pelatihan, setiap model diuji dan dibandingkan menggunakan metrik evaluasi. Hasil evaluasi digunakan untuk menentukan model dengan performa terbaik dan melakukan perbaikan jika diperlukan.]**

---

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING **[L]**

### 3.1 Problem Statements

1. Banyak konten promosi judi online tersebar di media sosial dan kolom komentar YouTube dengan variasi penulisan yang beragam.
2. Identifikasi dan penyaringan konten promosi secara manual membutuhkan waktu serta tenaga yang besar.
3. Diperlukan model klasifikasi otomatis yang mampu membedakan teks promosi judi online dan bukan promosi secara akurat.
4. Diperlukan perbandingan beberapa pendekatan model (baseline, machine learning, dan deep learning) untuk menentukan model dengan performa terbaik.

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka _Learning Problem_:

| Komponen      | Pertanyaan Panduan                                                                                          | Jawaban Anda                                                                                                                                                                                                                                                            |
| ------------- | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Target**    | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)?    | [ Mengklasifikasikan teks menjadi dua kelas: promosi judi online (1) dan bukan promosi judi online (0). Jenis tugas: Binary Classification. ]                                                                                                                           |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | [ Meminimalkan kesalahan prediksi menggunakan fungsi loss Cross-Entropy dan memperoleh nilai F1-Score yang baik. ]                                                                                                                                                      |
| **Data**      | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?)                          | [ Gabungan dataset teks berbahasa Indonesia dari Indonesian Online Gambling Promotion Multimodal Dataset (0xRafie, 5.028 data) dan dataset hasil crawling mandiri komentar YouTube berbahasa Indonesia (1.000 data), dengan total 6.028 data berlabel biner (0 dan 1) ] |

### 3.3 Goals

1. Mengolah dan membersihkan gabungan dataset teks promosi judi online dari media sosial dan komentar YouTube hingga siap digunakan untuk pemodelan.
2. Membangun dan melatih tiga pendekatan model klasifikasi teks, yaitu Multinomial Naive Bayes, Random Forest, dan Long Short-Term Memory (LSTM).
3. Membandingkan performa ketiga model menggunakan metrik evaluasi yang relevan (F1-Score, Accuracy, Precision, dan Recall).
4. Menentukan model terbaik dengan target capaian nilai F1-Score di atas 0,85 pada data pengujian (_test set_).
5. Mendukung upaya pencapaian SDG 3 (Target 3.4) melalui penyediaan model deteksi otomatis untuk membantu mengurangi paparan konten promosi judi online.

> Sertakan minimal satu goal yang menunjukkan kontribusi terhadap target SDG yang dipilih (Bab 2.2).

\*\*[1. Mengolah dataset promosi judi online menjadi data yang siap digunakan.

2. Membangun tiga model, yaitu Naive Bayes, Random Forest, dan LSTM.

3. Membandingkan performa ketiga model menggunakan metrik evaluasi.

4. Menentukan model terbaik berdasarkan nilai F1-Score.

5. Membantu proses identifikasi konten promosi judi online melalui klasifikasi teks.]\*\*

### 3.4 Solution Approach **[M]**

Mahasiswa **WAJIB** menggunakan minimal **tiga model** dengan komposisi sebagai berikut:

#### **Model 1 – Baseline Model**

Model sederhana sebagai pembanding dasar.
**Pilihan model:**

- Linear Regression (untuk regresi)
- Logistic Regression (untuk klasifikasi)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes

\*\*[Multinomial Naive Bayes

Model ini dipilih sebagai pembanding awal karena sederhana dan cocok untuk klasifikasi teks. Model memprediksi kategori berdasarkan pola kemunculan kata dalam teks.]\*\*

#### **Model 2 – Advanced / ML Model**

Model machine learning yang lebih kompleks.
**Pilihan model:**

- Random Forest
- Gradient Boosting (XGBoost, LightGBM, CatBoost)
- Support Vector Machine (SVM)
- Ensemble methods
- Clustering (K-Means, DBSCAN) - untuk unsupervised
- PCA / dimensionality reduction (untuk preprocessing)

\*\*[Random Forest

Random Forest dipilih karena menggunakan gabungan beberapa Decision Tree untuk menghasilkan prediksi. Model ini akan digunakan untuk membandingkan kemampuan klasifikasi terhadap Naive Bayes.]\*\*

#### **Model 3 – Deep Learning Model (WAJIB)**

Model deep learning yang sesuai dengan jenis data.
**Pilihan Implementasi (pilih salah satu sesuai dataset):**
**A. Tabular Data:**

- Multilayer Perceptron (MLP) / Neural Network
- Minimum: 2 hidden layers
- Contoh: prediksi harga, klasifikasi binary/multiclass

**B. Image Data:**

- CNN sederhana (minimum 2 convolutional layers) **ATAU**
- Transfer Learning (ResNet, VGG, MobileNet, EfficientNet) - **recommended**
- Contoh: klasifikasi gambar, object detection

**C. Text Data:**

- LSTM/GRU (minimum 1 layer) **ATAU**
- Embedding + Dense layers **ATAU**
- Pre-trained model (BERT, DistilBERT, Word2Vec)
- Contoh: sentiment analysis, text classification

**D. Time Series:**

- LSTM/GRU untuk sequential prediction
- Contoh: forecasting, anomaly detection

**E. Recommender Systems:**

- Neural Collaborative Filtering (NCF)
- Autoencoder-based Collaborative Filtering
- Deep Matrix Factorization

**Minimum Requirements untuk Deep Learning:**

- ✅ Model harus training minimal 10 epochs
- ✅ Harus ada plot loss dan accuracy/metric per epoch
- ✅ Harus ada hasil prediksi pada test set
- ✅ Training time dicatat (untuk dokumentasi)

**Tidak Diperbolehkan:**

- ❌ Copy-paste kode tanpa pemahaman
- ❌ Model tidak di-train (hanya define arsitektur)
- ❌ Tidak ada evaluasi pada test set

\*\*[Long Short-Term Memory (LSTM)

LSTM dipilih karena dapat mempelajari urutan kata dalam sebuah kalimat. Model ini digunakan untuk mengenali pola teks promosi judi online yang lebih kompleks.

Model akan dilatih minimal 10 epoch, kemudian dievaluasi menggunakan data testing. Hasil training akan ditampilkan melalui grafik loss dan accuracy.]\*\*

---

## 4. DATA UNDERSTANDING **[L]**

### 4.1 Informasi Dataset

**Sumber Dataset:**

1. **Indonesian Online Gambling Promotion Multimodal Dataset** (`hf_dataset.csv`, Hugging Face – `0xRafie`): https://huggingface.co/datasets/0xRafie/indonesian-gambling-multimodal-dataset (5.028 data dari platform X, TikTok, dan Facebook).
2. **YouTube Comments Gambling Dataset** (`youtube_comments.csv`, hasil _crawling_ mandiri dari kolom komentar YouTube berbahasa Indonesia sebanyak 1.000 data).

**Deskripsi Dataset (Gabungan):**

- **Jumlah baris (rows):** 6.028 data (5.028 data dari `hf_dataset.csv` + 1.000 data dari `youtube_comments.csv`)
- **Jumlah kolom (columns/features):** 5 kolom (`id`, `text_caption`, `image_path`, `platform`, `label`)
- **Tipe data:** Teks dan Gambar (_Multimodal_ pada dataset `0xRafie`, sedangkan dataset YouTube murni teks; penelitian ini berfokus pada fitur teks `text_caption`)
- **Ukuran dataset:** Sekitar 938 MB dari dataset `0xRafie` (termasuk file gambar) ditambah file `youtube_comments.csv`
- **Format file:** CSV (`hf_dataset.csv` dan `youtube_comments.csv`) serta JPG (untuk file gambar pada dataset `0xRafie`)

### 4.2 Deskripsi Fitur

Jelaskan setiap fitur/kolom yang ada dalam dataset.
**Contoh tabel:**
| Nama Fitur | Tipe Data | Deskripsi | Contoh Nilai |
|------------|-----------|-----------|--------------|
| id | Integer | ID unik data | 1, 2, 3 |
| text_caption | String | Teks atau caption postingan | "Daftar sekarang bonus member baru" |
| image_path | String | Lokasi file gambar | image/image_1.jpg |
| platform | Categorical | Asal platform media sosial | Facebook, TikTok, X, Youtube |
| label | Float | Kategori konten | 0.0 atau 1.0|

**Fitur yang digunakan dalam penelitian:**

Fokus utama pemodelan adalah kolom `text_caption` sebagai fitur input dan `label` sebagai target prediksi. Kolom `platform` digunakan sebagai kunci stratifikasi saat pembagian data agar distribusi asal platform tetap seimbang di setiap subset. Kolom `id` dan `image_path` tidak digunakan dalam pemodelan karena penelitian ini berfokus pada klasifikasi teks.

### 4.3 Kondisi Data

Jelaskan kondisi dan permasalahan data:

- **Missing Values:** Tidak ditemukan _missing values_ (0% pada seluruh 6.028 baris dan 5 kolom).
- **Duplicate Data:** Ditemukan **210 duplikat teks** pada data mentah sebelum pembersihan. Setelah dilakukan normalisasi teks serta penghapusan baris kosong dan duplikat pada tahap _Data Preparation_, jumlah data berkurang **491 baris (8,15%)** menjadi **5.537 sampel bersih**.
- **Outliers:** Panjang teks memiliki rata-rata **38,74 kata**, median **17 kata**, dan persentil ke-75 sebesar **35 kata**, namun terdapat _outlier_ teks sangat panjang hingga **1.359 kata**. Untuk menjaga efisiensi pelatihan model sekuensial (LSTM), panjang urutan input dibatasi pada **100 kata**.
- **Imbalanced Data:** Dataset gabungan awal memiliki distribusi kelas yang relatif berimbang, yaitu **55,29% bukan promosi / kelas `0` (3.333 data)** dan **44,71% promosi judi online / kelas `1` (2.695 data)**. Setelah pembersihan dan deduplikasi (5.537 data), proporsinya menjadi **58,21% kelas `0` (3.223 data)** dan **41,79% kelas `1` (2.314 data)**.
- **Noise:** Ditemukan berbagai variasi teks tidak baku khas media sosial dan komentar YouTube, meliputi **2.423 tautan (`http`)** dan **526 _mention_ (`@`)**, serta penggunaan karakter _stylized Unicode_, tanda baca/simbol, dan kombinasi huruf-angka (_leetspeak_ seperti `4`, `3`, `1`, `0`, `5`, `7`).
- **Data Quality Issues:** Proporsi label `0` dan `1` bervariasi di setiap platform sehingga pembagian data perlu mempertimbangkan asal platform. Selain itu, pada sebagian teks promosi terdapat penyamaran berbasis tanda baca pemisah (seperti `g.a.c.o.r`) atau karakter simbol di luar normalisasi `NFKC` yang perlu diperhatikan pada tahap pembersihan teks.
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Data diasumsikan mewakili pola konten promosi dan non-promosi pada media sosial serta komentar YouTube. Data _training_, _validation_, dan _testing_ harus dipisahkan dengan _stratified split_ sebelum tahap _fitting_ TF-IDF maupun _tokenizer_ agar tidak terjadi _data leakage_.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

**Requirement:** Minimal 3 visualisasi yang bermakna dan insight-nya.
**Contoh jenis visualisasi yang dapat digunakan:**

- Histogram (distribusi data)
- Boxplot (deteksi outliers)
- Heatmap korelasi (hubungan antar fitur)
- Bar plot (distribusi kategori)
- Scatter plot (hubungan 2 variabel)
- Wordcloud (untuk text data)
- Sample images (untuk image data)
- Time series plot (untuk temporal data)
- Confusion matrix heatmap
- Class distribution plot

#### Visualisasi 1: Distribusi Kelas Target per Platform Media Sosial

![Distribusi Kelas Target per Platform](../reports/figures/01_class_distribution_platform.png)

**Insight:**  
Platform **X** menyumbang jumlah data terbanyak (**2.167 data** / 35,95%), diikuti **TikTok** (**1.442 data** / 23,92%), **Facebook** (**1.419 data** / 23,54%), dan **YouTube** (**1.000 data** / 16,59%). Karena proporsi label `0` (55,29%) dan `1` (44,71%) tersebar berbeda di tiap platform, pembagian data dirancang menggunakan _stratified split_ berbasis kombinasi `platform_label` agar setiap subset (`train`, `val`, dan `test`) mewakili seluruh platform secara proporsional.

#### Visualisasi 2: Distribusi Panjang Kata per Kelas

![Distribusi Panjang Kata per Kelas](../reports/figures/02_word_length_distribution.png)

**Insight:**  
Sebaran jumlah kata berbentuk menceng ke kanan (_right-skewed_) dengan rata-rata **38,74 kata**, median **17 kata**, dan persentil ke-75 berada pada **35 kata**, sementara panjang maksimum mencapai **1.359 kata**. Penetapan batas _padding_ sebesar **100 kata** pada model LSTM sudah mencakup mayoritas distribusi dokumen tanpa terbebani _outlier_ teks yang terlalu panjang.

#### Visualisasi 3: Top 15 Kata Paling Sering Muncul per Kelas

![Top 15 Kata Paling Sering Muncul per Kelas](../reports/figures/03_top_ngrams_comparison.png)

**Insight:**  
Grafik membandingkan 15 kata tunggal (_unigram_) dengan frekuensi kemunculan tertinggi pada masing-masing kelas. Perbedaan kosakata yang kontras antar kelas menunjukkan bahwa representasi berbasis pembobotan kata (TF-IDF) maupun urutan kata (LSTM) sesuai untuk membedakan kedua kelas.

---

## 5. DATA PREPARATION **[L]**

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data yang dilakukan.

### 5.1 Data Cleaning

**Aktivitas:**

1. **Penggabungan Dataset & Reset ID:** Menggabungkan `hf_dataset.csv` (5.028 data) dan `youtube_comments.csv` (1.000 data) menjadi **6.028 data**, lalu memperbarui urutan kolom `id` dari `1` hingga `6.028` agar tidak terjadi tabrakan nomor indeks.
2. **Konversi Tipe Data Target:** Mengubah tipe data kolom `label` menjadi tipe bilangan bulat (`int`) bernilai `0` dan `1` agar sesuai dengan format target klasifikasi biner.
3. **Normalisasi Unicode (`NFKC`):** Menerapkan `unicodedata.normalize("NFKC", str(teks))` untuk mengonversi karakter _stylized Unicode_ menjadi huruf alfabet standar.
4. **Pembersihan Noise & Normalisasi Leetspeak:** Mengubah teks menjadi huruf kecil (_lowercase_), menghapus tautan URL (`http\S+|www\.\S+`) dan `@mention` (`@\w+`), serta menerjemahkan angka penyamaran pada kata campuran huruf-angka (`4`→`a`, `3`→`e`, `1`→`i`, `0`→`o`, `5`→`s`, `7`→`t`) agar kata seperti `g4cor` terbaca sebagai `gacor`.
5. **Penghapusan Baris Kosong & Deduplikasi:** Menghapus baris yang menjadi kosong setelah pembersihan serta baris duplikat pada kolom `clean_text` (total **491 baris** atau **8,15%** terhapus), sehingga menyisakan **5.537 data unik bersih** (Label `0`: **3.223 data** [58,21%], Label `1`: **2.314 data** [41,79%]).

### 5.2 Feature Engineering

**Aktivitas:**

1. **Ekstraksi Fitur TF-IDF (Unigram & Bigram):** Untuk model _Multinomial Naive Bayes_ dan _Random Forest_, teks bersih diekstraksi menggunakan `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` sehingga menghasilkan matriks latih berdimensi `(4429, 5000)` yang mampu menangkap bobot kata tunggal sekaligus frasa kunci dua kata. _Vectorizer_ disimpan ke `./models/tfidf_vectorizer.joblib`.
2. **Tokenisasi Sekuens Integer:** Untuk model _Deep Learning_ (LSTM), setiap kata dikonversi menjadi indeks bilangan bulat menggunakan Keras `Tokenizer(num_words=10000, oov_token="<OOV>")` dan disimpan ke `./models/lstm_tokenizer.joblib`.

### 5.3 Data Transformation

**Aktivitas:**

1. **Case Folding & Filtering Karakter:** Seluruh teks diseragamkan menjadi huruf kecil, disaring agar hanya menyisakan karakter alfabet (`a-z`) dan spasi (`re.sub(r"[^a-z\s]", " ", teks)`), serta dirapikan spasinya.
2. **Sequence Padding & Truncating:** Untuk menyamakan dimensi input pada layer _Embedding_ LSTM, seluruh urutan token diseragamkan panjangnya menjadi **100 token** (`maxlen=100`, `padding="post"`), sehingga menghasilkan matriks sekuens latih berdimensi `(4429, 100)`. Pemilihan batas 100 token didasarkan pada hasil EDA di mana mayoritas dokumen memiliki panjang di bawah 100 kata.

### 5.4 Data Splitting

Sebanyak **5.537 data bersih** dibagi menggunakan **Stratified Split** berdasarkan kombinasi kolom `platform` dan `label` (`strat_key`) dengan `random_state=42`, lalu disimpan ke `./data/processed/` (`train.csv`, `val.csv`, `test.csv`) dengan kolom `["id", "clean_text", "platform", "label"]`:

- **Training set:** 80% (**4.429 sampel** — Label `0`: 2.578 [58,21%], Label `1`: 1.851 [41,79%])
- **Validation set:** 10% (**554 sampel** — Label `0`: 322 [58,12%], Label `1`: 232 [41,88%])
- **Test set:** 10% (**554 sampel** — Label `0`: 323 [58,30%], Label `1`: 231 [41,70%])

**Alasan Pemilihan Strategi Splitting:**  
Rasio **80 : 10 : 10** dipilih agar porsi 80% (4.429 sampel) memberikan cakupan kosakata yang memadai bagi pelatihan model ML klasik dan LSTM, sementara masing-masing 10% (554 sampel) digunakan secara terpisah untuk validasi (_tuning_ dan _EarlyStopping_) serta pengujian akhir (_test set_). Penggunaan _stratified split_ berbasis gabungan `platform` dan `label` menjaga proporsi kelas target maupun komposisi asal platform (`Facebook`, `TikTok`, `X`, `YouTube`) tetap merata di setiap subset, dan `random_state=42` menjamin hasil pembagian bersifat _reproducible_. Seluruh proses _fitting_ `TfidfVectorizer` dan `Tokenizer` dilakukan **hanya pada training set** untuk mencegah _data leakage_.

### 5.5 Data Balancing

Tidak dilakukan teknik _oversampling_ sintetis (seperti SMOTE) maupun _undersampling_ karena rasio kelas pada data latih sudah relatif seimbang (**58,21% kelas 0** vs **41,79% kelas 1**).

### 5.6 Ringkasan Data Preparation

| Langkah                          | Apa yang Dilakukan                                                                                                                       | Mengapa Penting                                                                                                  | Bagaimana Implementasinya                                                                                                                               |
| :------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1. Integrasi & Cleaning Teks** | Menggabungkan 2 dataset (`6.028` data), normalisasi `NFKC`, _lowercase_, hapus URL/mention/simbol non-alfabet, dan konversi _leetspeak_. | Menyatukan sumber data dan menyamakan variasi penulisan spam judi online agar dikenali sebagai fitur yang sama.  | Menggunakan `pd.concat()`, `unicodedata.normalize("NFKC", ...)`, dan regex (`re`) dalam fungsi `bersihkan_teks()`.                                      |
| **2. Deduplikasi & Filtering**   | Menghapus baris kosong dan duplikat pada `clean_text` (491 baris terhapus, tersisa **5.537 data**).                                      | Mencegah teks kembar bocor ke _validation/test set_ yang dapat membuat skor evaluasi bias.                       | Menggunakan filter `df["clean_text"] != ""` dan `.drop_duplicates(subset=["clean_text"])` pada Pandas.                                                  |
| **3. Stratified Splitting**      | Membagi data menjadi **4.429** _train_, **554** _val_, dan **554** _test_ berdasarkan `platform` + `label`.                              | Menjaga proporsi kelas (~58,2% : 41,8%) dan komposisi platform tetap merata di setiap subset.                    | Menggunakan `train_test_split(..., stratify=df_clean["strat_key"], random_state=42)` dan mengekspornya ke `./data/processed/*.csv`.                     |
| **4. TF-IDF & Sequence Padding** | Pembobotan TF-IDF (5.000 fitur, unigram-bigram) dan tokenisasi + _padding_ (panjang 100).                                                | Mengubah teks tidak terstruktur menjadi representasi numerik bagi model ML klasik dan LSTM tanpa _data leakage_. | `TfidfVectorizer` dan Keras `Tokenizer` di-_fit_ hanya pada `train_df`, di-_transform_ ke `val_df` dan `test_df`, lalu disimpan ke `./models/*.joblib`. |

---

## 6. MODELING **[M + O]**

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model **[M]**

**Nama Model:** Multinomial Naive Bayes  
**Teori Singkat:**  
Multinomial Naive Bayes adalah algoritma klasifikasi probabilistik berbasis Teorema Bayes yang menghitung probabilitas suatu dokumen termasuk ke dalam kelas tertentu berdasarkan kemunculan dan bobot kata di dalamnya.  
**Alasan Pemilihan:**  
Multinomial Naive Bayes dipilih sebagai _baseline_ karena sesuai dengan karakteristik dataset teks dalam proyek ini yang direpresentasikan ke dalam matriks TF-IDF berdimensi tinggi (5.000 fitur _sparse_ unigram dan bigram) serta memiliki perbedaan kosakata yang kontras antar kelas (seperti _slot_, _gacor_, _pola_, dan _maxwin_ pada kelas promosi vs kosakata percakapan umum pada kelas bukan promosi). Selain sederhana dan memiliki waktu pelatihan sangat cepat, model ini bisa berperan sebagai tolok ukur dasar untuk mengukur peningkatan performa dari model _advanced_ (Random Forest) dan _deep learning_ (LSTM).

#### 6.1.2 Hypothesis Space & Inductive Bias **[M]**

- **Model family / arsitektur:** Probabilistic Generative Classifier
- **Hypothesis space:** Himpunan fungsi klasifikasi linear pada ruang logaritma probabilitas fitur kata, di mana keputusan kelas ditentukan oleh penjumlahan skor _log-likelihood_ setiap kata/frasa ditambah _log-prior_ kelas.
- **Inductive bias / asumsi:** Mengasumsikan _conditional independence_ (setiap kata/frasa dianggap saling independen satu sama lain apabila kelasnya telah diketahui) serta menerapkan pendekatan _bag-of-words_ yang mengabaikan urutan dan struktur tata bahasa dalam kalimat.
- **Implikasi terhadap dataset Anda:** Asumsi ini cocok untuk mendeteksi teks promosi yang secara eksplisit memuat kata kunci perjudian, tetapi memiliki keterbatasan dalam memahami konteks kalimat yang mengandung negasi, edukasi, atau sindiran (misalnya _"stop judi online"_ atau keluhan korban _"rungkad main slot"_), serta promosi terselubung dengan variasi penulisan yang jarang muncul pada data latih.

#### 6.1.3 Implementasi (Ringkas) **[M]**

```python
from sklearn.naive_bayes import MultinomialNB

model_baseline = MultinomialNB(alpha=1.0, fit_prior=True)
model_baseline.fit(X_train, y_train)
y_val_pred = model_baseline.predict(X_val)
```

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi **[O]**

**Objective/loss yang dioptimalkan:** Log-likelihood kelas terhadap fitur TF-IDF dengan regularisasi _Laplace Smoothing_ (`alpha=1.0`).
**Parameter yang digunakan:**

```
- alpha: 1.0
- fit_prior: true
```

#### 6.1.5 Hasil Awal **[O → P]**

Evaluasi awal dilakukan pada **Validation Set (554 sampel)** menggunakan `tfidf_vectorizer.joblib` yang di-_fit_ hanya pada data latih (_test set_ tetap disimpan untuk evaluasi akhir pada Bab 7), dengan waktu pelatihan sebesar **0,0129 detik**:

| Subset Data                     |  Accuracy  | Precision  |   Recall   |  F1-Score  |
| :------------------------------ | :--------: | :--------: | :--------: | :--------: |
| **Training Set** (4.429 sampel) |   0,9381   |   0,9834   |   0,8666   |   0,9213   |
| **Validation Set** (554 sampel) | **0,9097** | **0,9789** | **0,8017** | **0,8815** |

**Detail Evaluasi per Kelas (Validation Set):**

| Kelas                       | Precision | Recall | F1-Score | Support |
| :-------------------------- | :-------: | :----: | :------: | :-----: |
| **0 - Bukan Promosi**       |  0,8736   | 0,9876 |  0,9271  |   322   |
| **1 - Promosi Judi Online** |  0,9789   | 0,8017 |  0,8815  |   232   |

Untuk meningkatkan nilai _Recall_ pada kelas promosi yang masih berada di angka `0,8017`, dilakukan pencarian _hyperparameter_ menggunakan `GridSearchCV` dengan skema _5-Fold Stratified Cross-Validation_ (`scoring="f1"`, waktu _tuning_ **0,45 detik**) pada ruang pencarian berikut:

- `alpha`: `[0.05, 0.1, 0.25, 0.5, 1.0, 2.0]`
- `fit_prior`: `[True, False]`

Kombinasi parameter terbaik yang diperoleh adalah **`alpha = 0,05`** dan **`fit_prior = False`** dengan nilai _Best CV F1-Score_ sebesar **0,9182**. Berikut perbandingan performa antara model baseline awal dan model hasil _tuning_ pada _Validation Set_:

| Model                      | Train F1 | Val Accuracy | Val Precision | Val Recall | Val F1-Score |
| :------------------------- | :------: | :----------: | :-----------: | :--------: | :----------: |
| **Multinomial NB (Awal)**  |  0,9213  |    0,9097    |  **0,9789**   |   0,8017   |    0,8815    |
| **Multinomial NB (Tuned)** |  0,9496  |  **0,9296**  |    0,9707     | **0,8578** |  **0,9108**  |

**Analisis Perubahan:**  
Penyesuaian parameter `alpha` menjadi `0,05` (memperhalus dampak _smoothing_ pada kata kunci yang jarang muncul) serta `fit_prior = False` berhasil meningkatkan **Val Recall** sebesar **+0,0561** (dari `0,8017` menjadi `0,8578`) dan **Val F1-Score** sebesar **+0,0293** (dari `0,8815` menjadi `0,9108`). Meskipun **Val Precision** mengalami sedikit penurunan sebesar `-0,0082`, nilainya tetap sangat tinggi di `0,9707` sehingga model _tuned_ jauh lebih efektif dalam menjaring komentar promosi judi online tanpa mengorbankan ketepatan prediksi.

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model **[M]**

**Nama Model:** [Random Forest Classifier]  
**Teori Singkat:**  
[Random Forest merupakan algoritma Machine Learning yang menggabungkan banyak Decision Tree untuk menghasilkan keputusan klasifikasi.Dalam proyek ini, Random Forest digunakan untuk mengklasifikasikan teks promosi judi online berdasarkan fitur teks yang sudah diubah menjadi representasi angka menggunakan TF-IDF.]

**Alasan Pemilihan:**  
[Mengapa memilih model ini? Random Forest dipilih karena mampu mempelajari pola yang lebih kompleks dibandingkan model baseline. Algoritma ini juga dapat menangkap hubungan antarfitur dan tidak hanya bergantung pada hubungan linear.]

**Keunggulan:**

- Mampu mempelajari pola yang kompleks.

- Menggabungkan banyak Decision Tree sehingga hasil prediksi lebih stabil.

- Dapat digunakan untuk klasifikasi data teks yang sudah diubah menjadi fitur numerik.

**Kelemahan:**

- Membutuhkan sumber daya komputasi lebih besar dibandingkan Naive Bayes.

- Proses pelatihan dapat lebih lama ketika jumlah pohon meningkat.

- Hasilnya dapat sulit diinterpretasikan karena terdiri dari banyak pohon keputusan.

#### 6.2.2 Hypothesis Space & Inductive Bias **[M]**

- **Model family / arsitektur:** [Ensemble Learning berbasis Decision Tree]
- **Hypothesis space:** [Kumpulan fungsi keputusan non-linear yang dibentuk dari gabungan banyak pohon keputusan
- **Inductive bias / asumsi:** [Menggunakan pemisahan fitur berdasarkan kondisi atau threshold tertentu]
- **Perbandingan dengan baseline:** [apa yang bisa dipelajari model ini yang tidak bisa baseline? Random Forest mampu mempelajari pola kombinasi fitur yang lebih kompleks, sedangkan Naive Bayes menggunakan pendekatan probabilitas]

#### 6.2.3 Implementasi (Ringkas) **[M]**

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# Menggunakan X_train, X_val dari TF-IDF vectorizer yang di-fit pada data latih (8.446 train, 1.056 val)
model_advanced = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    n_jobs=-1
)
model_advanced.fit(X_train, y_train)
```

#### Tabel Perbandingan Validation Set

| Model                         |  Accuracy  | Precision  |   Recall   |  F1-Score  |
| :---------------------------- | :--------: | :--------: | :--------: | :--------: |
| **Multinomial NB (Baseline)** |   0,9097   |   0,9789   |   0,8017   |   0,8815   |
| **Random Forest (Awal)**      | **0,9386** | **0,9901** | **0,8621** | **0,9217** |

#### Ringkasan Perbandingan

- **Performa Keseluruhan:** Random Forest awal unggul di seluruh metrik evaluasi pada _validation set_, yakni **F1-Score** (`0,9217` vs `0,8815`, selisih **+0,0402**), **Accuracy** (`0,9386` vs `0,9097`, selisih **+0,0289**), **Recall** (`0,8621` vs `0,8017`, selisih **+0,0604**), dan **Precision** (`0,9901` vs `0,9789`, selisih **+0,0112**).
- **Precision vs Recall:** Selain memiliki tingkat ketepatan prediksi positif yang sangat tinggi (`0,9901`), Random Forest mampu menekan jumlah komentar promosi judi online yang terlewat sehingga _Recall_-nya meningkat cukup tajam dibanding Multinomial Naive Bayes.
- **Alasan Perbedaan:** Kemampuan pohon keputusan dalam membentuk batas pemisahan non-linear dan menangkap interaksi antarfitur TF-IDF membuat Random Forest lebih efektif membedakan pola promosi terselubung maupun variasi kalimat dibandingkan asumsi independensi bersyarat pada Naive Bayes.

#### 6.2.4 Optimization: Hyperparameter Tuning **[O]**

**Parameter terbaik yang digunakan:**

```
- n_estimators: 100
- max_depth: None
- min_samples_split: 5
- min_samples_leaf: 1
- class_weight: 'balanced'
```

**Hyperparameter Tuning:**

- **Metode:** `RandomizedSearchCV` (`n_iter=12`, total 36 _fit_, waktu eksekusi **75,56 detik**)
- **Search space:**
  - `n_estimators`: `[100, 200, 300]`
  - `max_depth`: `[None, 60, 100]`
  - `min_samples_split`: `[2, 5, 10]`
  - `min_samples_leaf`: `[1, 2, 4]`
  - `class_weight`: `[None, 'balanced']`
- **Skema validasi:** 3-Fold _Stratified Cross-Validation_ (`scoring="f1"`) hanya pada _training set_, kemudian dievaluasi pada _validation set_.
- **Best CV F1-Score:** `0,9302`
- **Skor validasi sebelum vs sesudah tuning:** Val F1-Score meningkat sebesar **+0,0028** (dari `0,9217` menjadi `0,9245`), Val Accuracy meningkat **+0,0018** (`0,9386` menjadi `0,9404`), dan Val Recall meningkat **+0,0086** (`0,8621` menjadi `0,8707`).

#### 6.2.5 Kontrol Overfitting **[O]**

Pada parameter awal (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`), setiap pohon keputusan dalam Random Forest tumbuh bebas hingga daun murni sehingga skor _Training F1_ mencapai `0,9957` dengan _generalization gap_ sebesar `0,0740`. Untuk menekan risiko _overfitting_ pada matriks TF-IDF berdimensi tinggi, diterapkan mekanisme regulasi selama proses _tuning_:

- **Pembatasan pemecahan node (`min_samples_split` & `min_samples_leaf`):** Pengaturan optimal `min_samples_split=5` mensyaratkan minimal 5 sampel sebelum sebuah node dipecah, sehingga pohon tidak mudah membentuk cabang spesifik hanya untuk menghafal _noise_ pada 1–2 komentar latih.
- **Pengujian kedalaman pohon (`max_depth`):** Ruang pencarian menguji batasan kedalaman (`60` dan `100`) terhadap `None`; hasil terbaik tetap memanfaatkan `max_depth=None` yang telah dikendalikan secara efektif oleh `min_samples_split=5`.
- **Penyeimbangan bobot kelas (`class_weight='balanced'`):** Memberikan bobot penalti kesalahan yang proporsional terhadap kelas promosi sebagai kelas minoritas sehingga model lebih peka menangkap konten promosi (_Recall_ naik) sekaligus menurunkan _Train–Val F1 gap_ dari `0,0740` menjadi `0,0698`.

#### 6.2.6 Hasil Model **[O → P]**

Perbandingan performa Random Forest sebelum dan sesudah _hyperparameter tuning_ pada **Validation Set (554 sampel)**:

| Model                     | Train F1 | Val Accuracy | Val Precision | Val Recall | Val F1-Score | Gap (Train–Val F1) |
| :------------------------ | :------: | :----------: | :-----------: | :--------: | :----------: | :----------------: |
| **Random Forest (Awal)**  |  0,9957  |    0,9386    |  **0,9901**   |   0,8621   |    0,9217    |       0,0740       |
| **Random Forest (Tuned)** |  0,9943  |  **0,9404**  |    0,9854     | **0,8707** |  **0,9245**  |     **0,0698**     |

**Detail Evaluasi per Kelas dari Random Forest Tuned (Validation Set):**

| Kelas                       | Precision | Recall | F1-Score | Support |
| :-------------------------- | :-------: | :----: | :------: | :-----: |
| **0 - Bukan Promosi**       |  0,9140   | 0,9907 |  0,9508  |   322   |
| **1 - Promosi Judi Online** |  0,9854   | 0,8707 |  0,9245  |   232   |

Hasil _tuning_ berhasil meningkatkan performa generalisasi model pada _validation set_ sekaligus memperkecil _generalization gap_ sebesar `0,0042` dibanding konfigurasi awal. Peningkatan terlihat pada _Recall_ kelas promosi (`0,8621` $\rightarrow$ `0,8707`) dengan penurunan _Precision_ yang sangat kecil (`-0,0047`), sehingga lebih banyak komentar promosi judi online dapat terdeteksi tanpa menurunkan keandalan prediksi.

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model **[M]**

**Nama Model:** Long Short-Term Memory (LSTM)

**Jenis Deep Learning:**

- [ ] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [x] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
LSTM dipilih karena data pada proyek ini berupa teks media sosial dan komentar YouTube berbahasa Indonesia yang maknanya sangat bergantung pada **urutan kata dan konteks kalimat**. Berbeda dengan Multinomial Naive Bayes dan Random Forest (berbasis TF-IDF) yang hanya melihat kemunculan kata secara terpisah, LSTM membaca kalimat secara berurutan dari awal hingga akhir sehingga lebih baik dalam membedakan konteks kalimat—misalnya antara imbauan _"stop judi online"_ dengan ajakan promosi _"daftar slot gacor hari ini"_.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias **[M]**

- **Inductive bias arsitektur:** LSTM memiliki asumsi **ketergantungan berurutan (_sequential dependency_)**. Artinya, model menganggap urutan kemunculan kata menentukan makna kalimat, lalu menyimpan informasi penting dari kata-kata sebelumnya melalui memori internal (_cell state_) sambil mengabaikan informasi yang tidak relevan.
- **Hypothesis space:** Ruang fungsi non-linear yang mampu dipelajari oleh susunan layer (`Embedding` $\rightarrow$ `LSTM` $\rightarrow$ `Dense` $\rightarrow$ `Dropout` $\rightarrow$ `Output`) dengan kapasitas total **675.137 parameter** yang seluruhnya dapat dilatih (_trainable_).

**Deskripsi Layer:**

| No  | Layer (Tipe)              | Output Shape      | Jumlah Parameter | Fungsi Singkat                                                                                                                                 |
| :-: | :------------------------ | :---------------- | :--------------: | :--------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | `embedding` (`Embedding`) | `(None, 100, 64)` |     640.000      | Mengubah setiap ID kata (dari 10.000 kosakata) menjadi vektor angka berdimensi 64 agar kemiripan makna kata bisa dipelajari (`mask_zero=True`) |
|  2  | `lstm` (`LSTM`)           | `(None, 64)`      |      33.024      | Membaca urutan 100 kata menggunakan 64 unit memori untuk menangkap konteks kalimat (`dropout=0.2`)                                             |
|  3  | `dense` (`Dense`)         | `(None, 32)`      |      2.080       | Lapisan tersembunyi (_hidden layer_) dengan aktivasi `ReLU` untuk merangkum pola fitur sebelum klasifikasi                                     |
|  4  | `dropout` (`Dropout`)     | `(None, 32)`      |        0         | Mematikan 30% neuron secara acak saat latihan agar model tidak sekadar menghafal data latih (_overfitting_)                                    |
|  5  | `dense_1` (`Dense`)       | `(None, 1)`       |        33        | Lapisan keluaran dengan aktivasi `sigmoid` yang menghasilkan probabilitas `0`–`1` (bukan promosi vs promosi judi)                              |

- **Total parameters:** `675.137` (2,58 MB)
- **Trainable parameters:** `675.137` (2,58 MB)
- **Non-trainable parameters:** `0`

#### 6.3.3 Input & Preprocessing Khusus **[M]**

**Input shape:** `(4429, 100)` untuk _training set_ dan `(554, 100)` untuk _validation set_.

**Preprocessing khusus untuk Deep Learning:**

- **Tokenisasi Sekuens Integer:** Teks bersih diubah menjadi deretan ID kata menggunakan `lstm_tokenizer.joblib` (`num_words=10000`, `oov_token="<OOV>"`) yang sudah di-_fit_ hanya pada data latih untuk mencegah kebocoran data (_data leakage_).
- **Sequence Padding & Truncating:** Panjang seluruh kalimat diseragamkan menjadi **100 token** (`maxlen=100`, `padding="post"`, `truncating="post"`). Kalimat yang kurang dari 100 kata diisi angka `0` di bagian belakang, sedangkan kalimat yang terlalu panjang dipotong.
- **Zero Masking (`mask_zero=True`):** Diaktifkan pada layer _Embedding_ agar angka `0` pengisi kosong di belakang kalimat pendek diabaikan saat diproses oleh LSTM.
- **Tanpa Augmentasi Teks:** Tidak dilakukan augmentasi buatan agar variasi bahasa gaul dan istilah lokal pada komentar media sosial Indonesia tetap sesuai kondisi aslinya.

#### 6.3.4 Optimization: Konfigurasi Training **[O]**

**Training Configuration (Tahap Awal / Sanity Check Minggu 4):**

```text
- Optimizer        : Adam
- Learning rate    : 1e-3 (0,001)
- Loss function    : binary_crossentropy
- Metrics          : accuracy, auc (dilengkapi evaluasi F1-Score, Precision, dan Recall)
- Batch size       : 32
- Epochs           : 15 (berhenti otomatis pada Epoch 5 melalui EarlyStopping)
- Validation data  : Validation set terpisah (val.csv, 554 sampel); test set belum dipakai
- Callbacks        : EarlyStopping (monitor="val_loss", patience=3, restore_best_weights=True)
- Regularisasi     : Dropout 0,2 pada layer LSTM dan Dropout 0,3 setelah layer Dense
```

**Training Configuration (Model Final):**

```text
- Optimizer        : Adam
- Learning rate    : 1e-3 (0,001) dengan ReduceLROnPlateau (factor=0,5, patience=2, min_lr=1e-5)
- Loss function    : binary_crossentropy
- Metrics          : accuracy, auc (dilengkapi evaluasi Precision, Recall, dan F1-Score)
- Batch size       : 32
- Epochs           : 12 epoch
- Validation data  : Validation set terpisah (val.csv, 554 sampel); test set belum dipakai
- Callbacks        : ModelCheckpoint (monitor="val_loss", save_best_only=True) dan ReduceLROnPlateau
- Regularisasi     : Dropout 0,3 pada layer LSTM dan Dropout 0,4 setelah layer Dense
```

| Eksperimen                              |    Learning Rate     | Batch Size | Regularisasi        | Val Loss _(Best Epoch)_ | Val Metric                                                                | Waktu Latih |
| :-------------------------------------- | :------------------: | :--------: | :------------------ | :---------------------: | :------------------------------------------------------------------------ | :---------: |
| **Exp-1_Baseline** _(EarlyStopping)_    |        `1e-3`        |    `32`    | `Dropout(0.2, 0.3)` |  `0,1392` _(Epoch 2)_   | Acc: `0,9531`, Prec: `0,9640`, Rec: `0,9224`, F1: `0,9427`, AUC: `0,9869` |  `18,80 s`  |
| **Exp-2_LR5e-4_Reg** _(EarlyStopping)_  |        `5e-4`        |    `32`    | `Dropout(0.3, 0.4)` |  `0,1560` _(Epoch 3)_   | Acc: `0,9495`, Prec: `0,9904`, Rec: `0,8879`, F1: `0,9364`, AUC: `0,9828` |  `12,78 s`  |
| **Exp-3_LR3e-4_B64** _(EarlyStopping)_  |        `3e-4`        |    `64`    | `Dropout(0.3, 0.5)` |  `0,2357` _(Epoch 9)_   | Acc: `0,9422`, Prec: `0,9587`, Rec: `0,9009`, F1: `0,9289`, AUC: `0,9731` |  `13,85 s`  |
| **Final Model** (`lstm_gambling_final`) | `1e-3` _(+ReduceLR)_ |    `32`    | `Dropout(0.3, 0.4)` |  `0,1455` _(Epoch 2)_   | Acc: `0,9567`, Prec: `0,9643`, Rec: `0,9310`, F1: `0,9474`, AUC: `0,9838` |  `25,43 s`  |

> **Catatan Hasil Training Awal:** Pada _sanity check_ dengan batas maksimal 15 epoch (waktu latih `15,61 detik` di GPU T4 Google Colab), _training loss_ turun tajam dari `0,3817` menjadi `0,0130` tanpa error. Model mencapai titik terbaik di **Epoch 2** (`val_loss = 0,1392`, `val_accuracy = 0,9531`, `val_auc = 0,9869`), lalu mulai menunjukkan tanda _overfitting_ pada Epoch 3–5 sehingga `EarlyStopping` menghentikan proses secara otomatis di Epoch 5 dan mengembalikan bobot terbaik dari Epoch 2.

> **Alasan Pemilihan Konfigurasi Final:**  
> Berdasarkan perbandingan 3 eksperimen, **Exp-1 (`LR=1e-3, Batch=32`)** memberikan konvergensi tercepat dengan `Val Loss` terendah (`0,1392`) serta `Val F1` (`0,9427`) dan `Val AUC` (`0,9869`) tertinggi. Penurunan _learning rate_ pada Exp-2 (`5e-4`) memang meningkatkan _Precision_ (`0,9904`), tetapi menurunkan _Recall_ ke `0,8879`. Sementara kombinasi _learning rate_ kecil dan _batch size_ besar pada Exp-3 (`3e-4, 64`) memperlambat konvergensi dan menurunkan performa keseluruhan. Oleh karena itu, model final menggunakan **LR `1e-3` dan Batch Size `32`**, dengan peningkatan regularisasi **`Dropout(0.3, 0.4)`** untuk menekan _overfitting_, serta dilatih selama **12 epoch** menggunakan `ModelCheckpoint` dan `ReduceLROnPlateau` untuk menyimpan bobot terbaik.

#### 6.3.5 Implementasi (Ringkas) **[M + O]**

**Framework:** TensorFlow / Keras

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

tf.keras.utils.set_random_seed(42)

final_model = keras.Sequential([
    keras.Input(shape=(100,)),
    layers.Embedding(input_dim=10000, output_dim=64, mask_zero=True),
    layers.LSTM(64, dropout=0.3),
    layers.Dense(32, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid")
], name="lstm_gambling_final")

final_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="auc")]
)

checkpoint_cb = callbacks.ModelCheckpoint(
    filepath="./models/model_lstm_final.keras",
    monitor="val_loss",
    save_best_only=True,
    mode="min",
    verbose=1
)

reduce_lr_cb = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=1e-5,
    verbose=1
)

final_history = final_model.fit(
    X_train_seq, y_train,
    validation_data=(X_val_seq, y_val),
    epochs=12,
    batch_size=32,
    callbacks=[checkpoint_cb, reduce_lr_cb],
    verbose=1
)
```

#### 6.3.6 Training Process & Diagnosis Optimasi **[O]**

**Training Time:**  
`25,43 detik` untuk model final selama 12 epoch (total waktu 3 eksperimen awal adalah `45,43 detik`).

**Computational Resource:**  
GPU Tesla T4 pada platform Google Colab.

**Training History Visualization:**

![Training dan Validation Loss serta Accuracy per Epoch](.././models/lstm_training_plots.png)

**Contoh visualisasi yang WAJIB:**

1. **Training & Validation Loss** per epoch
2. **Training & Validation Accuracy/Metric** per epoch

**Analisis Training:**

- Apakah model mengalami overfitting? **Ya.** Model mulai mengalami _overfitting_ sejak Epoch 3. Hal ini terlihat dari `train_loss` yang terus menurun drastis hingga `0,0066` (akurasi latih `99,82%`) pada Epoch 12, sedangkan `val_loss` justru terus meningkat dari titik terendahnya `0,1455` (Epoch 2) menjadi `0,2730` (Epoch 12). Meski demikian, penggunaan `ModelCheckpoint(save_best_only=True)` berhasil menyimpan bobot terbaik dari Epoch 2 sehingga evaluasi akhir tetap optimal (`Accuracy: 95,67%`, `F1-Score: 94,74%`).
- Apakah model sudah converge? **Ya.** Model sudah mencapai konvergensi sangat cepat pada **Epoch 2** dengan `val_loss = 0,1455`, `val_accuracy = 0,9567`, dan `val_auc = 0,9838`.
- Apakah perlu lebih banyak epoch? **Tidak.** Menambah jumlah epoch di atas 12 tidak diperlukan karena titik optimal sudah tercapai pada Epoch 2; penambahan epoch hanya akan membuat model semakin menghafal data latih (_overfit_).
- Apakah learning rate sesuai (loss stabil/osilasi/lambat)? **Ya, sudah sesuai.** _Learning rate_ awal `1e-3` pada optimizer Adam mampu menurunkan _loss_ secara cepat dan stabil menuju titik optimal tanpa osilasi ekstrem. Penurunan _learning rate_ otomatis oleh `ReduceLROnPlateau` mulai Epoch 4 (`5e-4` hingga `3.125e-5`) tidak lagi menurunkan `val_loss` karena model sudah terlanjur _overfit_ pada data latih.

#### 6.3.7 Model Summary

```text
Model: "lstm_gambling_final"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ embedding_4 (Embedding)         │ (None, 100, 64)        │       640,000 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ lstm_4 (LSTM)                   │ (None, 64)             │        33,024 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_8 (Dense)                 │ (None, 32)             │         2,080 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_4 (Dropout)             │ (None, 32)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_9 (Dense)                 │ (None, 1)              │            33 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 2,025,413 (7.73 MB)
 Trainable params: 675,137 (2.58 MB)
 Non-trainable params: 0 (0.00 B)
 Optimizer params: 1,350,276 (5.15 MB)
```

---

## 7. EVALUATION **[P]**

### 7.1 Metrik Evaluasi

Karena proyek ini merupakan tugas **Binary Classification** pada data teks (_NLP Text Classification_), metrik evaluasi yang digunakan adalah:

- **Accuracy:** Mengukur persentase keseluruhan prediksi yang benar dari total data uji.
- **Precision:** Mengukur ketepatan model saat memprediksi suatu teks sebagai promosi judi online (meminimalkan _False Positive_ agar komentar normal tidak salah diblokir).
- **Recall:** Mengukur kemampuan model dalam menemukan seluruh konten promosi judi online yang sebenarnya (meminimalkan _False Negative_ agar promosi judi tidak lolos).
- **F1-Score (Metrik Utama):** Rata-rata nilai antara _Precision_ dan _Recall_ untuk menilai keseimbangan keduanya.
- **ROC-AUC:** Mengukur kemampuan model dalam memisahkan kelas promosi (`1`) dan bukan promosi (`0`) pada berbagai ambang batas (_threshold_).
- **Confusion Matrix:** Menampilkan rincian jumlah prediksi benar (_True Positive_, _True Negative_) dan salah (_False Positive_, _False Negative_) pada setiap kelas.

**Justifikasi pemilihan metrik:**
Pemilihan metrik ini selaras dengan _Objective_ pada Bab 3.2 yang mengoptimalkan fungsi _loss_ Cross-Entropy untuk klasifikasi biner dengan **F1-Score** sebagai tolok ukur keberhasilan utama. _Accuracy_ saja tidak cukup karena distribusi kelas pada dataset tidak sepenuhnya seimbang (**58,21% kelas 0** vs **41,79% kelas 1**), sehingga model yang cenderung menebak kelas mayoritas bisa terlihat memiliki akurasi tinggi meskipun gagal mendeteksi konten promosi. **F1-Score** memastikan model memiliki keseimbangan antara ketepatan deteksi (_Precision_) dan cakupan deteksi (_Recall_).

### 7.2 Hasil Evaluasi Model (pada Test Set)

#### 7.2.1 Model 1 : Multinomial Naive Bayes Tuned (Baseline)

**Metrik:**

```
- Accuracy: 0.9404
- Precision 0.9500
- Recall: 0.9048
- F1-Score: 0.9268
- ROC-AUC: 0.9842
```

**Confusion Matrix / Visualization:**  
![Confusion Matrix Test Set](../reports/figures/04_confusion_matrices_test.png)

#### 7.2.2 Model 2 Random Forest Tuned (Advanced/ML)

**Metrik:**

```
- Accuracy: 0.9531
- Precision: 0.9724
- Recall: 0.9134
- F1-Score: 0.9420
- ROC-AUC: 0.9903
```

**Confusion Matrix / Visualization:**  
![Confusion Matrix Test Set](../reports/figures/04_confusion_matrices_test.png)

**Feature Importance (jika applicable):**  
![Random Forest Feature Importance](../reports/figures/06_rf_feature_importance.png)

#### 7.2.3 Model 3 : LSTM Final (Deep Learning)

**Metrik:**

```
- Accuracy: 0.9404
- Precision: 0.9267
- Recall: 0.9307
- F1-Score: 0.9287
- ROC-AUC: 0.9841
```

**Confusion Matrix / Visualization:**  
![Confusion Matrix Test Set](../reports/figures/04_confusion_matrices_test.png)

**Training History:**  
[Sudah diinsert di Section 6.3.6]

**Test Set Predictions:**  

**1. Contoh Prediksi Benar**

| Aktual | Prediksi | Probabilitas | Potongan Teks |
| :---: | :---: | :---: | :--- |
| 0 | 0 | 0.0005 | `bila yang bicara hukum paham dan mengerti tentang hukum pakar hukum tata negara feri amsari menyinggung adanya upaya men...` |
| 1 | 1 | 0.9707 | `bisnisad pg soft...` |
| 0 | 0 | 0.0531 | `mampus mael...` |
| 1 | 1 | 0.9956 | `yang mau order apk bot spaceman stok terbatas...` |
| 0 | 0 | 0.0376 | `belum ada bolong mak bet...` |

**2. Contoh Prediksi Salah**

| Aktual | Prediksi | Probabilitas | Potongan Teks |
| :---: | :---: | :---: | :--- |
| 1 | 0 | 0.0853 | `udah apa fyp viral beatdeluxemodifikasi motorbeatmodifikasi metic...` |
| 0 | 1 | 0.8498 | `pragmatic love itu cinta yang didasarkan kepercayaan dan toleransi jadi kalau ga kenal banyak banget gabisa jatuh cinta ...` |
| 0 | 1 | 0.6382 | `suka tidak suka absennya arkhan fikri membuat permainan timnas indonesia u e terasa berbeda pemain satu ini punya pengal...` |
| 1 | 0 | 0.3556 | `paying boys...` |
| 1 | 0 | 0.0460 | `el capcut maxxwin jjepep satpamloby...` |

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan:**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Training Time | Inference Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multinomial NB (Tuned)** | 0.9404 | 0.9500 | 0.9048 | 0.9268 | 0.9842 | 0.01 s | 0.0057 |
| **Random Forest (Tuned)** | **0.9531** | **0.9724** | 0.9134 | **0.9420** | **0.9903** | 75.56 s (Tuning) | 0.0946 |
| **LSTM (Final)** | 0.9404 | 0.9267 | **0.9307** | 0.9287 | 0.9841 | 25.43 s | 1.3700 |

**Visualisasi Perbandingan:**  
![Perbandingan Performa Model pada Test Set](../reports/figures/05_model_comparison_test.png)

### 7.4 Analisis Hasil

**Interpretasi:**

1. **Model Terbaik:**  
   Berdasarkan evaluasi pada *test set* (554 sampel), **Random Forest (Tuned)** menjadi model terbaik secara keseluruhan karena meraih performa tertinggi pada metrik utama, yaitu **Accuracy 0,9531**, **F1-Score 0,9420**, dan **ROC-AUC 0,9903**. Sementara itu, **LSTM (Final)** (`model_lstm_final.keras`) berada di posisi kedua secara keseluruhan (**Accuracy 0,9404**, **F1-Score 0,9287**), namun unggul pada metrik **Recall (0,9307)** sehingga paling efektif dalam menekan jumlah komentar promosi judi online yang lolos dari deteksi.

2. **Perbandingan dengan Baseline:**  
   Dibandingkan dengan *baseline* **Multinomial Naive Bayes**, baik Random Forest maupun LSTM menunjukkan peningkatan performa yang konsisten di seluruh metrik evaluasi. Hal ini membuktikan bahwa pendekatan *ensemble* dan *deep learning* jauh lebih mampu menangani variasi kosakata dan pola kalimat promosi judi online dibanding model probabilistik sederhana. Selain itu, di antara variasi eksperimen LSTM sendiri, `model_lstm_final.keras` tetap menjadi konfigurasi yang paling seimbang dibandingkan Exp-2 (yang terlalu konservatif sehingga Recall turun menjadi 0,8879) dan Exp-3 (yang belajar lebih lambat).

3. **Trade-off:**  
   Terdapat *trade-off* yang jelas antara kompleksitas komputasi dan cara model memahami teks. **Random Forest** dengan fitur TF-IDF lebih ringan dan cepat dalam proses inferensi serta tidak membutuhkan sumber daya GPU sebesar *deep learning*. Sebaliknya, **LSTM** memiliki **2.025.413 parameter** (mayoritas pada lapisan *embedding* dan LSTM) dengan waktu latih **25,43 detik** (12 *epoch*), sehingga komputasinya lebih berat, namun mampu membaca urutan kata dalam kalimat untuk menangkap konteks yang lebih kompleks.

4. **Error Analysis:**  
   Kesalahan prediksi yang paling sering terjadi umumnya berupa *False Negative* pada komentar promosi yang sengaja menyamarkan ejaan (misalnya menyisipkan angka, simbol, atau spasi tidak wajar agar terhindar dari filter kata kunci) serta komentar yang terlalu pendek sehingga minim konteks. Pada *test set*, tingginya **Recall LSTM (0,9307)** membuat *False Negative* dapat ditekan hingga sekitar **6,93%**, sedangkan *False Positive* muncul pada komentar normal yang menggunakan bahasa gaul atau kata-kata yang kebetulan mirip dengan istilah promosi.

5. **Overfitting/Underfitting & Generalization Gap:**  
   Pada pelatihan LSTM hingga 12 *epoch*, *training loss* terus turun hingga **0,0055** (akurasi latih **0,9982**), sementara *validation loss* terbaik dicapai pada **Epoch 2 (0,1455)** sebelum akhirnya naik kembali menjadi **0,2730**. Hal ini menunjukkan potensi *overfitting* jika pelatihan diteruskan, yang berhasil dicegah menggunakan `ModelCheckpoint` dengan menyimpan bobot terbaik dari Epoch 2. Jika dibandingkan antara *validation set* (F1-Score 0,9474) dan *test set* (F1-Score 0,9287), terdapat *generalization gap* sebesar ~1,87% pada LSTM, sedangkan Random Forest (Tuned) mampu melakukan generalisasi sedikit lebih baik pada *test set* (F1-Score 0,9420).

6. **Kesesuaian Inductive Bias:**  
   Asumsi (*inductive bias*) masing-masing model terbukti selaras dengan karakteristik data komentar media sosial. Pendekatan *ensemble* berbasis pohon keputusan (**Random Forest + TF-IDF**) sangat efektif menangkap kombinasi kata kunci dan frasa spesifik yang khas pada promosi judi online, sehingga menghasilkan akurasi dan ROC-AUC tertinggi. Di sisi lain, *inductive bias* sekuensial pada **LSTM** yang memproses urutan kata terbukti mampu menangkap konteks kalimat dengan cepat sejak 2–3 *epoch* awal dan menghasilkan Recall tertinggi pada data uji.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

Berdasarkan hasil evaluasi selama eksperimen, berikut adalah ringkasan iterasi perbaikan yang dilakukan pada siklus *lifecycle* pemodelan:

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
| --- | --- | --- | --- |
| *Baseline* Multinomial Naive Bayes kurang optimal dalam menangkap kombinasi frasa dan konteks urutan kata | **[M] Desain Model** | Mengimplementasikan model *ensemble* (**Random Forest**) dan *deep learning* sekuensial (**LSTM**) untuk membandingkan performa representasi teks | Peningkatan performa yang konsisten; **Random Forest (Tuned)** meraih F1-Score tertinggi (**0,9420**) dan **LSTM** meraih Recall tertinggi (**0,9307**) pada *test set* |
| Pelatihan LSTM hingga 12 *epoch* menunjukkan gejala *overfitting* (*training loss* turun ke 0,0055, sedangkan *validation loss* naik dari 0,1455 ke 0,2730) | **[O] Optimasi** | Menerapkan `ModelCheckpoint` untuk menyimpan bobot terbaik pada Epoch 2 serta menguji variasi *learning rate* dan *dropout* (Exp-2 dan Exp-3) | Mencegah penurunan generalisasi akibat *overfitting* dan menghasilkan konfigurasi paling seimbang pada `model_lstm_final.keras` (F1-Score validasi 0,9474; *test set* 0,9287) |

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**  
Berdasarkan hasil evaluasi pada *test set* (554 sampel), model **Random Forest (Tuned)** merupakan model terbaik secara keseluruhan dengan capaian **Accuracy 0,9531 (95,31%)**, **Precision 0,9724**, **Recall 0,9134**, **F1-Score 0,9420**, dan **ROC-AUC 0,9903**. Performa ini mengungguli **LSTM (Final)** (F1-Score 0,9287) dan **Multinomial Naive Bayes (Tuned)** (F1-Score 0,9268), meskipun **LSTM (Final)** tetap mencatatkan nilai **Recall** tertinggi (**0,9307**) dalam menjaring konten promosi judi online.

**Alasan:**  
Pendekatan *ensemble* berbasis pohon keputusan pada **Random Forest** yang dipadukan dengan fitur **TF-IDF (unigram dan bigram)** terbukti sangat efektif menangkap kombinasi kata kunci dan frasa spesifik yang khas pada teks promosi judi online. Selain itu, Random Forest memiliki kemampuan generalisasi yang lebih stabil pada *test set* dengan *inference time* yang jauh lebih cepat (**0,0946 detik**) dibandingkan LSTM (**1,3700 detik**), serta mampu menjaga keseimbangan *precision* dan *recall* terbaik (F1-Score = 0,9420) dengan tingkat pemisahan kelas yang sangat tinggi (ROC-AUC = 0,9903).

**Pencapaian Goals:**  
Seluruh target proyek pada Section 3.3 telah tercapai. Dataset multi-platform (media sosial dan komentar YouTube) berhasil dibersihkan dan diproses tanpa *data leakage*, ketiga model klasifikasi (Multinomial Naive Bayes, Random Forest, dan LSTM) telah dibangun dan dievaluasi secara komparatif, serta model terbaik (**Random Forest Tuned**) berhasil melampaui target awal F1-Score di atas 0,85 (mencapai **0,9420**). Model ini siap digunakan untuk mendukung identifikasi konten promosi judi online secara otomatis sejalan dengan tujuan SDG 3 (Target 3.4).

**Insight dari Data:**

- **Tingginya Variasi Penulisan dan *Noise*:** Teks promosi judi online di media sosial dan komentar YouTube banyak mengandung *noise* seperti tautan (`2.423` kemunculan), *mention* (`526` kemunculan), karakter *stylized Unicode*, serta penyamaran huruf-angka (*leetspeak* seperti `g4cor`), sehingga normalisasi `NFKC` dan pembersihan berbasis *regex* sangat krusial sebelum pemodelan.
- **Distribusi Panjang Teks yang *Right-Skewed*:** Mayoritas teks berukuran pendek dengan median **17 kata** dan persentil ke-75 sebesar **35 kata**, meskipun terdapat *outlier* hingga **1.359 kata**; hal ini membuat pembatasan panjang sekuens (*padding*) pada **100 kata** sudah sangat memadai tanpa membebani komputasi.
- **Kebutuhan *Stratified Split* Berbasis Platform:** Meskipun proporsi kelas target secara keseluruhan relatif seimbang (**58,21%** bukan promosi vs **41,79%** promosi), distribusi label di tiap platform (X, TikTok, Facebook, dan YouTube) berbeda-beda sehingga pembagian data (*train/val/test*) wajib menggunakan stratifikasi gabungan `platform` dan `label` serta deduplikasi agar bebas dari *data leakage*.

**Insight dari Modeling:**

- **Keunggulan TF-IDF + *Ensemble* pada Dataset Menengah:** **Random Forest (Tuned)** dengan fitur TF-IDF (*unigram* dan *bigram*) memberikan performa terbaik secara keseluruhan pada *test set* (**Accuracy 0,9531**, **F1-Score 0,9420**, **ROC-AUC 0,9903**) serta waktu inferensi yang jauh lebih cepat (**0,0946 detik**) dibandingkan LSTM (**1,3700 detik**), karena kata kunci dan frasa spesifik promosi judi online sudah cukup kuat menjadi pembeda.
- **Kekuatan *Recall* vs Risiko *Overfitting* pada LSTM:** **LSTM (Final)** mampu menangkap konteks urutan kata sehingga meraih **Recall tertinggi (0,9307)** pada *test set* (paling sedikit meloloskan konten promosi), namun model ini cepat mengalami *overfitting* setelah **Epoch 2** pada ukuran data latih yang terbatas (`4.429` sampel), sehingga penggunaan `ModelCheckpoint` sangat penting untuk mengunci bobot terbaik.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap                      | Keputusan Kunci | Pelajaran |
| -------------------------- | --------------- | --------- |
| **L** – Learning Problem   | Merumuskan masalah sebagai *Binary Classification* teks promosi judi online (`0` vs `1`) yang selaras dengan SDG 3 (Target 3.4); menggabungkan dataset Hugging Face dan hasil *crawling* YouTube (`6.028` $\rightarrow$ `5.537` data bersih); menerapkan normalisasi `NFKC`, konversi *leetspeak*, deduplikasi, serta *stratified split* (80:10:10) berbasis `platform` + `label`. | Pembersihan *noise* khas media sosial (tautan, *mention*, *leetspeak*) dan deduplikasi sebelum *splitting* sangat krusial untuk mencegah *data leakage* serta menjaga proporsi tiap platform tetap merata di semua subset. |
| **M** – Model Design       | Merancang tiga model dengan *inductive bias* berbeda: **Multinomial Naive Bayes** (*baseline* probabilistik TF-IDF), **Random Forest** (*ensemble* non-linear TF-IDF unigram-bigram), dan **LSTM** (*deep learning* sekuensial dengan *Embedding*, `mask_zero=True`, dan `maxlen=100`). | Representasi TF-IDF yang dipadukan dengan *ensemble* pohon keputusan sangat efektif menangkap kombinasi kata kunci/frasa spesifik promosi judi, sedangkan arsitektur sekuensial LSTM lebih unggul dalam membaca urutan dan konteks kalimat. |
| **O** – Optimization       | Melakukan *tuning* `GridSearchCV` pada Naive Bayes (`alpha=0,05`, `fit_prior=False`), `RandomizedSearchCV` pada Random Forest (`min_samples_split=5`, `class_weight='balanced'`), serta 3 eksperimen pada LSTM hingga menetapkan model final (`Adam`, `lr=1e-3`, `batch_size=32`, `Dropout(0.3, 0.4)`, 12 *epoch*) dengan `ModelCheckpoint` dan `ReduceLROnPlateau`. | Pada data latih berukuran menengah (`4.429` sampel), model LSTM cepat mencapai konvergensi (Epoch 2) namun rentan *overfitting* pada *epoch* berikutnya, sehingga penggunaan `ModelCheckpoint` dan regularisasi (*dropout*) sangat penting untuk mengunci bobot terbaik. |
| **P** – Predict & Evaluate | Mengevaluasi ketiga model pada *test set* (`554` sampel) dengan **F1-Score** sebagai metrik utama (didukung Accuracy, Precision, Recall, ROC-AUC, dan Confusion Matrix), serta melakukan *error analysis* pada contoh prediksi salah. | **Random Forest (Tuned)** terbukti menjadi model terbaik secara keseluruhan (F1-Score `0,9420`, ROC-AUC `0,9903`) dengan waktu inferensi jauh lebih cepat dibanding LSTM, sementara **LSTM** meraih Recall tertinggi (`0,9307`), menunjukkan pentingnya mempertimbangkan *trade-off* antara performa dan efisiensi komputasi. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**  
Model klasifikasi yang dihasilkan dapat dimanfaatkan sebagai sistem penyaringan (*filtering*) atau moderasi komentar otomatis bagi kreator YouTube, pengelola akun media sosial, maupun moderator komunitas digital. Dengan waktu inferensi yang sangat cepat (**0,0946 detik**) dan *Precision* tinggi (**0,9724**), model **Random Forest (Tuned)** dapat diintegrasikan ke dalam *pipeline* API atau bot moderasi untuk menandai dan menyembunyikan komentar promosi judi online secara otomatis tanpa banyak memblokir komentar pengguna normal.

**Kontribusi terhadap SDGs:**  
Proyek ini berkontribusi secara tidak langsung terhadap **SDG 3 (*Good Health and Well-Being*) — Target 3.4** (meningkatkan kesehatan mental dan kesejahteraan) melalui upaya preventif di ruang digital. Secara terukur, model terbaik mampu mendeteksi konten promosi judi online dengan **F1-Score 0,9420** dan **Recall 0,9134** (serta hingga **0,9307** pada LSTM), sehingga berpotensi mengurangi paparan iklan perjudian yang dapat memicu perilaku adiktif di masyarakat.  
Meski demikian, kontribusi ini memiliki beberapa keterbatasan: model hanya menganalisis teks (belum memproses konten gambar atau video), masih rentan terhadap penyamaran ejaan baru yang sangat ekstrem atau komentar yang terlalu pendek, serta hanya berfungsi sebagai alat bantu teknis penyaringan konten—bukan solusi tunggal untuk mengatasi kecanduan judi tanpa dukungan edukasi dan regulasi.

**Pembelajaran yang didapat:**  
Melalui proyek ini, tim mempelajari penerapan alur kerja *Machine Learning Lifecycle* (**L–M–O–P**) secara utuh dan sistematis. Beberapa poin penting yang dipelajari meliputi pentingnya pembersihan *noise* teks khas media sosial (normalisasi `NFKC`, konversi *leetspeak*, dan deduplikasi) sebelum *data splitting* untuk mencegah *data leakage*, pemahaman mengenai *trade-off* antara model *ensemble* berbasis TF-IDF (Random Forest) dan *deep learning* sekuensial (LSTM) pada dataset berukuran menengah, serta cara mendiagnosis *overfitting* dan melakukan optimasi model secara terukur.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**

- [x] Mengumpulkan lebih banyak data
- [x] Menambah variasi data
- [x] Feature engineering lebih lanjut

**Model:**

- [x] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [x] Ensemble methods (combining models)
- [x] Transfer learning dengan model yang lebih besar

**Deployment:**

- [x] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**

- [ ] Model compression (pruning, quantization)
- [x] Improving inference speed
- [x] Reducing model size

**Catatan Penjelasan Pengembangan:**
- **Data:** Penambahan jumlah dan variasi data diperlukan karena model LSTM cepat mengalami *overfitting* setelah Epoch 2 pada 4.429 sampel latih, serta masih terdapat kesalahan pada penyamaran ejaan ekstrem (seperti `maxxwin`) maupun teks sangat pendek. *Feature engineering* lanjutan juga dapat mencakup penanganan pemisah tanda baca (misalnya `g.a.c.o.r`) serta pemanfaatan fitur gambar (`image_path`) untuk klasifikasi multimodal.
- **Model:** Arsitektur *Bidirectional LSTM* (Bi-LSTM) atau *transfer learning* menggunakan model bahasa Indonesia pra-latih (seperti IndoBERT) berpotensi memahami konteks ambigu secara lebih baik (misalnya kata *"pragmatic"* pada konteks non-judi). Selain itu, penggabungan (*ensemble*) antara **Random Forest** (unggul di *Precision* 0,9724) dan **LSTM** (unggul di *Recall* 0,9307) dapat dieksplorasi untuk meningkatkan keseimbangan deteksi.
- **Deployment & Optimization:** Mengemas model terbaik (**Random Forest Tuned**) ke dalam REST API (`FastAPI`/`Flask`) agar  mendukung implementasi nyata sebagai bot moderasi komentar. Untuk model *deep learning* (`2.025.413` parameter / `7,73 MB` dengan waktu inferensi `1,3700 detik`), optimasi kecepatan inferensi dan ukuran model diperlukan agar lebih ringan saat dijalankan di lingkungan produksi.

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [\[uas-Klasifikasi-Promosi-Judi-Online\]](https://github.com/davinrafaelsuryatmoko/uas-Klasifikasi-Promosi-Judi-Online/tree/master)

**Repository harus berisi:**

- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**

```
project/
├── app/                                     # aplikasi Streamlit
│   ├── requirements.txt
│   └── streamlit_app.py
├── data/                                    # [L] dataset
│   ├── processed/
│   │   ├── test.csv
│   │   ├── train.csv
│   │   └── val.csv
│   └── raw/
│       ├── hf_dataset.csv
│       └── youtube_comments.csv
├── docs/                                    # dokumentasi & laporan proyek
│   ├── 09_LAMPIRAN_B.md
│   └── Laporan_Proyek ML_LMOP.md
├── models/                                  # model & artefak tersimpan
│   ├── lstm_model_summary.txt
│   ├── lstm_tokenizer.joblib
│   ├── lstm_training_plots.png
│   ├── model_lstm_final.keras
│   ├── model_lstm_initial.keras
│   ├── model_nb_baseline.joblib
│   ├── model_nb_tuned.joblib
│   ├── model_rf_tuned.joblib
│   └── tfidf_vectorizer.joblib
├── notebooks/                               # eksperimen per tahap lifecycle
│   ├── 01_learning_problem_eda.ipynb        # [L]
│   ├── 02_data_preparation.ipynb            # [L]
│   ├── 03_model_design_advanced_ml.ipynb    # [M]
│   ├── 03_model_design_baseline_ml.ipynb    # [M]
│   ├── 04_deep_learning_design.ipynb        # [M]
│   ├── 04_tuning_advanced_ml.ipynb          # [O]
│   ├── 04_tuning_baseline_ml.ipynb          # [O]
│   ├── 05_deep_learning_optimization.ipynb  # [O]
│   └── 05_evaluation_comparison.ipynb       # [P]
├── reports/
│   └── figures/                             # visualisasi hasil EDA & evaluasi
│       ├── 01_class_distribution_platform.png
│       ├── 01_class_distribution_platform_old.png
│       ├── 02_word_length_distribution.png
│       ├── 02_word_length_distribution_old.png
│       ├── 03_top_ngrams_comparison.png
│       ├── 03_top_ngrams_comparison_old.png
│       ├── 04_confusion_matrices_test.png
│       ├── 05_model_comparison_test.png
│       └── 06_rf_feature_importance.png
├── .gitigonore
├── README.md
└── requirements.txt
```

### 10.2 Environment & Dependencies

**Python Version:** 3.13.18

**Main Libraries & Versions:**

```text
numpy==2.4.6
pandas==2.2.3
scikit-learn==1.6.1
joblib==1.6.0
tensorflow==2.21.0
matplotlib==3.10.0
seaborn==0.13.2
```

### 10.3 Reproducibility Checklist

- [x] Random seed ditetapkan (misal 42) di semua library
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning
- [x] Versi library tercatat

---

## 11. TIMELINE PENGERJAAN (6 MINGGU)

Pengerjaan mengikuti urutan lifecycle L → M → O → P dengan satu iterasi perbaikan. Rincian tugas per minggu ada di file panduan terpisah: **Panduan_Tahapan_6_Minggu.md**.

| Minggu | Fokus Lifecycle            | Aktivitas                                                                                                                                               | Deliverable / Checkpoint                                                                     |
| ------ | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| **1**  | **L** – Learning Problem   | Mahasiswa mengajukan ide sendiri selaras dengan satu SDG, pilih dataset, studi literatur, rumuskan problem statement, target, objective, data (Bab 1–3) | Formulir ide + proposal singkat 1–2 halaman; ide & dataset disetujui dosen. **Checkpoint 1** |
| **2**  | **L** – Data               | Data understanding, EDA (opsional), cleaning, transformasi, splitting (Bab 4–5)                                                                         | Notebook data preparation + repo GitHub dibuat                                               |
| **3**  | **M** – Model Design       | Rancang & latih Model 1 (baseline) dan Model 2 (advanced); jelaskan hypothesis space & inductive bias (Bab 6.1–6.2)                                     | Hasil baseline & advanced pada validation set. **Checkpoint 2**                              |
| **4**  | **M → O**                  | Tuning Model 2; desain arsitektur Model 3 (deep learning) dan training pertama (Bab 6.2.4, 6.3.1–6.3.5)                                                 | Model DL berjalan end-to-end (training awal)                                                 |
| **5**  | **O** – Optimization       | Optimasi Model 3: eksperimen learning rate/batch size/regularisasi, plot loss/metric, diagnosis konvergensi (Bab 6.3.4–6.3.7)                           | Model DL terlatih (≥10 epoch) + tabel eksperimen. **Checkpoint 3**                           |
| **6**  | **P** – Predict & Evaluate | Evaluasi test set, perbandingan 3 model, error analysis, iterasi perbaikan, kesimpulan, video, finalisasi repo (Bab 7–10)                               | Laporan final + GitHub + video + presentasi                                                  |

**Catatan untuk dosen:**

- Enam minggu memberi ruang tambahan untuk tahap Optimization, tempat mahasiswa biasanya paling banyak mengalami kendala (training deep learning, tuning, overfitting).
- Tiga checkpoint (akhir minggu 1, 3, dan 5) membantu mendeteksi keterlambatan lebih awal.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen                                                                          | Tahap | Bobot    |
| --------------------------------------------------------------------------------- | ----- | -------- |
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2)                    | L     | 10%      |
| Problem formulation (target, objective, data), latar belakang & referensi         | L     | 10%      |
| Data understanding & data preparation (tanpa data leakage)                        | L     | 10%      |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias   | M     | 15%      |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric             | M + O | 15%      |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen        | O     | 10%      |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P     | 20%      |
| Reproducibility: GitHub, README, requirements, struktur folder                    | –     | 5%       |
| Video pembahasan & kualitas penulisan laporan                                     | –     | 5%       |
| **Total**                                                                         |       | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**

- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia)                                   | Contoh arah ide ML (inspirasi)                                                  |
| --- | -------------------------------------------------- | ------------------------------------------------------------------------------- |
| 1   | Tanpa Kemiskinan                                   | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular)          |
| 2   | Tanpa Kelaparan                                    | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular)       |
| 3   | Kehidupan Sehat dan Sejahtera                      | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes    |
| 4   | Pendidikan Berkualitas                             | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5   | Kesetaraan Gender                                  | Deteksi ujaran kebencian atau bias gender pada teks                             |
| 6   | Air Bersih dan Sanitasi Layak                      | Prediksi kelayakan/kualitas air minum (tabular)                                 |
| 7   | Energi Bersih dan Terjangkau                       | Forecasting konsumsi atau produksi energi (time series)                         |
| 8   | Pekerjaan Layak dan Pertumbuhan Ekonomi            | Klasifikasi lowongan kerja atau prediksi pengangguran                           |
| 9   | Industri, Inovasi, dan Infrastruktur               | Deteksi kerusakan jalan (image); predictive maintenance                         |
| 10  | Berkurangnya Kesenjangan                           | Pengenalan bahasa isyarat (image); analisis akses layanan publik                |
| 11  | Kota dan Permukiman yang Berkelanjutan             | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas                    |
| 12  | Konsumsi dan Produksi yang Bertanggung Jawab       | Klasifikasi jenis sampah (image); prediksi limbah makanan                       |
| 13  | Penanganan Perubahan Iklim                         | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan               |
| 14  | Ekosistem Lautan                                   | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang     |
| 15  | Ekosistem Daratan                                  | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra                 |
| 16  | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud                                |
| 17  | Kemitraan untuk Mencapai Tujuan                    | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah           |

---

## LAMPIRAN B. FORMULIR PENGAJUAN IDE (DIKUMPULKAN PADA CHECKPOINT 1)

| Komponen                                                 | Isian Mahasiswa                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Nama / NIM                                               | Alan Herva Ikhsan Saputra (244311001) dan Davin Rafael Suryatmoko (244311007)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Judul ide                                                | Klasifikasi Teks Promosi Judi Online Berbahasa Indonesia pada Media Sosial dan Komentar YouTube Menggunakan Machine Learning dan Deep Learning                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| SDG & target yang dipilih                                | SDG 3 – Good Health and Well-Being (Kehidupan Sehat dan Sejahtera), Target 3.4. Proyek ini diharapkan dapat mendukung upaya mengurangi paparan konten promosi judi online yang berpotensi berdampak buruk terhadap kesehatan mental dan kesejahteraan masyarakat.                                                                                                                                                                                                                                                                                                                                     |
| Masalah nyata yang diangkat                              | Promosi judi online marak ditemukan di media sosial dan kolom komentar YouTube dengan beragam variasi penulisan, istilah samaran, singkatan, maupun simbol. Volume konten yang besar membuat identifikasi manual tidak efisien, sehingga dibutuhkan sistem klasifikasi teks berbasis Machine Learning dan Deep Learning yang terstruktur dan dapat direproduksi untuk membedakan teks promosi judi online (1) dan non-promosi (0).                                                                                                                                                                                            |
| Tugas ML (Target & jenis tugas)                          | Target: Kolom label biner (1 = promosi judi online, 0 = bukan promosi judi online).Jenis tugas: Supervised Learning – Binary Text Classification (klasifikasi biner pada data teks).                                                                                                                                                                                                                                                                                                                                                                                                                |
| Objective & metrik utama                                 |Membangun, mengoptimalkan, dan membandingkan model klasifikasi teks pada alur siklus LMOP (Learning Problem, Model Design, Optimization, Predict & Evaluate) menggunakan artefak data (train.csv, val.csv, test.csv) serta model tersimpan (model_nb_baseline.joblib, model_nb_tuned.joblib, model_rf_tuned.joblib, dan model_lstm_final.keras).Metrik utama: F1-Score (dengan capaian model LSTM terbaik pada evaluasi validation set 554 sampel sebesar 0,9474, didukung Accuracy 0,9567, Precision 0,9643, Recall 0,9310, dan ROC-AUC 0,9838; pastikan mencantumkan hasil test set akhir dari 05_evaluation_comparison.ipynb bila sudah final).                                                                                                                                                                                                                                                                                                                                                                          |
| Dataset (sumber, URL, ukuran, jenis data)                | 1. Indonesian Online Gambling Promotion Multimodal Dataset — Sumber: Hugging Face (0xRafie), URL: [https://huggingface.co/datasets/0xRafie/indonesian-gambling-multimodal-dataset] , ukuran: 5.028 data (dari platform Facebook, TikTok, dan X), jenis data: teks berbahasa Indonesia dan gambar (pada proyek ini dimanfaatkan data teksnya, disimpan di data/raw/hf_dataset.csv).2.YouTube Comments Gambling Dataset (data/raw/youtube_comments.csv) — Sumber: hasil crawling mandiri komentar YouTube berbahasa Indonesia. Ukuran: 1.000 data, jenis data: teks berbahasa Indonesia (format CSV).Total gabungan awal berjumlah 6.028 data (5.028 + 1.000) dengan 5 kolom (id, text_caption, image_path, platform, label), yang kemudian melalui tahapan data preparation (02_data_preparation.ipynb) dan dipisah menjadi train.csv, val.csv, dan test.csv di folder data/processed/.                                         |
| Rencana tiga model (baseline / advanced / deep learning) |1. Baseline: Multinomial Naive Bayes dengan fitur TF-IDF (model_nb_baseline.joblib dan hasil tuning model_nb_tuned.joblib dengan tfidf_vectorizer.joblib), 2. Advanced ML: Random Forest dengan fitur TF-IDF (model_rf_tuned.joblib), 3. Deep Learning: Long Short-Term Memory (model_lstm_final.keras beserta lstm_tokenizer.joblib dan checkpoint terbaik pada Epoch 2, val_loss = 0,1455). Seluruh model dievaluasi dan dibandingkan menggunakan metrik yang seragam pada notebook evaluasi (05_evaluation_comparison.ipynb).                                                                                                                                                                                                                                                                                                                                                   |
| Risiko & pertimbangan etika (bias, privasi)              | Dataset berpotensi mengandung bias domain maupun bahasa akibat perbedaan karakteristik sumber data (media sosial dan komentar YouTube), variasi slang/ejaan tidak baku, serta konteks ambigu (misalnya berita atau edukasi anti-judi online yang menyebut kata kunci terkait). Dari sisi privasi, pengolahan hanya difokuskan pada teks untuk keperluan akademik tanpa mengumpulkan, mengekspos, atau mengidentifikasi data pribadi maupun identitas pemilik akun.                                                                                                                                                                                                                       |
| Referensi awal (minimal 2)                               | 1. Riza, F. J. M., Guntara, R. G., & Nugraha, M. R. (2025). Implementasi Algoritma Naive Bayes untuk Filtrasi Spam Komentar Judi Online pada YouTube. Indonesian Journal of Digital Business, 5(2), 411–423. [https://doi.org/10.17509/ijdb.v5i2.88641] ,2. Pratama, M. L. A., Yusuf, M. E., Ramdhani, M. R., Fathoni, & Ibrahim, A. (2026). Deteksi dan Klasifikasi Konten Promosi Judi Online pada Media Sosial YouTube Menggunakan Pendekatan Natural Language Processing dan Machine Learning. JATI (Jurnal Mahasiswa Teknik Informatika), 10(3). [https://doi.org/10.36040/jati.v10i3.18440] |

**Kriteria persetujuan dosen:**

- [ ] Ide berasal dari mahasiswa dan tidak duplikat
- [ ] Selaras jelas dengan satu SDG dan targetnya
- [ ] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [ ] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [ ] Layak untuk tiga model termasuk deep learning dalam 6 minggu
