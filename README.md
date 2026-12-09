# Klasifikasi Teks Promosi Judi Online Berbahasa Indonesia pada Media Sosial dan Komentar YouTube Menggunakan Machine Learning dan Deep Learning

## Identitas Kelompok

| Nama | NIM | Program Studi | 
| ----- | ----- | ----- | 
| Alan Herva Ikhsan Saputra | 244311001 | Teknologi Rekayasa Perangkat Lunak | 
| Davin Rafael Suryatmoko | 244311007 | Teknologi Rekayasa Perangkat Lunak | 

* **Mata Kuliah:** Data Science
* **Dosen Pengampu:** Gus Nanang Syaifuddiin, S.Kom., M.Kom.
* **Tahun Akademik:** 2024 / Semester 5
* **Aplikasi Web (Streamlit):** [Buka Aplikasi Online](https://klasifikasi-promosi-judi-online-kelompok-8.streamlit.app/)
* **Dokumentasi Lengkap:** [Laporan Proyek ML (L-M-O-P)](docs/Laporan_Proyek%20ML_LMOP.md) | [Formulir Pengajuan Ide](docs/09_LAMPIRAN_B.md)

## Deskripsi Proyek

Proyek Data Science ini dirancang untuk mendeteksi dan mengklasifikasikan teks promosi judi online berbahasa Indonesia secara otomatis ke dalam dua kelas (*Binary Classification*), yaitu **Promosi Judi Online (`1`)** dan **Bukan Promosi (`0`)**. Penyebaran promosi judi online di media sosial dan kolom komentar YouTube kerap menggunakan variasi penulisan tidak baku (seperti *leetspeak* dan karakter simbolik Unicode) untuk menghindari filter otomatis. Melalui komparasi pendekatan *Machine Learning* dan *Deep Learning* berbasis kerangka **ML Lifecycle (L-M-O-P)**, proyek ini menyediakan solusi penyaringan konten yang akurat dan efisien.

## Dataset

Penelitian ini menggabungkan dua sumber dataset teks berbahasa Indonesia dari empat platform digital (**X, TikTok, Facebook, dan YouTube**):

1. **Indonesian Online Gambling Promotion Multimodal Dataset** — [Hugging Face (`0xRafie`)](https://huggingface.co/datasets/0xRafie/indonesian-gambling-multimodal-dataset) (**5.028 data** dari X, TikTok, dan Facebook; penelitian ini memfokuskan pemodelan pada fitur teks `text_caption`).

2. **YouTube Comments Gambling Dataset** — hasil *crawling* mandiri dari kolom komentar YouTube berbahasa Indonesia (**1.000 data**).

**Ringkasan Statistik Dataset:**

* **Total Data Mentah:** 6.028 baris (3.333 bukan promosi \[55,29%\], 2.695 promosi judi online \[44,71%\])

* **Total Data Bersih (setelah *cleaning* & deduplikasi):** 5.537 baris unik (3.223 bukan promosi \[58,21%\], 2.314 promosi \[41,79%\])

* **Pembagian Data (*Stratified Split* 80 : 10 : 10 berdasarkan `platform` + `label`):**

  * **Training Set:** 4.429 sampel

  * **Validation Set:** 554 sampel

  * **Test Set:** 554 sampel

## Metode

Pengembangan sistem mengikuti kerangka **ML Lifecycle (L-M-O-P)** dengan membandingkan tiga tingkat kompleksitas model klasifikasi teks:

1. **Preprocessing & Ekstraksi Fitur:**

   * Pembersihan teks meliputi normalisasi Unicode (`NFKC`), *case folding*, penghapusan URL/`@mention`/simbol non-alfabet, serta normalisasi *leetspeak* (seperti `g4cor` $\rightarrow$ `gacor`).

   * **TF-IDF Vectorizer** (`max_features=5000`, unigram & bigram) untuk model *Machine Learning* klasik.

   * **Tokenizer & Sequence Padding** (`num_words=10000`, `maxlen=100`) untuk model *Deep Learning*.

2. **Model 1 – Baseline Model: Multinomial Naive Bayes**

   Model probabilistik berbasis kemunculan kata (*bag-of-words*) sebagai tolok ukur performa awal yang cepat dan ringan untuk klasifikasi teks.

3. **Model 2 – Advanced ML Model: Random Forest**

   Model *ensemble* berbasis gabungan banyak *Decision Tree* untuk menangkap interaksi fitur non-linear antar kata/frasa pada matriks TF-IDF.

4. **Model 3 – Deep Learning Model: Long Short-Term Memory (LSTM)**

   Arsitektur *Recurrent Neural Network* (RNN) dengan layer *Embedding* (`mask_zero=True`) untuk mempelajari konteks dan ketergantungan urutan kata dalam kalimat secara sekuensial.

## Hasil Evaluasi (Test Set)

Evaluasi akhir dilakukan pada **554 sampel *test set*** menggunakan **F1-Score** sebagai metrik utama:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Training Time | Inference Time | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| **Multinomial NB (Tuned)** | 0.9404 | 0.9500 | 0.9048 | 0.9268 | 0.9842 | 0.01 s | 0.0057 s | 
| **Random Forest (Tuned)** ⭐ | **0.9531** | **0.9724** | 0.9134 | **0.9420** | **0.9903** | 75.56 s *(Tuning)* | 0.0946 s | 
| **LSTM (Final)** | 0.9404 | 0.9267 | **0.9307** | 0.9287 | 0.9841 | 25.43 s | 1.3700 s | 

* **Model Terbaik:** **Random Forest (Tuned)** dipilih sebagai model terbaik secara keseluruhan karena meraih **F1-Score tertinggi (`0,9420`)**, **Accuracy (`95,31%`)**, **ROC-AUC (`0,9903`)**, serta waktu inferensi yang jauh lebih cepat (`0,0946 detik`).

* **Keunggulan LSTM:** **LSTM (Final)** meraih nilai **Recall tertinggi (`0,9307`)**, sehingga paling efektif menekan jumlah komentar promosi yang lolos dari deteksi.

## Cara Menjalankan Aplikasi (Streamlit)

Aplikasi web interaktif menggunakan model **Random Forest (Tuned)** dapat diakses secara langsung melalui tautan berikut:

- **Akses Online:** [https://klasifikasi-promosi-judi-online-kelompok-8.streamlit.app/](https://klasifikasi-promosi-judi-online-kelompok-8.streamlit.app/)

Untuk menjalankannya secara lokal (Python 3.13):

```bash
# 1. Clone repository
git clone https://github.com/davinrafaelsuryatmoko/uas-Klasifikasi-Promosi-Judi-Online.git
cd uas-Klasifikasi-Promosi-Judi-Online

# 2. Install dependensi aplikasi
pip install -r app/requirements.txt

# 3. Jalankan aplikasi Streamlit
streamlit run app/streamlit_app.py
```

## Tujuan & Keterkaitan SDGs

* Mengolah dan membersihkan gabungan dataset teks promosi judi online dari media sosial dan komentar YouTube agar siap digunakan tanpa *data leakage*.

* Membangun, mengoptimasi, dan membandingkan performa **Multinomial Naive Bayes**, **Random Forest**, dan **LSTM** dengan target capaian **F1-Score > 0,85** pada *test set*.

* Mendukung pencapaian **SDG 3 – Good Health and Well-Being (Target 3.4)** dan **SDG 16 (Target 16.6)** melalui pengembangan model deteksi otomatis yang membantu mengurangi paparan konten promosi judi online di ruang digital.

> **Catatan Etika:** Dataset yang digunakan hanya memuat teks publik untuk keperluan penelitian akademik tanpa mengumpulkan atau mengidentifikasi informasi pribadi pemilik akun.

## Struktur Repository

```text
uas-Klasifikasi-Promosi-Judi-Online/
├── app/                                     # Aplikasi web Streamlit
│   ├── requirements.txt
│   └── streamlit_app.py
├── data/                                    # [L] Dataset
│   ├── raw/                                 # Dataset mentah (hf_dataset.csv & youtube_comments.csv)
│   └── processed/                           # Hasil split bersih (train.csv, val.csv, test.csv)
├── docs/                                    # Dokumentasi & laporan proyek
│   ├── 09_LAMPIRAN_B.md                     # Formulir pengajuan ide (Checkpoint 1)
│   └── Laporan_Proyek ML_LMOP.md            # Laporan lengkap kerangka ML Lifecycle (L-M-O-P)
├── models/                                  # Model terlatih (.joblib / .keras), vectorizer, & tokenizer
├── notebooks/                               # Eksperimen per tahap lifecycle
│   ├── 01_learning_problem_eda.ipynb        # [L] Data Understanding & Visualisasi EDA
│   ├── 02_data_preparation.ipynb            # [L] Data Cleaning, Splitting, & Feature Extraction
│   ├── 03_model_design_baseline_ml.ipynb    # [M] Desain Baseline (Multinomial NB)
│   ├── 03_model_design_advanced_ml.ipynb    # [M] Desain Advanced ML (Random Forest)
│   ├── 04_deep_learning_design.ipynb        # [M] Desain Deep Learning (LSTM)
│   ├── 04_tuning_baseline_ml.ipynb          # [O] Tuning Multinomial NB
│   ├── 04_tuning_advanced_ml.ipynb          # [O] Tuning Random Forest
│   ├── 05_deep_learning_optimization.ipynb  # [O] Eksperimen & Optimasi LSTM
│   └── 05_evaluation_comparison.ipynb       # [P] Evaluasi Akhir & Perbandingan 3 Model
├── reports/
│   └── figures/                             # Grafik EDA, training history, & confusion matrix
├── .gitignore
├── README.md
└── requirements.txt
```
