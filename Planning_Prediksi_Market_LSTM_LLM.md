# Planning Pengembangan Sistem Prediksi Market
## Perbaikan Pipeline LSTM + Integrasi Analisa Sentimen LLM

**Repo referensi:** `yulius98/Prediksi-Market`
**Dokumen ini disusun untuk:** Yulius
**Status:** Draft v1

---

## 0. Catatan Realistis Sebelum Mulai

Penting untuk meluruskan ekspektasi di awal agar planning ini dieksekusi dengan tujuan yang tepat:

- **Tidak ada model yang bisa memprediksi harga saham/crypto secara "super akurat"** dalam arti presisi tinggi dan konsisten. Pasar finansial sangat dipengaruhi oleh informasi baru yang secara definisi tidak bisa diprediksi (earnings surprise, kebijakan, sentimen mendadak). Ini prinsip dasar di quant finance (efficient market hypothesis).
- **Target realistis proyek ini**: meningkatkan *directional accuracy* (ketepatan arah naik/turun) dan menurunkan error relatif terhadap baseline naif secara **konsisten dan teruji**, bukan mengejar angka akurasi tinggi yang sebenarnya menyesatkan (lihat Fase 1).
- Tujuan akhir yang lebih jujur: sistem *decision-support* yang membantu analisa, bukan mesin prediksi yang bisa "dipercaya penuh" untuk trading otomatis.

Dengan pemahaman ini, dokumen dilanjutkan dengan target: **model yang lebih andal, teruji dengan benar, dan informatif** — bukan "sempurna".

---

## 1. Ringkasan Fase

| Fase | Fokus | Estimasi Waktu |
|------|-------|-----------------|
| Fase 1 | Perbaikan bug & pipeline dasar (data leakage, metrik, baseline) | 1–2 minggu |
| Fase 2 | Validasi model yang benar (walk-forward, feature engineering teknikal) | 1–2 minggu |
| Fase 3 | Implementasi LLM untuk analisa sentimen pasar | 2–3 minggu |
| Fase 4 | Penggabungan LSTM + LLM (fusion) | 2–3 minggu |
| Fase 5 | Evaluasi end-to-end, backtesting, dokumentasi | 1–2 minggu |

Total estimasi: **7–12 minggu**, bisa dikerjakan iteratif (tiap fase menghasilkan sistem yang tetap bisa dijalankan, bukan menunggu semua selesai).

---

## 2. Fase 1 — Perbaikan Bug & Pipeline Dasar

Tujuan fase ini: memastikan angka evaluasi yang dihasilkan **jujur dan bisa dipercaya**. Tanpa ini, semua pengembangan di fase berikutnya dibangun di atas fondasi yang menyesatkan.

### 2.1 Perbaiki Data Leakage pada Scaler
- **Masalah**: `MinMaxScaler` di-*fit* ke seluruh dataset sebelum train/test split → statistik dari data masa depan bocor ke training.
- **Aksi**:
  1. Split data berdasarkan waktu (time-based split) **sebelum** scaling.
  2. `scaler.fit_transform()` hanya pada data training.
  3. `scaler.transform()` (bukan fit) untuk data test/validation.
- **Kriteria selesai**: scaler tidak pernah "melihat" data test selama fit.

### 2.2 Ganti Metrik "Akurasi" yang Menyesatkan
- **Masalah**: `accuracy = (1 - MAE/mean_price) * 100` menghasilkan angka tinggi palsu karena fluktuasi harga kecil dibanding levelnya.
- **Aksi**: tambahkan metrik berikut, tampilkan semuanya di laporan evaluasi:
  - **Directional Accuracy** — persentase prediksi arah (naik/turun) yang benar
  - **MAPE** (Mean Absolute Percentage Error)
  - **R²** (koefisien determinasi)
  - **RMSE, MAE** (tetap dipakai, tapi bukan sebagai satu-satunya patokan)
- **Kriteria selesai**: laporan evaluasi tidak lagi menampilkan "akurasi 90%+" tanpa konteks metrik lain.

### 2.3 Tambahkan Baseline Pembanding
- **Masalah**: tidak ada cara mengetahui apakah LSTM benar-benar lebih baik dari tebakan sederhana.
- **Aksi**: implementasikan dan selalu bandingkan terhadap:
  - **Naive persistence**: prediksi besok = harga hari ini
  - **Simple moving average** sebagai baseline kedua
- **Kriteria selesai**: setiap eksperimen model baru wajib menampilkan perbandingan metrik vs kedua baseline ini.

### 2.4 Ubah Target Prediksi ke Return, Bukan Harga Absolut
- **Masalah**: harga level cenderung membuat model "malas" — belajar shortcut mendekati nilai hari sebelumnya.
- **Aksi**: ubah target `y` menjadi log return atau persentase perubahan harga (`(P_t+1 - P_t) / P_t`), lalu konversi balik ke harga saat inferensi.
- **Kriteria selesai**: distribusi target lebih stasioner (bisa dicek dengan uji stasioneritas sederhana, misal ADF test).

### 2.5 Perbaiki Prediksi Multi-Step Iteratif
- **Masalah**: saat rolling prediksi ke hari berikutnya, hanya `Close` yang di-update, indikator lain (RSI, MACD, dst) tetap statis → error terakumulasi.
- **Aksi**: gunakan pendekatan **direct multi-output** yang konsisten (model sudah punya `Dense(days_ahead)`, pastikan dipakai penuh, bukan iteratif per hari), atau hitung ulang indikator teknikal secara sintetis di tiap langkah iterasi.

### 2.6 Perbaiki Fitur Fundamental (EPS, P/E)
- **Masalah**: nilai di-forward-fill konstan sepanjang tahun → nyaris tanpa informasi harian.
- **Aksi**: ubah jadi fitur "delta terhadap rilis kuartalan sebelumnya", atau keluarkan dari fitur model harian dan pindahkan ke modul fair-value analysis terpisah (yang memang sudah ada di kode).

### 2.7 Housekeeping Kode
- Tambahkan `random.seed()` dan `tf.random.set_seed()` untuk reproducibility.
- Hilangkan `input()` interaktif dari `use_pretrained_model()`, ganti dengan parameter fungsi agar bisa dijalankan non-interaktif (penting untuk fase otomasi berikutnya).
- Tambahkan unit test dasar untuk fungsi-fungsi murni (`add_indicators`, `create_multistep_dataset`, `calculate_fair_value`).

**Output Fase 1**: pipeline LSTM yang sama fungsinya, tapi hasil evaluasinya jujur dan bisa dipercaya sebagai baseline untuk fase berikutnya.

---

## 3. Fase 2 — Validasi yang Benar & Penguatan Sisi Teknikal

### 3.1 Walk-Forward Validation
- **Masalah**: split train/test statis 80/20 tidak merepresentasikan berbagai rezim pasar (bull/bear/sideways).
- **Aksi**: implementasikan expanding atau rolling window backtest — latih di window 1, uji di window 2, geser, ulangi beberapa kali.
- **Output**: distribusi metrik (bukan satu angka), sehingga terlihat konsistensi model di berbagai periode.

### 3.2 Hyperparameter Tuning Terstruktur
- Ganti nilai hardcoded (`LSTM_UNITS`, `DROPOUT_RATE`, `look_back`) dengan pencarian otomatis (Optuna atau KerasTuner), dievaluasi dengan walk-forward validation di atas — bukan single split.

### 3.3 Eksperimen Arsitektur Pembanding
- Bandingkan LSTM dengan:
  - ARIMA/SARIMA (baseline statistik klasik)
  - GRU (alternatif lebih ringan)
  - Regresi sederhana pada fitur teknikal
- Tujuan: memastikan kompleksitas LSTM sepadan dengan gain akurasinya. Kalau tidak, pertimbangkan model lebih sederhana yang lebih mudah di-maintain.

**Output Fase 2**: model teknikal (LSTM) yang tervalidasi dengan benar, siap jadi salah satu input di fase fusion.

---

## 4. Fase 3 — Implementasi LLM untuk Analisa Sentimen Pasar

### 4.1 Sumber Data
- Berita keuangan (RSS/API dari portal berita ekonomi Indonesia, misal Kontan/CNBC Indonesia/Bisnis.com — cek ketersediaan API resmi/legal)
- Laporan keuangan kuartalan (untuk ringkasan earnings surprise)
- Opsional: media sosial/X untuk sentimen retail (perlu API resmi, hati-hati soal ToS & biaya)

### 4.2 Desain Sentiment Scoring
- Gunakan LLM untuk menghasilkan skor kontinu, misal **-1 (sangat negatif) sampai +1 (sangat positif)**, per artikel/berita.
- Agregasi harian: rata-rata skor semua berita relevan hari itu → `Sentiment_Score`.
- Tambahkan `Sentiment_Momentum` = perubahan skor dari hari sebelumnya.
- Tambahkan `Sentiment_Volume` = jumlah berita relevan hari itu (proxy tingkat perhatian pasar).

### 4.3 Earnings/Report Summarization
- LLM meringkas laporan kuartalan menjadi skor kualitatif (beat/miss ekspektasi analis), dipakai sebagai fitur event-driven — menggantikan EPS/P/E statis dari Fase 1.6.

### 4.4 Penanganan Look-Ahead Bias (Kritis)
- **Aturan wajib**: timestamp sentimen harus **lebih awal** dari timestamp target prediksi.
- Kalau proses scoring LLM makan waktu (batch harian), masukkan lag realistis — misal sentimen sampai jam 15:00 hari H dipakai untuk prediksi harga penutupan H+1, bukan H.
- Dokumentasikan pipeline timestamp secara eksplisit agar tidak terulang jadi bug data leakage versi baru.

### 4.5 Infrastruktur
- Pipeline scoring LLM berjalan terpisah dari training loop (batch job harian), hasil disimpan di tabel baru di `model_history.db` atau file terpisah (`sentiment_scores.db`), bukan di-generate on-the-fly saat training — supaya biaya API terkontrol dan hasil reproducible.
- Cache hasil skor per artikel agar tidak perlu memanggil LLM berulang untuk data historis yang sama.

**Output Fase 3**: dataset sentimen harian yang bersih, timestamp-aman, siap digabung ke pipeline teknikal.

---

## 5. Fase 4 — Penggabungan LSTM (Teknikal) + LLM (Sentimen)

Dilakukan bertahap, dari yang paling cepat divalidasi ke yang paling kompleks:

### 5.1 Tahap A — Early Fusion (mulai di sini)
- Tambahkan `Sentiment_Score`, `Sentiment_Momentum`, `Sentiment_Volume` sebagai kolom fitur tambahan ke input LSTM yang sudah ada.
- Perubahan kode minimal — masuk ke `features` list dan `MinMaxScaler` yang sama.
- **Validasi wajib**: ukur dengan walk-forward backtest (Fase 2.1) apakah menambah fitur ini **menurunkan** error dibanding tanpa fitur sentimen. Kalau tidak ada perbaikan signifikan, jangan lanjut ke tahap B — evaluasi ulang kualitas sentiment scoring dulu.

### 5.2 Tahap B — Late Fusion (kalau Tahap A menunjukkan sinyal positif)
- Pisahkan jadi dua model: Model A (LSTM teknikal, sudah ada), Model B (sinyal dari sentimen, bisa berupa model klasifikasi sederhana bullish/neutral/bearish).
- Gabungkan lewat weighted ensemble, bobot dicari lewat meta-model kecil (regresi linier) yang dilatih di atas output kedua model.
- Kelebihan: tiap model bisa dievaluasi & didiagnosis terpisah.

### 5.3 Tahap C — Hybrid Multi-Input Architecture (opsional, paling canggih)
- Satu model dengan dua branch input (technical time-series + sentiment time-series) yang di-*concatenate* sebelum output layer.
- Memungkinkan model menangkap interaksi non-linear (mis. "RSI oversold + sentimen positif = sinyal beli kuat").
- Direkomendasikan hanya jika Tahap A & B sudah terbukti memberi *lift* konsisten — arsitektur ini lebih sulit didebug dan butuh data lebih banyak untuk generalisasi baik.

**Output Fase 4**: model gabungan yang tervalidasi bertahap, dengan bukti kuantitatif di tiap tahap bahwa penggabungan benar-benar menambah value (bukan sekadar menambah kompleksitas).

---

## 6. Fase 5 — Evaluasi End-to-End & Dokumentasi

### 6.1 Backtesting Realistis
- Simulasikan strategi trading sederhana berbasis sinyal model (mis. beli jika prediksi naik >X%, jual jika turun) di atas data historis out-of-sample.
- Bandingkan return strategi vs **buy-and-hold** sebagai benchmark akhir yang paling jujur.
- Sertakan biaya transaksi & slippage realistis dalam simulasi — jangan diabaikan.

### 6.2 Laporan Akhir
- Ringkasan metrik semua fase (Fase 1 baseline → Fase 5 final) dalam satu tabel perbandingan.
- Dokumentasi asumsi, keterbatasan, dan kondisi pasar di mana model cenderung gagal (mis. saat volatilitas ekstrem/black swan).

### 6.3 Monitoring Berkelanjutan
- Rencana retraining berkala (mis. bulanan) karena rezim pasar berubah.
- Alert otomatis jika performa model di data baru turun signifikan di bawah baseline naif — tanda model perlu retrain/investigasi.

---

## 7. Risiko & Mitigasi

| Risiko | Mitigasi |
|--------|----------|
| Overfitting ke periode historis tertentu | Walk-forward validation wajib di semua fase |
| Biaya API LLM membengkak (sentiment scoring) | Batch harian + caching, bukan real-time per request |
| Sentiment scoring bias/tidak konsisten | Uji inter-rater dengan beberapa prompt/model, ambil skor rata-rata |
| Look-ahead bias tersembunyi | Audit timestamp secara eksplisit sebelum training (Fase 3.4) |
| Model kompleks tapi tidak lebih baik dari baseline | Selalu wajibkan perbandingan vs naive persistence di setiap fase |
| Kesalahan interpretasi hasil sebagai "sinyal trading pasti benar" | Dokumentasikan eksplisit sebagai decision-support, bukan otomasi trading tanpa pengawasan |

---

## 8. Ringkasan Prioritas Eksekusi

1. **Jangan mulai Fase 3/4 sebelum Fase 1 selesai** — dua bug di Fase 1 (data leakage & metrik palsu) membuat semua pengukuran selanjutnya tidak valid.
2. Fase 2 (walk-forward validation) adalah fondasi pengukuran untuk menilai apakah tiap penambahan di Fase 3–4 benar-benar membantu.
3. Di Fase 4, **jangan lompat ke Tahap C langsung** — buktikan value di Tahap A dulu dengan data kuantitatif, baru naik kompleksitas.
