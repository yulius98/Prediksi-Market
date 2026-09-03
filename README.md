# Sistem Prediksi Pasar — LSTM + Analisa Sentimen LLM

Sistem *decision-support* untuk memprediksi harga saham/crypto dengan
**LSTM (teknikal)** digabung dengan **analisa sentimen pasar berbasis LLM**.
Proyek ini mengikuti rencana pengembangan pada
`Planning_Prediksi_Market_LSTM_LLM.md` dan diimplementasikan dalam 5 fase:
perbaikan pipeline, validasi walk-forward, sentimen LLM, fusion, dan
evaluasi end-to-end.

> ⚠️ **Catatan realistis**: tidak ada model yang bisa memprediksi pasar secara
> "super akurat". Output sistem ini bersifat **decision-support** untuk
> membantu analisa, BUKAN jaminan trading otomatis. Target utama adalah
> meningkatkan *directional accuracy* dan menurunkan error secara konsisten
> terhadap baseline naif, bukan mengejar angka akurasi tinggi yang menyesatkan.

---

## Fitur Utama

### Fase 1 — Pipeline yang Jujur
- **Anti data-leakage**: split time-based **sebelum** scaling (`MinMaxScaler`
  hanya di-fit pada data training).
- **Target return**, bukan harga absolut — model dilatih memprediksi
  persentase perubahan harga, lalu dikonversi balik ke harga.
- **Metrik jujur**: Directional Accuracy, MAPE, R², RMSE, MAE (bukan "akurasi
  90%+" palsu).
- **Baseline pembanding**: naive persistence & SMA-20 untuk tahu apakah LSTM
  benar-benar lebih baik dari tebakan sederhana.
- **Beyond/indikator teknikal**: RSI, MACD, Bollinger Bands, SMA, dst.
- **Fair-value analysis**: modul terpisah untuk EPS/P/E (tidak lagi jadi fitur
  harian yang menyesatkan).

### Fase 2 — Validasi yang Benar
- **Walk-forward validation** (expanding window) — mengukur konsistensi model
  di berbagai rezim pasar, menghilangkan split statis 80/20.
- **Hyperparameter tuning** otomatis via KerasTuner (`--tune`).
- **Eksperimen arsitektur pembanding**: LSTM vs GRU vs regresi teknikal vs
  ARIMA vs SARIMA (`--experiment`).

### Fase 3 — Analisa Sentimen Pasar via LLM
- Kolektor berita dari RSS portal ekonomi Indonesia (Kontan, CNBC Indonesia,
  Bisnis) + berita global (Yahoo, CNBC, Investing).
- **Sentiment scoring kontinu −1 s/d +1** per artikel (LLM OpenAI-compatible;
  fallback lexicon tanpa jaringan).
- **Agregasi harian**: `Sentiment_Score`, `Sentiment_Momentum`,
  `Sentiment_Volume`.
- **Earnings summarization** → skor kualitatif beat/miss.
- **Anti look-ahead**: timestamp sentimen di-lag agar tidak bocor ke masa
  depan.
- **Infrastruktur batch + caching**: hasil disimpan di `sentiment_scores.db`
  terpisah, biaya API terkontrol & reproducible.

### Fase 4 — Fusion LSTM + Sentimen (bertahap)
- **Tahap A — Early Fusion**: tambah kolom sentimen sebagai fitur LSTM,
  divalidasi A/B (tanpa vs dengan sentimen).
- **Tahap B — Late Fusion**: meta-learner (regresi linier) menggabungkan
  Model A (teknikal) + Model B (sinyal sentimen).
- **Tahap C — Hybrid Multi-Input**: satu model dua-branch (teknikal +
  sentimen), hanya bila Tahap A/B terbukti memberi *lift*.

### Fase 5 — Evaluasi End-to-End
- **Backtesting realistis**: strategi trading vs buy-and-hold, **termasuk
  biaya transaksi + slippage**.
- **Laporan akhir**: tabel metrik semua fase + dokumentasi asumsi & kondisi
  di mana model cenderung gagal.
- **Monitoring berkelanjutan**: deteksi drift performa vs baseline naive +
  peringatan retraining berkala.

---

## Struktur Proyek

```
├── app.py                 # UI Streamlit (dashboard interaktif)
├── main.py                # CLI utama + orkestrasi pipeline LSTM
├── pipeline.py            # Pure functions inti (metrik, scaling, baseline, dataset)
├── validation.py          # Fase 2: walk-forward, tuning, eksperimen arsitektur
├── sentiment.py           # Fase 3: kolektor RSS, scoring LLM, anti look-ahead
├── fusion.py              # Fase 4: early/late/hybrid fusion LSTM+sentimen
├── evaluation.py          # Fase 5: backtest, laporan, monitoring drift
├── test_*.py              # Unit test tiap modul (jalankan via pytest)
├── requirements.txt       # Dependensi Python
├── Dockerfile             # Build image (Python 3.12)
└── Planning_Prediksi_Market_LSTM_LLM.md  # Dokumen perencanaan 5 fase
```

---

## Persyaratan

- **Python 3.12** (TensorFlow tidak mendukung Python 3.14+). Disarankan
  menggunakan environment virtual.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

- **API LLM (opsional)**: salin `.env.example` ke `.env` dan isi
  `OPENAI_API_KEY` untuk scoring sentimen via LLM. Tanpa key, sistem otomatis
  memakai fallback lexicon (tanpa jaringan).

```dotenv
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1   # opsional (Groq dll)
OPENAI_MODEL=gpt-4o-mini                    # opsional
```

---

## Cara Penggunaan

### 1. Jalankan UI (Streamlit)

```bash
streamlit run app.py
```

Buka `http://localhost:8501`. Atur parameter di sidebar lalu klik
**Jalankan Prediksi**.

### 2. Jalankan via CLI (modus teks)

```bash
# Training + prediksi + evaluasi penuh (LSTM)
python main.py

# Eksperimen arsitektur (LSTM/GRU/regresi/ARIMA/SARIMA) walk-forward
python main.py --experiment

# Hyperparameter tuning (KerasTuner)
python main.py --tune
```

> **Menggunakan model tersimpan / fine-tune**: pilihan "Gunakan model terbaik
> dari database", "Fine-tune model", "Simpan model", dan "Gabung fitur
> sentimen" tersedia lewat **checkbox di UI Streamlit** (`app.py`), bukan via
> flag CLI.

### 3. Analisa Sentimen (Fase 3)

```bash
# Ambil berita asli dari RSS + scoring LLM + simpan ke DB
python main.py --sentiment

# Mode offline (data sintetis, tanpa jaringan/API)
python main.py --sentiment --offline

# Lewati LLM, pakai lexicon fallback saja
python main.py --sentiment --no-llm
```

### 4. Fusion LSTM + Sentimen (Fase 4)

```bash
# Tahap A - Early Fusion (A/B: tanpa vs dengan sentimen)
python main.py --fusion --stage ab

# Tahap B - Late Fusion (ensemble meta-learner)
python main.py --fusion --stage late

# Tahap C - Hybrid multi-input
python main.py --fusion --stage hybrid

# Jalankan semua tahap bertahap (A → B → C)
python main.py --fusion --stage all

# Gunakan sentimen sintetis offline
python main.py --fusion --offline
```

> Catatan: defaultnya Tahap B/C hanya dijalankan jika Tahap A menunjukkan
> sinyal positif. Gunakan `--force` untuk memaksakan.

### 5. Evaluasi End-to-End (Fase 5)

```bash
# Backtesting realistis vs buy-and-hold (dengan biaya + slippage)
python main.py --backtest

# Monitoring drift performa & peringatan retraining
python main.py --monitor

# Laporan akhir (tabel metrik semua fase)
python main.py --report
```

---

## Menjalankan Test

```bash
pytest
# atau per file
pytest test_pipeline.py test_evaluation.py
```

---

## Docker

```bash
docker build -t prediksi-saham-ai .
docker run -p 8501:8501 prediksi-saham-ai
```

Buka `http://localhost:8501`.

---

## Catatan Penting

- **Jangan melompat antar fase**: Fase 1 (anti-leakage & metrik jujur) adalah
  fondasi. Semua pengukuran di Fase 3–4 tidak valid tanpa itu.
- **Selalu bandingkan dengan baseline naif**: model wajib mengungguli naive
  persistence secara konsisten agar dianggap layak.
- **Backtest tetap membutuhkan data out-of-sample** dan biaya transaksi
  realistis agar hasilnya jujur.
- Hasil negatif (mis. sinyal trading tidak menguntungkan) adalah **hasil yang
  valid dan bermanfaat** untuk menghindari keputusan yang buruk — bukan bug.

---

## Lisensi

Proyek ini dibuat untuk tujuan edukasi dan analisa pasar. Gunakan dengan
bijak dan penuh kehati-hatian; keputusan investasi sepenuhnya tanggung jawab
pengguna.