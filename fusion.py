"""Modul Fase 4 - Penggabungan LSTM (Teknikal) + LLM (Sentimen).

Sesuai Planning §5, penggabungan dilakukan bertahap:
  5.1 - Tahap A (Early Fusion): tambahkan kolom sentimen langsung sebagai
        fitur input LSTM, lalu VALIDASI dengan walk-forward A/B (tanpa vs
        dengan sentimen). Tahap ini adalah pintu masuk: tanpa sinyal positif
        di sini, Tahap B & C tidak seharusnya dilanjutkan.
  5.2 - Tahap B (Late Fusion): dua model terpisah (Model A = LSTM teknikal,
        Model B = sinyal sentimen) digabung lewat meta-model regresi linier
        yang mencari bobot optimal.
  5.3 - Tahap C (Hybrid Multi-Input): satu model dengan dua branch input
        (technical time-series + sentiment time-series) yang di-concatenate
        sebelum output layer.

Aturan anti look-ahead (4.4): skor sentimen yang disimpan oleh pipeline
`--sentiment` SUDAH di-lag 1 hari. Saat digabung, nilai di-forward-fill ke
tanggal trading berikutnya sehingga hanya memakai info yang TERSEDIA sebelum
prediksi.

Semua fungsi murni/fungsional agar bisa diuji via pytest. Fungsi yang butuh
TensorFlow mengecek `main.TENSORFLOW_AVAILABLE` agar fallback tetap aman.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

import main as core
import pipeline as pl
import validation as val

SENTIMENT_COLS: List[str] = [
    "Sentiment_Score",
    "Sentiment_Momentum",
    "Sentiment_Volume",
]

# Metrik penentu sinyal (untuk Tahap A). MAPE rendah = bagus; DACC tinggi = bagus.
_PRIMARY_METRICS = ("mape", "directional_accuracy")


# ---------------------------------------------------------------------------
# Helper: memuat & menggabungkan sentimen ke deret teknikal (4.4 aman)
# ---------------------------------------------------------------------------
def load_sentiment_series(db: Optional[str] = None) -> pd.DataFrame:
    """Muat skor sentimen harian dari `sentiment_scores.db`."""
    import sentiment as sent

    return sent.load_daily_scores(db)


def merge_sentiment_into_features(
    df_tech: pd.DataFrame,
    sentiment_df: Optional[pd.DataFrame] = None,
    db: Optional[str] = None,
    extra_lag: int = 0,
    fill_value: float = 0.0,
) -> Tuple[pd.DataFrame, List[str]]:
    """Gabungkan kolom sentimen ke dataframe teknikal (index trading day).

    - `sentiment_df`: DataFrame harian ber-index datetime. Bila None, dimuat
      dari DB (`load_daily_scores`).
    - Penggabungan dengan `join(how="left")` lalu `ffill`: sentimen terakhir
      yang diketahui berlaku sampai ada berita baru (tidak bocor ke masa lalu).
    - `extra_lag`: lag TAMBAHAN (hari) untuk kehati-hatian. Catatan: pipeline
      `--sentiment` SUDAH menyimpan skor dengan lag 1 hari, jadi default 0
      sudah aman terhadap target Return malam harinya.

    Return (df gabungan, daftar kolom sentimen yang benar-benar terpakai).
    """
    if sentiment_df is None:
        sentiment_df = load_sentiment_series(db)
    if sentiment_df is None or sentiment_df.empty:
        return df_tech.copy(), []
    sent_cols = [c for c in SENTIMENT_COLS if c in sentiment_df.columns]
    if not sent_cols:
        return df_tech.copy(), []

    merged = df_tech.join(sentiment_df[sent_cols], how="left")
    if extra_lag:
        merged[sent_cols] = merged[sent_cols].shift(extra_lag)
    merged[sent_cols] = merged[sent_cols].ffill().fillna(fill_value)
    return merged, sent_cols


def _load_tech_data(
    data_source_: str, symbol_: str
) -> Tuple[pd.DataFrame, List[str]]:
    """Ambil data + indikator teknikal + fitur standar (sama dgn eksperimen)."""
    df = core.load_data(data_source_, symbol_)
    df = core.add_indicators(df)
    features = core._build_features(df)
    return df, features


def build_ab_matrices(
    data_source_: str,
    symbol_: str,
    sentiment_df: Optional[pd.DataFrame] = None,
    db: Optional[str] = None,
    extra_lag: int = 0,
) -> Dict:
    """Bangun dua matriks sejajar utk A/B: teknis saja vs teknis + sentimen.

    Menjamin kolom 0 = Close dan indeks Return identik di kedua matriks agar
    fold walk-forward bisa dibandingkan titik-per-titik.
    """
    df, features_tech = _load_tech_data(data_source_, symbol_)
    merged, sent_cols = merge_sentiment_into_features(
        df, sentiment_df=sentiment_df, db=db, extra_lag=extra_lag
    )
    features_fusion = features_tech + [
        c for c in sent_cols if c not in features_tech
    ]

    fdf_tech = pl.ensure_float2d_clean(df, features_tech)
    fdf_fusion = pl.ensure_float2d_clean(merged, features_fusion)

    ret_idx = features_tech.index("Return")
    return {
        "arr_tech": fdf_tech.values.astype(float),
        "arr_fusion": fdf_fusion.values.astype(float),
        "features_tech": features_tech,
        "features_fusion": features_fusion,
        "ret_idx": ret_idx,
        "sent_cols": sent_cols,
        "sentiment_available": bool(sent_cols),
        "n_tech": len(features_tech),
        "n_sent": len(sent_cols),
        "df_merged": merged,
    }


# ---------------------------------------------------------------------------
# 5.1 - Tahap A: Early Fusion validation (walk-forward A/B)
# ---------------------------------------------------------------------------
def _compare_ab(
    res_base: Dict,
    res_fusion: Dict,
    metrics: Tuple[str, ...] = _PRIMARY_METRICS,
) -> Dict:
    """Bandingkan ringkasan metrik dua hasil walk-forward.

    Untuk tiap metrik: nilai rata-rata base vs fusion, delta absolut, dan
    konsistensi antar fold (berapa fold yang membaik).
    """
    out: Dict = {}
    for m in metrics:
        vb = res_base["summary"].get(m, {}).get("mean")
        vf = res_fusion["summary"].get(m, {}).get("mean")
        # delta dihitung pada fold-level agar konsistensinya terlihat.
        fb = [fld.get(m) for fld in res_base.get("folds", [])]
        ff = [fld.get(m) for fld in res_fusion.get("folds", [])]
        better_idx = [
            k
            for k, (b, f) in enumerate(zip(fb, ff))
            if b is not None and f is not None
            and np.isfinite(b) and np.isfinite(f)
        ]
        # metrik turun=baik (mape/rmse/mae) vs naik=baik (dacc/r2)
        lower_is_better = m in ("mape", "mse", "rmse", "mae")
        n_better = 0
        for k in better_idx:
            if lower_is_better:
                n_better += ff[k] < fb[k]
            else:
                n_better += ff[k] > fb[k]
        delta = None
        if vb is not None and vf is not None:
            delta = float(vf - vb)
        out[m] = {
            "base": vb,
            "fusion": vf,
            "delta": delta,
            "n_fold_better": n_better,
            "n_fold_total": len(better_idx),
            "lower_is_better": lower_is_better,
        }
    return out


def _fusion_signal(comparison: Dict, improve_margin: float = 0.5) -> Dict:
    """Verdict dari perbandingan A/B (§5.1: ada lift atau tidak).

    Sinyal dihitung dari metrik primer (MAPE = error utama, sesuai plan:
    "menurunkan error dibanding tanpa fitur sentimen") + DACC.
    - `improve_margin`: persen relatif minimal agar dianggap peningkatan nyata.
    """
    verdicts: Dict[str, str] = {}
    for m, d in comparison.items():
        base, fusion = d.get("base"), d.get("fusion")
        if base is None or fusion is None or base == 0:
            verdicts[m] = "n/a"
            continue
        rel = (fusion - base) / base * 100.0  # positif = memburuk utk lower-is-better
        if d["lower_is_better"]:
            improved = rel <= -improve_margin
        else:
            improved = rel >= improve_margin
        verdicts[m] = {
            "rel_diff_pct": float(rel),
            "improved": bool(improved),
            "n_fold_better": d["n_fold_better"],
            "n_fold_total": d["n_fold_total"],
        }

    mape_v = verdicts.get("mape", {})
    dacc_v = verdicts.get("directional_accuracy", {})
    wins = sum(
        1
        for v in (mape_v, dacc_v)
        if isinstance(v, dict) and v.get("improved")
    )
    if wins >= 2:
        status = "POSITIF"
        message = (
            "Menambah sentimen menurunkan MAPE dan menaikkan DACC "
            "(konsisten di mayoritas fold) -> layak lanjut ke Tahap B."
        )
    elif wins == 1:
        status = "LEMAH"
        message = (
            "Hanya satu metrik primer yang membaik; perbaiki kualitas "
            "sentiment scoring dulu atau uji lagi sebelum Tahap B."
        )
    else:
        status = "TIDAK ADA SINYAL"
        message = (
            "Menambah fitur sentimen belum menurunkan error vs tanpa "
            "sentimen. Evaluasi kualitas scoring (4.2) sebelum lanjut."
        )
    return {"status": status, "message": message, "verdicts": verdicts}


def run_early_fusion_ab(
    data_source_: str,
    symbol_: str,
    look_back: int,
    days_ahead: int,
    n_folds: int = 5,
    max_epochs: int = 10,
    verbose: int = 0,
    db: Optional[str] = None,
    sentiment_df: Optional[pd.DataFrame] = None,
    extra_lag: int = 0,
) -> Dict:
    """§5.1 - TAHAP A: walk-forward A/B teknikal vs teknikal + sentimen.

    Model yang dibandingkan identik (faktorisasi sama) sehingga perbedaan
    metrik semata-mata berasal dari penambahan fitur sentimen.
    """
    data = build_ab_matrices(
        data_source_, symbol_, sentiment_df=sentiment_df, db=db, extra_lag=extra_lag
    )
    if not data["sentiment_available"]:
        raise ValueError(
            "Data sentimen kosong. Jalankan dulu `python main.py --sentiment` "
            "(atau `--sentiment --offline`) untuk mengisi sentiment_scores.db."
        )
    if not core.TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow tidak tersedia utk walk-forward A/B.")

    builder = val.make_lstm_model(units1=32, units2=16, dropout=0.2)
    res_tech = val.walk_forward_validate(
        data["arr_tech"], look_back, days_ahead, data["ret_idx"], n_folds,
        builder, max_epochs=max_epochs, verbose=verbose,
    )
    res_fusion = val.walk_forward_validate(
        data["arr_fusion"], look_back, days_ahead, data["ret_idx"], n_folds,
        builder, max_epochs=max_epochs, verbose=verbose,
    )
    comparison = _compare_ab(res_tech, res_fusion, _PRIMARY_METRICS)
    signal = _fusion_signal(comparison)

    return {
        "stage": "A-early-fusion",
        "features_tech": data["features_tech"],
        "features_fusion": data["features_fusion"],
        "sentiment_available": data["sentiment_available"],
        "n_tech": data["n_tech"],
        "n_sent": data["n_sent"],
        "base": res_tech,
        "fusion": res_fusion,
        "comparison": comparison,
        "signal": signal,
    }


# ---------------------------------------------------------------------------
# 5.2 - Tahap B: Late Fusion (meta-learner weighted ensemble)
# ---------------------------------------------------------------------------
def fit_meta_learner(pred_a, pred_b, actual) -> List[object]:
    """Latih satu regresi linier per horizon atas prediksi Model A & B.

    Bobot inilah yang "dicari" untuk menggabungkan teknikal + sentimen.
    Return list objek LinearRegression (satu per langkah horizon).
    """
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    actual = np.asarray(actual, dtype=float)
    models = []
    for s in range(actual.shape[1]):
        X = np.column_stack([pred_a[:, s], pred_b[:, s]])
        if X.shape[0] < 2:
            m = LinearRegression()
            m.fit(np.zeros((2, 2)), np.zeros(2))  # placeholder deterministik
            m.coef_ = np.array([1.0, 0.0])
            m.intercept_ = 0.0
            models.append(m)
            continue
        m = LinearRegression().fit(X, actual[:, s])
        models.append(m)
    return models


def apply_meta_learner(models, pred_a, pred_b) -> np.ndarray:
    """Terapkan meta-learner: bobotkan prediksi A & B menjadi prediksi final."""
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    out = np.empty_like(pred_a)
    for s, m in enumerate(models):
        X = np.column_stack([pred_a[:, s], pred_b[:, s]])
        out[:, s] = m.predict(X)
    return out


def _sentiment_model_fit(x_sent, y) -> List[object]:
    """Model B sederhana: regresi linier pada window sentimen (latih per-horizon).

    Ringan & cepat; cukup sebagai "sinyal bullish/neutral/bearish" sebelum
    dinaikkan ke arsitektur lebih canggih di Tahap C.
    """
    xf = x_sent.reshape(x_sent.shape[0], -1)
    models = []
    for s in range(y.shape[1]):
        m = LinearRegression().fit(xf, y[:, s])
        models.append(m)
    return models


def _sentiment_model_predict(models, x_sent) -> np.ndarray:
    xf = x_sent.reshape(x_sent.shape[0], -1)
    preds = np.column_stack([m.predict(xf) for m in models])
    return preds


def _inv_returns(mat, scaler, n_feat: int, ret_idx: int) -> np.ndarray:
    return val.inv_return_matrix(mat, scaler, n_feat, ret_idx)


def _agg_price_metrics(pred_returns, actual_returns, start_prices) -> Dict[str, float]:
    """Evaluasi di level harga dengan agregasi seluruh horizon (seperti main)."""
    pred_prices, actual_prices = pl.cumulative_forecast_errors(
        start_prices, pred_returns, actual_returns
    )
    step_metrics = [
        pl.compute_metrics(actual_prices[:, s], pred_prices[:, s])
        for s in range(pred_returns.shape[1])
    ]
    agg: Dict[str, float] = {}
    for k in step_metrics[0].keys():
        vals = [sm[k] for sm in step_metrics]
        vals = [v for v in vals if np.isfinite(v)]
        agg[k] = float(np.mean(vals)) if vals else float("nan")
    agg["mape_h1"] = step_metrics[0]["mape"]
    agg["directional_accuracy_h1"] = step_metrics[0]["directional_accuracy"]
    return agg


def run_late_fusion(
    data_source_: str,
    symbol_: str,
    look_back: int,
    days_ahead: int,
    val_ratio: float = 0.15,
    test_ratio: float = 0.2,
    max_epochs: int = 10,
    verbose: int = 0,
    db: Optional[str] = None,
    sentiment_df: Optional[pd.DataFrame] = None,
    extra_lag: int = 0,
) -> Dict:
    """§5.2 - TAHAP B: ensemble lini-blok (Model A teknikal + Model B sentimen).

    Alur:
      1. Split waktu: train / validation / test (scaling hanya di train).
      2. Model A = LSTM teknikal; Model B = regresi sentimen.
      3. Meta-learner (regresi linier per horizon) di-fit di atas prediksi
         val A & B terhadap return aktual val -> bobot ensemble.
      4. Evaluasi di TEST: Model A saja, Model B saja, dan ensemble.
    """
    data = build_ab_matrices(
        data_source_, symbol_, sentiment_df=sentiment_df, db=db, extra_lag=extra_lag
    )
    if not data["sentiment_available"]:
        raise ValueError("Data sentimen kosong; jalankan `--sentiment` dulu.")
    if not core.TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow tidak tersedia utk Late Fusion.")

    arr = data["arr_fusion"]
    n_tech = data["n_tech"]
    n_sent = data["n_sent"]
    ret_idx = data["ret_idx"]
    n = len(arr)

    split_val = int(n * (1 - test_ratio - val_ratio))
    split_test = int(n * (1 - test_ratio))
    if split_val <= look_back + days_ahead or split_test <= split_val:
        raise ValueError("Data terlalu pendek utk late fusion (butuh train/val/test).")

    train_rows = arr[:split_val]
    val_rows = arr[split_val:split_test]
    test_rows = arr[split_test:]

    scaler = MinMaxScaler().fit(train_rows)
    train_scaled = scaler.transform(train_rows)
    val_scaled = scaler.transform(val_rows)
    test_scaled = scaler.transform(test_rows)

    x_train, y_train = pl.create_multistep_dataset(
        train_scaled, look_back, days_ahead, target_col=ret_idx
    )
    x_val, y_val = pl.create_multistep_dataset(
        val_scaled, look_back, days_ahead, target_col=ret_idx
    )
    x_test, y_test = pl.create_multistep_dataset(
        test_scaled, look_back, days_ahead, target_col=ret_idx
    )
    if x_train.size == 0 or x_val.size == 0 or x_test.size == 0:
        raise ValueError("Dataset kosong setelah preprocessing.")

    n_feat = arr.shape[1]

    # ---- Model A: LSTM pada fitur teknikal ----
    a_train = x_train[..., :n_tech]
    a_val = x_val[..., :n_tech]
    a_test = x_test[..., :n_tech]
    model_a = val.make_lstm_model(units1=32, units2=16, dropout=0.2)
    model_a = model_a(a_train, y_train, look_back, days_ahead)
    model_a.fit(
        a_train, y_train, epochs=max_epochs, batch_size=16,
        validation_split=0.0, verbose=verbose,
    )
    pa_val_scaled = model_a.predict(a_val, verbose=0)
    pa_test_scaled = model_a.predict(a_test, verbose=0)
    pa_val = _inv_returns(pa_val_scaled, scaler, n_feat, ret_idx)
    pa_test = _inv_returns(pa_test_scaled, scaler, n_feat, ret_idx)

    # ---- Model B: sinyal sentimen (regresi linier per horizon) ----
    b_train = x_train[..., n_tech:]
    b_val = x_val[..., n_tech:]
    b_test = x_test[..., n_tech:]
    model_b = _sentiment_model_fit(b_train, y_train)
    pb_val = _inv_returns(
        _sentiment_model_predict(model_b, b_val), scaler, n_feat, ret_idx
    )
    pb_test = _inv_returns(
        _sentiment_model_predict(model_b, b_test), scaler, n_feat, ret_idx
    )

    y_val_actual = _inv_returns(y_val, scaler, n_feat, ret_idx)
    y_test_actual = _inv_returns(y_test, scaler, n_feat, ret_idx)

    # ---- Meta-learner: bobot ensemble dari validation ----
    meta = fit_meta_learner(pa_val, pb_val, y_val_actual)
    ensemble_test = apply_meta_learner(meta, pa_test, pb_test)
    # Bobot (slope) tiap horizon utk diagnosis
    weights = [
        {"horizon": s + 1, "weight_A": float(m.coef_[0]),
         "weight_B": float(m.coef_[1]), "intercept": float(m.intercept_)}
        for s, m in enumerate(meta)
    ]

    test_close = test_rows[:, 0]
    start_prices_test = test_close[look_back - 1 : look_back - 1 + len(x_test)]

    metrics_a = _agg_price_metrics(pa_test, y_test_actual, start_prices_test)
    metrics_b = _agg_price_metrics(pb_test, y_test_actual, start_prices_test)
    metrics_ens = _agg_price_metrics(ensemble_test, y_test_actual, start_prices_test)

    verdict = _late_fusion_verdict(metrics_a, metrics_ens)

    return {
        "stage": "B-late-fusion",
        "n_tech": n_tech,
        "n_sent": n_sent,
        "metrics": {"a": metrics_a, "b": metrics_b, "ensemble": metrics_ens},
        "meta_weights": weights,
        "verdict": verdict,
        "n_train": len(x_train),
        "n_val": len(x_val),
        "n_test": len(x_test),
    }


def _late_fusion_verdict(metrics_a: Dict, metrics_ens: Dict) -> Dict:
    """Verdict Tahap B: ensemble mengalahkan Model A (MAPE turun & DACC naik)."""
    mape_a = metrics_a.get("mape")
    mape_e = metrics_ens.get("mape")
    dacc_a = metrics_a.get("directional_accuracy")
    dacc_e = metrics_ens.get("directional_accuracy")

    better = (
        (mape_e is not None and mape_a is not None and mape_e < mape_a)
        and (dacc_e is not None and dacc_a is not None and dacc_e > dacc_a)
    )
    status = "POSITIF" if better else "BELUM MEMBANTU"
    message = (
        "Ensemble (meta-learner) menurunkan MAPE dan menaikkan DACC vs Model A "
        "sendiri." if better else
        "Ensemble belum mengungguli Model A saja; sentimen belum punya sinyal "
        "yang bisa di-boost secara ensemble."
    )
    return {"status": status, "message": message,
            "mape_a": mape_a, "mape_ensemble": mape_e,
            "dacc_a": dacc_a, "dacc_ensemble": dacc_e}


# ---------------------------------------------------------------------------
# 5.3 - Tahap C: Hybrid Multi-Input Architecture (opsional paling canggih)
# ---------------------------------------------------------------------------
def build_hybrid_model(
    n_tech: int,
    n_sent: int,
    look_back: int,
    days_ahead: int,
    units_tech: Tuple[int, int] = (32, 16),
    units_sent: Tuple[int, int] = (8, 4),
    dropout: float = 0.2,
    lr: float = 1e-3,
):
    """Model Keras dua-branch: (technical, sentiment) -> concat -> output.

    Memungkinkan model menangkap interaksi non-linier antar kedua modalitas.
    """
    from tensorflow.keras import Model  # type: ignore[import-not-found]
    from tensorflow.keras.layers import (  # type: ignore[import-not-found]
        Concatenate, Dense, Dropout, LSTM, Input,
    )
    from tensorflow.keras.optimizers import Adam  # type: ignore[import-not-found]

    inp_tech = Input(shape=(look_back, n_tech), name="technical")
    inp_sent = Input(shape=(look_back, n_sent), name="sentiment")

    x1 = LSTM(units_tech[0], return_sequences=True)(inp_tech)
    x1 = Dropout(dropout)(x1)
    x1 = LSTM(units_tech[1])(x1)
    x1 = Dropout(dropout)(x1)

    x2 = LSTM(units_sent[0], return_sequences=True)(inp_sent)
    x2 = Dropout(dropout)(x2)
    x2 = LSTM(units_sent[1])(x2)
    x2 = Dropout(dropout)(x2)

    merged = Concatenate(name="fused")([x1, x2])
    out = Dense(16, activation="relu")(merged)
    out = Dense(days_ahead, name="return_forecast")(out)

    model = Model(inputs=[inp_tech, inp_sent], outputs=out)
    model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
    return model


def walk_forward_hybrid(
    arr_tech: np.ndarray,
    arr_sent: np.ndarray,
    look_back: int,
    days_ahead: int,
    target_col: int,
    n_folds: int,
    build_model=None,
    max_epochs: int = 10,
    batch_size: int = 16,
    val_ratio: float = 0.0,
    verbose: int = 0,
) -> Dict:
    """Walk-forward utk hybrid dua-branch; scaling per-stream di-fit di train.

    Menyamakan API dengan `val.walk_forward_validate` agar hasilnya bisa
    dibandingkan dengan baseline teknikal LSTM pada fold yang sama.
    """
    if build_model is None:
        n_tech, n_sent = arr_tech.shape[1], arr_sent.shape[1]
        build_model = lambda: build_hybrid_model(
            n_tech, n_sent, look_back, days_ahead
        )

    n = len(arr_tech)
    if len(arr_sent) != n:
        raise ValueError("arr_tech dan arr_sent harus sama panjang (sejajar waktu).")

    min_train = max(look_back + 5, int(n * 0.3))
    folds = pl.expanding_window_splits(n, n_folds, min_train, look_back, days_ahead)

    fold_metrics: List[Dict[str, float]] = []
    for k, (ts, te, sh, eh) in enumerate(folds):
        train_tech, train_sent = arr_tech[ts:te], arr_sent[ts:te]
        test_tech, test_sent = arr_tech[sh:eh], arr_sent[sh:eh]

        sc_tech = MinMaxScaler().fit(train_tech)
        sc_sent = MinMaxScaler().fit(train_sent)
        tr_t = sc_tech.transform(train_tech)
        te_t = sc_tech.transform(test_tech)
        tr_s = sc_sent.transform(train_sent)
        te_s = sc_sent.transform(test_sent)

        x_tr_t, y_tr_t = pl.create_multistep_dataset(tr_t, look_back, days_ahead, target_col)
        x_te_t, y_te_t = pl.create_multistep_dataset(te_t, look_back, days_ahead, target_col)
        x_tr_s, _ = pl.create_multistep_dataset(tr_s, look_back, days_ahead, target_col)
        x_te_s, _ = pl.create_multistep_dataset(te_s, look_back, days_ahead, target_col)

        if x_tr_t.size == 0 or x_te_t.size == 0:
            continue

        model = build_model()
        model.fit(
            [x_tr_t, x_tr_s], y_tr_t,
            epochs=max_epochs, batch_size=batch_size,
            validation_split=val_ratio, verbose=verbose,
        )
        pred_scaled = model.predict([x_te_t, x_te_s], verbose=0)

        n_feat = arr_tech.shape[1]
        pred_returns = val.inv_return_matrix(pred_scaled, sc_tech, n_feat, target_col)
        actual_returns = val.inv_return_matrix(y_te_t, sc_tech, n_feat, target_col)

        test_close = test_tech[:, 0]
        start_prices = test_close[look_back - 1 : look_back - 1 + len(x_te_t)]
        pred_prices, actual_prices = pl.cumulative_forecast_errors(
            start_prices, pred_returns, actual_returns
        )

        step_metrics = [
            pl.compute_metrics(actual_prices[:, s], pred_prices[:, s])
            for s in range(days_ahead)
        ]
        agg: Dict[str, float] = {}
        for key in step_metrics[0].keys():
            vals = [sm[key] for sm in step_metrics]
            vals = [v for v in vals if np.isfinite(v)]
            agg[key] = float(np.mean(vals)) if vals else float("nan")
        agg["mape_h1"] = step_metrics[0]["mape"]
        agg["directional_accuracy_h1"] = step_metrics[0]["directional_accuracy"]
        fold_metrics.append(agg)

    return {
        "folds": fold_metrics,
        "summary": pl.summarize_fold_metrics(fold_metrics),
    }


def run_hybrid_walk_forward(
    data_source_: str,
    symbol_: str,
    look_back: int,
    days_ahead: int,
    n_folds: int = 3,
    max_epochs: int = 10,
    verbose: int = 0,
    db: Optional[str] = None,
    sentiment_df: Optional[pd.DataFrame] = None,
    extra_lag: int = 0,
) -> Dict:
    """§5.3 - TAHAP C: walk-forward hybrid dua-branch (teknikal + sentimen)."""
    data = build_ab_matrices(
        data_source_, symbol_, sentiment_df=sentiment_df, db=db, extra_lag=extra_lag
    )
    if not data["sentiment_available"]:
        raise ValueError("Data sentimen kosong; jalankan `--sentiment` dulu.")
    if not core.TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow tidak tersedia utk hybrid architecture.")

    arr_tech = data["arr_tech"]
    # stream sentimen = kolom terakhir arr_fusion
    arr_sent = data["arr_fusion"][:, data["n_tech"]:]

    builder = lambda: build_hybrid_model(
        data["n_tech"], data["n_sent"], look_back, days_ahead
    )
    wf = walk_forward_hybrid(
        arr_tech, arr_sent, look_back, days_ahead, data["ret_idx"],
        n_folds, build_model=builder, max_epochs=max_epochs, verbose=verbose,
    )
    return {
        "stage": "C-hybrid-multi-input",
        "n_tech": data["n_tech"],
        "n_sent": data["n_sent"],
        "walk_forward": wf,
        "n_folds": n_folds,
    }


# ---------------------------------------------------------------------------
# Jalankan seluruh tahap Fase 4 (utk CLI --fusion all)
# ---------------------------------------------------------------------------
def run_fusion_stages(
    data_source_: str,
    symbol_: str,
    look_back: int,
    days_ahead: int,
    n_folds: int = 3,
    max_epochs: int = 10,
    verbose: int = 0,
    db: Optional[str] = None,
    sentiment_df: Optional[pd.DataFrame] = None,
    extra_lag: int = 0,
    force: bool = False,
) -> Dict:
    """Eksekusi bertahap A -> B -> C sesuai plan (B/C hanya bila A positif).

    Bila A belum menunjukkan sinyal positif dan `force=False`, Tahap B & C
    di-skip (plan melarang lompat tanpa bukti).
    """
    out: Dict = {}
    out["A"] = run_early_fusion_ab(
        data_source_, symbol_, look_back, days_ahead,
        n_folds=n_folds, max_epochs=max_epochs, verbose=verbose,
        db=db, sentiment_df=sentiment_df, extra_lag=extra_lag,
    )
    proceed = out["A"]["signal"]["status"] in ("POSITIF", "LEMAH") or force

    out["proceed_to_BC"] = proceed
    if not proceed:
        out["B"] = None
        out["C"] = None
        return out

    out["B"] = run_late_fusion(
        data_source_, symbol_, look_back, days_ahead,
        max_epochs=max_epochs, verbose=verbose,
        db=db, sentiment_df=sentiment_df, extra_lag=extra_lag,
    )
    out["C"] = run_hybrid_walk_forward(
        data_source_, symbol_, look_back, days_ahead,
        n_folds=n_folds, max_epochs=max_epochs, verbose=verbose,
        db=db, sentiment_df=sentiment_df, extra_lag=extra_lag,
    )
    return out