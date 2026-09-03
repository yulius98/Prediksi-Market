"""Modul bersama (pure functions) untuk pipeline prediksi LSTM.

Modul ini memuat logika inti pipeline yang dibagi antara CLI (main.py)
dan UI Streamlit (app.py), serta diuji via pytest. Semua fungsi bersifat
murni (tanpa side-effect global) sehingga mudah diverifikasi.

Fokus Fase 1:
  - Split berbasis waktu SEBELUM scaling (menghilangkan data leakage).
  - Target berupa persentase perubahan harga (pct change), dikonversi
    balik ke harga saat evaluasi/inferensi.
  - Metrik yang jujur: Directional Accuracy, MAPE, R2, RMSE, MAE.
  - Baseline pembanding: naive persistence & simple moving average.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Metrik evaluasi yang jujur (2.2)
# ---------------------------------------------------------------------------
def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error (%). Hati-hati dengan nilai 0."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denom = np.where(np.abs(actual) < 1e-9, np.nan, np.abs(actual))
    return float(np.nanmean(np.abs((actual - predicted) / denom) * 100.0))


def r2_score(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Koefisien determinasi R^2."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def directional_accuracy(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Persentase prediksi arah (naik/turun/flat) yang benar.

    Membandingkan arah perubahan antara titik ke-i dan titik ke-i-1 pada
    kedua deret. Baris pertama tidak dihitung karena tidak punya titik acuan.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) < 2 or len(predicted) < 2:
        return float("nan")

    actual_dir = np.sign(np.diff(actual))
    pred_dir = np.sign(np.diff(predicted))
    # Samakan panjang (potong ke yang lebih pendek)
    n = min(len(actual_dir), len(pred_dir))
    if n == 0:
        return float("nan")
    correct = np.mean(actual_dir[:n] == pred_dir[:n])
    return float(correct * 100.0)


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Hitung seluruh metrik evaluasi sekaligus.

    Return dict berisi: 'mse', 'rmse', 'mae', 'mape', 'r2', 'directional_accuracy'.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mse = float(np.mean((actual - predicted) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(actual - predicted)))

    metrics: Dict[str, float] = {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape": mape(actual, predicted),
        "r2": r2_score(actual, predicted),
        "directional_accuracy": directional_accuracy(actual, predicted),
    }
    return metrics


# ---------------------------------------------------------------------------
# Split berbasis waktu & scaling yang aman (2.1)
# ---------------------------------------------------------------------------
def time_series_split(
    data: np.ndarray, train_ratio: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    """Split deret menjadi (train, test) berbasis urutan waktu.

    `data` diasumsikan sudah terurut berdasarkan waktu. Tidak ada acak.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio harus antara 0 dan 1 (eksklusif).")
    split = int(len(data) * train_ratio)
    return data[:split], data[split:]


def create_multistep_dataset(
    data: np.ndarray, look_back: int, forecast_horizon: int, target_col: int = 0
) -> Tuple[np.ndarray, np.ndarray]:
    """Buat dataset (X, y) multi-step / multi-output.

    `data`: array 2D (n_samples, n_features), sudah terurut waktu.
    X = window `look_back` baris terakhir (semua fitur).
    y = `forecast_horizon` nilai target berikutnya pada kolom `target_col`.
    """
    X, y = [], []
    for i in range(look_back, len(data) - forecast_horizon + 1):
        X.append(data[i - look_back : i])
        y.append(data[i : i + forecast_horizon, target_col])
    return np.array(X), np.array(y)


# ---------------------------------------------------------------------------
# Target return (2.4) & konversi balik
# ---------------------------------------------------------------------------
def add_return_column(df: pd.DataFrame, col: str = "Close") -> pd.DataFrame:
    """Tambahkan kolom return = pct change dari `col`."""
    df = df.copy()
    df["Return"] = df[col].pct_change()
    df["Return"] = df["Return"].replace([np.inf, -np.inf], np.nan)
    return df


def adf_stationarity_test(
    series: Sequence[float],
    use_adfuller: bool = True,
) -> Dict[str, object]:
    """Uji stasioneritas sederhana utk deret (2.4).

    Menggunakan Augmented Dickey-Fuller (ADF) bila `statsmodels` tersedia
    (fallback: rasio variabilitas & drift). Berguna utk memverifikasi bahwa
    target *return* lebih stasioner daripada harga level.

    Return dict: {p_value, is_stationary, source, detail}.
    """
    series = np.asarray(series, dtype=float)
    series = series[np.isfinite(series)]
    if len(series) < 5:
        return {"p_value": np.nan, "is_stationary": False,
                "source": "insufficient", "detail": {}}

    if use_adfuller:
        try:
            from statsmodels.tsa.stattools import adfuller  # type: ignore[import-not-found]

            stat, p, *_ = adfuller(series, autolag="AIC")
            return {
                "p_value": float(p),
                "is_stationary": bool(p <= 0.05),
                "source": "adf",
                "detail": {"adf_statistic": float(stat)},
            }
        except Exception as e:
            logger = __import__("logging").getLogger(__name__)
            logger.debug("ADF tidak tersedia (%s); pakai fallback variabilitas.", e)

    # Fallback: stasioner jika variabelitas antar segmen rendah dibandingkan
    # dengan level (proxy sederhana tanpa dependensi eksternal).
    n = len(series)
    half = n // 2
    std_total = float(np.std(series))
    std_half = float(np.std(series[:half]) + np.std(series[half:])) / 2
    drift = float(np.abs(series[-1] - series[0]) / max(np.abs(series).mean(), 1e-9))
    is_stationary = bool(std_total > 0 and (std_half / max(std_total, 1e-9)) < 2.5 and drift < 1.0)
    return {
        "p_value": np.nan,
        "is_stationary": is_stationary,
        "source": "variability-fallback",
        "detail": {"std_total": std_total, "std_half_avg": std_half, "drift": drift},
    }


# ---------------------------------------------------------------------------
# Baseline pembanding (2.3)
# ---------------------------------------------------------------------------
def naive_persistence_baseline(
    prices: Sequence[float], horizon: int = 1
) -> np.ndarray:
    """Prediksi harga = harga sebelumnya (persistence).

    Untuk tiap titik t, prediksi sederhana adalah harga pada t-horizon.
    """
    prices = np.asarray(prices, dtype=float)
    if len(prices) <= horizon:
        raise ValueError("Data terlalu sedikit untuk naive baseline.")
    return prices[:-horizon]


def sma_baseline(
    prices: Sequence[float], window: int = 20, horizon: int = 1
) -> np.ndarray:
    """Prediksi harga = simple moving average trailing `window`."""
    prices = np.asarray(prices, dtype=float)
    if len(prices) <= window:
        raise ValueError("Data terlalu sedikit untuk SMA baseline.")
    out = []
    for i in range(window, len(prices) - horizon + 1):
        out.append(np.mean(prices[i - window : i]))
    return np.array(out, dtype=float)


# ---------------------------------------------------------------------------
# Helpers umum
# ---------------------------------------------------------------------------
def ensure_float2d_clean(
    df: pd.DataFrame, features: List[str]
) -> pd.DataFrame:
    """Validasi & bersihkan fitur; return copy dengan tipe float, tanpa NaN."""
    df = df.copy()
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Fitur tidak ditemukan di dataframe: {missing}")
    df = df[features].astype(float)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.ffill().bfill().fillna(0.0)
    return df


def returns_to_prices(
    start_price: float, returns: Sequence[float]
) -> np.ndarray:
    """Konversi deret return (pct change) menjadi deret harga kumulatif.

    `returns` adalah persentase perubahan berurutan; hasil adalah harga
    pada tiap langkah: price_i = start_price * prod(1 + returns[:i]).
    """
    start_price = float(start_price)
    returns = np.asarray(returns, dtype=float)
    if len(returns) == 0:
        return np.array([], dtype=float)
    factors = 1.0 + returns
    factors = np.where(np.isfinite(factors), factors, 1.0)
    prices = start_price * np.cumprod(factors)
    return prices


def cumulative_forecast_errors(
    start_prices: np.ndarray,
    pred_returns: np.ndarray,
    actual_returns: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Konversi matrix return (N, steps) menjadi harga kumulatif per sampel.

    Return (pred_prices, actual_prices) keduanya shape (N, steps).
    `start_prices[i]` adalah harga awal untuk sampel ke-i (sebelum langkah 1).
    """
    start_prices = np.asarray(start_prices, dtype=float)
    pred_returns = np.asarray(pred_returns, dtype=float)
    actual_returns = np.asarray(actual_returns, dtype=float)

    pred_prices = np.stack(
        [
            returns_to_prices(start_prices[i], pred_returns[i])
            for i in range(len(start_prices))
        ]
    )
    actual_prices = np.stack(
        [
            returns_to_prices(start_prices[i], actual_returns[i])
            for i in range(len(start_prices))
        ]
    )
    return pred_prices, actual_prices


# ---------------------------------------------------------------------------
# Walk-Forward Validation (3.1)
# ---------------------------------------------------------------------------
def expanding_window_splits(
    n: int,
    n_folds: int,
    min_train: int,
    look_back: int,
    days_ahead: int,
) -> List[Tuple[int, int, int, int]]:
    """Buat fold-fold expanding window untuk walk-forward validation.

    Mengembalikan list tuple (train_start, train_end, test_start, test_end)
    dalam indeks array mentah (bukan indeks sampel dataset).

    Setiap fold: train = [.. batasTrain], test = ukuran tetap `test_len`.
    Batas test maksimum = n - look_back - days_ahead (ruang untuk membuat
    sampel multi-step yang valid).
    """
    if n_folds < 1:
        raise ValueError("n_folds harus >= 1")
    if min_train < look_back + 1:
        raise ValueError(
            f"min_train ({min_train}) harus > look_back ({look_back}+1)."
        )

    # Titik mulai test pertama harus cukup buat look_back + days_ahead.
    usable = n - look_back - days_ahead + 1
    if usable < min_train + 1:
        raise ValueError("Data terlalu pendek untuk walk-forward validation.")

    # Batas akhir test terakhir (eksklusif) = n - days_ahead + 1 agar masih
    # ada y utk forecast_horizon.
    last_test_end = usable

    total_test_span = last_test_end - (min_train + 1)
    if total_test_span < n_folds:
        raise ValueError(
            f"Data terlalu pendek: butuh setidaknya {n_folds} titik utk test per fold."
        )

    test_len = max(1, total_test_span // n_folds)

    folds = []
    test_start = min_train + 1
    for k in range(n_folds):
        te_start = test_start + k * test_len
        te_end = te_start + test_len
        if k == n_folds - 1:
            te_end = last_test_end  # fold terakhir maksimalkan
        # train = [0, te_start) (expanding)
        folds.append((0, te_start, te_start, te_end))
    return folds


def summarize_fold_metrics(metrics_list: List[Dict[str, float]]) -> Dict[str, Dict]:
    """Rangkum distribusi metrik antar fold.

    Return {metrik: {mean, std, min, max, median}}.
    """
    if not metrics_list:
        return {}
    keys = metrics_list[0].keys()
    summary: Dict[str, Dict] = {}
    for k in keys:
        vals = [m[k] for m in metrics_list if m.get(k) is not None]
        vals = [v for v in vals if np.isfinite(v)]  # drop NaN/inf
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        summary[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "median": float(np.median(arr)),
        }
    return summary
