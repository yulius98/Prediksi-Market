"""Modul Fase 2 — Walk-Forward Validation, Tuning & Eksperimen Arsitektur.

Berisi:
  - walk-forward validation (expanding window) yang bebas data-leakage
    (split & scaling dilakukan per fold: scaler hanya di-fit di train).
  - Hyperparameter tuning (KerasTuner) yang dievaluasi via walk-forward.
  - Eksperimen arsitektur pembanding: LSTM, GRU, regresi teknikal,
    ARIMA/SARIMA (baseline statistik klasik).

Semua fungsi bersifat fungsional/murni terhadap data untuk diuji via pytest.
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

import pipeline as pl


# ---------------------------------------------------------------------------
# Pendukung
# ---------------------------------------------------------------------------
def _build_dataset(
    rows: np.ndarray, look_back: int, days_ahead: int, target_col: int
) -> Tuple[np.ndarray, np.ndarray]:
    return pl.create_multistep_dataset(rows, look_back, days_ahead, target_col=target_col)


def _inverse(scaler, n_feat: int, idx: int, value: float) -> float:
    vec = np.zeros((1, n_feat))
    vec[0, idx] = value
    return float(scaler.inverse_transform(vec)[0, idx])


def inv_return_matrix(
    mat: np.ndarray, scaler: MinMaxScaler, n_feat: int, ret_idx: int
) -> np.ndarray:
    out = np.empty_like(mat, dtype=float)
    for i in range(mat.shape[0]):
        for s in range(mat.shape[1]):
            out[i, s] = _inverse(scaler, n_feat, ret_idx, mat[i, s])
    return out


# ---------------------------------------------------------------------------
# Walk-Forward Validation utama (expanding window)
# ---------------------------------------------------------------------------
def make_lstm_model(units1=32, units2=16, dropout=0.2, lr=1e-3):
    """Factory model LSTM (dipakai walk-forward & tuning)."""

    def _build(X_train, y_train, look_back, days_ahead):
        from tensorflow.keras.layers import Dense, Dropout, LSTM
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.optimizers import Adam

        model = Sequential()
        model.add(LSTM(units1, return_sequences=True, input_shape=(look_back, X_train.shape[2])))
        model.add(Dropout(dropout))
        model.add(LSTM(units2))
        model.add(Dropout(dropout))
        model.add(Dense(16, activation="relu"))
        model.add(Dense(days_ahead))
        model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
        return model

    return _build


def make_gru_model(units1=32, units2=16, dropout=0.2, lr=1e-3):
    """Factory model GRU (alternatif lebih ringan)."""

    def _build(X_train, y_train, look_back, days_ahead):
        from tensorflow.keras.layers import Dense, Dropout, GRU
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.optimizers import Adam

        model = Sequential()
        model.add(GRU(units1, return_sequences=True, input_shape=(look_back, X_train.shape[2])))
        model.add(Dropout(dropout))
        model.add(GRU(units2))
        model.add(Dropout(dropout))
        model.add(Dense(16, activation="relu"))
        model.add(Dense(days_ahead))
        model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
        return model

    return _build


def walk_forward_validate(
    arr: np.ndarray,
    look_back: int,
    days_ahead: int,
    target_col: int,
    n_folds: int,
    build_model: Callable[[np.ndarray, np.ndarray, int, int], object],
    max_epochs: int = 20,
    batch_size: int = 16,
    val_ratio: float = 0.2,
    verbose: int = 0,
) -> Dict:
    """Jalankan walk-forward validation untuk model Keras (LSTM/GRU).

    `build_model(X_train, y_train)` harus mengembalikan model Keras yang
    SUDAH compile (dipanggil per fold), karena data shape bergantung fold.
    Mengembalikan dict: folds (list metrik), summary (distribusi),
    per-fold predictions.
    """
    n = len(arr)
    min_train = max(look_back + 5, int(n * 0.3))
    folds = pl.expanding_window_splits(n, n_folds, min_train, look_back, days_ahead)

    fold_metrics: List[Dict[str, float]] = []
    all_pred_prices = []
    all_actual_prices = []

    for k, fold in enumerate(folds):
        train_start, train_end, test_start, test_end = fold

        train_rows = arr[train_start:train_end]
        test_rows = arr[test_start:test_end]

        scaler = MinMaxScaler().fit(train_rows)
        train_scaled = scaler.transform(train_rows)
        test_scaled = scaler.transform(test_rows)

        X_train, y_train = _build_dataset(train_scaled, look_back, days_ahead, target_col)
        X_test, y_test = _build_dataset(test_scaled, look_back, days_ahead, target_col)

        if X_train.size == 0 or X_test.size == 0:
            continue

        test_close = test_rows[:, 0]
        start_prices = test_close[look_back - 1 : look_back - 1 + len(X_test)]

        model = build_model(X_train, y_train, look_back, days_ahead)
        model.fit(
            X_train, y_train,
            epochs=max_epochs,
            batch_size=batch_size,
            validation_split=val_ratio,
            verbose=verbose,
        )

        pred_scaled = model.predict(X_test, verbose=0)
        n_feat = arr.shape[1]
        pred_returns = inv_return_matrix(pred_scaled, scaler, n_feat, target_col)
        actual_returns = inv_return_matrix(y_test, scaler, n_feat, target_col)

        pred_prices, actual_prices = pl.cumulative_forecast_errors(
            start_prices, pred_returns, actual_returns
        )

        # Metrik pada semua horizon, lalu ambil horizon-1 & rata-rata
        step_metrics = []
        for s in range(days_ahead):
            step_metrics.append(pl.compute_metrics(actual_prices[:, s], pred_prices[:, s]))

        agg: Dict[str, float] = {}
        for key in step_metrics[0].keys():
            vals = [sm[key] for sm in step_metrics]
            vals = [v for v in vals if np.isfinite(v)]
            agg[key] = float(np.mean(vals)) if vals else float("nan")

        # tambahkan metrik horizon-1 eksplisit
        agg["directional_accuracy_h1"] = step_metrics[0]["directional_accuracy"]
        agg["mape_h1"] = step_metrics[0]["mape"]

        fold_metrics.append(agg)
        all_pred_prices.append(pred_prices)
        all_actual_prices.append(actual_prices)

    return {
        "folds": fold_metrics,
        "summary": pl.summarize_fold_metrics(fold_metrics),
        "pred_prices": all_pred_prices,
        "actual_prices": all_actual_prices,
    }


# ---------------------------------------------------------------------------
# Eksperimen arsitektur pembanding (3.3)
# ---------------------------------------------------------------------------
def regression_api(
    close: np.ndarray, look_back: int, days_ahead: int
) -> Dict:
    """Regresi linier sederhana pada fitur teknikal (ukuran window dari Close).

    Fitur: return lag-1..look_back. Prediksi direct multi-output utk
    days_ahead langkah. Dikembalikan metrik pada harga konversi.
    """
    close = np.asarray(close, dtype=float)
    ret = np.diff(close) / close[:-1]

    X, y = [], []
    for i in range(look_back, len(ret) - days_ahead + 1):
        X.append(ret[i - look_back : i])
        y.append(ret[i : i + days_ahead])
    if len(X) < 10:
        return {"folds": [], "summary": {}}
    X, y = np.array(X), np.array(y)

    split = int(len(X) * 0.8)
    Xtr, ytr = X[:split], y[:split]
    Xte, yte = X[split:], y[split:]

    model = LinearRegression().fit(Xtr, ytr)
    pred_ret = model.predict(Xte)

    start_prices = close[split + look_back : split + look_back + len(Xte)]
    pred_prices, actual_prices = pl.cumulative_forecast_errors(start_prices, pred_ret, yte)
    m = pl.compute_metrics(actual_prices[:, 0], pred_prices[:, 0])
    return {"folds": [m], "summary": pl.summarize_fold_metrics([m])}


def arima_api(
    close: np.ndarray, look_back: int, days_ahead: int, order=(1, 0, 1)
) -> Dict:
    """ARIMA sederhana pada return (stasioner) utk baseline klasik."""
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except Exception as e:  # pragma: no cover
        return {"folds": [], "summary": {}, "error": str(e)}

    close = np.asarray(close, dtype=float)
    ret = np.diff(close) / close[:-1]
    if len(ret) < 30:
        return {"folds": [], "summary": {}}

    split = int(len(ret) * 0.8)
    train, test = ret[:split], ret[split:]

    pred_ret = []
    history = list(train)
    for i in range(len(test)):
        try:
            m = ARIMA(history, order=order).fit()
            fc = m.forecast(steps=1)[0]
        except Exception:
            fc = np.mean(history[-10:]) if history else 0.0
        pred_ret.append(fc)
        history.append(test[i])

    pred_ret = np.asarray(pred_ret, dtype=float)[:, None]
    actual = np.asarray(test, dtype=float)[:, None]
    start_prices = close[split : split + len(test)]
    pred_prices, actual_prices = pl.cumulative_forecast_errors(start_prices, pred_ret, actual)
    m = pl.compute_metrics(actual_prices[:, 0], pred_prices[:, 0])
    return {"folds": [m], "summary": pl.summarize_fold_metrics([m])}


def sarima_api(
    close: np.ndarray, look_back: int, days_ahead: int,
    order=(1, 0, 1), seasonal_order=(0, 0, 0, 0),
) -> Dict:
    """SARIMA pada return (jika ada musiman)."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except Exception as e:  # pragma: no cover
        return {"folds": [], "summary": {}, "error": str(e)}

    close = np.asarray(close, dtype=float)
    ret = np.diff(close) / close[:-1]
    if len(ret) < 40:
        return {"folds": [], "summary": {}}

    split = int(len(ret) * 0.8)
    train, test = ret[:split], ret[split:]

    pred_ret = []
    history = list(train)
    for i in range(len(test)):
        try:
            m = SARIMAX(history, order=order, seasonal_order=seasonal_order).fit(disp=False)
            fc = m.forecast(steps=1)[0]
        except Exception:
            fc = np.mean(history[-10:]) if history else 0.0
        pred_ret.append(fc)
        history.append(test[i])

    pred_ret = np.asarray(pred_ret, dtype=float)[:, None]
    actual = np.asarray(test, dtype=float)[:, None]
    start_prices = close[split : split + len(test)]
    pred_prices, actual_prices = pl.cumulative_forecast_errors(start_prices, pred_ret, actual)
    m = pl.compute_metrics(actual_prices[:, 0], pred_prices[:, 0])
    return {"folds": [m], "summary": pl.summarize_fold_metrics([m])}


# ---------------------------------------------------------------------------
# Hyperparameter Tuning dengan KerasTuner (3.2)
# ---------------------------------------------------------------------------
def build_tuner(
    X_train: np.ndarray,
    y_train: np.ndarray,
    look_back: int,
    days_ahead: int,
    feature_count: int,
    model_factory: Callable = None,
    max_trials: int = 8,
    execution_per_trial: int = 1,
    seed: Optional[int] = None,
) -> "object":
    """Buat KerasTuner RandomSearch + jalankan pencarian hyperparameter.

    Mengembalikan tuner yang sudah di-search (untuk diambil best hyperparams).
    """
    import keras_tuner as kt
    from tensorflow.keras.layers import Dense, Dropout, LSTM
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    def _hp_model(hp):
        model = Sequential()
        units1 = hp.Int("units1", 16, 64, step=16)
        units2 = hp.Int("units2", 8, 32, step=8)
        dropout = hp.Float("dropout", 0.1, 0.4, step=0.1)
        lr = hp.Float("lr", 1e-4, 1e-2, sampling="log")
        model.add(LSTM(units1, return_sequences=True, input_shape=(X_train.shape[1], feature_count)))
        model.add(Dropout(dropout))
        model.add(LSTM(units2))
        model.add(Dropout(dropout))
        model.add(Dense(16, activation="relu"))
        model.add(Dense(days_ahead))
        model.compile(optimizer=Adam(learning_rate=lr), loss="mse", metrics=["mae"])
        return model

    tuner = kt.RandomSearch(
        _hp_model,
        objective="val_loss",
        max_trials=max_trials,
        executions_per_trial=execution_per_trial,
        directory="kt_tuning",
        project_name="lstm_tune",
        seed=seed,
        overwrite=True,
    )
    tuner.search(
        X_train,
        y_train,
        epochs=15,
        batch_size=16,
        validation_split=0.2,
        verbose=0,
    )
    return tuner


def best_hyperparams(tuner, X_train, y_train, look_back, days_ahead, feature_count):
    """Ambil hyperparameter terbaik & kembalikan model + param dict."""
    best_hp = tuner.get_best_hyperparameters()[0]
    return {
        "units1": best_hp.get("units1"),
        "units2": best_hp.get("units2"),
        "dropout": best_hp.get("dropout"),
        "lr": best_hp.get("lr"),
    }
