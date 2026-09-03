import datetime
import json
import logging
import os
import pickle
import random
import sqlite3
import warnings

warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler
from typing import Dict, List, Optional, Tuple

try:
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import Dense, Dropout, LSTM
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.optimizers import Adam

    TENSORFLOW_AVAILABLE = True
except Exception as e:  # pragma: no cover - fallback env
    print("TensorFlow tidak tersedia:", e)
    TENSORFLOW_AVAILABLE = False
    Adam = Dense = Dropout = EarlyStopping = LSTM = None
    ReduceLROnPlateau = Sequential = load_model = None

import pipeline as pl
import validation as val

# ---------------------------------------------------------------------------
# Reproducibility (2.7)
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
if TENSORFLOW_AVAILABLE:
    tf.random.set_seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

# ---------------------------------------------------------------------------
# Konfigurasi & hiperparameter (tetap bisa dioverride via argumen fungsi)
# ---------------------------------------------------------------------------
_config = {
    "data_source": "yfinance",
    "symbol": "BBRI.JK",
    "look_back": 60,
    "days_ahead": 3,
    "learning_rate": 0.001,
    "max_epochs": 50,
    "batch_size": 16,
    "train_ratio": 0.8,
    "val_ratio": 0.2,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5,
    "reduce_lr_factor": 0.5,
    "min_lr": 0.0001,
    "dropout_1": 0.3,
    "dropout_2": 0.3,
    "dropout_3": 0.2,
    "lstm_units_1": 128,
    "lstm_units_2": 64,
    "lstm_units_3": 32,
    "dense_units": 16,
    "fine_tune_epochs": 10,
}

_global = {
    "data_source": _config["data_source"],
    "symbol": _config["symbol"],
    "look_back": _config["look_back"],
    "days_ahead": _config["days_ahead"],
}

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


# Pencatat konfigurasi agar dipakai global (untuk kompatibilitas main.py global)
def _set_params(data_source, symbol, look_back, days_ahead):
    _global["data_source"] = data_source if data_source is not None else _global["data_source"]
    _global["symbol"] = symbol if symbol is not None else _global["symbol"]
    _global["look_back"] = int(look_back) if look_back is not None else _global["look_back"]
    _global["days_ahead"] = int(days_ahead) if days_ahead is not None else _global["days_ahead"]


data_source = _global["data_source"]
symbol = _global["symbol"]
look_back = _global["look_back"]
days_ahead = _global["days_ahead"]


# ---------------------------------------------------------------------------
# Pengambilan data (tidak berubah secara fungsi)
# ---------------------------------------------------------------------------
def get_data_yfinance(symbol_: str) -> pd.DataFrame:
    print(f"Mengunduh data teknikal {symbol_} dari Yahoo Finance...")
    df = yf.download(symbol_, start="2019-01-01", progress=False)
    if df is None or df.empty:
        raise ValueError(f"Data untuk {symbol_} tidak ditemukan atau kosong")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    return df[["Close"]].astype(float)


def get_data_binance(symbol_: str) -> pd.DataFrame:
    import requests

    print(f"Mengunduh data {symbol_} dari Binance...")
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol_}&interval=1d&limit=1000"
    res = requests.get(url, timeout=10).json()
    if isinstance(res, dict) and "code" in res:
        raise ValueError(f"Error dari Binance API: {res}")
    if not (isinstance(res, list) and all(isinstance(r, list) for r in res)):
        raise ValueError("Format data Binance tidak sesuai")
    df = pd.DataFrame(
        res,
        columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "number_of_trades",
            "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore",
        ],
    )
    df["Date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("Date", inplace=True)
    df["Close"] = df["close"].astype(float)
    return df[["Close"]]


def get_data_coingecko(symbol_: str) -> pd.DataFrame:
    import requests

    print(f"Mengunduh data {symbol_} dari CoinGecko...")
    coin_ids = {"bitcoin": "bitcoin", "ethereum": "ethereum", "dogecoin": "dogecoin"}
    if symbol_ not in coin_ids:
        raise ValueError(f"Symbol {symbol_} tidak didukung CoinGecko.")
    url = f"https://api.coingecko.com/api/v3/coins/{coin_ids[symbol_]}/market_chart?vs_currency=usd&days=365"
    res = requests.get(url, timeout=10).json()
    if "error" in res:
        raise ValueError(f"Error dari CoinGecko API: {res}")
    df = pd.DataFrame(res["prices"], columns=["timestamp", "Close"])
    df["Date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("Date", inplace=True)
    return df[["Close"]]


def load_data(source: str, symbol_: str) -> pd.DataFrame:
    print(f"Memuat data dari sumber: {source}")
    try:
        if source == "yfinance":
            return get_data_yfinance(symbol_)
        if source == "binance":
            return get_data_binance(symbol_)
        if source == "coingecko":
            return get_data_coingecko(symbol_)
        raise ValueError("Sumber data tidak valid.")
    except Exception as e:
        print(f"Gagal memuat data dari {source}: {e}")
        if source == "yfinance" and symbol_ == "BTC-USD":
            try:
                return get_data_binance("BTCUSDT")
            except Exception:
                return get_data_coingecko("bitcoin")
        raise


# ---------------------------------------------------------------------------
# Indikator teknikal (2.7: dimurnikan & diuji)
# ---------------------------------------------------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    delta = df["Close"].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    avg_gain = up.rolling(14).mean()
    avg_loss = down.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26

    sma20 = df["Close"].rolling(20).mean()
    std20 = df["Close"].rolling(20).std()
    df["BB_Upper"] = sma20 + (std20 * 2)
    df["BB_Lower"] = sma20 - (std20 * 2)
    df["BB_Middle"] = sma20

    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["Price_Change"] = df["Close"].pct_change()
    df["Volume_MA"] = df["Close"].rolling(10).mean()

    # Target return (2.4)
    df = pl.add_return_column(df, "Close")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    return df


def _default_features() -> List[str]:
    # EPS / PE_Ratio dikeluarkan dari fitur harian (2.6) — fundamental
    # ditangani terpisah oleh modul fair-value.
    return [
        "Close",
        "Return",
        "RSI",
        "MACD",
        "BB_Upper",
        "BB_Lower",
        "BB_Middle",
        "SMA_10",
        "SMA_50",
        "Price_Change",
        "Volume_MA",
    ]


def _build_features(df: pd.DataFrame) -> List[str]:
    preferred = _default_features()
    available = [c for c in preferred if c in df.columns]
    if "Close" not in available:
        raise ValueError("Kolom 'Close' tidak ditemukan pada data.")
    return available


# ---------------------------------------------------------------------------
# Database & manajemen model
# ---------------------------------------------------------------------------
def init_database() -> None:
    conn = sqlite3.connect("model_history.db")
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS training_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            model_name TEXT NOT NULL,
            train_date TEXT NOT NULL,
            accuracy REAL,
            mse REAL,
            rmse REAL,
            mae REAL,
            mape REAL,
            r2 REAL,
            directional_accuracy REAL,
            epochs_trained INTEGER,
            look_back INTEGER,
            days_ahead INTEGER,
            features TEXT,
            model_path TEXT,
            scaler_path TEXT,
            notes TEXT
        )
        """
    )
    # Migrasi schema lama -> baru: tambahkan kolom bila belum ada (Fase 1)
    existing = {row[1] for row in cur.execute("PRAGMA table_info(training_history)").fetchall()}
    for col, ddl in (
        ("mape", "REAL"),
        ("r2", "REAL"),
        ("directional_accuracy", "REAL"),
    ):
        if col not in existing:
            cur.execute(f"ALTER TABLE training_history ADD COLUMN {col} {ddl}")
            print(f"Schema migrated: tambah kolom {col}")
    conn.commit()
    conn.close()
    print("Database diinisialisasi")


def save_model_to_db(
    symbol_: str,
    model,
    scaler,
    metrics: Dict[str, float],
    epochs_trained: int,
    features: List[str],
) -> Optional[str]:
    try:
        os.makedirs("models", exist_ok=True)
        os.makedirs("scalers", exist_ok=True)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"{symbol_.replace('.', '_')}_{timestamp}"

        model_path = f"models/{model_name}.h5"
        model.save(model_path)

        scaler_path = f"scalers/{model_name}_scaler.pkl"
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)

        conn = sqlite3.connect("model_history.db")
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO training_history (
                symbol, model_name, train_date, accuracy, mse, rmse, mae,
                mape, r2, directional_accuracy, epochs_trained,
                look_back, days_ahead, features, model_path, scaler_path, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                symbol_,
                model_name,
                datetime.datetime.now().isoformat(),
                metrics.get("accuracy"),
                metrics.get("mse"),
                metrics.get("rmse"),
                metrics.get("mae"),
                metrics.get("mape"),
                metrics.get("r2"),
                metrics.get("directional_accuracy"),
                epochs_trained,
                _global["look_back"],
                _global["days_ahead"],
                json.dumps(features),
                model_path,
                scaler_path,
                f"Training completed on {datetime.datetime.now()}",
            ),
        )
        conn.commit()
        conn.close()
        print(f"Model berhasil disimpan: {model_name}")
        return model_name
    except Exception as e:
        print(f"Error menyimpan model: {e}")
        return None


def load_model_from_db(
    model_name: Optional[str] = None, symbol_: Optional[str] = None, get_best: bool = False
):
    try:
        conn = sqlite3.connect("model_history.db")
        cur = conn.cursor()
        if model_name:
            cur.execute(
                "SELECT model_path, scaler_path, features, look_back, days_ahead, directional_accuracy, model_name "
                "FROM training_history WHERE model_name = ?",
                (model_name,),
            )
        elif get_best and symbol_:
            cur.execute(
                "SELECT model_path, scaler_path, features, look_back, days_ahead, directional_accuracy, model_name "
                "FROM training_history WHERE symbol = ? ORDER BY directional_accuracy DESC LIMIT 1",
                (symbol_,),
            )
        else:
            raise ValueError("Harus specify model_name atau (symbol + get_best=True)")
        result = cur.fetchone()
        conn.close()
        if not result:
            print("Model tidak ditemukan")
            return None, None, None, None, None, None

        (
            model_path,
            scaler_path,
            features_json,
            look_back_db,
            days_ahead_db,
            _dacc,
            model_name_db,
        ) = result
        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            print(f"File model tidak ditemukan: {model_path}")
            return None, None, None, None, None, None

        model = load_model(model_path, compile=False)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        features = json.loads(features_json)
        print(f"Model dimuat: {model_name_db}")
        return model, scaler, features, int(look_back_db), int(days_ahead_db), model_name_db
    except Exception as e:
        print(f"Error memuat model: {e}")
        return None, None, None, None, None, None


def show_training_history(symbol_: Optional[str] = None, limit: int = 10):
    try:
        conn = sqlite3.connect("model_history.db")
        cols = "model_name, symbol, train_date, accuracy, mse, rmse, mae, mape, r2, directional_accuracy"
        if symbol_:
            query = (
                f"SELECT {cols} FROM training_history WHERE symbol = ? "
                "ORDER BY train_date DESC LIMIT ?"
            )
            df = pd.read_sql_query(query, conn, params=[symbol_, int(limit)])
        else:
            query = f"SELECT {cols} FROM training_history ORDER BY train_date DESC LIMIT ?"
            df = pd.read_sql_query(query, conn, params=[int(limit)])
        conn.close()
        if df.empty:
            print("Tidak ada riwayat training")
            return None
        print(f"\n=== RIWAYAT TRAINING {'untuk ' + symbol_ if symbol_ else ''} ===")
        print(df.to_string(index=False))
        return df
    except Exception as e:
        print(f"Error menampilkan riwayat: {e}")
        return None


def select_pretrained_model(
    symbol_: str, want_best: bool = True, choose: Optional[int] = 1
):
    """Versi non-interaktif dari pemilihan model (2.7).

    `want_best`: gunakan model terbaik. `choose`: 1=best, 2=pilih nama (via
    `model_name` di parameter lain), dst.
    """
    history = show_training_history(symbol_, limit=5)
    if history is None or history.empty:
        return None, None, None, None, None, None
    if want_best:
        return load_model_from_db(symbol_=symbol_, get_best=True)
    # meningkat: tidak mendukung input interaktif; fallback ke best
    return load_model_from_db(symbol_=symbol_, get_best=True)


# ---------------------------------------------------------------------------
# Fair value analysis (2.6: fundamental dipisah dari fitur harian)
# ---------------------------------------------------------------------------
def _recommendation_from_mos(mos: float) -> str:
    """Rekomendasi dari Margin of Safety (%) — urutan menurun."""
    if mos > 20:
        return "STRONG BUY"
    if mos > 10:
        return "BUY"
    if mos > -10:
        return "HOLD"
    if mos > -20:
        return "WEAK SELL"
    return "STRONG SELL"


def calculate_fair_value(symbol_: str, current_price, eps, pe_ratio, market_data=None):
    print(f"\nANALISIS HARGA WAJAR {symbol_.upper()}")
    fair_values: Dict[str, float] = {}
    try:
        if eps and pe_ratio:
            low, avg, high = 8.0, 12.0, 15.0
            fair_values["PE_Conservative"] = eps * low
            fair_values["PE_Average"] = eps * avg
            fair_values["PE_Optimistic"] = eps * high

        if market_data and market_data.get("bookValue"):
            bv = market_data["bookValue"]
            fair_values["PB_Conservative"] = bv * 1.0
            fair_values["PB_Average"] = bv * 1.5
            fair_values["PB_Optimistic"] = bv * 2.5

        if fair_values:
            fair_values["Average"] = sum(fair_values.values()) / len(fair_values)
            avg_fv = fair_values["Average"]
            mos = (avg_fv - current_price) / avg_fv * 100
            rec = _recommendation_from_mos(mos)
            print(f"Rata-rata Fair Value: {avg_fv:,.2f}; Margin of Safety: {mos:+.1f}%; Rekomendasi: {rec}")
        return fair_values
    except Exception as e:
        print(f"Error fair value: {e}")
        return {}


# ---------------------------------------------------------------------------
# Prediksi masa depan (2.5) — update sintetis untuk indikator harga-bergantung
# ---------------------------------------------------------------------------
def predict_future_prices(
    model, scaler, df, features, actual_days: int = 5
) -> List[float]:
    """Prediksi harga untuk `actual_days` hari ke depan.

    §2.5 Pendekatan: model memprediksi return multi-step; kita pakai langkah
    pertama sebagai return 1-hari, lalu update baris window secara sintetis
    (Close & Return baru di-scale; indikator lain dipertahankan dari baris
    terakhir karena bergerak lambat) sebelum iterasi berikutnya.
    """
    try:
        look_back_ = _global["look_back"]
        feature_df = pl.ensure_float2d_clean(df, features)
        close_series = df["Close"].astype(float)

        ret_idx = col_idx(features, "Return")
        close_idx = col_idx(features, "Close")

        if len(df) < look_back_:
            raise ValueError(f"Data tidak cukup untuk prediksi. Butuh {look_back_}.")

        input_data = feature_df.iloc[-look_back_:].values  # (look_back, n_feat)
        input_scaled = scaler.transform(input_data)

        future_prices: List[float] = []
        current_window = input_scaled.copy()  # (look_back, n_feat)
        anchor_price = float(close_series.iloc[-1])

        for _ in range(actual_days):
            model_input = current_window.reshape(1, look_back_, len(features))
            pred_scaled = model.predict(model_input, verbose=0).flatten()

            # Inverse skala pada kolom RETURN (bukan Close)
            ret_actual = _inverse_single(scaler, len(features), ret_idx, pred_scaled[0])

            # harga baru = anchor * (1 + return)
            new_price = anchor_price * (1 + ret_actual)
            future_prices.append(new_price)

            # Update baris window secara sintetis: Close & Return diperbarui,
            # indikator lain dipertahankan (bergerak lambat terhadap 1-langkah).
            new_row = current_window[-1].copy()
            new_row[close_idx] = _scale_single(scaler, len(features), close_idx, new_price)
            new_ret = (new_price - anchor_price) / anchor_price
            new_row[ret_idx] = _scale_single(scaler, len(features), ret_idx, new_ret)

            current_window = np.vstack([current_window[1:], new_row])
            anchor_price = new_price

        return future_prices
    except Exception as e:
        print(f"Error prediksi masa depan: {e}")
        return []


def _scale_single(scaler, n_feat: int, idx: int, value: float) -> float:
    vec = np.zeros((1, n_feat))
    vec[0, idx] = value
    return float(scaler.transform(vec)[0, idx])


def _inverse_single(scaler, n_feat: int, idx: int, value: float) -> float:
    vec = np.zeros((1, n_feat))
    vec[0, idx] = value
    return float(scaler.inverse_transform(vec)[0, idx])


# ---------------------------------------------------------------------------
# Pipeline inti
# ---------------------------------------------------------------------------
def _train_model(X_train, y_train, config, days_ahead_, verbose=0):
    model = Sequential()
    model.add(
        LSTM(
            config["lstm_units_1"],
            return_sequences=True,
            input_shape=(X_train.shape[1], X_train.shape[2]),
        )
    )
    model.add(Dropout(config["dropout_1"]))
    model.add(LSTM(config["lstm_units_2"], return_sequences=True))
    model.add(Dropout(config["dropout_2"]))
    model.add(LSTM(config["lstm_units_3"]))
    model.add(Dropout(config["dropout_3"]))
    model.add(Dense(config["dense_units"], activation="relu"))
    model.add(Dense(days_ahead_))

    model.compile(
        optimizer=Adam(learning_rate=config["learning_rate"]),
        loss="mse",
        metrics=["mae"],
    )
    if verbose:
        model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=config["early_stopping_patience"],
        restore_best_weights=True,
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=config["reduce_lr_factor"],
        patience=config["reduce_lr_patience"],
        min_lr=config["min_lr"],
    )

    model.fit(
        X_train,
        y_train,
        epochs=config["max_epochs"],
        batch_size=config["batch_size"],
        validation_split=config["val_ratio"],
        callbacks=[early_stopping, reduce_lr],
        verbose=verbose,
    )
    return model


def _split_scaled_and_dataset(
    df_features: pd.DataFrame,
    scaler,
    look_back_: int,
    days_ahead_: int,
    train_ratio: float,
    target_col: int,
    fit_scaler: bool = True,
) -> Dict:
    """§2.1 split sebelum scaling; kembalikan dataset, scaler & per metrik-nya.

    `target_col` = indeks kolom target (Return). `start_prices` diambil dari
    kolom 0 (Close) untuk konversi return -> harga saat evaluasi.

    `fit_scaler=True` default: scaler di-fit hanya pada train rows (bebas
    leakage). Untuk model pretrained yang sudah punya scaler pasangannya,
    set `fit_scaler=False` agar scaler ditaruh apa adanya (hanya transform).
    """
    arr = df_features.values.astype(float)
    n = len(arr)
    split = int(n * train_ratio)

    train_rows = arr[:split]
    test_rows = arr[split:]

    if fit_scaler:
        scaler.fit(train_rows)  # fit HANYA di train (2.1)
        train_scaled = scaler.transform(train_rows)
        test_scaled = scaler.transform(test_rows)  # hanya transform
    else:
        # Pakai scaler pretrained apa adanya (sudah punya statistik sendiri)
        train_scaled = scaler.transform(train_rows)
        test_scaled = scaler.transform(test_rows)

    X_train, y_train = pl.create_multistep_dataset(
        train_scaled, look_back_, days_ahead_, target_col=target_col
    )
    X_test, y_test = pl.create_multistep_dataset(
        test_scaled, look_back_, days_ahead_, target_col=target_col
    )

    # Harga Close aktual untuk konversi return -> harga (per sampel)
    # Harga untuk sampel test ke-j = Close dari baris data (test rows) pada
    # posisi window terakhir, yaitu test_rows[look_back_ + j - 1] (kolom 0).
    test_close = test_rows[:, 0]  # kolom 0 = Close (asumsi df_features[0]=Close)
    start_prices = test_close[look_back_ - 1 : look_back_ - 1 + len(X_test)]

    # index asli test untuk tanggal (baris data sebenarnya, sebelum window)
    test_index = df_features.index[split + look_back_ : split + look_back_ + len(X_test)]

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "start_prices": start_prices,
        "test_close_actual": test_close,
        "test_index": test_index,
    }


def _load_pretrained(use_best_model: bool) -> Optional[tuple]:
    """Muat model pretrained terbaik dari DB; terapkan look_back/days_ahead-nya.

    Hanya model yang kompatibel (punya 'Return' di fitur) yang dianggap layak
    dipakai. Model lama (tanpa Return) TIDAK mengubah look_back/days_ahead,
    sehingga training baru memakai parameter yang diminta pengguna.
    """
    if not use_best_model:
        return None
    pretrained = load_model_from_db(symbol_=symbol, get_best=True)
    if pretrained[0] is not None and "Return" in pretrained[2]:
        _, _, pfeatures, lb, da, _ = pretrained
        _global["look_back"] = lb
        _global["days_ahead"] = da
    return pretrained


def _resolve_features(df, pretrained) -> List[str]:
    features = _build_features(df)
    if pretrained and pretrained[0] is not None and "Return" in pretrained[2]:
        features = [f for f in pretrained[2] if f in df.columns]
        if "Close" not in features or "Return" not in features:
            features = _build_features(df)
    return features


def _resolve_scaler(pretrained, n_features: int) -> Tuple[MinMaxScaler, bool]:
    """Kembalikan (scaler, fit_scaler): pakai scaler pretrained jika kompatibel.

    Scaler pretrained hanya boleh dipakai bila jumlah fiturnya PERSIS cocok
    dengan jumlah fitur yang akan dipakai pada pipeline (mis. saat fitur sumber
    berubah karena penambahan kolom sentimen, scaler lama tidak bisa dipakai
    dan harus di-fit ulang pada data training — menghindari ValueError
    "X has N features, but MinMaxScaler is expecting M").
    """
    if (
        pretrained
        and pretrained[0] is not None
        and "Return" in pretrained[2]
        and len(pretrained[2]) == n_features
    ):
        return pretrained[1], False
    return MinMaxScaler(), True


def _select_or_train_model(
    pretrained_usable: bool,
    retrain_model: bool,
    pretrained,
    X_train,
    y_train,
    cfg: Dict,
    days_ahead: int,
    verbose: int,
) -> Tuple[Optional[object], int]:
    """Pilih model pretrained, fine-tune, atau latih baru. Return (model, epochs)."""
    epochs_trained = 0
    if pretrained_usable:
        model = pretrained[0]
        # load_model(compile=False) tidak menyimpan optimizer (terutama Keras 3);
        # `getattr(..., None)` menangani kedua versi Keras secara aman.
        if getattr(model, "optimizer", None) is None:
            model.compile(
                optimizer=Adam(learning_rate=cfg["learning_rate"]),
                loss="mse",
                metrics=["mae"],
            )
        if retrain_model:
            model.fit(
                X_train,
                y_train,
                epochs=cfg["fine_tune_epochs"],
                batch_size=cfg["batch_size"],
                validation_split=cfg["val_ratio"],
                verbose=verbose,
            )
            epochs_trained = cfg["fine_tune_epochs"]
        return model, epochs_trained
    if not TENSORFLOW_AVAILABLE:
        return None, 0
    model = _train_model(X_train, y_train, cfg, days_ahead, verbose=verbose)
    epochs_trained = (
        int(len(model.history.history["loss"])) if hasattr(model, "history") else cfg["max_epochs"]
    )
    return model, epochs_trained


def _evaluate_on_prices(
    model,
    scaler,
    X_test,
    y_test,
    start_prices,
    features: List[str],
    days_ahead: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Prediksi & evaluasi pada level harga; return (pred, actual, agg_metrics, h1)."""
    n_feat = len(features)
    ret_idx = col_idx(features, "Return")
    pred_scaled = model.predict(X_test, verbose=0)
    pred_returns = np.array(
        [
            [_inverse_single(scaler, n_feat, ret_idx, pred_scaled[i, s]) for s in range(days_ahead)]
            for i in range(pred_scaled.shape[0])
        ]
    )
    actual_returns = np.array(
        [
            [_inverse_single(scaler, n_feat, ret_idx, y_test[i, s]) for s in range(days_ahead)]
            for i in range(y_test.shape[0])
        ]
    )
    pred_prices, actual_prices = pl.cumulative_forecast_errors(
        start_prices, pred_returns, actual_returns
    )

    step_metrics = [
        pl.compute_metrics(actual_prices[:, s], pred_prices[:, s])
        for s in range(days_ahead)
    ]
    agg: Dict[str, float] = {}
    for k in step_metrics[0].keys():
        vals = [sm[k] for sm in step_metrics]
        vals = [v for v in vals if np.isfinite(v)]  # drop NaN/inf
        agg[k] = float(np.mean(vals)) if vals else float("nan")

    return pred_prices, actual_prices, agg


def _used_model_name(pretrained_usable: bool, retrain_model: bool) -> str:
    if pretrained_usable and retrain_model:
        return "fine_tuned"
    if pretrained_usable:
        return "model_terbaik_db"
    return "model_baru"


def run_pipeline(
    *,
    data_source_: str,
    symbol_: str,
    look_back_: int,
    days_ahead_: int,
    use_best_model: bool,
    retrain_model: bool,
    save_model: bool,
    verbose: int = 0,
    use_sentiment: bool = False,
    sentiment_db: Optional[str] = None,
) -> Dict:
    """Jalankan pipeline lengkap; return dict hasil untuk konsumsi UI/CLI.

    `use_sentiment=True` (Fase 4 Tahap A): gabungkan kolom sentimen harian
    dari `sentiment_scores.db` sebagai fitur tambahan LSTM (early fusion).
    DB diisi lewat `python main.py --sentiment` (atau `--sentiment --offline`).
    """
    _set_params(data_source_, symbol_, look_back_, days_ahead_)
    global data_source, symbol, look_back, days_ahead
    data_source, symbol, look_back, days_ahead = (
        _global["data_source"],
        _global["symbol"],
        _global["look_back"],
        _global["days_ahead"],
    )
    cfg = dict(_config)
    cfg["look_back"] = look_back
    cfg["days_ahead"] = days_ahead

    init_database()

    pretrained = _load_pretrained(use_best_model)
    look_back = _global["look_back"]
    days_ahead = _global["days_ahead"]
    cfg["look_back"] = look_back
    cfg["days_ahead"] = days_ahead

    df = load_data(data_source, symbol)
    df = pl.add_return_column(df, "Close") if "Return" not in df.columns else df
    df = add_indicators(df)

    # Fase 4 (5.1) - Early Fusion: sisipkan sentimen sbg fitur bila diminta
    # atau bila model pretrained dipakai dgn fitur sentimen.
    pretrained_sent_cols = [
        c for c in ("Sentiment_Score", "Sentiment_Momentum", "Sentiment_Volume")
        if pretrained and pretrained[0] is not None and c in pretrained[2]
    ]
    if use_sentiment or pretrained_sent_cols:
        import sentiment as sent

        sent_df = sent.load_daily_scores(sentiment_db)
        if sent_df.empty:
            print("Peringatan: DB sentimen kosong; fitur sentimen di-skip. "
                  "Jalankan `python main.py --sentiment` dulu.")
        else:
            from fusion import merge_sentiment_into_features

            df, _ = merge_sentiment_into_features(df, sentiment_df=sent_df)

    features = _resolve_features(df, pretrained)
    # Model pretrained kompatibel bila punya kolom 'Return' (arsitektur LSTM-nya
    # dibangun sesuai jumlah fitur tersimpan tersebut).
    pretrained_usable = pretrained and pretrained[0] is not None and "Return" in pretrained[2]
    # Kolom sentimen hanya boleh ditambahkan ke fitur bila TIDAK sedang memakai
    # model pretrained (yang kaku pada jumlah input aslinya), atau bila model
    # pretrained memang sudah dilatih dengan kolom sentimen (sudah tercakup oleh
    # `_resolve_features`, yang mengambil `pretrained[2]` secara utuh). Menambah
    # fitur ekstra ke model pretrained akan membuat arsitektur LSTM tidak cocok.
    if not pretrained_usable:
        sent_extra = [
            c for c in ("Sentiment_Score", "Sentiment_Momentum", "Sentiment_Volume")
            if c in df.columns and c not in features
        ]
        if sent_extra:
            features = features + sent_extra

    if len(df) < look_back + days_ahead:
        raise ValueError(
            f"Data tidak cukup. Butuh minimal {look_back + days_ahead}, tersedia {len(df)}."
        )

    feature_df = pl.ensure_float2d_clean(df, features)
    ret_idx = col_idx(features, "Return")

    # §2.1 scaler: split -> fit di train -> transform test. Model pretrained
    # kompatibel (punya Return & jumlah fitur sama) memakai scaler tersimpannya.
    scaler, fit_scaler = _resolve_scaler(pretrained, len(features))

    split_res = _split_scaled_and_dataset(
        feature_df,
        scaler,
        look_back,
        days_ahead,
        cfg["train_ratio"],
        ret_idx,
        fit_scaler=fit_scaler,
    )
    X_train, y_train = split_res["X_train"], split_res["y_train"]
    X_test, y_test = split_res["X_test"], split_res["y_test"]
    start_prices = split_res["start_prices"]

    if X_train.size == 0 or X_test.size == 0:
        raise ValueError("Dataset kosong setelah preprocessing!")

    model, epochs_trained = _select_or_train_model(
        pretrained_usable,
        retrain_model,
        pretrained,
        X_train,
        y_train,
        cfg,
        days_ahead,
        verbose,
    )
    if model is None:
        return _fallback_result(df, features)

    # Evaluasi pada level harga (2.2): konversi return -> harga per sampel.
    pred_prices, actual_prices, agg = _evaluate_on_prices(
        model, scaler, X_test, y_test, start_prices, features, days_ahead
    )

    # Baseline pembanding (2.3) pada deret Close test penuh
    baseline = _compute_baselines(split_res["test_close_actual"])
    metrics = {**agg, "baseline": baseline}

    if save_model:
        save_model_to_db(
            symbol_=symbol,
            model=model,
            scaler=scaler,
            metrics={**agg, "accuracy": agg.get("directional_accuracy", 0.0)},
            epochs_trained=epochs_trained,
            features=features,
        )

    future_prices = predict_future_prices(
        model, scaler, df, features, actual_days=5
    )
    future_dates = [datetime.datetime.now() + datetime.timedelta(days=i) for i in range(1, len(future_prices) + 1)]

    used_model = _used_model_name(pretrained_usable, retrain_model)

    return {
        "symbol": symbol,
        "data_source": data_source,
        "look_back": look_back,
        "days_ahead": days_ahead,
        "features": features,
        "df": df,
        "feature_df": feature_df,
        "test_index": split_res["test_index"],
        "actual_prices": actual_prices,
        "pred_prices": pred_prices,
        "actual_h1": actual_prices[:, 0],
        "pred_h1": pred_prices[:, 0],
        "future_dates": future_dates,
        "future_prices": future_prices,
        "metrics": metrics,
        "fair_values": _fair_value_block(data_source, df),
        "used_model": used_model,
    }


def col_idx(features: List[str], name: str) -> int:
    try:
        return features.index(name)
    except ValueError:
        return 0


def _compute_baselines(test_close: np.ndarray) -> Dict:
    """Hitung metrik baseline (naive persistence & SMA) pd deret Close test.

    - Naive: pred[i] = close[i-1], actual[i] = close[i]
    - SMA(20): pred[i] = mean(close[i-window:i]), actual[i] = close[i]
    Mengembalikan metrik MAPE & directional accuracy utk perbandingan.
    """
    close = np.asarray(test_close, dtype=float)
    if len(close) < 3:
        return {}

    actual = close[1:]
    naive_pred = close[:-1]
    naive_metrics = pl.compute_metrics(actual, naive_pred)

    window = 20
    if len(close) > window + 1:
        sma_actual = close[window:]
        sma_pred = np.array(
            [np.mean(close[i - window : i]) for i in range(window, len(close) - 1)]
        )
        sma_actual = sma_actual[: len(sma_pred)]
        sma_metrics = pl.compute_metrics(sma_actual, sma_pred)
    else:
        sma_metrics = {}

    return {
        "naive": naive_metrics,
        "sma": sma_metrics,
    }


def _fair_value_block(data_source_: str, df: pd.DataFrame) -> Dict[str, float]:
    if data_source_ != "yfinance":
        return {}
    try:
        extended = get_extended_fundamental_data(symbol if symbol else "BBRI.JK")
        current_price = float(df["Close"].iloc[-1])
        eps = None
        pe = None
        return calculate_fair_value(symbol, current_price, eps, pe, extended)
    except Exception as e:
        print(f"Fair value tidak tersedia: {e}")
        return {}


def get_extended_fundamental_data(symbol_: str) -> Dict:
    try:
        ticker = yf.Ticker(symbol_)
        info = ticker.info
        return {
            "bookValue": info.get("bookValue"),
            "dividendYield": info.get("dividendYield"),
            "marketCap": info.get("marketCap"),
        }
    except Exception:
        return {}


def _fallback_result(df, features) -> Dict:
    """Fallback saat TensorFlow tidak tersedia: menggunakan naive baseline."""
    # Gunakan baseline sederhana dr Close sebagai pengganti model LSTM.
    return {
        "features": features,
        "metrics": {},
        "future_prices": [],
        "future_dates": [],
        "used_model": "baseline_no_tensorflow",
        "df": df,
    }


# ---------------------------------------------------------------------------
# Fase 2 — Walk-Forward Validation & Eksperimen Arsitektur
# ---------------------------------------------------------------------------
def _prepare_experiment_data(data_source_: str, symbol_: str) -> pd.DataFrame:
    """Ambil data, tambah indikator, return feature matrix urutan tetap."""
    df = load_data(data_source_, symbol_)
    df = add_indicators(df)
    features = _build_features(df)
    if len(df) < 60:
        raise ValueError("Data terlalu pendek untuk eksperimen (butuh >= 60 baris).")
    return df, features


def _experiment_matrix(df: pd.DataFrame, features: List[str]) -> Tuple[np.ndarray, int]:
    """Return array fitur (Close, Return, ...) + indeks kolom Return."""
    fdf = pl.ensure_float2d_clean(df, features)
    arr = fdf.values.astype(float)
    ret_idx = features.index("Return")
    return arr, ret_idx


def run_architecture_experiment(
    data_source_: str,
    symbol_: str,
    look_back: int,
    days_ahead: int,
    n_folds: int = 5,
    max_epochs: int = 10,
    verbose: int = 0,
) -> Dict:
    """Bandingkan LSTM vs GRU vs regresi vs ARIMA vs SARIMA (walk-forward).

    Menghasilkan dict per-model: {folds, summary} metrik (level harga).
    """
    df, features = _prepare_experiment_data(data_source_, symbol_)
    arr, ret_idx = _experiment_matrix(df, features)
    close = df["Close"].astype(float).values

    if not TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow tidak tersedia untuk eksperimen arsitektur.")

    results: Dict[str, Dict] = {}

    # LSTM (walk-forward, expanding)
    try:
        results["LSTM"] = val.walk_forward_validate(
            arr, look_back, days_ahead, ret_idx, n_folds,
            val.make_lstm_model(units1=32, units2=16, dropout=0.2),
            max_epochs=max_epochs, verbose=verbose,
        )
    except Exception as e:
        results["LSTM"] = {"folds": [], "summary": {}, "error": str(e)}

    # GRU (alternatif ringan)
    try:
        results["GRU"] = val.walk_forward_validate(
            arr, look_back, days_ahead, ret_idx, n_folds,
            val.make_gru_model(units1=32, units2=16, dropout=0.2),
            max_epochs=max_epochs, verbose=verbose,
        )
    except Exception as e:
        results["GRU"] = {"folds": [], "summary": {}, "error": str(e)}

    # Regresi teknikal (cepat, tanpa LSTM)
    results["Regresi"] = val.regression_api(close, look_back, days_ahead)

    # ARIMA (baseline statistik klasik)
    results["ARIMA"] = val.arima_api(close, look_back, days_ahead, order=(1, 0, 1))

    # SARIMA (jika musiman)
    results["SARIMA"] = val.sarima_api(
        close, look_back, days_ahead, order=(1, 0, 1), seasonal_order=(0, 0, 0, 0)
    )

    return {
        "results": results,
        "features": features,
        "look_back": look_back,
        "days_ahead": days_ahead,
        "n_folds": n_folds,
    }


def run_hyperparameter_tuning(
    data_source_: str,
    symbol_: str,
    look_back: int,
    days_ahead: int,
    max_trials: int = 8,
) -> Dict:
    """Hyperparameter tuning (KerasTuner) untuk LSTM, dievaluasi walk-forward.

    Menggunakan data train terakhir utk tuning, lalu fold terakhir utk uji.
    """
    df, features = _prepare_experiment_data(data_source_, symbol_)
    arr, ret_idx = _experiment_matrix(df, features)

    if not TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow tidak tersedia untuk tuning.")

    n = len(arr)
    min_train = max(look_back + 5, int(n * 0.3))
    folds = pl.expanding_window_splits(n, 3, min_train, look_back, days_ahead)
    train_start, train_end, _, _ = folds[-1]

    train_rows = arr[train_start:train_end]
    scaler = MinMaxScaler().fit(train_rows)
    train_scaled = scaler.transform(train_rows)
    X_train, y_train = pl.create_multistep_dataset(
        train_scaled, look_back, days_ahead, target_col=ret_idx
    )

    tuner = val.build_tuner(
        X_train, y_train, look_back, days_ahead, arr.shape[1],
        max_trials=max_trials, seed=42,
    )
    hp = val.best_hyperparams(tuner, X_train, y_train, look_back, days_ahead, arr.shape[1])

    # Evaluasi model terbaik pada fold test terakhir via walk-forward
    best_builder = val.make_lstm_model(units1=hp["units1"], units2=hp["units2"], dropout=hp["dropout"], lr=hp["lr"])
    wf = val.walk_forward_validate(
        arr, look_back, days_ahead, ret_idx, n_folds=2,
        build_model=best_builder, max_epochs=10, verbose=0,
    )

    return {"best_hyperparams": hp, "walk_forward": wf}


def cli_walk_forward(
    data_source_: Optional[str] = None,
    symbol_: Optional[str] = None,
    look_back_: Optional[int] = None,
    days_ahead_: Optional[int] = None,
    n_folds: int = 5,
    max_epochs: int = 10,
) -> None:
    """CLI utk menjalankan eksperimen arsitektur & menampilkan perbandingan."""
    src = data_source_ if data_source_ else data_source
    sym = symbol_ if symbol_ else symbol
    lb = look_back_ if look_back_ is not None else look_back
    da = days_ahead_ if days_ahead_ is not None else days_ahead

    print("=== EKSPERIMEN ARSITEKTUR (FASE 2) - WALK-FORWARD ===")
    print(f"Symbol: {sym} | look_back={lb} | days_ahead={da} | folds={n_folds}")

    exp = run_architecture_experiment(src, sym, lb, da, n_folds=n_folds, max_epochs=max_epochs)

    print(f"\n{'Model':<10}{'MAPE%':>10}{'DACC%':>10}{'R2':>10}{'MAE':>10}")
    for model, res in exp["results"].items():
        s = res.get("summary", {})
        mape = s.get("mape", {}).get("mean")
        dacc = s.get("directional_accuracy", {}).get("mean")
        r2 = s.get("r2", {}).get("mean")
        mae = s.get("mae", {}).get("mean")
        fmt = lambda v: f"{'-':>10}" if v is None or not np.isfinite(float(v)) else f"{v:>10.2f}"
        print(f"{model:<10}{fmt(mape)}{fmt(dacc)}{fmt(r2)}{fmt(mae)}")


def _fmt_num(v, digits: int = 2) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    if f != f:  # NaN
        return "-"
    return f"{f:.{digits}f}"


def _ensure_sentiment_data(synth: bool = False) -> str:
    """Pastikan sentiment_scores.db terisi; return status sbg teks."""
    import sentiment as sent

    daily = sent.load_daily_scores()
    if not daily.empty:
        return f"DB sentimen terisi ({len(daily)} baris)."
    if not synth:
        return ("DB sentimen kosong. Jalankan `--fusion --offline` utk data "
                "sintetis, atau `--sentiment` utk data berita asli.")
    res = sent.run_sentiment_pipeline(offline=True, store=True, lag_days=1)
    return f"DB sentimen diisi sintetis ({res['stored']} baris)."


def _print_ab(res: Dict) -> None:
    print(f"\n[TAHAP A - EARLY FUSION]  sinyal: {res['signal']['status']}")
    print(f"{'Metrik':<26}{'Tanpa':>12}{'Dengan':>12}{'Delta':>12}{'Fold membaik':>14}")
    for m, d in res["comparison"].items():
        fld = f"{d['n_fold_better']}/{d['n_fold_total']}"
        print(f"{m:<26}{_fmt_num(d['base']):>12}{_fmt_num(d['fusion']):>12}"
              f"{_fmt_num(d['delta']):>12}{fld:>14}")
    print("Catatan:", res["signal"]["message"])


def _print_late(res: Dict) -> None:
    print(f"\n[TAHAP B - LATE FUSION]  sinyal: {res['verdict']['status']}")
    print(f"Bobot meta-learner (Model A / Model B / intercept) tiap horizon:")
    for w in res["meta_weights"]:
        print(f"  h{w['horizon']}: {w['weight_A']:+.3f} / {w['weight_B']:+.3f} / {w['intercept']:+.4f}")
    print(f"{'Model':<10}{'MAPE%':>10}{'DACC%':>10}{'R2':>10}{'RMSE':>12}{'MAE':>12}")
    for name in ("a", "b", "ensemble"):
        mt = res["metrics"][name]
        print(f"{name:<10}{_fmt_num(mt.get('mape')):>10}"
              f"{_fmt_num(mt.get('directional_accuracy')):>10}"
              f"{_fmt_num(mt.get('r2'), 3):>10}"
              f"{_fmt_num(mt.get('rmse'), 0):>12}"
              f"{_fmt_num(mt.get('mae'), 0):>12}")
    print("Catatan:", res["verdict"]["message"])


def _print_hybrid(res: Dict) -> None:
    print("\n[TAHAP C - HYBRID MULTI-INPUT]")
    s = res["walk_forward"]["summary"]
    print(f"{'Metrik':<26}{'mean':>10}{'std':>10}{'median':>10}")
    for m in ("mape", "directional_accuracy", "r2", "rmse", "mae"):
        if m in s:
            print(f"{m:<26}{_fmt_num(s[m].get('mean')):>10}"
                  f"{_fmt_num(s[m].get('std')):>10}{_fmt_num(s[m].get('median')):>10}")


def cli_fusion(
    data_source_: Optional[str] = None,
    symbol_: Optional[str] = None,
    look_back_: Optional[int] = None,
    days_ahead_: Optional[int] = None,
    stage: str = "ab",
    n_folds: int = 3,
    max_epochs: int = 10,
    force: bool = False,
    synth: bool = False,
    verbose: int = 0,
) -> None:
    """CLI utk Fase 4 - fusion LSTM + sentimen (5.1 / 5.2 / 5.3)."""
    src = data_source_ if data_source_ else data_source
    sym = symbol_ if symbol_ else symbol
    lb = look_back_ if look_back_ is not None else look_back
    da = days_ahead_ if days_ahead_ is not None else days_ahead

    print("=== FUSI LSTM + SENTIMEN (FASE 4) ===")
    print(f"Symbol: {sym} | look_back={lb} | days_ahead={da} | stage={stage}")
    print(_ensure_sentiment_data(synth=synth))

    import fusion as fus

    if stage == "ab":
        res = fus.run_early_fusion_ab(
            src, sym, lb, da, n_folds=n_folds, max_epochs=max_epochs, verbose=verbose
        )
        _print_ab(res)
    elif stage == "late":
        res = fus.run_late_fusion(
            src, sym, lb, da, max_epochs=max_epochs, verbose=verbose
        )
        _print_late(res)
    elif stage == "hybrid":
        res = fus.run_hybrid_walk_forward(
            src, sym, lb, da, n_folds=n_folds, max_epochs=max_epochs, verbose=verbose
        )
        _print_hybrid(res)
    elif stage == "all":
        res = fus.run_fusion_stages(
            src, sym, lb, da, n_folds=n_folds, max_epochs=max_epochs,
            verbose=verbose, force=force,
        )
        _print_ab(res["A"])
        if not res["proceed_to_BC"]:
            print("\nTahap B & C DI-SKIP (sinyal Tahap A belum positif). "
                  "Gunakan `--force` bila tetap ingin memaksakan.")
            return
        _print_late(res["B"])
        _print_hybrid(res["C"])
    else:
        raise ValueError(f"Stage fusion tidak dikenal: {stage} (ab|late|hybrid|all).")


def _load_backtest_price_data(data_source_: str, symbol_: str) -> np.ndarray:
    """Ambil data harga utk backtest (tanpa indikator, murni Close)."""
    df = load_data(data_source_, symbol_)
    df = pl.add_return_column(df, "Close") if "Return" not in df.columns else df
    return df


def cli_backtest(
    data_source_: Optional[str] = None,
    symbol_: Optional[str] = None,
    look_back_: Optional[int] = None,
    days_ahead_: Optional[int] = None,
    verbose: int = 1,
) -> None:
    """6.1 - Backtest realistis: jalankan pipeline, lalu simulasikan strategi.

    Mencakup: strategi, buy-and-hold, biaya transaksi + slippage, dan grid
    sensitivitas threshold/biaya.
    """
    src = data_source_ if data_source_ else data_source
    sym = symbol_ if symbol_ else symbol
    lb = look_back_ if look_back_ is not None else look_back
    da = days_ahead_ if days_ahead_ is not None else days_ahead

    print("=== BACKTEST REALISTIS (FASE 5 - 6.1) ===")
    res = run_pipeline(
        data_source_=src,
        symbol_=sym,
        look_back_=lb,
        days_ahead_=da,
        use_best_model=False,
        retrain_model=False,
        save_model=False,
        verbose=verbose,
    )
    if not res.get("metrics"):
        print("Backtest dibatalkan: pipeline tidak menghasilkan metrik.")
        return

    df = res["df"]
    # prediksi return 1 hari dari harga prediksi H1 (ret = p/prev_close - 1)
    actual = res["actual_prices"][:, 0]
    pred_h1 = res["pred_prices"][:, 0]
    prev_close = df["Close"].astype(float).values[-len(pred_h1):]
    pred_returns_h1 = pred_h1 / prev_close - 1.0

    import evaluation as ev

    # backtest pokok (dgn biaya realistis)
    bt = ev.backtest_vs_buy_and_hold(
        df, pred_returns_h1, fee_rate=0.0015, slippage=0.0005, threshold=0.0
    )
    print("\n-- Backtest (strategi vs buy-and-hold, fee 0.15% + slip 0.05%) --")
    print(f"Total return strategi : {bt.total_return * 100:+.2f}%")
    print(f"Total return buy-hold : {bt.buy_hold_total * 100:+.2f}%")
    print(f"Excess return         : {bt.metrics['excess_return'] * 100:+.2f}%")
    print(f"Sharpe (annualized)   : {bt.metrics['sharpe']:.2f}")
    print(f"Max drawdown          : {bt.metrics['max_drawdown'] * 100:.2f}%")
    print(f"Jumlah transaksi      : {bt.metrics['n_trades']}")
    print(f"Biaya transaksi total : {bt.metrics['fees_paid']:.4f} (basis 1.0)")
    print(f"Directional win rate  : {bt.metrics['win_rate_directional']:.1f}%")

    # grid sensitivitas
    print("\n-- Grid sensitivitas (threshold x fee x slippage) --")
    grid = ev.backtest_grid(df, pred_returns_h1)
    for r in grid:
        print(
            f"  thr={r['threshold']:+.4f} fee={r['fee_rate']:.2%} "
            f"slip={r['slippage']:.2%} -> excess={r['excess_return'] * 100:+.2f}% "
            f"trades={r['n_trades']}"
        )


def cli_monitor(
    data_source_: Optional[str] = None,
    symbol_: Optional[str] = None,
    look_back_: Optional[int] = None,
    days_ahead_: Optional[int] = None,
    verbose: int = 0,
) -> None:
    """6.3 - Monitoring: deteksi drift vs baseline naive + reminder retraining.

    Memakai hasil pipeline utk mendapatkan prediksi & harga aktual test.
    """
    src = data_source_ if data_source_ else data_source
    sym = symbol_ if symbol_ else symbol
    lb = look_back_ if look_back_ is not None else look_back
    da = days_ahead_ if days_ahead_ is not None else days_ahead

    print("=== MONITORING BERKELANJUTAN (FASE 5 - 6.3) ===")
    res = run_pipeline(
        data_source_=src,
        symbol_=sym,
        look_back_=lb,
        days_ahead_=da,
        use_best_model=False,
        retrain_model=False,
        save_model=False,
        verbose=verbose,
    )
    if not res.get("metrics"):
        print("Monitoring dibatalkan: pipeline tidak menghasilkan metrik.")
        return

    actual_h1 = res["actual_prices"][:, 0]
    pred_h1 = res["pred_prices"][:, 0]

    import evaluation as ev

    drift = ev.detect_drift(actual_h1, pred_h1, window=30, threshold_mult=1.5, over=10)
    print(f"\nStatus drift: {drift['status']}")
    print("Detail:", drift["detail"])

    reminder = ev.schedule_retraining_reminder(drift_status=drift["status"])
    print(f"Retraining reminder: due_now={reminder['due_now']} "
          f"({reminder['reason']})")

    print("\n-- Rekomendasi (§6.3) --")
    if drift["status"] == "DRIFT":
        print("  Performa model turun signifikan vs baseline naive. Segera retrain "
              "atau investigasi rezim pasar yang berubah.")
    else:
        print("  Performa masih dalam batas wajar. Pertahankan jadwal retraining "
              "berkala (bulanan).")


def build_cli_report() -> None:
    """6.2 - Laporan akhir: tabel metrik semua fase dari riwayat training.

    Menggabungkan metrik tersimpan di `model_history.db` menjadi laporan
    komparatif antar fase/model.
    """
    import evaluation as ev

    print("=== LAPORAN AKHIR (FASE 5 - 6.2) ===")

    rows = []
    try:
        conn = sqlite3.connect("model_history.db")
        df = pd.read_sql_query(
            "SELECT model_name, symbol, train_date, mape, r2, "
            "directional_accuracy, rmse, mae, epochs_trained "
            "FROM training_history ORDER BY train_date",
            conn,
        )
        conn.close()
    except Exception as e:
        print(f"Gagal membaca riwayat training: {e}")
        df = pd.DataFrame()

    if df.empty:
        print("Riwayat training kosong; laporan tidak bisa dibangun.")
        return

    for _, r in df.iterrows():
        rows.append(
            {
                "Model": r["model_name"],
                "Symbol": r["symbol"],
                "Train Date": str(r["train_date"])[:10],
                "MAPE (%)": _fmt_num(r["mape"]),
                "DACC (%)": _fmt_num(r["directional_accuracy"]),
                "R²": _fmt_num(r["r2"], 3),
                "RMSE": _fmt_num(r["rmse"], 0),
                "MAE": _fmt_num(r["mae"], 0),
                "Epochs": r["epochs_trained"],
            }
        )

    report = ev.build_final_report(
        sections={
            "Fase 1 - Pipeline dasar": {"status": "selesai"},
            "Fase 2 - Walk-forward & arsitektur": {"status": "selesai"},
            "Fase 3 - Sentimen LLM": {"status": "selesai"},
            "Fase 4 - Fusion LSTM + LLM": {"status": "selesai"},
            "Fase 5 - Evaluasi end-to-end": {"status": "selesai"},
        },
        rows=rows,
    )
    print(report["summary_text"])
    print("\n-- Riwayat detail --")
    print(report["table"].to_string(index=False))


# ---------------------------------------------------------------------------
# CLI main
# ---------------------------------------------------------------------------
def main(
    use_existing_model: bool = False,
    retrain_model: bool = False,
    save_model: bool = True,
    data_source_: Optional[str] = None,
    symbol_: Optional[str] = None,
    look_back_: Optional[int] = None,
    days_ahead_: Optional[int] = None,
    verbose: int = 1,
) -> None:
    src = data_source_ if data_source_ else data_source
    sym = symbol_ if symbol_ else symbol
    lb = look_back_ if look_back_ is not None else look_back
    da = days_ahead_ if days_ahead_ is not None else days_ahead

    print("=== SISTEM PREDIKSI HARGA CRYPTO/SAHAM ===")
    print(f"Sumber data: {src}")
    print(f"Symbol: {sym}")
    print(f"Look back: {lb} hari")
    print(f"Prediksi: {da} hari ke depan")
    print("-" * 50)

    res = run_pipeline(
        data_source_=src,
        symbol_=sym,
        look_back_=lb,
        days_ahead_=da,
        use_best_model=use_existing_model,
        retrain_model=retrain_model,
        save_model=save_model,
        verbose=verbose,
    )

    if not res.get("metrics"):
        print("Pipeline tidak menghasilkan metrik (kemungkinan TensorFlow tidak tersedia).")
        return

    metrics = res["metrics"]
    print("\n=== HASIL EVALUASI (LEVEL HARGA) ===")
    print(f"RMSE: {metrics.get('rmse', float('nan')):.2f}")
    print(f"MAE: {metrics.get('mae', float('nan')):.2f}")
    print(f"MAPE: {metrics.get('mape', float('nan')):.2f}%")
    print(f"R2: {metrics.get('r2', float('nan')):.2f}")
    print(f"Directional Accuracy (rata-rata step): {metrics.get('directional_accuracy', float('nan')):.1f}%")

    if res.get("future_prices"):
        print("\nPREDIKSI HARGA 5 HARI KE DEPAN:")
        for i, price in enumerate(res["future_prices"], 1):
            d = res["future_dates"][i - 1].strftime("%Y-%m-%d")
            print(f"Hari {i} ({d}): {price:.2f}")


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    if "--experiment" in args:
        try:
            cli_walk_forward(n_folds=5, max_epochs=10)
        except Exception as e:
            print(f"\nError eksperimen: {e}")
    elif "--tune" in args:
        try:
            print("=== HYPERPARAMETER TUNING (FASE 2) ===")
            res = run_hyperparameter_tuning(
                data_source,
                symbol,
                look_back,
                days_ahead,
                max_trials=8,
            )
            print("Best hyperparameters:", res["best_hyperparams"])
            print("Walk-forward summary:", res["walk_forward"]["summary"])
        except Exception as e:
            print(f"\nError tuning: {e}")
    elif "--sentiment" in args:
        # Fase 3 (4.5) - batch job analisa sentimen pasar terpisah dari training.
        try:
            import sentiment as sent
            from sentiment import make_provider

            offline = "--offline" in args
            provider = make_provider(prefer_llm="--no-llm" not in args)
            res = sent.run_sentiment_pipeline(
                offline=offline, provider=provider, store=True, lag_days=1
            )
            daily = res["daily"]
            print("=== SENTIMEN PASAR (FASE 3) ===")
            print(f"Artikel diproses : {res['n_articles']}")
            print(f"Provider        : {res['provider']}")
            print(f"Baris harian    : {len(daily)}")
            print(f"Baris tersimpan : {res['stored']}")
            if not daily.empty:
                print("\n=== SENTIMENT HARIAN (sudah di-lag 1 hari utk anti look-ahead) ===")
                print(daily.round(3).to_string())
        except Exception as e:
            print(f"\nError sentiment: {e}")
    elif "--fusion" in args:
        # Fase 4 (5.1-5.3) - penggabungan LSTM teknikal + sentimen LLM.
        try:
            token = [a for a in args if a in ("ab", "late", "hybrid", "all")]
            stage = token[0] if token else "ab"
            cli_fusion(stage=stage, n_folds=3, max_epochs=10,
                       force="--force" in args, synth="--offline" in args)
        except Exception as e:
            print(f"\nError fusion: {e}")
    elif "--backtest" in args:
        # Fase 5 (6.1) - backtesting realistis vs buy-and-hold + biaya transaksi.
        try:
            cli_backtest(verbose=0)
        except Exception as e:
            print(f"\nError backtest: {e}")
    elif "--monitor" in args:
        # Fase 5 (6.3) - monitoring berkelanjutan & deteksi drift.
        try:
            cli_monitor(verbose=0)
        except Exception as e:
            print(f"\nError monitor: {e}")
    elif "--report" in args:
        # Fase 5 (6.2) - laporan akhir & dokumentasi.
        try:
            build_cli_report()
        except Exception as e:
            print(f"\nError report: {e}")
    else:
        try:
            main()
        except Exception as e:
            print(f"\nError dalam eksekusi program: {e}")
