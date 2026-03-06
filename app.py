import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import main as core


@dataclass
class PredictionResult:
    symbol: str
    data_source: str
    look_back: int
    days_ahead: int
    features: List[str]
    df: pd.DataFrame
    test_dates: pd.DatetimeIndex
    actual_rescaled: np.ndarray
    predicted_rescaled: np.ndarray
    future_dates: List[dt.datetime]
    future_prices: List[float]
    metrics: Dict[str, float]
    fair_values: Dict[str, float]
    used_model: str


def _ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    return df


def _baseline_predictions(df: pd.DataFrame) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """
    Fallback tanpa TensorFlow:
    - Prediksi untuk test set = harga kemarin (naive lag-1).
    """
    close = df["Close"].astype(float)
    if len(close) < 30:
        raise ValueError("Data terlalu sedikit untuk baseline (minimal 30 baris).")

    actual = close.iloc[1:].to_numpy()
    predicted = close.shift(1).iloc[1:].to_numpy()
    dates = close.index[1:]
    return dates, actual, predicted


def _baseline_future_prices(df: pd.DataFrame, days: int = 5) -> List[float]:
    """
    Fallback tanpa TensorFlow:
    - Prediksi 5 hari = SMA_10 terakhir (jika ada), jika tidak pakai Close terakhir.
    """
    if "SMA_10" in df.columns and not df["SMA_10"].isna().all():
        base = float(df["SMA_10"].iloc[-1])
    else:
        base = float(df["Close"].iloc[-1])
    return [base for _ in range(days)]


def _build_features(data_source: str, df: pd.DataFrame) -> List[str]:
    if data_source == "yfinance":
        preferred = [
            "Close",
            "RSI",
            "MACD",
            "BB_Upper",
            "BB_Lower",
            "BB_Middle",
            "SMA_10",
            "SMA_50",
            "Price_Change",
            "Volume_MA",
            "EPS",
            "PE_Ratio",
        ]
    else:
        preferred = [
            "Close",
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

    available = [c for c in preferred if c in df.columns]
    if "Close" not in available:
        raise ValueError("Kolom 'Close' tidak ditemukan pada data.")
    return available


def _make_timeseries_fig(
    symbol: str,
    test_dates: pd.DatetimeIndex,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_dates,
            y=actual,
            mode="lines",
            name="Actual",
            line=dict(width=2, color="#2563eb"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_dates,
            y=predicted,
            mode="lines",
            name="Predicted",
            line=dict(width=2, color="#ef4444"),
        )
    )
    fig.update_layout(
        title=f"Prediksi vs Actual ({symbol.upper()})",
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(tickprefix="Rp", separatethousands=True)
    fig.update_xaxes(title_text="Tanggal")
    return fig


def _make_future_fig(
    symbol: str,
    hist_dates: pd.DatetimeIndex,
    hist_prices: np.ndarray,
    future_dates: List[dt.datetime],
    future_prices: List[float],
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_dates,
            y=hist_prices,
            mode="lines",
            name="Historical (10 hari)",
            line=dict(width=2, color="#2563eb"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_prices,
            mode="lines+markers",
            name="Prediksi (5 hari)",
            line=dict(width=2, color="#22c55e"),
        )
    )
    if len(hist_dates) > 0 and len(future_dates) > 0:
        fig.add_trace(
            go.Scatter(
                x=[hist_dates[-1], future_dates[0]],
                y=[float(hist_prices[-1]), float(future_prices[0])],
                mode="lines",
                showlegend=False,
                line=dict(width=2, dash="dash", color="#22c55e"),
            )
        )
    fig.update_layout(
        title=f"Prediksi 5 Hari ke Depan ({symbol.upper()})",
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(tickprefix="Rp", separatethousands=True)
    fig.update_xaxes(title_text="Tanggal")
    return fig


def run_pipeline(
    *,
    data_source: str,
    symbol: str,
    look_back: int,
    days_ahead: int,
    use_best_model: bool,
    retrain_model: bool,
    save_model: bool,
) -> PredictionResult:
    core.data_source = data_source
    core.symbol = symbol
    core.look_back = int(look_back)
    core.days_ahead = int(days_ahead)

    core.init_database()

    pretrained_model = None
    pretrained_scaler = None
    pretrained_features = None
    used_model = "model_baru"

    if use_best_model:
        (
            pretrained_model,
            pretrained_scaler,
            pretrained_features,
            look_back_db,
            days_ahead_db,
        ) = core.load_model_from_db(symbol=symbol, get_best=True)
        if pretrained_model is not None:
            core.look_back = int(look_back_db)
            core.days_ahead = int(days_ahead_db)
            used_model = "model_terbaik_db"

    df = core.load_data(data_source, symbol)
    df = _ensure_datetime_index(df)

    if data_source == "yfinance":
        df_f = core.get_fundamental_data_yfinance(symbol)
        df_f = _ensure_datetime_index(df_f)
        df = df.join(df_f, how="left")
        df["EPS"] = df["EPS"].fillna(method="ffill").fillna(df["EPS"].mean())
        df["PE_Ratio"] = df["PE_Ratio"].fillna(method="ffill").fillna(df["PE_Ratio"].mean())

    df = core.add_indicators(df)

    # Jika TensorFlow tidak tersedia, tetap jalankan UI dengan baseline (tanpa LSTM).
    if not core.TENSORFLOW_AVAILABLE:
        test_dates, actual_rescaled, predicted_rescaled = _baseline_predictions(df)
        mse = float(np.mean((predicted_rescaled - actual_rescaled) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(predicted_rescaled - actual_rescaled)))
        avg_price = float(np.mean(actual_rescaled)) if len(actual_rescaled) else 0.0
        accuracy = float(max(0.0, (1 - (mae / avg_price)) * 100)) if avg_price else 0.0
        metrics = {"mse": mse, "rmse": rmse, "mae": mae, "accuracy": accuracy}

        future_prices = _baseline_future_prices(df, days=5)
        future_dates = [dt.datetime.now() + dt.timedelta(days=i) for i in range(1, len(future_prices) + 1)]

        fair_values: Dict[str, float] = {}
        if data_source == "yfinance":
            extended = core.get_extended_fundamental_data(symbol)
            current_price = float(df["Close"].iloc[-1])
            eps = float(df["EPS"].iloc[-1]) if "EPS" in df.columns else None
            pe = float(df["PE_Ratio"].iloc[-1]) if "PE_Ratio" in df.columns else None
            fair_values = core.calculate_fair_value(symbol, current_price, eps, pe, extended) or {}

        return PredictionResult(
            symbol=symbol,
            data_source=data_source,
            look_back=int(core.look_back),
            days_ahead=int(core.days_ahead),
            features=_build_features(data_source, df),
            df=df,
            test_dates=test_dates,
            actual_rescaled=actual_rescaled,
            predicted_rescaled=predicted_rescaled,
            future_dates=future_dates,
            future_prices=future_prices,
            metrics=metrics,
            fair_values={k: float(v) for k, v in fair_values.items() if isinstance(v, (int, float))},
            used_model="baseline_no_tensorflow",
        )

    features = pretrained_features if pretrained_features else _build_features(data_source, df)
    features = [f for f in features if f in df.columns]
    df[features] = df[features].fillna(method="ffill").fillna(method="bfill").fillna(0)

    if len(df) < core.look_back + core.days_ahead:
        raise ValueError(
            f"Data tidak cukup. Butuh minimal {core.look_back + core.days_ahead} baris, tersedia {len(df)}."
        )

    if pretrained_scaler is not None:
        scaler = pretrained_scaler
        scaled = scaler.transform(df[features])
    else:
        scaler = core.MinMaxScaler()
        scaled = scaler.fit_transform(df[features])

    X_data, y_data = core.create_multistep_dataset(scaled, core.look_back, core.days_ahead)
    train_size = int(len(X_data) * 0.8)
    X_train, y_train = X_data[:train_size], y_data[:train_size]
    X_test, y_test = X_data[train_size:], y_data[train_size:]

    if pretrained_model is not None:
        model = pretrained_model
        if retrain_model:
            model.fit(
                X_train,
                y_train,
                epochs=10,
                batch_size=16,
                validation_split=0.2,
                verbose=0,
            )
            used_model = "fine_tuned"
    else:
        if not core.TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow tidak tersedia. Install dengan `pip install tensorflow`.")

        model = core.Sequential()
        model.add(core.LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])))
        model.add(core.Dropout(0.3))
        model.add(core.LSTM(64, return_sequences=True))
        model.add(core.Dropout(0.3))
        model.add(core.LSTM(32))
        model.add(core.Dropout(0.2))
        model.add(core.Dense(16, activation="relu"))
        model.add(core.Dense(core.days_ahead))

        optimizer = core.Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss="mse", metrics=["mae"])

        early_stopping = core.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=0)
        reduce_lr = core.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=0.0001, verbose=0)

        model.fit(
            X_train,
            y_train,
            epochs=50,
            batch_size=16,
            validation_split=0.2,
            callbacks=[early_stopping, reduce_lr],
            verbose=0,
        )

    predicted = model.predict(X_test, verbose=0)

    predicted_reshaped = np.zeros((predicted.shape[0], len(features)))
    predicted_reshaped[:, 0] = predicted[:, 0]
    predicted_rescaled = scaler.inverse_transform(predicted_reshaped)[:, 0]

    actual_reshaped = np.zeros((y_test.shape[0], len(features)))
    actual_reshaped[:, 0] = y_test[:, 0]
    actual_rescaled = scaler.inverse_transform(actual_reshaped)[:, 0]

    mse = float(np.mean((predicted_rescaled - actual_rescaled) ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(predicted_rescaled - actual_rescaled)))
    avg_price = float(np.mean(actual_rescaled)) if len(actual_rescaled) else 0.0
    accuracy = float(max(0.0, (1 - (mae / avg_price)) * 100)) if avg_price else 0.0

    metrics = {"mse": mse, "rmse": rmse, "mae": mae, "accuracy": accuracy}

    if save_model:
        try:
            core.save_model_to_db(
                symbol=symbol,
                model=model,
                scaler=scaler,
                accuracy=accuracy,
                mse=mse,
                rmse=rmse,
                mae=mae,
                epochs_trained=0,
                features=features,
            )
        except Exception:
            pass

    future_prices = core.predict_future_prices(
        model,
        scaler,
        df,
        features,
        core.days_ahead,
        actual_days=5,
    )
    future_dates = [dt.datetime.now() + dt.timedelta(days=i) for i in range(1, len(future_prices) + 1)]

    fair_values: Dict[str, float] = {}
    if data_source == "yfinance":
        extended = core.get_extended_fundamental_data(symbol)
        current_price = float(df["Close"].iloc[-1])
        eps = float(df["EPS"].iloc[-1]) if "EPS" in df.columns else None
        pe = float(df["PE_Ratio"].iloc[-1]) if "PE_Ratio" in df.columns else None
        fair_values = core.calculate_fair_value(symbol, current_price, eps, pe, extended) or {}

    test_dates = df.index[-len(actual_rescaled) :] if len(actual_rescaled) else df.index[:0]

    return PredictionResult(
        symbol=symbol,
        data_source=data_source,
        look_back=int(core.look_back),
        days_ahead=int(core.days_ahead),
        features=features,
        df=df,
        test_dates=test_dates,
        actual_rescaled=actual_rescaled,
        predicted_rescaled=predicted_rescaled,
        future_dates=future_dates,
        future_prices=future_prices,
        metrics=metrics,
        fair_values={k: float(v) for k, v in fair_values.items() if isinstance(v, (int, float))},
        used_model=used_model,
    )


st.set_page_config(page_title="Prediksi Saham AI", page_icon="📈", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
      [data-testid="stMetricValue"] { font-size: 1.3rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Prediksi Saham/Crypto berbasis LSTM")
st.caption("UI responsif untuk menjalankan pipeline prediksi di browser.")

if not core.TENSORFLOW_AVAILABLE:
    st.warning(
        "TensorFlow tidak terdeteksi di environment ini (umumnya karena versi Python terlalu baru). "
        "Aplikasi tetap bisa jalan dengan **mode baseline**. "
        "Jika ingin mode LSTM, gunakan Python 3.10–3.12 lalu install TensorFlow."
    )

with st.sidebar:
    st.subheader("Pengaturan")
    data_source = st.selectbox("Sumber data", ["yfinance", "binance", "coingecko"], index=0)
    symbol = st.text_input("Symbol", value="BBRI.JK" if data_source == "yfinance" else "BTCUSDT")

    col_a, col_b = st.columns(2)
    with col_a:
        look_back = st.slider("Look-back", min_value=20, max_value=200, value=60, step=5)
    with col_b:
        days_ahead = st.slider("Days ahead (multi-step)", min_value=1, max_value=10, value=3, step=1)

    st.divider()
    use_best_model = st.checkbox("Gunakan model terbaik dari database (jika ada)", value=True)
    retrain_model = st.checkbox("Fine-tune model (10 epoch)", value=False, disabled=not use_best_model)
    save_model = st.checkbox("Simpan model (jika training/fine-tune)", value=False)
    run_btn = st.button("Jalankan Prediksi", type="primary", use_container_width=True)

if not run_btn:
    st.info("Atur parameter di sidebar, lalu klik **Jalankan Prediksi**.")
    st.stop()

with st.spinner("Menjalankan pipeline... (training bisa cukup lama)"):
    result = run_pipeline(
        data_source=data_source,
        symbol=symbol.strip(),
        look_back=look_back,
        days_ahead=days_ahead,
        use_best_model=use_best_model,
        retrain_model=retrain_model,
        save_model=save_model,
    )

top = st.container()
with top:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi relatif", f"{result.metrics['accuracy']:.1f}%")
    c2.metric("MAE", f"Rp{result.metrics['mae']:,.2f}")
    c3.metric("RMSE", f"Rp{result.metrics['rmse']:,.2f}")
    c4.metric("Model", result.used_model)

tabs = st.tabs(["Grafik", "Prediksi 5 Hari", "Fair Value", "Data & Fitur"])

with tabs[0]:
    fig1 = _make_timeseries_fig(result.symbol, result.test_dates, result.actual_rescaled, result.predicted_rescaled)
    st.plotly_chart(fig1, use_container_width=True)

    if result.future_prices:
        last_dates = result.df.index[-10:]
        last_prices = result.df["Close"].tail(10).values
        fig2 = _make_future_fig(result.symbol, last_dates, last_prices, result.future_dates, result.future_prices)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.warning("Prediksi masa depan tidak tersedia (cek error pipeline / model).")

with tabs[1]:
    if result.future_prices:
        pred_tbl = pd.DataFrame(
            {
                "Tanggal": [d.strftime("%Y-%m-%d") for d in result.future_dates],
                "Prediksi (Rp)": result.future_prices,
            }
        )
        st.dataframe(pred_tbl, use_container_width=True, hide_index=True)
    else:
        st.info("Belum ada prediksi masa depan.")

with tabs[2]:
    if result.fair_values:
        fv = pd.DataFrame(
            [{"Metode": k, "Nilai (Rp)": v} for k, v in result.fair_values.items()]
        ).sort_values("Metode")
        st.dataframe(fv, use_container_width=True, hide_index=True)
    else:
        st.info("Fair value hanya dihitung untuk `yfinance` dan jika data fundamental tersedia.")

with tabs[3]:
    st.write("Fitur yang dipakai:")
    st.code(", ".join(result.features))
    st.write("Cuplikan data terbaru:")
    st.dataframe(result.df.tail(20), use_container_width=True)

