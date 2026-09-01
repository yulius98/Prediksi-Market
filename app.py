import datetime as dt
from dataclasses import dataclass
from typing import Any, Dict, List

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
    test_index: pd.DatetimeIndex
    actual_h1: np.ndarray
    pred_h1: np.ndarray
    actual_prices: np.ndarray
    pred_prices: np.ndarray
    future_dates: List[dt.datetime]
    future_prices: List[float]
    metrics: Dict[str, Any]
    baseline: Dict[str, Any]
    fair_values: Dict[str, float]
    used_model: str


def _fill_from_dict(res: Dict) -> "PredictionResult":
    return PredictionResult(
        symbol=res.get("symbol", core.symbol),
        data_source=res.get("data_source", core.data_source),
        look_back=res.get("look_back", core.look_back),
        days_ahead=res.get("days_ahead", core.days_ahead),
        features=res.get("features", []),
        df=res.get("df", pd.DataFrame()),
        test_index=res.get("test_index", pd.DatetimeIndex([])),
        actual_h1=np.asarray(res.get("actual_h1", [])),
        pred_h1=np.asarray(res.get("pred_h1", [])),
        actual_prices=np.asarray(res.get("actual_prices", [])),
        pred_prices=np.asarray(res.get("pred_prices", [])),
        future_dates=res.get("future_dates", []),
        future_prices=res.get("future_prices", []),
        metrics=res.get("metrics", {}),
        baseline=res.get("metrics", {}).get("baseline", {}),
        fair_values=res.get("fair_values", {}),
        used_model=res.get("used_model", "model_baru"),
    )


def _make_timeseries_fig(
    symbol: str,
    test_index: pd.DatetimeIndex,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=test_index, y=actual, mode="lines", name="Actual",
                   line=dict(width=2, color="#2563eb"))
    )
    fig.add_trace(
        go.Scatter(x=test_index, y=predicted, mode="lines", name="Predicted",
                   line=dict(width=2, color="#ef4444"))
    )
    fig.update_layout(
        title=f"Prediksi vs Actual — Horizon 1 ({symbol.upper()})",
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
        go.Scatter(x=hist_dates, y=hist_prices, mode="lines", name="Historical (10 hari)",
                   line=dict(width=2, color="#2563eb"))
    )
    fig.add_trace(
        go.Scatter(x=future_dates, y=future_prices, mode="lines+markers",
                   name="Prediksi (5 hari)", line=dict(width=2, color="#22c55e"))
    )
    if len(hist_dates) > 0 and len(future_dates) > 0:
        fig.add_trace(
            go.Scatter(x=[hist_dates[-1], future_dates[0]],
                       y=[float(hist_prices[-1]), float(future_prices[0])],
                       mode="lines", showlegend=False,
                       line=dict(width=2, dash="dash", color="#22c55e"))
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


def _fmt_num(v, digits: int = 1) -> str:
    try:
        f = float(v)
        if f != f:  # NaN
            return "-"
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return "-"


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
st.caption(
    "Fase 1: pipeline jujur (split time-based sebelum scaling, target return, "
    "metrik standar + baseline). Fase 2: walk-forward validation, eksperimen "
    "arsitektur pembanding (LSTM/GRU/regresi/ARIMA/SARIMA)."
)

if not core.TENSORFLOW_AVAILABLE:
    st.warning(
        "TensorFlow tidak terdeteksi di environment ini. "
        "Aplikasi hanya akan berjalan pada mode baseline / hasil tidak penuh. "
        "Gunakan Python 3.10–3.12 lalu install TensorFlow untuk mode LSTM penuh."
    )

with st.sidebar:
    st.subheader("Pengaturan")
    data_source = st.selectbox("Sumber data", ["yfinance", "binance", "coingecko"], index=0)
    symbol = st.text_input("Symbol", value="BBRI.JK" if data_source == "yfinance" else "BTCUSDT")

    col_a, col_b = st.columns(2)
    with col_a:
        look_back = st.slider("Look-back", min_value=20, max_value=200, value=60, step=5)
    with col_b:
        days_ahead = st.slider("Days ahead", min_value=1, max_value=10, value=3, step=1)

    st.divider()
    use_best_model = st.checkbox("Gunakan model terbaik dari database (jika ada)", value=False)
    retrain_model = st.checkbox("Fine-tune model", value=False, disabled=not use_best_model)
    save_model = st.checkbox("Simpan model (jika training/fine-tune)", value=False)
    run_btn = st.button("Jalankan Prediksi", type="primary", width="stretch")

    st.divider()
    st.subheader("Eksperimen (Fase 2)")
    run_experiment = st.checkbox("Jalankan eksperimen arsitektur (walk-forward)", value=False)

if not run_btn:
    st.info("Atur parameter di sidebar, lalu klik **Jalankan Prediksi**.")
    st.stop()

with st.spinner("Menjalankan pipeline... (training bisa cukup lama)"):
    raw = core.run_pipeline(
        data_source_=data_source,
        symbol_=symbol.strip(),
        look_back_=look_back,
        days_ahead_=days_ahead,
        use_best_model=use_best_model,
        retrain_model=retrain_model,
        save_model=save_model,
        verbose=0,
    )
    result = _fill_from_dict(raw)

m = result.metrics
base = result.baseline

c1, c2, c3, c4 = st.columns(4)
c1.metric("Directional Accuracy", f"{_fmt_num(m.get('directional_accuracy'))}%")
c2.metric("MAPE", f"{_fmt_num(m.get('mape'))}%")
c3.metric("R²", _fmt_num(m.get("r2"), 3))
c4.metric("RMSE", f"Rp{_fmt_num(m.get('rmse'), 0)}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("MAE", f"Rp{_fmt_num(m.get('mae'), 0)}")
c6.metric("Model", result.used_model)
c7.metric("Baseline Naive MAPE", f"{_fmt_num(base.get('naive', {}).get('mape'))}%")
c8.metric("Baseline Naive DACC", f"{_fmt_num(base.get('naive', {}).get('directional_accuracy'))}%")

if base:
    with st.expander("Perbandingan vs Baseline (Fase 1 — 2.3)"):
        rows = []
        casing = {"naive": "Naive Persistence", "sma": "SMA-20"}
        for key in ("naive", "sma"):
            b = base.get(key, {})
            if not b:
                continue
            rows.append({
                "Baseline": casing[key],
                "MAPE (%)": _fmt_num(b.get("mape")),
                "R²": _fmt_num(b.get("r2"), 3),
                "Directional Acc (%)": _fmt_num(b.get("directional_accuracy")),
                "MAE": f"Rp{_fmt_num(b.get('mae'), 0)}",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption(
            "Catatan: model diukur pada harga kumulatif multi-step (rata-rata seluruh horizon), "
            "sedangkan baseline diukur pada deret harga test penuh. Arah keputusan utama: "
            "apakah model mengalahkan naive persistence secara konsisten."
        )

if run_experiment:
    st.markdown("---")
    with st.spinner("Menjalankan eksperimen arsitektur (walk-forward, expanding window)... bisa lama"):
        try:
            exp = core.run_architecture_experiment(
                data_source_=data_source,
                symbol_=symbol.strip(),
                look_back=look_back,
                days_ahead=days_ahead,
                n_folds=5,
                max_epochs=10,
                verbose=0,
            )
        except Exception as e:
            st.error(f"Gagal menjalankan eksperimen: {e}")
            exp = None

    if exp:
        st.subheader("Eksperimen Arsitektur — Walk-Forward (Fase 2)")
        st.caption(
            "Expanding window: train membesar tiap fold, test berukuran tetap. "
            "Setiap fold: scaler di-fit hanya di train (bebas leakage). Nilai = rata-rata antar fold."
        )
        rows = []
        casing_map = {"LSTM": "LSTM", "GRU": "GRU", "Regresi": "Regresi teknikal",
                      "ARIMA": "ARIMA", "SARIMA": "SARIMA"}
        for model, res in exp["results"].items():
            s = res.get("summary", {})
            rows.append({
                "Model": casing_map.get(model, model),
                "MAPE (%)": _fmt_num(s.get("mape", {}).get("mean")),
                "DACC (%)": _fmt_num(s.get("directional_accuracy", {}).get("mean")),
                "R²": _fmt_num(s.get("r2", {}).get("mean"), 3),
                "MAE": f"Rp{_fmt_num(s.get('mae', {}).get('mean'), 0)}",
                "RMSE": f"Rp{_fmt_num(s.get('rmse', {}).get('mean'), 0)}",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        with st.expander("Distribusi metrik antar fold (LSTM, GRU)"):
            for model in ("LSTM", "GRU"):
                s = exp["results"].get(model, {}).get("summary", {})
                if not s:
                    st.write(f"**{model}**: tidak ada fold.")
                    continue
                dist = pd.DataFrame(
                    [
                        {"Metric": k, **{kk: vv for kk, vv in v.items()}}
                        for k, v in s.items()
                    ]
                )
                st.markdown(f"**{model}**")
                st.dataframe(dist, width="stretch", hide_index=True)

tabs = st.tabs(["Grafik", "Prediksi 5 Hari", "Fair Value", "Data & Fitur"])

with tabs[0]:
    if result.test_index.size and result.actual_h1.size:
        fig1 = _make_timeseries_fig(result.symbol, result.test_index, result.actual_h1, result.pred_h1)
        st.plotly_chart(fig1, width="stretch")
    else:
        st.warning("Tidak ada data test untuk digambar.")

    if result.future_prices:
        last_dates = result.df.index[-10:]
        last_prices = result.df["Close"].tail(10).values
        fig2 = _make_future_fig(result.symbol, last_dates, last_prices, result.future_dates, result.future_prices)
        st.plotly_chart(fig2, width="stretch")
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
        st.dataframe(pred_tbl, width="stretch", hide_index=True)
    else:
        st.info("Belum ada prediksi masa depan.")

with tabs[2]:
    if result.fair_values:
        fv = pd.DataFrame(
            [{"Metode": k, "Nilai (Rp)": v} for k, v in result.fair_values.items()]
        ).sort_values("Metode")
        st.dataframe(fv, width="stretch", hide_index=True)
    else:
        st.info("Fair value hanya dihitung untuk `yfinance` dan jika data fundamental tersedia (2.6).")

with tabs[3]:
    st.write("Fitur yang dipakai (EPS/P/E **tidak** lagi jadi fitur harian — §2.6):")
    st.code(", ".join(result.features))
    st.write("Cuplikan data terbaru:")
    if not result.df.empty:
        st.dataframe(result.df.tail(20), width="stretch")
