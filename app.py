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
    "arsitektur pembanding (LSTM/GRU/regresi/ARIMA/SARIMA). "
    "Fase 4: fusion LSTM (teknikal) + sentimen LLM (early/late/hybrid). "
    "Fase 5: backtesting realistis, monitoring drift, laporan akhir."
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
    use_sentiment = st.checkbox("Gabung fitur sentimen (Early Fusion, Fase 4)", value=False)
    sentiment_synth = st.checkbox("Isi DB sentimen sintetis jika kosong", value=False)
    run_btn = st.button("Jalankan Prediksi", type="primary", width="stretch")

    st.divider()
    st.subheader("Eksperimen (Fase 2)")
    run_experiment = st.checkbox("Jalankan eksperimen arsitektur (walk-forward)", value=False)

    st.divider()
    st.subheader("Fusion LSTM + Sentimen (Fase 4)")
    run_fusion = st.checkbox("Jalankan uji fusion", value=False)
    fusion_stage = st.selectbox(
        "Tahap", ["ab", "late", "hybrid", "all"],
        index=0,
        help="ab=Early (A/B) | late=Late (ensemble) | hybrid=Multi-input | all=bertahap",
    )
    fusion_offline = st.checkbox("Gunakan sentimen sintetis offline (bukan berita)", value=False)
    fusion_force = st.checkbox("Paksa Tahap B/C walau sinyal A negatif", value=False)

    st.divider()
    st.subheader("Evaluasi End-to-End (Fase 5)")
    run_backtest = st.checkbox("Jalankan backtesting realistis (6.1)", value=False)
    run_monitor = st.checkbox("Jalankan monitoring drift (6.3)", value=False)

if not run_btn:
    st.info("Atur parameter di sidebar, lalu klik **Jalankan Prediksi**.")
    st.stop()

if use_sentiment:
    import sentiment as sent

    if sent.load_daily_scores().empty:
        if sentiment_synth:
            with st.spinner("DB sentimen kosong — mengisi data sintetis offline..."):
                sent.run_sentiment_pipeline(offline=True, store=True, lag_days=1)
        else:
            st.warning(
                "DB sentimen kosong. Fitur sentimen akan di-skip. "
                "Centang 'Isi DB sentimen sintetis jika kosong' atau "
                "jalankan `python main.py --sentiment` untuk data berita asli."
            )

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
        use_sentiment=use_sentiment,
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

if run_fusion:
    import fusion as fus

    st.markdown("---")
    st.subheader("Fusion LSTM + Sentimen (Fase 4)")

    if fusion_offline:
        with st.spinner("Menyiapkan data sentimen sintetis..."):
            import sentiment as sent
            sent.run_sentiment_pipeline(offline=True, store=True, lag_days=1)

    n_fold = 3 if fusion_stage in ("ab", "hybrid", "all") else 1
    with st.spinner(
        "Menjalankan uji fusion... (training berulang per fold, bisa lama)"
    ):
        try:
            if fusion_stage == "ab":
                fres = fus.run_early_fusion_ab(
                    data_source, symbol.strip(), look_back, days_ahead,
                    n_folds=n_fold, max_epochs=10, verbose=0,
                )
            elif fusion_stage == "late":
                fpres = fus.run_late_fusion(
                    data_source, symbol.strip(), look_back, days_ahead,
                    max_epochs=10, verbose=0,
                )
            elif fusion_stage == "hybrid":
                fpres = fus.run_hybrid_walk_forward(
                    data_source, symbol.strip(), look_back, days_ahead,
                    n_folds=n_fold, max_epochs=10, verbose=0,
                )
            else:  # all
                fpres = fus.run_fusion_stages(
                    data_source, symbol.strip(), look_back, days_ahead,
                    n_folds=n_fold, max_epochs=10, verbose=0, force=fusion_force,
                )
        except Exception as e:
            fpres = None
            st.error(f"Gagal menjalankan fusion: {e}")

    if not fpres:
        st.warning(
            "Tidak ada hasil fusion. Pastikan DB sentimen terisi (default "
            "semua tahap butuh sentimen) — gunakan 'offline' untuk data sintetis."
        )

    st.caption(
        "Prinsip Fase 4: tiap tahap wajib menunjukkan bukti kuantitatif bahwa "
        "penggabungan menambah value, bukan sekadar menambah kompleksitas (§5)."
    )
    for stage_key in ("A", "B", "C"):
        d = (fpres or {}).get(stage_key)
        if not d:
            continue
        if stage_key == "A":
            cmp = d["comparison"]
            sig = d["signal"]
            rows = [
                {
                    "Metrik": m,
                    "Tanpa sentimen": _fmt_num(v["base"]),
                    "Dengan sentimen": _fmt_num(v["fusion"]),
                    "Delta": f"{_fmt_num(v['delta'])}%",
                    "Fold membaik": f"{v['n_fold_better']}/{v['n_fold_total']}",
                }
                for m, v in cmp.items()
            ]
            st.markdown(f"**Tahap A — Early Fusion: {sig['status']}**")
            st.info(sig["message"])
            if rows:
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        elif stage_key == "B":
            v = d["verdict"]
            mt = d["metrics"]
            rows = []
            for name in ("a", "b", "ensemble"):
                m = mt[name]
                rows.append(
                    {
                        "Model": name,
                        "MAPE (%)": _fmt_num(m.get("mape")),
                        "DACC (%)": _fmt_num(m.get("directional_accuracy")),
                        "R²": _fmt_num(m.get("r2"), 3),
                        "RMSE": f"Rp{_fmt_num(m.get('rmse'), 0)}",
                    }
                )
            st.markdown(f"**Tahap B — Late Fusion: {v['status']}**")
            st.info(v["message"])
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            with st.expander("Bobot meta-learner per horizon"):
                st.dataframe(
                    pd.DataFrame(d["meta_weights"]), width="stretch", hide_index=True
                )

        elif stage_key == "C":
            s = d["walk_forward"]["summary"]
            rows = [
                {
                    "Metrik": m,
                    "mean": _fmt_num(s[m]["mean"]),
                    "std": _fmt_num(s[m]["std"]),
                    "median": _fmt_num(s[m]["median"]),
                }
                for m in ("mape", "directional_accuracy", "r2", "rmse", "mae")
                if m in s
            ]
            st.markdown("**Tahap C — Hybrid Multi-Input Architecture**")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if fpres is not None and not fpres.get("proceed_to_BC", True) and "B" in fpres:
        st.warning(
            "Sinyal Tahap A belum positif, maka Tahap B & C di-skip. "
            "Centang 'Paksa Tahap B/C' untuk memaksakan menjalankannya."
        )

if run_backtest:
    import evaluation as ev

    st.markdown("---")
    st.subheader("Backtesting Realistis (Fase 5 — 6.1)")
    st.caption(
        "Strategi long/flat berbasis sinyal prediksi 1 hari, dibandingkan "
        "dgn buy-and-hold, **dgn biaya transaksi + slippage** (tidak diabaikan)."
    )
    try:
        actual = np.asarray(result.actual_h1, dtype=float)
        pred = np.asarray(result.pred_h1, dtype=float)
        df_close = result.df["Close"].astype(float).values
        # prediksi return 1 hari dari harga prediksi H1
        prev_close = df_close[-len(pred):]
        pred_returns_h1 = pred / prev_close - 1.0

        bt = ev.backtest_vs_buy_and_hold(
            result.df, pred_returns_h1, fee_rate=0.0015, slippage=0.0005, threshold=0.0
        )
        mt = bt.metrics
        c1b, c2b, c3b, c4b = st.columns(4)
        c1b.metric("Return Strategi", f"{mt['total_return'] * 100:+.2f}%")
        c2b.metric("Return Buy-Hold", f"{bt.buy_hold_total * 100:+.2f}%")
        c3b.metric("Excess Return", f"{mt['excess_return'] * 100:+.2f}%")
        c4b.metric("Sharpe", f"{_fmt_num(mt['sharpe'], 2)}")
        c5b, c6b, c7b, c8b = st.columns(4)
        c5b.metric("Max Drawdown", f"{mt['max_drawdown'] * 100:.2f}%")
        c6b.metric("Transaksi", int(mt["n_trades"]))
        c7b.metric("Biaya Transaksi", f"{mt['fees_paid']:.4f}")
        c8b.metric("DACC Sinyal", f"{_fmt_num(mt['win_rate_directional'])}%")

        grid = ev.backtest_grid(result.df, pred_returns_h1)
        gdf = pd.DataFrame(
            [
                {
                    "Threshold": r["threshold"],
                    "Fee": f"{r['fee_rate']:.2%}",
                    "Slippage": f"{r['slippage']:.2%}",
                    "Excess (%)": f"{r['excess_return'] * 100:+.2f}",
                    "Trades": r["n_trades"],
                }
                for r in grid
            ]
        )
        with st.expander("Grid sensitivitas (threshold x biaya)"):
            st.dataframe(gdf, width="stretch", hide_index=True)
        st.info(
            "Interpretasi: excess return positif & konsisten di berbagai "
            "skenario biaya = strategi layak. Ini decision-support, bukan "
            "jaminan trading (§0)."
        )
    except Exception as e:
        st.error(f"Gagal menjalankan backtest: {e}")

if run_monitor:
    import evaluation as ev

    st.markdown("---")
    st.subheader("Monitoring Berkelanjutan (Fase 5 — 6.3)")
    st.caption(
        "Deteksi degradasi performa model vs baseline naive + peringatan "
        "retraining berkala."
    )
    actual = np.asarray(result.actual_h1, dtype=float)
    pred = np.asarray(result.pred_h1, dtype=float)
    drift = ev.detect_drift(actual, pred, window=30, threshold_mult=1.5, over=10)
    reminder = ev.schedule_retraining_reminder(drift_status=drift["status"], interval_days=30)

    c1d, c2d = st.columns(2)
    c1d.metric("Status Drift", drift["status"])
    c2d.metric("Perlu Retrain", "Ya" if reminder["due_now"] else "Tidak")
    st.write("**Detail drift:**")
    st.json(drift["detail"])
    st.write(f"**Rekomendasi retraining:** {reminder['reason']}")
    if drift["status"] == "DRIFT":
        st.warning(
            "Model menunjukkan penurunan performa signifikan vs naive. "
            "Investigasi rezim pasar & pertimbangkan retrain."
        )
    else:
        st.success("Performa model masih dalam batas wajar terhadap baseline naive.")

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
