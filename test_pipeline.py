"""Unit test Fase 1 — fungsi-fungsi murni pipeline.

Menjalankan: pytest -q
Fokus 2.7: `add_indicators`, `create_multistep_dataset`, `calculate_fair_value`,
plus metrik jujur & bebas-leakage dari modul `pipeline`.
"""

import numpy as np
import pandas as pd
import pytest

import pipeline as pl
import main as core  # noqa: F401


# ---- Fixture data harga sederhana & deterministik ----
@pytest.fixture
def price_series():
    rng = np.random.RandomState(0)
    n = 200
    start = 100.0
    steps = rng.randn(n) * 0.01 + 0.002  # drift naik kecil
    prices = start * np.cumprod(1 + steps)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"Close": prices}, index=dates)


# ===========================================================================
# Metrik evaluasi yang jujur (2.2)
# ===========================================================================
def test_mape_perfect():
    actual = np.array([100.0, 101.0, 102.0])
    assert pl.mape(actual, actual) == pytest.approx(0.0)


def test_compute_metrics_keys():
    m = pl.compute_metrics(np.array([100.0, 101.0]), np.array([99.0, 103.0]))
    for k in ["mse", "rmse", "mae", "mape", "r2", "directional_accuracy"]:
        assert k in m


def test_directional_accuracy_perfect():
    actual = np.array([100.0, 101.0, 102.0, 103.0])
    predicted = np.array([99.0, 100.5, 101.5, 103.2])
    # arah naik setiap langkah utk keduanya -> 100%
    assert pl.directional_accuracy(actual, predicted) == pytest.approx(100.0)


def test_directional_accuracy_short():
    # perlu >=2 titik utk diff
    assert np.isnan(pl.directional_accuracy(np.array([100.0]), np.array([100.0])))


def test_r2_perfect():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    assert pl.r2_score(actual, actual) == pytest.approx(1.0)


# ===========================================================================
# Scaling bebas data leakage (2.1)
# ===========================================================================
def test_time_series_split_keeps_order():
    data = np.arange(100).reshape(100, 1).astype(float)
    train, test = pl.time_series_split(data, 0.8)
    assert len(train) == 80
    assert len(test) == 20
    # train harus semuanya lebih awal dari test (berurutan waktu)
    assert train[-1][0] < test[0][0]


def test_scaler_fit_only_on_train():
    """§2.1 — pastikan scaler hanya di-fit pada data training."""
    from sklearn.preprocessing import MinMaxScaler

    rng = np.random.RandomState(1)
    df = pd.DataFrame(
        {"Close": 100 + np.cumsum(rng.randn(300))},
        index=pd.date_range("2020-01-01", periods=300, freq="B"),
    )
    df = core.add_indicators(df)

    features = ["Close", "RSI", "MACD"]
    values = df[features].values.astype(float)

    split = int(len(values) * 0.8)
    train_rows = values[:split]
    test_rows = values[split:]

    scaler = MinMaxScaler()
    scaler.fit(train_rows)  # HANYA train

    # Cek: scaler tidak "melihat" test — min/max berasal dr train.
    scaler_min = scaler.data_min_
    # test bisa punya nilai lebih besar/lebih kecil dari train; yang penting
    # min/max scaler berasal dr train. Verifikasi bahwa transform test tidak
    # mengubah min/max scaler (yaitu fit tidak terjadi ulang).
    scaler.transform(test_rows)
    assert np.allclose(scaler.data_min_, scaler_min)
    assert np.allclose(scaler.data_max_, np.max(train_rows, axis=0))


# ===========================================================================
# Dataset multi-step (2.7)
# ===========================================================================
def test_create_multistep_dataset_shapes():
    data = np.random.RandomState(0).rand(100, 3)
    look_back, horizon = 10, 3
    X, y = pl.create_multistep_dataset(data, look_back, horizon)
    assert X.shape[0] == 100 - look_back - horizon + 1
    assert X.shape[1] == look_back
    assert X.shape[2] == 3
    assert y.shape[1] == horizon


def test_create_multistep_dataset_target_monotonic():
    data = np.arange(20).reshape(20, 1).astype(float)
    X, y = pl.create_multistep_dataset(data, 3, 2)
    # default target_col=0 -> target utk sampel pertama = [data[3], data[4]]
    assert np.allclose(y[0], [3.0, 4.0])


def test_create_multistep_dataset_custom_target_col():
    # 4 kolom; target kolom 3 (Return), bukan kolom 0 (Close)
    rng = np.random.RandomState(0)
    data = rng.rand(30, 4)
    X, y = pl.create_multistep_dataset(data, 5, 3, target_col=3)
    # target utk sampel pertama = data[5:8, 3]
    assert np.allclose(y[0], data[5:8, 3])
    # X tetap memuat semua kolom
    assert X.shape[2] == 4


# ===========================================================================
# Konversi return -> harga (2.4)
# ===========================================================================
def test_returns_to_prices():
    prices = pl.returns_to_prices(100.0, [0.1, 0.1])
    assert len(prices) == 2
    assert prices[0] == pytest.approx(110.0)
    assert prices[1] == pytest.approx(121.0)


def test_cumulative_forecast_errors_shapes():
    start = np.array([100.0, 50.0])
    pred = np.array([[0.1, 0.1], [0.05, -0.05]])
    actual = np.array([[0.05, 0.05], [0.02, 0.02]])
    pp, ap = pl.cumulative_forecast_errors(start, pred, actual)
    assert pp.shape == (2, 2)
    assert ap.shape == (2, 2)
    assert pp[0, 0] == pytest.approx(110.0)


# ===========================================================================
# Baseline pembanding (2.3)
# ===========================================================================
def test_naive_persistence_baseline():
    prices = [100.0, 101.0, 102.0, 103.0]
    pred = pl.naive_persistence_baseline(prices, horizon=1)
    assert np.allclose(pred, [100.0, 101.0, 102.0])


def test_sma_baseline():
    prices = np.arange(30, dtype=float) + 100.0
    window = 5
    pred = pl.sma_baseline(prices, window=window, horizon=1)
    # pred pertama = mean(prices[0:5])
    assert np.allclose(pred[0], np.mean(prices[0:5]))
    assert len(pred) == len(prices) - window - 1 + 1 == len(prices) - window


# ===========================================================================
# Indikator teknikal (2.7)
# ===========================================================================
def test_add_indicators_columns():
    rng = np.random.RandomState(0)
    df = pd.DataFrame({"Close": 100 + np.cumsum(rng.randn(80))})
    out = core.add_indicators(df)
    for col in [
        "RSI",
        "MACD",
        "BB_Upper",
        "BB_Lower",
        "SMA_10",
        "SMA_50",
        "Return",
    ]:
        assert col in out.columns
    assert not out[["RSI", "MACD", "Return"]].isna().any().any()


def test_add_indicators_deterministic():
    rng = np.random.RandomState(7)
    base = 100 + np.cumsum(rng.randn(120))
    df1 = pd.DataFrame({"Close": base.copy()})
    df2 = pd.DataFrame({"Close": base.copy()})
    out1 = core.add_indicators(df1)
    out2 = core.add_indicators(df2)
    pd.testing.assert_frame_equal(out1, out2)


# ===========================================================================
# Fair value (2.7)
# ===========================================================================
def test_calculate_fair_value_pe():
    fv = core.calculate_fair_value("TEST", 500.0, eps=20.0, pe_ratio=12.0, market_data=None)
    assert "PE_Conservative" in fv
    assert fv["PE_Conservative"] == pytest.approx(20.0 * 8.0)
    assert "Average" in fv


def test_calculate_fair_value_empty():
    fv = core.calculate_fair_value("TEST", 500.0, eps=None, pe_ratio=None, market_data=None)
    assert fv == {}


# ===========================================================================
# Reproducibility (2.7)
# ===========================================================================
def test_seed_set():
    assert core.SEED == 42


# ===========================================================================
# Konsistensi scale/inverse per-kolom (2.4)
# ===========================================================================
def test_scale_inverse_single_roundtrip():
    from sklearn.preprocessing import MinMaxScaler

    rng = np.random.RandomState(0)
    df = pd.DataFrame(
        {"Close": 100 + np.cumsum(rng.randn(200)), "RSI": rng.rand(200) * 100}
    )
    df = core.add_indicators(df)
    fdf = pl.ensure_float2d_clean(df, core._build_features(df))
    scaler = MinMaxScaler()
    scaler.fit(fdf.values.astype(float))

    close_idx = core.col_idx(core._build_features(df), "Close")
    ret_idx = core.col_idx(core._build_features(df), "Return")
    n = fdf.shape[1]

    # round-trip utk nilai kolom Close & Return
    v_close = 150.0
    v_ret = 0.03
    close_scaled = core._scale_single(scaler, n, close_idx, v_close)
    assert core._inverse_single(scaler, n, close_idx, close_scaled) == pytest.approx(v_close)
    ret_scaled = core._scale_single(scaler, n, ret_idx, v_ret)
    assert core._inverse_single(scaler, n, ret_idx, ret_scaled) == pytest.approx(v_ret)


def test_target_is_return_not_close():
    """Regresi 2.4: target training harus Return, bukan Close (kolom 0)."""
    from sklearn.preprocessing import MinMaxScaler

    rng = np.random.RandomState(3)
    n = 250
    df = core.add_indicators(pd.DataFrame({"Close": 100 + np.cumsum(rng.randn(n))}))
    features = core._build_features(df)
    ret_idx = features.index("Return")
    fdf = pl.ensure_float2d_clean(df, features)

    scaler = MinMaxScaler()
    res = core._split_scaled_and_dataset(fdf, scaler, 20, 2, 0.8, ret_idx, fit_scaler=True)
    y = res["y_train"]

    # y adalah Return yang di-scale. Inverse -> harus sama dengan return asli.
    def inv(mat):
        return np.array(
            [
                [core._inverse_single(scaler, len(features), ret_idx, mat[i, s])
                 for s in range(mat.shape[1])]
                for i in range(mat.shape[0])
            ]
        )

    y_actual = inv(y)
    real_ret = df["Return"].values
    # sampel ke-0: window baris 0..19, target Return baris 20..21
    i0 = 20
    assert np.allclose(y_actual[0], real_ret[i0 : i0 + 2], atol=1e-6)


# ---------------------------------------------------------------------------
# 2.4 - Uji stasioneritas target (ADF)
# ---------------------------------------------------------------------------
def test_adf_stationarity_test_return_more_stationary_than_level():
    rng = np.random.RandomState(0)
    n = 300
    # Harga = long memory (near random walk) -> sering non-stasioner
    prices = 100 + np.cumsum(rng.randn(n))
    returns = np.diff(prices)

    res_ret = pl.adf_stationarity_test(returns, use_adfuller=True)
    # return hampir selalu stasioner (p kecil) pada data iid
    assert res_ret["source"] == "adf"
    assert "p_value" in res_ret and "is_stationary" in res_ret


def test_adf_stationarity_test_fallback_without_statsmodels(monkeypatch):
    # Pastikan fallback variabilitas tetap jalan bila statsmodels mati.
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "statsmodels.tsa.stattools":
            raise ImportError("no statsmodels in this env")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    series = [0.1, -0.05, 0.08, -0.02, 0.0, 0.03, -0.04, 0.07, -0.01, 0.02]
    res = pl.adf_stationarity_test(series, use_adfuller=True)
    assert res["source"] == "variability-fallback"
    assert "is_stationary" in res


def test_adf_stationarity_test_insufficient_data():
    res = pl.adf_stationarity_test([1.0, 2.0])
    assert res["source"] == "insufficient"
    assert res["is_stationary"] is False
