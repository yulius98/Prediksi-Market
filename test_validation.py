"""Unit test Fase 2 — walk-forward validation & eksperimen arsitektur."""

import numpy as np
import pytest

import pipeline as pl
import validation as val


def _mock_arr(n=300, seed=42, pct_noise=0.01):
    rng = np.random.RandomState(seed)
    close = np.cumsum(rng.normal(0.001, pct_noise, n)) + 50
    ret = np.diff(close) / close[:-1]
    return np.column_stack([close[1:], ret]), close[1:]


class DummyModel:
    """Model palsu untuk mengetes walk-forward tanpa TensorFlow.

    Memprediksi mean return pada tiap step.
    """

    def __init__(self, mean=None, shape=None):
        self.mean = mean
        self._shape = shape

    def fit(self, *a, **k):
        return self

    def predict(self, X, verbose=0):
        n = X.shape[0]
        steps = self._shape[1] if self._shape is not None else 1
        if self.mean is not None:
            return np.full((n, steps), float(self.mean))
        # fallback: prediksi nol (harga flat)
        return np.zeros((n, steps))


# ---------------------------------------------------------------------------
# 3.1 Walk-Forward splits
# ---------------------------------------------------------------------------
def test_expanding_window_train_grows_and_starts_at_zero():
    folds = pl.expanding_window_splits(n=500, n_folds=5, min_train=100, look_back=30, days_ahead=3)
    assert len(folds) == 5
    prev_train_end = -1
    for ts, te, x_start, x_end in folds:
        assert ts == 0  # expanding: selalu mulai dari awal
        assert te > prev_train_end  # train bertambah
        assert x_start == te
        assert x_end > x_start  # test ukuran positif
        prev_train_end = te


def test_expanding_window_test_size_roughly_equal():
    folds = pl.expanding_window_splits(n=1000, n_folds=4, min_train=150, look_back=30, days_ahead=3)
    sizes = [x_end - x_start for _, _, x_start, x_end in folds]
    assert max(sizes) - min(sizes) <= 1


def test_expanding_window_too_short_raises():
    with pytest.raises(ValueError):
        pl.expanding_window_splits(n=50, n_folds=5, min_train=100, look_back=30, days_ahead=3)


def test_summarize_fold_metrics_drops_nan():
    metrics = [
        {"dacc": 60.0, "mape": None},
        {"dacc": 70.0, "mape": float("nan")},
        {"dacc": 50.0, "mape": 2.0},
    ]
    s = pl.summarize_fold_metrics(metrics)
    assert "dacc" in s and "mape" in s
    assert s["dacc"]["mean"] == 60.0
    assert "mape" in s  # hanya 1 valid -> tetap ada


# ---------------------------------------------------------------------------
# 3.1 Walk-Forward end-to-end (model dummy, tanpa TF)
# ---------------------------------------------------------------------------
def test_walk_forward_validate_returns_folds_and_summary():
    arr, _ = _mock_arr(300)
    builder = lambda X, y, lb, da: DummyModel(mean=0.0, shape=(1, da))

    res = val.walk_forward_validate(
        arr, look_back=20, days_ahead=2, target_col=1, n_folds=3,
        build_model=builder, max_epochs=1,
    )
    assert len(res["folds"]) == 3
    for m in res["folds"]:
        assert "directional_accuracy" in m
        assert "mape" in m
        assert "mape_h1" in m
        assert "directional_accuracy_h1" in m
    assert "directional_accuracy" in res["summary"]


def test_walk_forward_scales_per_fold_no_leakage():
    """Scaler harus di-fit hanya pada train; pastikan tidak crash + fold terpisah."""
    arr, _ = _mock_arr(320)
    calls = {"n": 0}

    def builder(X, y, lb, da):
        calls["n"] += 1
        return DummyModel(mean=0.001, shape=(1, da))

    res = val.walk_forward_validate(
        arr, look_back=10, days_ahead=1, target_col=1, n_folds=2,
        build_model=builder, max_epochs=1,
    )
    assert calls["n"] == 2  # model dibangun ulang per fold
    assert len(res["pred_prices"]) == 2


# ---------------------------------------------------------------------------
# 3.3 Eksperimen arsitektur
# ---------------------------------------------------------------------------
def test_regression_api_returns_valid_summary():
    arr, close = _mock_arr(300)
    res = val.regression_api(close, look_back=20, days_ahead=3)
    assert len(res["folds"]) == 1
    s = res["summary"]
    for key in ("mape", "r2", "directional_accuracy", "mae", "rmse"):
        assert key in s


def test_arima_api_returns_valid_summary():
    arr, close = _mock_arr(260)
    res = val.arima_api(close, look_back=20, days_ahead=1, order=(1, 0, 1))
    assert len(res["folds"]) == 1
    s = res["summary"]
    assert "directional_accuracy" in s
    assert "mape" in s


def test_sarima_api_returns_valid_summary():
    arr, close = _mock_arr(260)
    res = val.sarima_api(close, look_back=20, days_ahead=1, order=(1, 0, 1))
    assert len(res["folds"]) == 1
    assert "directional_accuracy" in res["summary"]


def test_inv_return_matrix_roundtrip():
    rng = np.random.RandomState(3)
    from sklearn.preprocessing import MinMaxScaler

    X = rng.rand(50, 3)
    scaler = MinMaxScaler().fit(X)
    mat = np.array([[0.01, -0.02], [0.03, 0.04]])
    inv = val.inv_return_matrix(mat, scaler, 3, 0)
    assert inv.shape == mat.shape
    # nilai asli (kolom 0 asli di mat) terjaga skala aslinya
    assert np.allclose(inv[:, 0], mat[:, 0] * (X[:, 0].max() - X[:, 0].min()) + X[:, 0].min())


# ---------------------------------------------------------------------------
# 3.2 Tuning helper (build_tuner membutuhkan TF; uji hanya best_hyperparams via stub)
# ---------------------------------------------------------------------------
def test_best_hyperparams_reads_tuner_stub():
    class _HP:
        def get(self, k):
            return {"units1": 32, "units2": 16, "dropout": 0.2, "lr": 0.001}.get(k)

    class _TunerStub:
        def get_best_hyperparameters(self, n=1):
            return [_HP()]

    hp = val.best_hyperparams(_TunerStub(), None, None, 20, 3, 5)
    assert hp == {"units1": 32, "units2": 16, "dropout": 0.2, "lr": 0.001}
