"""Unit test Fase 4 - Penggabungan LSTM (Teknikal) + LLM (Sentimen).

Menjalankan: pytest test_fusion.py -q
Test pure-function berjalan tanpa jaringan/DB. Test yang butuh training
TensorFlow diberi `@pytest.mark.skipif` bila `core.TENSORFLOW_AVAILABLE` False.
"""

import numpy as np
import pandas as pd
import pytest

import fusion as fus
import main as core
import pipeline as pl


def _tech_df(n=180, seed=0):
    rng = np.random.RandomState(seed)
    start = 100.0
    steps = rng.randn(n) * 0.01 + 0.001
    prices = start * np.cumprod(1 + steps)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"Close": prices}, index=idx)


def _sentiment_df(idx, n_days=40):
    rng = np.random.RandomState(7)
    dates = idx[-n_days:]
    return pd.DataFrame(
        {
            "Sentiment_Score": rng.rand(n_days) * 0.8 - 0.2,
            "Sentiment_Momentum": rng.rand(n_days) * 0.3 - 0.15,
            "Sentiment_Volume": rng.randint(1, 8, size=n_days).astype(float),
        },
        index=dates,
    )


# ===========================================================================
# 4.4 - Penggabungan sentimen ke deret teknikal (ffill horisontal, tanpa bocor)
# ===========================================================================
def test_merge_sentiment_into_features_ffill():
    df = core.add_indicators(_tech_df())
    sent = _sentiment_df(df.index)
    merged, cols = fus.merge_sentiment_into_features(df, sentiment_df=sent)

    assert cols == fus.SENTIMENT_COLS
    for c in cols:
        assert c in merged.columns
    # tidak ada NaN setelah ffill (nilai sebelum sentimen pertama = 0/netral)
    assert not merged[cols].isna().any().any()
    # sentimen berlaku terus sampai ada nilai baru -> kolomnya non-konstan nol
    assert merged["Sentiment_Volume"].iloc[-1] > 0


def test_merge_sentiment_empty_keeps_df():
    df = core.add_indicators(_tech_df())
    merged, cols = fus.merge_sentiment_into_features(df, sentiment_df=pd.DataFrame())
    assert cols == []
    assert list(merged.columns) == list(df.columns)


def test_merge_sentiment_extra_lag_shifts():
    df = core.add_indicators(_tech_df())
    sent = _sentiment_df(df.index)
    merged0, _ = fus.merge_sentiment_into_features(df, sentiment_df=sent, extra_lag=0)
    merged1, _ = fus.merge_sentiment_into_features(df, sentiment_df=sent, extra_lag=1)
    # dengan lag 1 hari, seluruh deret bergeser 1 baris ke depan
    assert merged1["Sentiment_Volume"].iloc[-1] == merged0["Sentiment_Volume"].iloc[-2]
    assert merged1["Sentiment_Volume"].iloc[1] == merged0["Sentiment_Volume"].iloc[0]
    assert merged1["Sentiment_Volume"].iloc[0] == 0.0


# ===========================================================================
# 5.1 - Matriks A/B & validasi early fusion
# ===========================================================================
def test_build_ab_matrices_alignment(monkeypatch):
    df = core.add_indicators(_tech_df())
    features = core._build_features(df)

    def fake_load(src, sym):
        return df, features

    monkeypatch.setattr(fus, "_load_tech_data", fake_load)
    sent = _sentiment_df(df.index)
    data = fus.build_ab_matrices("yfinance", "X", sentiment_df=sent)

    assert data["sentiment_available"] is True
    assert data["n_sent"] == 3
    assert data["arr_tech"].shape[0] == data["arr_fusion"].shape[0]
    # Close harus tetap di kolom 0 & indeks Return identik
    assert data["features_tech"][0] == "Close"
    assert data["features_fusion"][0] == "Close"
    assert data["arr_tech"].shape[1] + 3 == data["arr_fusion"].shape[1]
    assert data["ret_idx"] == data["features_tech"].index("Return")
    # valid: Return memang kolom target
    assert data["arr_tech"][:, data["ret_idx"]].shape[0] == data["arr_tech"].shape[0]


def test_build_ab_matrices_no_sentiment(monkeypatch):
    df = core.add_indicators(_tech_df())
    features = core._build_features(df)

    def fake_load(src, sym):
        return df, features

    monkeypatch.setattr(fus, "_load_tech_data", fake_load)
    data = fus.build_ab_matrices("yfinance", "X", sentiment_df=pd.DataFrame())
    assert data["sentiment_available"] is False
    assert data["features_fusion"] == data["features_tech"]
    assert data["n_sent"] == 0


def test_run_early_fusion_ab_requires_sentiment():
    with pytest.raises(ValueError):
        fus.run_early_fusion_ab("yfinance", "X", 10, 2, sentiment_df=pd.DataFrame())


def test_compare_ab_deltas_and_fold_counts():
    base_folds = [{"mape": 3.0, "directional_accuracy": 60.0},
                 {"mape": 4.0, "directional_accuracy": 55.0}]
    fusion_folds = [{"mape": 2.5, "directional_accuracy": 62.0},
                    {"mape": 4.5, "directional_accuracy": 50.0}]
    res_base = {"folds": base_folds,
                "summary": pl.summarize_fold_metrics(base_folds)}
    res_fusion = {"folds": fusion_folds,
                  "summary": pl.summarize_fold_metrics(fusion_folds)}
    cmp = fus._compare_ab(res_base, res_fusion)

    # mape: fold0 membaik (2.5<3.0), fold1 memburuk (4.5>4.0) -> 1/2
    assert cmp["mape"]["n_fold_better"] == 1
    assert cmp["mape"]["n_fold_total"] == 2
    # dacc: fold0 membaik, fold1 memburuk -> 1/2
    assert cmp["directional_accuracy"]["n_fold_better"] == 1
    # delta mape positif = memburuk (fusion lebih besar rata-ratanya)
    assert cmp["mape"]["delta"] == pytest.approx(0.0, abs=1e-9)


def test_fusion_signal_positive_and_negative():
    # (prediksi naik utk mape = negatif delta: membaik)
    pos = {
        "mape": {"base": 3.0, "fusion": 2.4, "lower_is_better": True,
                 "n_fold_better": 5, "n_fold_total": 5},
        "directional_accuracy": {"base": 60.0, "fusion": 65.0,
                                 "lower_is_better": False,
                                 "n_fold_better": 4, "n_fold_total": 5},
    }
    sig = fus._fusion_signal(pos)
    assert sig["status"] == "POSITIF"

    neg = {
        "mape": {"base": 3.0, "fusion": 3.6, "lower_is_better": True,
                 "n_fold_better": 1, "n_fold_total": 5},
        "directional_accuracy": {"base": 60.0, "fusion": 55.0,
                                 "lower_is_better": False,
                                 "n_fold_better": 1, "n_fold_total": 5},
    }
    sig_neg = fus._fusion_signal(neg)
    assert sig_neg["status"] == "TIDAK ADA SINYAL"


# ===========================================================================
# 5.2 - Meta-learner late fusion
# ===========================================================================
def test_meta_learner_recovers_linear_weights():
    rng = np.random.RandomState(0)
    n, h = 100, 3
    pa = rng.randn(n, h)
    pb = rng.randn(n, h)
    actual = 0.7 * pa - 0.3 * pb + 0.05
    meta = fus.fit_meta_learner(pa, pb, actual)
    ens = fus.apply_meta_learner(meta, pa + 0.0, pb + 0.0)
    # pada data latih, ensemble harus sembuh mendekati sempurna
    assert np.allclose(ens, actual, atol=1e-9)
    # bobot Model A mendekati 0.7 & Model B mendekati -0.3
    assert meta[0].coef_[0] == pytest.approx(0.7, abs=1e-6)
    assert meta[0].coef_[1] == pytest.approx(-0.3, abs=1e-6)


def test_late_fusion_verdict_positive():
    a = {"mape": 4.0, "directional_accuracy": 55.0}
    e = {"mape": 3.2, "directional_accuracy": 62.0}
    v = fus._late_fusion_verdict(a, e)
    assert v["status"] == "POSITIF"


def test_late_fusion_verdict_negative():
    a = {"mape": 4.0, "directional_accuracy": 55.0}
    e = {"mape": 4.4, "directional_accuracy": 53.0}
    v = fus._late_fusion_verdict(a, e)
    assert v["status"] == "BELUM MEMBANTU"


# ===========================================================================
# 5.3 - Hybrid multi-input (butuh TensorFlow)
# ===========================================================================
TENSORFLOW_ON = core.TENSORFLOW_AVAILABLE
skip_if_no_tf = pytest.mark.skipif(not TENSORFLOW_ON, reason="TensorFlow tak tersedia")


@skip_if_no_tf
def test_hybrid_model_builds_and_outputs():
    model = fus.build_hybrid_model(n_tech=6, n_sent=3, look_back=10, days_ahead=2)
    assert len(model.inputs) == 2
    assert model.inputs[0].name == "technical"
    assert model.inputs[1].name == "sentiment"
    assert model.outputs[0].shape[-1] == 2


@skip_if_no_tf
def test_walk_forward_hybrid_smoke():
    rng = np.random.RandomState(0)
    n = 150
    # arr_tech: col0 = Close (mirip deret harga), col1 = Return, sisanya indikator
    close = 100 * np.cumprod(1 + rng.randn(n) * 0.01)
    ret = np.zeros(n)
    ret[1:] = close[1:] / close[:-1] - 1
    arr_tech = np.column_stack(
        [close, ret] + [rng.rand(n) for _ in range(4)]
    )
    arr_sent = rng.rand(n, 3) * 0.6 - 0.2
    ret_idx = 1

    res = fus.walk_forward_hybrid(
        arr_tech, arr_sent, look_back=10, days_ahead=2, target_col=ret_idx,
        n_folds=2, max_epochs=1, verbose=0,
    )
    assert res["folds"]  # setidaknya ada satu fold
    for m in ("mape", "directional_accuracy", "r2"):
        assert m in res["summary"]


@skip_if_no_tf
def test_run_hybrid_walk_forward_smoke(monkeypatch):
    df = core.add_indicators(_tech_df(n=160))
    features = core._build_features(df)

    def fake_load(src, sym):
        return df, features

    monkeypatch.setattr(fus, "_load_tech_data", fake_load)
    sent = _sentiment_df(df.index, n_days=60)
    res = fus.run_hybrid_walk_forward(
        "yfinance", "X", look_back=10, days_ahead=2, n_folds=2,
        max_epochs=1, sentiment_df=sent,
    )
    assert res["stage"] == "C-hybrid-multi-input"
    assert res["n_tech"] == len(features)
    assert res["n_sent"] == 3
    assert "summary" in res["walk_forward"]


@skip_if_no_tf
def test_run_late_fusion_smoke(monkeypatch):
    df = core.add_indicators(_tech_df(n=200))
    features = core._build_features(df)

    def fake_load(src, sym):
        return df, features

    monkeypatch.setattr(fus, "_load_tech_data", fake_load)
    sent = _sentiment_df(df.index, n_days=80)
    res = fus.run_late_fusion(
        "yfinance", "X", look_back=10, days_ahead=2, max_epochs=1,
        sentiment_df=sent,
    )
    assert res["stage"] == "B-late-fusion"
    for name in ("a", "b", "ensemble"):
        assert "mape" in res["metrics"][name]
    assert len(res["meta_weights"]) == 2
    assert res["verdict"]["status"] in ("POSITIF", "BELUM MEMBANTU")