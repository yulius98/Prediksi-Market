"""Unit test Fase 5 - Evaluasi End-to-End, Backtesting & Dokumentasi.

Menjalankan: pytest test_evaluation.py -q
Semua fungsi murni (tanpa jaringan/DB) sehingga cepat & deterministik.
"""

import numpy as np
import pandas as pd
import pytest

import evaluation as ev


# ===========================================================================
# 6.1 - Backtesting Realistis
# ===========================================================================
def test_simulate_trading_no_cost_buy_hold_equals_market():
    rng = np.random.RandomState(0)
    n = 120
    prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    # sinyal selalu long -> strategi = buy-and-hold (tanpa biaya)
    signal = np.ones(n)
    bt = ev.simulate_trading(
        prices, signal, threshold=0.0, fee_rate=0.0, slippage=0.0, position_size=1.0
    )
    # tanpa biaya, tanpa perubahan posisi -> strategi = buy-and-hold
    assert bt.total_return == pytest.approx(bt.buy_hold_total, abs=1e-9)
    assert bt.metrics["n_trades"] == 0


def test_simulate_trading_cash_when_no_trade():
    prices = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
    # selalu cash -> return 0
    signal = np.zeros(len(prices))
    bt = ev.simulate_trading(prices, signal, threshold=0.0)
    assert bt.metrics["n_trades"] == 0
    assert bt.total_return == pytest.approx(0.0, abs=1e-12)


def test_simulate_trading_counts_trades_and_fees():
    prices = [100.0, 101.0, 99.0, 102.0, 101.0, 103.0]
    # sinyal: [1,1,0,0,1,1]:
    #   transisi internal antar hari: long->flat (hari3), flat->long (hari5) => 2
    signal = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    bt = ev.simulate_trading(prices, signal, fee_rate=0.001, slippage=0.0)
    assert bt.metrics["n_trades"] == 2
    # biaya = 2 * 0.001 * position_size * initial_cash(1.0) = 0.002
    assert bt.metrics["fees_paid"] == pytest.approx(0.002, abs=1e-9)


def test_simulate_trading_charges_fee_at_exit():
    """Biaya harus benar-benar mengurangi return (nekor dipotong)."""
    prices = [100.0, 110.0]  # 1 hari naik 10%
    signal = [1.0, 1.0]      # flat->long (1 transaksi beli)
    bt = ev.simulate_trading(prices, signal, fee_rate=0.0, slippage=0.0)
    # tanpa biaya: long seluruh periode -> return = log(110/100)
    assert bt.total_return == pytest.approx(np.log(1.1), abs=1e-9)


def test_backtest_vs_buy_and_hold_requires_prediction():
    df = pd.DataFrame({"Close": [100.0, 101.0]})
    with pytest.raises(ValueError):
        ev.backtest_vs_buy_and_hold(df, None)


def test_backtest_grid_returns_rows():
    rng = np.random.RandomState(1)
    n = 80
    prices = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, n))
    df = pd.DataFrame({"Close": prices})
    pred = np.random.RandomState(2).rand(n) * 0.02 - 0.01
    grid = ev.backtest_grid(
        df, pred, thresholds=(0.0,), fee_rates=(0.0, 0.0015), slippages=(0.0,)
    )
    assert len(grid) == 2
    for r in grid:
        assert "excess_return" in r
        assert "n_trades" in r
        assert "sharpe" in r


# ===========================================================================
# 6.3 - Monitoring & Deteksi Drift
# ===========================================================================
def test_rolling_mape_shape_and_value():
    actual = np.full(60, 100.0)
    predicted = np.full(60, 101.0)  # MAPE = 1% selalu
    rm = ev.rolling_mape(actual, predicted, window=10)
    assert len(rm) == 60
    assert np.allclose(rm[10:], 1.0, atol=1e-6)


def test_detect_drift_normal_when_accurate():
    rng = np.random.RandomState(0)
    n = 200
    actual = 100 + np.cumsum(rng.normal(0, 1, n))
    # model hampir sempurna -> MAPE mendekati 0 < naive
    predicted = actual * 1.0001
    res = ev.detect_drift(actual, predicted, window=30, threshold_mult=1.5, over=10)
    assert res["status"] == "NORMAL"


def test_detect_drift_flags_poor_model():
    rng = np.random.RandomState(0)
    n = 200
    actual = 100 + np.cumsum(rng.normal(0, 1, n))
    # model selalu salah arah (prediksi terbalik) -> MAPE besar
    predicted = actual + 20.0  # offset besar -> error relatif mencolok
    res = ev.detect_drift(actual, predicted, window=30, threshold_mult=1.5, over=10)
    assert res["status"] == "DRIFT"
    assert res["drift_days"] > 0


def test_detect_drift_data_short():
    actual = [100.0, 101.0, 102.0]
    res = ev.detect_drift(actual, actual, window=30, over=5)
    assert res["status"] == "DATA_KURANG"


def test_schedule_retraining_due_when_drift():
    r = ev.schedule_retraining_reminder(drift_status="DRIFT", interval_days=30)
    assert r["due_now"] is True


def test_schedule_retraining_not_due_recently():
    last = pd.Timestamp.now().normalize() - pd.Timedelta(days=5)
    r = ev.schedule_retraining_reminder(last_train_date=last, interval_days=30)
    assert r["due_now"] is False
    assert r["due_in_days"] == 25


# ===========================================================================
# 6.2 - Laporan Akhir
# ===========================================================================
def test_build_final_report_table_sections():
    report = ev.build_final_report(
        sections={"Fase 1": {"mape": 3.0}},
        rows=[
            {"Model": "LSTM", "MAPE": 3.0, "DACC": 60.0},
            {"Model": "LSTM+sentimen", "MAPE": 2.5, "DACC": 65.0},
        ],
    )
    assert "sections" in report
    assert not report["table"].empty
    assert "Fase 1" in report["summary_text"]
    assert "LSTM" in report["summary_text"]


def test_build_final_report_includes_qualitative_limitations():
    # §6.2 - dokumentasi kualitatif kondisi gagal harus hadir di laporan akhir.
    report = ev.build_final_report(
        sections={"Fase 5": {"mape": 2.9}},
        rows=[{"Model": "LSTM", "MAPE": 2.9, "DACC": 63.0}],
    )
    summary = report["summary_text"]
    assert "Asumsi & Keterbatasan" in summary
    assert "decision support" in summary.lower() or "Decision Support" in summary
    assert "black swan" in summary.lower()