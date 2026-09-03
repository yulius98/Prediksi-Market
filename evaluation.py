"""Modul Fase 5 - Evaluasi End-to-End, Backtesting & Dokumentasi.

Sesuai Planning §6:
  6.1 - Backtesting Realistis: simulasi strategi trading berbasis sinyal model,
        membandingkan return strategi vs buy-and-hold, dan MENYERTAKAN biaya
        transaksi + slippage (jangan diabaikan!).
  6.2 - Laporan Akhir: tabel perbandingan metrik semua fase.
  6.3 - Monitoring Berkelanjutan: rencana retraining + deteksi drift performa
        vs baseline naive (alert otomatis bila turun signifikan).

Semua fungsi murni/fungsional agar bisa diuji via pytest. Modul tidak butuh
TensorFlow, hanya numpy/pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import pipeline as pl


# ===========================================================================
# 6.1 - Backtesting Realistis
# ===========================================================================
@dataclass
class BacktestResult:
    """Hasil simulasi trading (satu set parameter)."""

    strategy_returns: np.ndarray      # return log/produk yg dihasilkan strategi
    buy_hold_returns: np.ndarray      # benchmark buy-and-hold
    total_return: float               # strategi (penjumlahan return)
    buy_hold_total: float             # benchmark
    n_trades: int                     # jumlah transaksi (utk hitung biaya)
    fees_paid: float                  # total biaya transaksi
    metrics: Dict[str, float]


def simulate_trading(
    prices: Sequence[float],
    signal: Sequence[float],
    threshold: float = 0.0,
    fee_rate: float = 0.0015,
    slippage: float = 0.0005,
    initial_cash: float = 1.0,
    position_size: float = 1.0,
) -> BacktestResult:
    """Simulasi strategi trading sederhana pada deret harga.

    Strategi (§6.1): long bila `signal[i] > threshold`, flat/cash bila tidak.
    Setiap kali posisi BERUBAH (flat<->long) dihitung satu transaksi (beli
    atau jual) yang kena biaya transaksi `fee_rate` + `slippage`.

    `returns` dihitung sebagai log-return kumulatif strategi:
      - saham naik:  return = log-return harga periode tsb
      - pakai signal hari i utk posisi yang berlaku DARI hari i ke i+1 (no leak).
    """
    prices = np.asarray(prices, dtype=float)
    signal = np.asarray(signal, dtype=float)
    n = len(prices)
    if n < 2:
        raise ValueError("Butuh minimal 2 harga.")

    # posisi (0 = cash, 1 = long) memakai signal hari ke-i utk periode i -> i+1
    position = (signal > threshold).astype(int)

    # log-return harga harian
    log_ret = np.zeros(n)
    log_ret[1:] = np.log(prices[1:] / prices[:-1])

    # deteksi perubahan posisi ANTAR hari (i -> i+1), bukan setup awal (hari 0).
    # Setup awal dr cash ke posisi pertama TIDAK dihitung sbg trading decision
    # agar backtest konsisten dgn buy-and-hold (all-long = 0 transaksi, 0 biaya).
    pos_internal = position[1:] - position[:-1]  # panjang n-1
    n_trades = int(np.sum(np.abs(pos_internal)))
    cost_per_trade = fee_rate + slippage
    fees_paid = n_trades * cost_per_trade * position_size * initial_cash

    # return strategi per hari: exposure = posisi pada awal periode tsb
    strategy_ret = position[:-1] * log_ret[1:] * position_size

    # koreksi biaya transaksi ke return saat posisi berubah antar hari
    # pos_internal[j] = perubahan posisi antara hari j dan j+1 -> memengaruhi
    # strategy_ret index j (periode dari j ke j+1).
    change_cost = np.abs(pos_internal) * cost_per_trade
    strategy_ret -= change_cost

    buy_hold_ret = log_ret[1:]  # selalu fully invested

    total_return = float(np.sum(strategy_ret))
    buy_hold_total = float(np.sum(buy_hold_ret))

    metrics = {
        "total_return": total_return,
        "buy_hold_total": buy_hold_total,
        "excess_return": total_return - buy_hold_total,
        "annualized_return": total_return * (252 / max(n - 1, 1)),
        "annualized_buy_hold": buy_hold_total * (252 / max(n - 1, 1)),
        "sharpe": _sharpe_ratio(strategy_ret),
        "max_drawdown": _max_drawdown_from_logret(strategy_ret),
        "n_trades": n_trades,
        "fees_paid": fees_paid,
        "win_rate_directional": _direction_win_rate(prices, signal, threshold),
    }

    return BacktestResult(
        strategy_returns=strategy_ret,
        buy_hold_returns=buy_hold_ret,
        total_return=total_return,
        buy_hold_total=buy_hold_total,
        n_trades=n_trades,
        fees_paid=fees_paid,
        metrics=metrics,
    )


def _sharpe_ratio(log_returns: np.ndarray, rf: float = 0.0) -> float:
    r = np.asarray(log_returns, dtype=float)
    if r.size < 2 or np.std(r) == 0:
        return float("nan")
    # anualisasi dari return harian
    mean = float(np.mean(r) * 252)
    std = float(np.std(r) * np.sqrt(252))
    if std == 0:
        return float("nan")
    return float((mean - rf) / std)


def _max_drawdown_from_logret(log_returns: np.ndarray) -> float:
    """Max drawdown (posisif) dari deret return log harian."""
    log_returns = np.asarray(log_returns, dtype=float)
    if log_returns.size == 0:
        return 0.0
    cum = np.cumsum(log_returns)
    if cum.size == 0:
        return 0.0
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    return float(np.max(dd)) if dd.size else 0.0


def _direction_win_rate(
    prices: Sequence[float], signal: Sequence[float], threshold: float
) -> float:
    """% hari utk model (bukan strategi): arah prediksi sinyal vs arah harga."""
    prices = np.asarray(prices, dtype=float)
    signal = np.asarray(signal, dtype=float)
    if len(prices) < 2:
        return float("nan")
    actual_dir = np.sign(np.diff(prices))
    # sinyal = arah return yang diprediksi model; bandingkan dgn return aktual
    signed = np.where(signal >= threshold, 1, -1)
    n = min(len(actual_dir), len(signed))
    # signed[i] memprediksi return dari i ke i+1 -> cocokkan dgn actual_dir[i]
    correct = np.mean(signed[:n] == actual_dir[:n])
    return float(correct * 100.0)


def backtest_vs_buy_and_hold(
    df: pd.DataFrame,
    pred_returns_h1: Optional[Sequence[float]],
    fee_rate: float = 0.0015,
    slippage: float = 0.0005,
    threshold: float = 0.0,
) -> BacktestResult:
    """Backtest strategi berbasis prediksi 1-horizon vs buy-and-hold.

    `pred_returns_h1`: prediksi return 1 hari (dr model utk tiap hari test).
    `df`: dataframe ber-index tanggal dgn kolom 'Close'.
    Mengembalikan `BacktestResult` utk dibandingkan dgn buy-and-hold.
    """
    closes = df["Close"].astype(float).values
    if pred_returns_h1 is None or len(pred_returns_h1) == 0:
        raise ValueError("pred_returns_h1 kosong; tak bisa backtest.")
    n = len(closes)
    m = len(pred_returns_h1)
    if m > n:
        raise ValueError("pred_returns_h1 lebih panjang dari deret harga.")
    # ambil segmen harga terakhir sepanjang prediksi (asumsi prediksi utk
    # m hari terakhir test)
    seg = closes[-m:]
    return simulate_trading(
        seg, pred_returns_h1, threshold=threshold,
        fee_rate=fee_rate, slippage=slippage,
    )


def backtest_grid(
    df: pd.DataFrame,
    pred_returns_h1: Optional[Sequence[float]],
    thresholds: Sequence[float] = (0.0, 0.001, -0.001),
    fee_rates: Sequence[float] = (0.0, 0.0015),
    slippages: Sequence[float] = (0.0, 0.0005),
) -> List[Dict[str, Any]]:
    """Jalankan grid backtest utk sensitivitas threshold & biaya (§6.1)."""
    results: List[Dict[str, Any]] = []
    for thr in thresholds:
        for fee in fee_rates:
            for slip in slippages:
                bt = backtest_vs_buy_and_hold(
                    df, pred_returns_h1, fee_rate=fee, slippage=slip, threshold=thr
                )
                results.append(
                    {
                        "threshold": thr,
                        "fee_rate": fee,
                        "slippage": slip,
                        **bt.metrics,
                    }
                )
    return results


# ===========================================================================
# 6.3 - Monitoring Berkelanjutan & Deteksi Drift
# ===========================================================================
def rolling_mape(
    actual: Sequence[float],
    predicted: Sequence[float],
    window: int = 30,
) -> pd.Series:
    """MAPE bergulir untuk deteksi degradasi performa seiring waktu."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    n = min(len(actual), len(predicted))
    if n < 2:
        return pd.Series(dtype=float)
    a = actual[:n]
    p = predicted[:n]
    # pct error per titik (guard denom nol)
    denom = np.where(np.abs(a) < 1e-9, np.nan, np.abs(a))
    ar = np.abs((a - p) / denom) * 100.0

    out = []
    for i in range(len(ar)):
        lo = max(0, i - window + 1)
        seg = ar[lo : i + 1]
        out.append(float(np.nanmean(seg)) if np.any(np.isfinite(seg)) else float("nan"))
    return pd.Series(out)


def detect_drift(
    actual: Sequence[float],
    predicted: Sequence[float],
    naive_pred: Optional[Sequence[float]] = None,
    window: int = 30,
    threshold_mult: float = 1.5,
    over: int = 10,
) -> Dict[str, Any]:
    """Deteksi degradasi performa model vs baseline naive.

    Model dianggap DRIFT jika MAPE bergulir naik > `threshold_mult` x MAPE
    baseline naive, selama minimal `over` hari berturut-turut.

    `naive_pred` default = persistence (harga kemarin).
    Return dict dgn status, indeks hari drift pertama, dan ringkasan.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if naive_pred is None:
        # persistence: pred[i] = actual[i-1]
        naive = np.concatenate([[actual[0]], actual[:-1]])
    else:
        naive = np.asarray(naive_pred, dtype=float)

    n = min(len(actual), len(predicted), len(naive))
    if n < window:
        return {"status": "DATA_KURANG", "drift_days": 0, "detail": {}}

    model_mape = rolling_mape(actual[:n], predicted[:n], window=window)
    naive_mape = rolling_mape(actual[:n], naive[:n], window=window)

    # baseline utk perbandingan = median naive MAPE dlm window
    ref = float(np.nanmedian(naive_mape.values))
    if not np.isfinite(ref) or ref <= 0:
        return {"status": "REF_TIDAK_VALID", "drift_days": 0, "detail": {}}

    flags = model_mape.values > ref * threshold_mult
    drift_hits: List[int] = []
    streak = 0
    first_drift = None
    for i, f in enumerate(flags):
        if f:
            streak += 1
            if streak == over:
                first_drift = i
                break
        else:
            streak = 0

    status = "DRIFT" if first_drift is not None else "NORMAL"
    return {
        "status": status,
        "drift_days": (n - first_drift + 1) if first_drift is not None else 0,
        "first_drift_index": first_drift,
        "detail": {
            "model_mape_mean": float(np.nanmean(model_mape.values)),
            "naive_mape_mean": float(np.nanmean(naive_mape.values)),
            "threshold_mult": threshold_mult,
            "window": window,
            "over": over,
            "consecutive_breaches": streak,
        },
    }


def schedule_retraining_reminder(
    last_train_date: Optional[pd.Timestamp] = None,
    interval_days: int = 30,
    drift_status: str = "NORMAL",
) -> Dict[str, Any]:
    """§6.3 - Rencana retraining berkala + rekomendasi kapan retrain.

    Mengembalikan dict dgn `due_in_days` & flag `due_now` + saran retrain.
    """
    now = pd.Timestamp.now().normalize()
    if last_train_date is None or pd.isna(last_train_date):
        return {
            "due_now": True,
            "due_in_days": 0,
            "reason": "Belum ada catatan training; segera retrain.",
            "interval_days": interval_days,
        }
    last = pd.Timestamp(last_train_date).normalize()
    days_since = (now - last).days
    due_in = max(0, interval_days - days_since)
    due_now = drift_status == "DRIFT" or days_since >= interval_days
    if drift_status == "DRIFT":
        reason = "Drift terdeteksi: retrain lebih cepat dari jadwal."
    elif days_since >= interval_days:
        reason = "Interval retraining berkala tercapai."
    else:
        reason = "Belum waktunya; performa normal."
    return {
        "due_now": due_now,
        "due_in_days": due_in,
        "days_since_train": days_since,
        "reason": reason,
        "interval_days": interval_days,
    }


# ===========================================================================
# 6.2 - Laporan Akhir (tabel metrik semua fase)
# ===========================================================================
def _qualitative_limitations(rows: List[Dict[str, Any]], table: pd.DataFrame) -> str:
    """§6.2 - Dokumentasi kualitatif asumsi, keterbatasan, dan kondisi gagal.

    Dokumentasi ini bukan angka, melainkan peringatan operasional tentang
    kapan model cenderung gagal (volatilitas ekstrem / black swan, pergantian
    rezim, data jarang) agar pengguna tidak menganggap output sebagai jaminan
    trading. Konten statis disesuaikan dgn hasil tabel bila tersedia.
    """
    lines = [
        "[Asumsi & Keterbatasan]",
        "  - Output bersifat DECISION SUPPORT, bukan jaminan trading.",
        "  - Asumsi: masa lalu yg terpola sebagian dapat mengulang; di luar itu model gagal.",
        "  - Kondisi di mana model cenderung GAGAL:",
        "    * Black swan / volatilitas ekstrem (crash, krisis, event tak terduga).",
        "    * Pergantian rezim pasar (trend berubah arah) yg tak ada di data latih.",
        "    * Data jarang / sampel kecil -> estimasi tidak stabil.",
        "    * Fitur fundamental nyata (EPS/PER) TIDAK dipakai; harga mengabaikan valuasi.",
        "  - Biaya transaksi & slip memangkas keunggulan utk sinyal frekuensi tinggi.",
    ]
    return "\n".join(lines)


def build_final_report(
    sections: Dict[str, Dict[str, Any]],
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Bungkus ringkasan semua fase menjadi laporan akhir terstruktur (6.2).

    `sections`: {nama_fase: {metrik: nilai}} utk bagian ringkasan.
    `rows`: daftar dict utk tabel perbandingan (mis. per model).
    """
    table = pd.DataFrame(rows)
    summary = _report_summary(sections, table)
    summary = f"{summary}\n\n{_qualitative_limitations(rows, table)}"
    return {
        "sections": sections,
        "table": table,
        "summary_text": summary,
    }


def _report_summary(sections: Dict[str, Dict[str, Any]], table: pd.DataFrame) -> str:
    lines = ["=== LAPORAN AKHIR - SISTEM PREDIKSI MARKET ==="]
    for name, kv in sections.items():
        lines.append(f"[{name}]")
        for k, v in kv.items():
            if isinstance(v, float):
                lines.append(f"  {k}: {v:.4f}")
            else:
                lines.append(f"  {k}: {v}")
    if not table.empty:
        lines.append("[Perbandingan model]")
        lines.append(table.to_string(index=False))
    return "\n".join(lines)
