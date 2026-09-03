"""Unit test Fase 3 - Analisa Sentimen Pasar (LLM/RSS).

Menjalankan: pytest test_sentiment.py -q
Tidak memerlukan jaringan/API key: semua provider & kolektor diuji offline.
"""

import numpy as np
import pandas as pd
import pytest

import sentiment as st


# ---------------------------------------------------------------------------
# 4.1 - Parser RSS
# ---------------------------------------------------------------------------
def test_parse_rss_items():
    xml = """<?xml version="1.0"?><rss><channel><item>
    <title>BBRI profit Naik</title>
    <description><![CDATA[Laba naik 12%, <b>rekomendasi beli</b>]]></description>
    <pubDate>Mon, 25 Aug 2026 10:00:00 GMT</pubDate>
    </item></channel></rss>"""
    arts = st.parse_rss(xml, source="Test", lang="id")
    assert len(arts) == 1
    a = arts[0]
    assert a.title == "BBRI profit Naik"
    assert "rekomendasi beli" in a.summary  # HTML dibersihkan
    assert a.published is not None


def test_parse_rss_invalid_xml_returns_empty():
    assert st.parse_rss("not xml at all", source="Test") == []


# ---------------------------------------------------------------------------
# 4.2 - Provider & scoring
# ---------------------------------------------------------------------------
def test_lexicon_score_positive_negative():
    lex = st.LexiconFallback()
    assert lex.score("laba naik, rekomendasi beli kuat") > 0
    assert lex.score("saham anjlok, perusahaan rugi besar") < 0
    assert lex.score("halo dunia") == 0.0


def test_lexicon_respects_negation():
    lex = st.LexiconFallback()
    # "tidak naik" => negasi membalik arah positif
    assert lex.score("laba tidak naik") <= 0


def test_make_provider_falls_back_without_key(tmp_path, monkeypatch):
    # Pastikan deterministik: tanpa OPENAI_API_KEY harus jadi lexicon.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = st.make_provider(prefer_llm=True)
    # tanpa OPENAI_API_KEY harus jadi lexicon (offline-friendly)
    assert isinstance(provider, st.LexiconFallback)


# ---------------------------------------------------------------------------
# 4.4 - Look-ahead bias: lag aman
# ---------------------------------------------------------------------------
def test_aggregate_daily_skips_no_date():
    lex = st.LexiconFallback()
    scored = []
    for a in st._synthetic_articles():
        scored.append(st.ScoredArticle(a, lex.score(a.text())))
    daily = st.aggregate_daily(scored)
    assert not daily.empty
    for col in ("Sentiment_Score", "Sentiment_Momentum", "Sentiment_Volume"):
        assert col in daily.columns


def test_safe_sentiment_lag_shifts():
    daily = pd.DataFrame(
        {"Sentiment_Score": [0.5, 0.7], "Sentiment_Momentum": [0.0, 0.2],
         "Sentiment_Volume": [2, 1]},
        index=pd.to_datetime(["2026-08-25", "2026-08-26"]),
    )
    lagged = st.safe_sentiment_lag(daily, lag_days=1)
    # kolom baris pertama menjadi NaN (tidak ada info hari sebelumnya)
    assert np.isnan(lagged.iloc[0]["Sentiment_Score"])
    # nilai hari 0 pindah ke hari 1
    assert lagged.iloc[1]["Sentiment_Score"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4.5 - Penyimpanan & cache (DB terpisah)
# ---------------------------------------------------------------------------
def test_store_and_load_daily_scores(tmp_path):
    db = str(tmp_path / "sent.db")
    daily = pd.DataFrame(
        {"Sentiment_Score": [0.5], "Sentiment_Momentum": [0.0], "Sentiment_Volume": [1]},
        index=pd.to_datetime(["2026-08-25"]),
    )
    assert st.store_daily_scores(daily, db=db) == 1
    loaded = st.load_daily_scores(db=db)
    assert len(loaded) == 1
    assert loaded["Sentiment_Score"].iloc[0] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4.3 - Earnings summarization
# ---------------------------------------------------------------------------
def test_summarize_earnings_lexicon():
    lex = st.LexiconFallback()
    res = st.summarize_earnings("laba naik pesat, rekomendasi beli", lex)
    assert "status" in res and "score" in res and "alasan" in res


# ---------------------------------------------------------------------------
# 4.1 - Fetch earnings terbaru (tanpa jaringan -> graceful n/a)
# ---------------------------------------------------------------------------
def test_fetch_latest_earnings_offline_graceful(monkeypatch):
    # Tanpa jaringan/API, fungsi harus mengembalikan dict tanpa melempar.
    def _boom(*a, **k):
        raise OSError("no network")
    monkeypatch.setattr("yfinance.Ticker", _boom)
    res = st.fetch_latest_earnings("BBRI")
    assert isinstance(res, dict)
    assert "status" in res
    assert res["status"] in {"n/a", "neutral"}


# ---------------------------------------------------------------------------
# 7 - Inter-rater scoring (rata-rata beberapa provider)
# ---------------------------------------------------------------------------
class _DummyProvider:
    def __init__(self, value, name="dummy"):
        self.value = value
        self.name = name
        self._client = None

    def score(self, text):  # noqa: ARG002
        return self.value


def test_score_articles_inter_rater_average(monkeypatch, tmp_path):
    import sentiment as _st
    monkeypatch.setattr(_st, "_score_cache_path", str(tmp_path / "nonexistent_cache.json"))
    arts = [st.NewsArticle(title="t", summary="s", link="u", source="x", published=None)]
    p1 = _DummyProvider(0.4, name="model-a")
    p2 = _DummyProvider(0.2, name="model-b")
    res = st.score_articles_inter_rater(arts, [p1, p2])
    assert len(res) == 1
    assert res[0].score == pytest.approx(0.3)


def test_score_articles_inter_rater_single_falls_back(monkeypatch):
    # Satu provider -> delegasikan ke score_articles biasa agar cache tetap jalan.
    arts = [st.NewsArticle(title="t", summary="s", link="u", source="x", published=None)]
    called = {}

    def fake_score(articles, provider, max_articles=200):
        called["n"] = len(articles)
        return [st.ScoredArticle(articles[0], 0.1)]

    monkeypatch.setattr(st, "score_articles", fake_score)
    res = st.score_articles_inter_rater(arts, [_DummyProvider(0.1)])
    assert called.get("n") == 1
    assert res[0].score == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# 4.4 - Audit look-ahead
# ---------------------------------------------------------------------------
def test_audit_lookahead_amane():
    sent = pd.DataFrame({"score": [0.5]}, index=pd.to_datetime(["2026-08-01"]))
    res = st.audit_lookahead(sent, target_index=pd.to_datetime(["2026-08-02"]), lag_days=1)
    assert res["status"] == "AMAN"

    res_lag0 = st.audit_lookahead(
        sent, target_index=pd.to_datetime(["2026-08-01"]), lag_days=0
    )
    # lag 0 dan target SAMA hari: dianggap aman (bukan false-alarm)
    assert res_lag0["status"] == "AMAN"


def test_audit_lookahead_positif_negatif_lag():
    sent = pd.DataFrame({"score": [0.5]}, index=pd.to_datetime(["2026-08-03"]))
    # lag negatif -> sentimen masa depan dipakai -> PERLU_MITIGASI
    res = st.audit_lookahead(sent, lag_days=-1)
    assert res["status"] == "PERLU_MITIGASI"


# ---------------------------------------------------------------------------
# Pipeline offline end-to-end (4.5 - batch job, tanpa jaringan)
# ---------------------------------------------------------------------------
def test_run_sentiment_pipeline_offline_network_free():
    # off-lide: tidak boleh ada pemanggilan jaringan -> gunakan list source yg
    # jelas rusak; jika kode mencoba fetch akan raise/telah jadi daftar kosong.
    bad_sources = [{"name": "X", "url": "http://127.0.0.1:1/nope", "lang": "en"}]
    res = st.run_sentiment_pipeline(
        sources=bad_sources, offline=True, store=False, provider=st.LexiconFallback()
    )
    # offline=True -> pakai artikel sintetis tanpa jaringan
    assert res["n_articles"] > 0
    assert not res["daily"].empty
    assert res["provider"] == "lexicon"
