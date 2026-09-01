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


def test_make_provider_falls_back_without_key(tmp_path):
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
