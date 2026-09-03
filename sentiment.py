"""Modul Fase 3 - Analisa Sentimen Pasar via LLM.

Fungsi utama (sesuai rencana Planning §4):
  4.1 - Kolektor berita dari RSS (portal ekonomi Indonesia + berita global).
  4.2 - Sentiment scoring: skor kontinu -1 (negatif) s/d +1 (positif) per
        artikel, lalu agregasi harian menjadi Sentiment_Score / Momentum /
        Volume.
  4.3 - Earnings/report summarization -> skor kualitatif beat/miss.
  4.4 - Look-ahead bias: timestamp sentimen dipastikan berlabel tanggal
        dan di-mask agar tidak memakai info masa depan saat fusion.
  4.5 - Infrastruktur: batch job terpisah, penyimpanan di SQLite + cache
        agar API tidak dipanggil berulang.

Desain provider:
  - `LlmProvider` (antarmuka) + `OpenAICompatibleProvider` (bekerja dengan
    OpenAI, Groq, dan endpoint OpenAI-compatible via key + base_url).
  - `LexiconFallback` murni berbasis kata kunci (tanpa jaringan/API) untuk
    mode offline/test dan sebagai jaring pengaman saat API gagal.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import sqlite3
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Muat variabel dari file .env (OPENAI_API_KEY, DLL) agar tidak perlu export manual.
# Tahan bila python-dotenv belum terpasang -> cukup andalkan env/export OS.
try:  # pragma: no cover - tergantung lingkungan
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

# ---------------------------------------------------------------------------
# 4.1 - Kolektor berita lewat RSS (stdlib, tanpa dependensi tambahan)
# ---------------------------------------------------------------------------
# Kanal: portal ekonomi Indonesia + berita global (bahasa Inggris).
# `query` opsional utk RSS yang mendukung pencarian kata kunci.
RSS_SOURCES: List[Dict[str, str]] = [
    # Portal ekonomi Indonesia
    {"name": "Kontan", "url": "https://www.kontan.co.id/rss/index.php", "lang": "id"},
    {"name": "CNBC Indonesia", "url": "https://www.cnbcindonesia.com/market/rss", "lang": "id"},
    {"name": "Bisnis Indonesia", "url": "https://ekonomi.bisnis.com/rss", "lang": "id"},
    # Berita global (bahasa Inggris)
    {"name": "Yahoo Finance", "url": "https://finance.yahoo.com/news/rssindex", "lang": "en"},
    {"name": "CNBC World", "url": "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114", "lang": "en"},
    {"name": "Investing", "url": "https://www.investing.com/rss/news.rss", "lang": "en"},
]


@dataclass
class NewsArticle:
    """Artikel berita tunggal hasil parse RSS."""
    title: str
    summary: str = ""
    link: str = ""
    source: str = ""
    lang: str = "en"
    published: Optional[dt.datetime] = None

    def text(self) -> str:
        """Teks lengkap utk di-scoring LLM."""
        if self.summary and len(self.summary) > 20:
            return f"{self.title}. {self.summary}"
        return self.title


def parse_rss(xml_text: str, source: str = "", lang: str = "en") -> List[NewsArticle]:
    """Parse XML RSS/Atom menjadi daftar artikel. Bebas dependensi eksternal."""
    articles: List[NewsArticle] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        logger.warning("Gagal parse RSS %s: %s", source, e)
        return articles

    # RSS: channel/item ; Atom: feed/entry
    items = root.findall(".//item") or root.findall(".//{*}entry")
    for it in items:
        def _t(tag: str) -> str:
            el = it.find(tag)
            if el is None:
                el = it.find(f"{{*}}{tag}")
            return (el.text or "").strip() if el is not None else ""

        title = _t("title")
        if not title:
            continue
        summary = _t("description") or _t("summary") or _t("content")
        link = _t("link")
        pub = _t("pubDate") or _t("published")
        published = _parse_rss_date(pub) if pub else None
        articles.append(
            NewsArticle(
                title=title,
                summary=_strip_html(summary),
                link=link,
                source=source,
                lang=lang,
                published=published,
            )
        )
    return articles


def _strip_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", text).strip()


_TZ_NAMES = {
    "UT": 0, "UTC": 0, "GMT": 0, "Z": 0,
    "EST": -5, "EDT": -4, "CST": -6, "CDT": -5,
    "MST": -7, "MDT": -6, "PST": -8, "PDT": -7,
}


def _parse_rss_date(s: str) -> Optional[dt.datetime]:
    s = s.strip()
    # Nama timezone (GMT/UTC/EST, dst) bukan offset %z -> ubah jadi offset numerik.
    for name, off in _TZ_NAMES.items():
        s = re.sub(rf"\b{name}\b", f"{off:+03d}00", s, flags=re.IGNORECASE)
    for fmt in ("%a, %d %b %Y %H:%M:%S %z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S"):
        try:
            parsed = dt.datetime.strptime(s, fmt)
            return parsed.replace(tzinfo=None)
        except ValueError:
            continue
    return None


def fetch_rss(url: str, timeout: int = 15) -> str:
    """Ambil XML RSS dari URL. Raise OSError saat gagal (offline/HTTP)."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def collect_news(sources: Optional[List[Dict[str, str]]] = None,
                 max_per_source: int = 25,
                 offline: bool = False) -> List[NewsArticle]:
    """Ambil berita dari semua sumber RSS.

    `offline=True` -> jangan melakukan request jaringan (utk test/CI);
    mengembalikan daftar kosong. Kesalahan per-sumber tidak mematikan yang lain.
    """
    sources = sources or RSS_SOURCES
    if offline:
        return []
    out: List[NewsArticle] = []
    for src in sources:
        try:
            xml_text = fetch_rss(src["url"])
        except Exception as e:  # pragma: no cover - jaringan
            logger.warning("Gagal ambil RSS %s: %s", src["name"], e)
            continue
        arts = parse_rss(xml_text, source=src["name"], lang=src["lang"])
        out.extend(arts[:max_per_source])
    return out


# ---------------------------------------------------------------------------
# Provider scoring sentimen (4.2 + 4.5)
# ---------------------------------------------------------------------------
class BaseProvider:
    """Antarmuka minimal provider scoring sentimen."""
    name = "base"

    def score(self, text: str) -> float:
        """Kembalikan skor sentimen kontinu -1 s/d +1."""
        raise NotImplementedError


_PROMPT = (
    "Berikan skor sentimen pasar untuk teks berita keuangan berikut. "
    "Balas HANYA satu angka desimal antara -1.0 (sangat negatif) dan +1.0 "
    "(sangat positif), tanpa teks lain.\n\nBerita:\n{text}"
)


class OpenAICompatibleProvider(BaseProvider):
    """Provider LLM via API OpenAI-compatible (OpenAI, Groq, dst).

    Membaca konfigurasi dari env:
      OPENAI_API_KEY  (wajib) - atau nama env via `key_env`
      OPENAI_BASE_URL - default https://api.openai.com/v1 (untuk Groq ganti
                        ke https://api.groq.com/openai/v1)
      OPENAI_MODEL    - default gpt-4o-mini (Groq: llama3-8b-8192, dst.)
    Menggunakan library `openai` bila tersedia, fallback ke HTTP `requests`.
    """

    name = "openai-compatible"

    def __init__(self, api_key: Optional[str] = None,
                 base_url: Optional[str] = None,
                 model: Optional[str] = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        )
        self.model = model or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        if not self.api_key:
            logger.warning("LLM provider dibuat tanpa API key; gunakan lexicon fallback.")
        self._client = self._make_client()

    def _make_client(self) -> Optional[Any]:
        if not self.api_key:
            return None
        try:
            from openai import OpenAI

            return OpenAI(api_key=self.api_key, base_url=self.base_url)
        except Exception:  # pragma: no cover - openai rakus tak wajib
            return None  # akan pakai fallback HTTP

    def score(self, text: str) -> float:
        if not self.api_key:
            raise RuntimeError("API key LLM belum diatur (OPENAI_API_KEY).")
        try:
            out = (
                self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "Kamu asisten analis sentimen pasar."},
                        {"role": "user", "content": _PROMPT.format(text=text[:3000])},
                    ],
                    temperature=0.0,
                    max_tokens=4,
                )
                .choices[0]
                .message.content
            )
        except Exception:
            out = self._http_chat(text)

        try:
            val = float(re.findall(r"[-+]?\d*\.?\d+", out or "")[0])
        except (IndexError, ValueError):
            return 0.0
        return float(np.clip(val, -1.0, 1.0))

    def _http_chat(self, text: str) -> str:  # pragma: no cover - butuh jaringan
        import requests

        resp = requests.post(
            f"{self.base_url.rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": "Kamu asisten analis sentimen pasar."},
                    {"role": "user", "content": _PROMPT.format(text=text[:3000])},
                ],
                "temperature": 0.0,
                "max_tokens": 4,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


# Lexicon sederhana berbahasa Indonesia & Inggris (fallback offline + pengaman)
_POSITIVE_WORDS = {
    "naik", "tumbuh", "meningkat", "positif", "untung", "rekomendasi", "beli",
    "kuat", "cemerlang", "menguat", "surplus", "gemilang", "menanjak", "optimistis",
    "profit", "gain", "growth", "surge", "rally", "beat", "upgrade", "bullish",
    "rise", "boost", "record", "strong", "positive", "jump", "soar", "recommend",
}
_NEGATIVE_WORDS = {
    "turun", "merosot", "menurun", "negatif", "rugi", "jual", "lemah", "anjlok",
    "defisit", "tertekan", "jatuh", "pesimistis", "melemah", "krisis",
    "loss", "decline", "drop", "fall", "downgrade", "bearish", "miss", "weak",
    "negative", "plunge", "crash", "bankrupt", "worst", "sell", "slump",
}
_NEGATIONS = {"tidak", "bukan", "tak", "tanpa", "no", "not", "never", "without"}


class LexiconFallback(BaseProvider):
    """Skor sentimen berbasis kamus kata (tanpa jaringan). Utk test/offline."""
    name = "lexicon"

    def __init__(self, positive=None, negative=None):
        self.positive = set(positive) if positive is not None else set(_POSITIVE_WORDS)
        self.negative = set(negative) if negative is not None else set(_NEGATIVE_WORDS)

    def score(self, text: str) -> float:
        words = re.findall(r"[a-zA-Z0-9]+", text.lower())
        if not words:
            return 0.0
        pos = neg = 0
        prev_negated = False
        for w in words:
            if w in _NEGATIONS:
                prev_negated = True
                continue
            if w in self.positive:
                pos += 0 if prev_negated else 1
            elif w in self.negative:
                neg += 0 if prev_negated else 1
            prev_negated = False
        total = pos + neg
        if total == 0:
            return 0.0
        return float((pos - neg) / total)


def make_provider(prefer_llm: bool = True) -> BaseProvider:
    """Buat provider: LLM bila diminta & ada key, else lexicon fallback."""
    if prefer_llm:
        provider = OpenAICompatibleProvider()
        if provider.api_key:
            return provider
    return LexiconFallback()


# ---------------------------------------------------------------------------
# Agregasi harian (4.2) & look-ahead bias (4.4)
# ---------------------------------------------------------------------------
@dataclass
class ScoredArticle:
    article: NewsArticle
    score: float = 0.0

    @property
    def date(self) -> Optional[dt.date]:
        return self.article.published.date() if self.article.published else None


def score_articles(
    articles: List[NewsArticle],
    provider: BaseProvider,
    max_articles: int = 200,
) -> List[ScoredArticle]:
    """Scoring tiap artikel via provider (dengan cache per-teks untuk 4.5)."""
    cache = _load_score_cache()
    out: List[ScoredArticle] = []
    for a in articles[:max_articles]:
        key = a.text()
        if key in cache:
            score = cache[key]
        else:
            try:
                score = provider.score(key)
            except Exception as e:  # pragma: no cover - API error
                logger.warning("Gagal scoring artikel: %s", e)
                score = 0.0
            _save_score_cache(key, score)
        out.append(ScoredArticle(a, score))
    return out


def aggregate_daily(scored: List[ScoredArticle]) -> pd.DataFrame:
    """Agregasi skor per tanggal -> Sentiment_Score, _Momentum, _Volume.

    Hanya artikel yg punya `published` ikut; artikel tanpa tanggal dilewati
    (tidak membuat look-ahead bias). Kolom:
      Sentiment_Score    = rata-rata skor harian (-1..1)
      Sentiment_Momentum = perubahan skor dari hari sebelumnya
      Sentiment_Volume   = jumlah artikel harian (proxy perhatian pasar)
    """
    rows: Dict[dt.date, List[float]] = {}
    for sa in scored:
        if sa.date is None:
            continue
        rows.setdefault(sa.date, []).append(sa.score)

    if not rows:
        return pd.DataFrame()

    idx = sorted(rows)
    scores = [float(np.mean(rows[d])) for d in idx]
    volumes = [len(rows[d]) for d in idx]
    momentum = [0.0] + [scores[i] - scores[i - 1] for i in range(1, len(scores))]

    return pd.DataFrame(
        {
            "date": idx,
            "Sentiment_Score": scores,
            "Sentiment_Momentum": momentum,
            "Sentiment_Volume": volumes,
        }
    ).set_index("date")


def safe_sentiment_lag(df: pd.DataFrame, lag_days: int = 0) -> pd.DataFrame:
    """§4.4 - Terapkan lag agar sentimen TIDAK memakai info masa depan.

    Nilai sentimen tanggal T dipindah ke tanggal T+lag_days (sebagai null saat
    belum tersedia). Ini menjamin ketika digabung dgn harga penutupan T+1,
    skor yang dipakai adalah sentimen yang TERSEDIA SEBELUM prediksi, bukan
    yang bocor dari hari yang sama/kemudian.
    """
    if df.empty:
        return df
    out = df.shift(lag_days)
    return out


def audit_lookahead(
    sentiment_df: pd.DataFrame,
    target_index: Optional[pd.DatetimeIndex] = None,
    lag_days: int = 1,
) -> Dict[str, object]:
    """§4.4 - Audit eksplisit potensi look-ahead bias.

    Memverifikasi bahwa kolom sentimen yg dikonsumsi model TIDAK boleh mengandung
    nilai pada tanggal selain tanggal-tanggal yg tersedia sebelum prediksi.
    Return status audit + tanggal-tanggal berisiko.

    - `sentiment_df`: deret sentimen (index datetime) yg akan digabung.
    - `target_index`: indeks tanggal baris target (Close) tempat sentimen dipakai.
    - `lag_days`: jumlah hari lag yg sudah diterapkan.
    """
    if sentiment_df is None or sentiment_df.empty:
        return {"status": "SKIP", "reason": "tidak ada data sentimen", "risky_dates": []}

    risky: List[str] = []
    idx = pd.DatetimeIndex(sentiment_df.index)
    if lag_days < 0:
        risky = [str(d.date()) for d in idx]

    if target_index is not None:
        target = pd.DatetimeIndex(target_index)
        for d in idx:
            # sentimen tanggal d boleh dipakai utk target PADA ATAU SETELAH d+lag
            earliest_use = d + pd.Timedelta(days=max(lag_days, 0))
            if (target < earliest_use).any():
                risky.append(str(d.date()))

    status = "AMAN" if not risky else "PERLU_MITIGASI"
    return {
        "status": status,
        "lag_days": lag_days,
        "n_risky_dates": len(risky),
        "risky_dates": sorted(set(risky))[:50],
        "reason": (
            "Semua sentimen hanya dipakai pada/ setelah tanggal (lag diterapkan)."
            if not risky else
            "Ada tanggal sentimen yg tersedia lebih awal dr target (berisiko bocor)."
        ),
    }


# ---------------------------------------------------------------------------
# 4.5 - Penyimpanan & cache (SQLite). DB terpisah dr training_history.
# ---------------------------------------------------------------------------
def _db_path(db: Optional[str] = None) -> str:
    return db or os.environ.get("SENTIMENT_DB") or "sentiment_scores.db"


_EMO_SCHEMA = """
CREATE TABLE IF NOT EXISTS sentiment_scores (
    date TEXT PRIMARY KEY,
    score REAL,
    momentum REAL,
    volume INTEGER
);
"""

_CACHE_SCHEMA = """
CREATE TABLE IF NOT EXISTS score_cache (
    text_hash TEXT PRIMARY KEY,
    score REAL,
    created_at TEXT
);
"""


def init_sentiment_db(db: Optional[str] = None) -> None:
    conn = sqlite3.connect(_db_path(db))
    conn.executescript(_EMO_SCHEMA + _CACHE_SCHEMA)
    conn.commit()
    conn.close()


def store_daily_scores(df: pd.DataFrame, db: Optional[str] = None) -> int:
    """Simpan agregasi harian (UPSERT berdasarkan tanggal). Return jumlah baris."""
    if df is None or df.empty:
        return 0
    init_sentiment_db(db)
    conn = sqlite3.connect(_db_path(db))
    rows = 0
    for date, r in df.iterrows():
        score = r["Sentiment_Score"]
        momentum = r["Sentiment_Momentum"]
        volume = r["Sentiment_Volume"]
        if not (np.isfinite(score) and np.isfinite(momentum) and np.isfinite(volume)):
            continue
        conn.execute(
            "INSERT OR REPLACE INTO sentiment_scores (date, score, momentum, volume) "
            "VALUES (?, ?, ?, ?)",
            (str(date), float(score), float(momentum), int(round(float(volume)))),
        )
        rows += 1
    conn.commit()
    conn.close()
    return rows


def load_daily_scores(db: Optional[str] = None) -> pd.DataFrame:
    conn = sqlite3.connect(_db_path(db))
    try:
        df = pd.read_sql_query(
            "SELECT date, score, momentum, volume FROM sentiment_scores ORDER BY date",
            conn,
        )
    except Exception:
        df = pd.DataFrame()
    conn.close()
    if df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df = df.rename(
        columns={
            "score": "Sentiment_Score",
            "momentum": "Sentiment_Momentum",
            "volume": "Sentiment_Volume",
        }
    )
    return df


def _score_cache_path() -> str:
    return os.environ.get("SENTIMENT_CACHE") or os.path.join(
        os.path.dirname(__file__), ".score_cache.json"
    )


def _load_score_cache() -> Dict[str, float]:
    try:
        with open(_score_cache_path(), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_score_cache(key: str, score: float) -> None:
    try:
        cache = _load_score_cache()
        cache[key] = score
        with open(_score_cache_path(), "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:  # pragma: no cover
        pass


# ---------------------------------------------------------------------------
# 4.3 - Earnings/report summarization (beat/miss)
# ---------------------------------------------------------------------------
_EARNINGS_PROMPT = (
    "Anda analis keuangan. Dari teks laporan laba kuartalan berikut, "
    "klasifikasikan hasilnya. Balas HANYA JSON: "
    '{"status": "beat"|"miss"|"neutral", "score": -1.0..1.0, "alasan": "..."}\n\n'
    "Laporan:\n{text}"
)


def summarize_earnings(
    report_text: str, provider: BaseProvider
) -> Dict[str, Any]:
    """Ringkas laporan kuartalan menjadi skor kualitatif beat/miss (4.3).

    Return dict {status, score, alasan}. Skor -1..+1.
    """
    if isinstance(provider, LexiconFallback):
        score = provider.score(report_text)
        status = "beat" if score > 0.15 else ("miss" if score < -0.15 else "neutral")
        return {"status": status, "score": score, "alasan": "ringkasan lexicon"}
    try:
        out = provider._client.chat.completions.create(
            model=provider.model,
            messages=[
                {"role": "system", "content": "Analis laporan keuangan."},
                {"role": "user", "content": _EARNINGS_PROMPT.format(text=report_text[:4000])},
            ],
            temperature=0.0,
            max_tokens=150,
        ).choices[0].message.content
        data = json.loads(out)
        score = float(np.clip(float(data.get("score", 0.0)), -1.0, 1.0))
        return {
            "status": data.get("status", "neutral"),
            "score": score,
            "alasan": data.get("alasan", ""),
        }
    except Exception as e:
        logger.warning("Gagal summarize earnings: %s", e)
        return {"status": "neutral", "score": 0.0, "alasan": str(e)}


def fetch_latest_earnings(symbol: str) -> Dict[str, Any]:
    """§4.1 - Ambil ringkasan laba kuartalan terbaru dr yfinance (beat/miss).

    Memanfaatkan `.get_earnings_dates()` utk tanggal rilis lalu data eps dr
    `_quarterly_income_stmt`. Tidak butuh text laporan manual; menghasilkan
    ringkasan terstruktur utk di-feed ke `summarize_earnings`.
    """
    try:
        import yfinance as yf

        ticker = yf.Ticker(symbol)
        dates = ticker.get_earnings_dates(limit=1)
        if dates is None or dates.empty:
            return {"status": "n/a", "score": 0.0, "alasan": "tidak ada jadwal earning"}
        report_date = str(getattr(dates.index[-1], "date", dates.index[-1]))
        eps = dates.iloc[-1].get("Reported EPS")
        est = dates.iloc[-1].get("EPS Estimate")
        try:
            eps_f = float(eps) if eps is not None and not pd.isna(eps) else None
        except (TypeError, ValueError):
            eps_f = None
        try:
            est_f = float(est) if est is not None and not pd.isna(est) else None
        except (TypeError, ValueError):
            est_f = None
        if eps_f is None or est_f is None:
            return {"status": "neutral", "score": 0.0,
                    "alasan": f"EPS/estimasi tak tersedia utk {report_date}"}
        diff = eps_f - est_f
        denom = max(abs(est_f), 1e-9)
        score = float(np.clip(diff / denom, -1.0, 1.0))
        status = "beat" if score > 0.05 else ("miss" if score < -0.05 else "neutral")
        return {
            "status": status,
            "score": score,
            "alasan": f"EPS {eps_f:.2f} vs estimasi {est_f:.2f} ({report_date})",
            "report_date": report_date,
            "eps": eps_f,
            "estimate": est_f,
        }
    except Exception as e:
        logger.warning("Gagal fetch earnings %s: %s", symbol, e)
        return {"status": "n/a", "score": 0.0, "alasan": str(e)}


def score_articles_inter_rater(
    articles: List[NewsArticle],
    providers: List[BaseProvider],
    max_articles: int = 200,
) -> List[ScoredArticle]:
    """§7 - Inter-rater: skor rata-rata dari beberapa provider/prompt utk
    mengurangi bias satu penilai.

    Bila hanya satu provider, hasilnya sama dgn `score_articles` (av studio).
    Return list ScoredArticle dengan skor = mean seluruh provider.
    """
    if not providers:
        return []
    if len(providers) == 1:
        return score_articles(articles, providers[0], max_articles=max_articles)
    cache = _load_score_cache()
    out: List[ScoredArticle] = []
    for a in articles[:max_articles]:
        text = a.text()
        scores = []
        for p in providers:
            key = f"{p.name}::{text}"
            if key in cache:
                scores.append(cache[key])
            else:
                try:
                    sc = p.score(text)
                except Exception:  # pragma: no cover - API error
                    sc = 0.0
                _save_score_cache(key, sc)
                scores.append(sc)
        out.append(ScoredArticle(a, float(np.mean(scores))))
    return out


# ---------------------------------------------------------------------------
# Pipelines end-to-end (bisa dijalankan sebagai batch job terpisah - 4.5)
# ---------------------------------------------------------------------------
def run_sentiment_pipeline(
    *,
    sources: Optional[List[Dict[str, str]]] = None,
    provider: Optional[BaseProvider] = None,
    offline: bool = False,
    store: bool = True,
    lag_days: int = 0,
) -> Dict[str, Any]:
    """Jalankan pipeline Fase 3: fetch -> score -> aggregate -> (store).

    `offline=True` menyediakan berita sintetis agar pipeline tetap bisa
    diuji tanpa jaringan. Return dict berisi df harian & jumlah artikel.
    """
    articles = collect_news(sources=sources, offline=offline)
    if not articles and offline:
        articles = _synthetic_articles()
    prov = provider or make_provider()

    scored = score_articles(articles, prov)
    daily = aggregate_daily(scored)
    safe = safe_sentiment_lag(daily, lag_days)

    stored = 0
    if store and not safe.empty:
        init_sentiment_db()
        stored = store_daily_scores(safe)

    return {
        "daily": safe,
        "n_articles": len(scored),
        "stored": stored,
        "provider": prov.name,
    }


def _synthetic_articles() -> List[NewsArticle]:
    """Artikel sintetis utk mode offline/test."""
    base = dt.datetime(2026, 8, 25, 10, 0, 0)
    return [
        NewsArticle("BBRI laba bersih naik 12% kuartal ini, rekomendasi beli", "", "x", "Synth", "id", base),
        NewsArticle("Market rally: saham menguat tajam", "", "x", "Synth", "en", base + dt.timedelta(days=1)),
        NewsArticle("Emiten merugi, saham anjlok dan di-downgrade", "", "x", "Synth", "id", base + dt.timedelta(days=2)),
    ]
