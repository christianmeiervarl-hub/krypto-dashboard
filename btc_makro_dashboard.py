import os
import re
import io
import json
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

BTC_ICON_B64 = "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"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE_DIR, "dashboard.html")
LOG_PATH = os.path.join(BASE_DIR, "prognose_log.csv")

TICKERS = {
    # Kern-Assets (Krypto & Rohstoffe)
    "BTC_EUR": "BTC-EUR",
    "BTC_USD": "BTC-USD",
    "ETH_EUR": "ETH-EUR",
    "ETH_USD": "ETH-USD",
    "SOL_EUR": "SOL-EUR",
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "OIL": "CL=F",

    # Krypto-Aktien (Institutioneller Vorlauf)
    "MSTR": "MSTR",
    "COIN": "COIN",
    "MARA": "MARA",
    "CLSK": "CLSK",

    # Vermögensverwalter & Krypto-ETFs
    "BLK": "BLK",
    "STT": "STT",
    "IBIT": "IBIT",
    "FBTC": "FBTC",
    "BITO": "BITO",

    # Großinvestoren, Private Equity & VC
    "BRK": "BRK-B",
    "BX": "BX",
    "KKR": "KKR",
    "APO": "APO",
    "CG": "CG",
    "SFTBY": "9984.T",

    # Globale Investment-, Verwahr- & Euro-Banken
    "JPM": "JPM",
    "GS": "GS",
    "MS": "MS",
    "BAC": "BAC",
    "C": "C",
    "UBS": "UBS",
    "BK": "BK",
    "DBK": "DBK.DE",
    "CBK": "CBK.DE",

    # Zentralbanken, Anleihen, Volatilität, Währungen & Wirtschaftsräume
    "VIX": "^VIX",
    "US10Y": "^TNX",
    "TLT": "TLT",
    "DXY": "DX-Y.NYB",
    "EURUSD": "EURUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DAX": "^GDAXI",
    "FTSE": "^FTSE",
    "HSI": "^HSI",
    "NIFTY": "^NSEI",

    # Marktinfrastruktur, Indexanbieter & Ratingagenturen
    "CME": "CME",
    "MSCI": "MSCI",
    "SPGI": "SPGI",
    "MCO": "MCO",
}

ACTOR_GROUPS = {
    "Krypto-Aktien (US Vorlauf)": ["MSTR", "COIN", "MARA", "CLSK"],
    "Asset Manager & ETFs": ["BLK", "STT", "IBIT", "FBTC", "BITO"],
    "Großinvestoren, PE & VC": ["BRK", "BX", "KKR", "APO", "CG", "SFTBY"],
    "Globale & Euro-Banken": ["JPM", "GS", "MS", "BAC", "C", "UBS", "BK", "DBK", "CBK"],
    "Wirtschaftsräume (Aktien)": ["SP500", "NASDAQ", "DAX", "FTSE", "HSI", "NIFTY"],
    "Edelmetalle & Rohstoffe": ["GOLD", "SILVER", "OIL"],
    "Marktinfrastruktur & Ratings": ["CME", "MSCI", "SPGI", "MCO"],
}

FEATURE_LABELS = {
    "DIST_200DMA": "Abstand 200-Tage-Linie",
    "DIST_50WMA": "Abstand 50-Wochen-Linie",
    "RSI_14": "RSI (14T Wilder)",
    "BB_WIDTH": "Bollinger-Squeeze (Vola)",
    "BTC_RET_7D": "BTC Momentum (7T)",
    "BTC_RET_30D": "BTC Momentum (30T)",
    "ETH_BTC_14D": "ETH/BTC Stärke (14T)",
    "IDX_CRYPTO_EQ": "Krypto-Aktien (MSTR/COIN)",
    "IDX_ASSET_MGR": "Asset Manager & ETFs",
    "IDX_PE_VC": "Großinvestoren / PE / VC",
    "IDX_BANKS": "Globale & Euro-Banken",
    "IDX_REGIONS": "Welt-Aktienmärkte",
    "IDX_METALS": "Gold, Silber & Öl",
    "NASDAQ_RET_30D": "US Tech-Risikoappetit (Nasdaq 30T)",
    "VIX_LVL": "Wall-Street Angst (VIX)",
    "REAL10Y_CHG_30D": "US-Realzins-Druck (30T)",
    "DXY_RET_30D": "US-Dollar-Index (DXY)",
    "STABLE_CHG_30D": "Stablecoin-Liquidität (30T)",
    "DEFI_TVL_30D": "Globales DeFi TVL (30T)",
    "NET_LIQ_CHG_30D": "Fed Net Liquidity (30T)",
    "NET_LIQ_LAG_45D": "Fed Net Liquidity (45T Lag)",
    "M2_YOY": "Fed M2-Geldmenge (YoY)",
    "HY_SPREAD": "US Kreditstress (High-Yield)",
    "NFCI_LVL": "Chicago Fed Finanzstress (NFCI)",
    "T10Y2Y_LVL": "US-Zinskurve (10J - 2J)",
    "BREAKEVEN_10Y": "US-Inflationserwartung (10J)",
}

HORIZONS = [
    ("1 Tag", 1, "Extrem hoch (Rauschen)"),
    ("2 Tage", 2, "Extrem hoch (Rauschen)"),
    ("3 Tage", 3, "Sehr hoch (Event-Risiko)"),
    ("7 Tage", 7, "Hoch"),
    ("14 Tage", 14, "Mittel-Hoch"),
    ("4 Wochen", 28, "Mittel"),
    ("6 Wochen", 42, "Mittel"),
    ("8 Wochen", 56, "Mittel-Niedrig"),
    ("10 Wochen", 70, "Trend-Indikator"),
    ("12 Wochen", 84, "Trend-Indikator"),
]

DE_EXPERT_FEEDS = [
    ("Blocktrainer.de", "https://www.blocktrainer.de/feed/"),
    ("BTC-ECHO", "https://www.btc-echo.de/feed/"),
    ("Bitcoin2Go", "https://www.bitcoin2go.de/feed/"),
]

INTL_RSS_FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Bitcoin Magazine", "https://bitcoinmagazine.com/.rss/full/"),
]

CENTRAL_BANK_FEEDS = [
    ("US Federal Reserve (Geldpolitik)", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("EZB Pressemitteilungen", "https://www.ecb.europa.eu/rss/press.html"),
]


def fmt_de(val, decimals: int = 0, suffix: str = "") -> str:
    """Formatiert Zahlen sauber nach deutschem Standard (z.B. 82.450 € oder +3,4 %)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    s = f"{float(val):,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{s}{suffix}"


def fmt_de_signed(val, decimals: int = 1, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "n/a"
    v = float(val)
    sign = "+" if v >= 0 else ""
    return f"{sign}{fmt_de(v, decimals, suffix)}"


def calc_rsi_wilder(series: pd.Series, period: int = 14) -> pd.Series:
    """Berechnet den exakten Wilder-RSI (identisch zu TradingView & Börsen-Charts)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def fetch_yahoo_ohlc(key: str, symbol: str, range_str: str = "3y") -> tuple:
    enc = urllib.parse.quote(symbol, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range={range_str}&interval=1d"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=14) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        result = data.get("chart", {}).get("result")
        if not result:
            return key, None, None, None
        res0 = result[0]
        timestamps = res0.get("timestamp", [])
        quotes = res0.get("indicators", {}).get("quote", [{}])[0]
        closes = quotes.get("close", [])
        highs = quotes.get("high", [])
        lows = quotes.get("low", [])
        if not timestamps or not closes:
            return key, None, None, None
        dates = pd.to_datetime(timestamps, unit="s").normalize()
        s_close = pd.Series(closes, index=dates, dtype=float).dropna().groupby(level=0).last().sort_index()
        s_high = pd.Series(highs, index=dates, dtype=float).dropna().groupby(level=0).max().sort_index() if highs else s_close
        s_low = pd.Series(lows, index=dates, dtype=float).dropna().groupby(level=0).min().sort_index() if lows else s_close
        return key, s_close, s_high, s_low
    except Exception:
        return key, None, None, None


def fetch_fred_series(series_id: str, calendar_index: pd.DatetimeIndex) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            text = resp.read().decode("utf-8")
        fred_df = pd.read_csv(io.StringIO(text), na_values=["."])
        date_col, val_col = fred_df.columns[0], fred_df.columns[1]
        fred_df[date_col] = pd.to_datetime(fred_df[date_col])
        s = pd.to_numeric(fred_df[val_col], errors="coerce").dropna()
        s.index = fred_df.loc[s.index, date_col]
        return s.reindex(calendar_index, method="ffill").bfill()
    except Exception as e:
        print(f"Hinweis FRED ({series_id}): {e}")
        return pd.Series(index=calendar_index, dtype=float)


def fetch_hash_ribbons() -> dict:
    url = "https://api.blockchain.info/charts/hash-rate?timespan=180days&format=json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vals = data.get("values", [])
        if len(vals) < 65:
            return {"status": "n/a", "sma30": None, "sma60": None, "signal": "warn"}
        s = pd.Series([float(v["y"]) for v in vals])
        sma30 = float(s.rolling(30).mean().iloc[-1])
        sma60 = float(s.rolling(60).mean().iloc[-1])
        sma30_prev = float(s.rolling(30).mean().iloc[-5])
        sma60_prev = float(s.rolling(60).mean().iloc[-5])
        if sma30 > sma60 and sma30_prev <= sma60_prev:
            status, sig = "KAUFSIGNAL (Kapitulation beendet)", "good"
        elif sma30 > sma60:
            status, sig = "GESUND (Miner-Wachstum)", "good"
        else:
            status, sig = "MINER-KAPITULATION (Stress)", "bad"
        return {"status": status, "sma30": round(sma30 / 1e6, 1), "sma60": round(sma60 / 1e6, 1), "signal": sig}
    except Exception:
        return {"status": "n/a", "sma30": None, "sma60": None, "signal": "warn"}


def fetch_blockchain_fundamentals() -> dict:
    """Lädt aktive Bitcoin-Adressen & Miner-Umsatz (90 Tage) über Blockchain.info."""
    res = {
        "active_addr_now": None,
        "active_addr_chg30": None,
        "miner_rev_mio": None,
        "miner_rev_chg30": None,
        "ok": False,
    }
    try:
        req = urllib.request.Request(
            "https://api.blockchain.info/charts/n-unique-addresses?timespan=90days&format=json",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            vals = json.loads(resp.read().decode("utf-8")).get("values", [])
        if len(vals) >= 35:
            s = pd.Series([float(v["y"]) for v in vals])
            cur7 = float(s.tail(7).mean())
            prev30 = float(s.iloc[-37:-30].mean())
            res["active_addr_now"] = round(cur7, 0)
            res["active_addr_chg30"] = round((cur7 / max(prev30, 1.0) - 1.0) * 100.0, 1)
            res["ok"] = True
    except Exception:
        pass

    try:
        req = urllib.request.Request(
            "https://api.blockchain.info/charts/miners-revenue?timespan=90days&format=json",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            vals = json.loads(resp.read().decode("utf-8")).get("values", [])
        if len(vals) >= 35:
            s = pd.Series([float(v["y"]) for v in vals])
            cur7 = float(s.tail(7).mean())
            prev30 = float(s.iloc[-37:-30].mean())
            res["miner_rev_mio"] = round(cur7 / 1e6, 2)
            res["miner_rev_chg30"] = round((cur7 / max(prev30, 1.0) - 1.0) * 100.0, 1)
            res["ok"] = True
    except Exception:
        pass
    return res


def fetch_lightning_stats() -> dict:
    """Lädt öffentliche Bitcoin Lightning-Network Kapazität & Nodes über Mempool.space."""
    res = {"btc_capacity": None, "node_count": None, "channel_count": None, "ok": False}
    try:
        req = urllib.request.Request(
            "https://mempool.space/api/v1/lightning/statistics/latest",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=9) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        latest = d.get("latest", d)
        cap_sat = latest.get("total_capacity")
        if cap_sat is not None:
            res["btc_capacity"] = round(float(cap_sat) / 1e8, 0)
        res["node_count"] = latest.get("node_count")
        res["channel_count"] = latest.get("channel_count")
        res["ok"] = res["btc_capacity"] is not None
    except Exception:
        pass
    return res


def fetch_defi_tvl(calendar_index: pd.DatetimeIndex) -> tuple:
    """Lädt globales DeFi TVL (Zeitreihe) & Ethereum TVL über DeFiLlama."""
    global_series = pd.Series(index=calendar_index, dtype=float)
    info = {
        "global_tvl_mrd": None,
        "global_chg30": None,
        "eth_tvl_mrd": None,
        "eth_chg30": None,
        "ok": False,
    }
    try:
        req = urllib.request.Request("https://api.llama.fi/v2/historicalChainTvl", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = {}
        for item in data:
            ts, tvl = item.get("date"), item.get("tvl")
            if ts is not None and tvl is not None:
                rows[pd.to_datetime(int(ts), unit="s").normalize()] = float(tvl)
        if rows:
            s = pd.Series(rows).sort_index()
            global_series = s.reindex(calendar_index).ffill().bfill()
            cur = float(s.iloc[-1])
            prev = float(s.iloc[-31]) if len(s) > 31 else cur
            info["global_tvl_mrd"] = round(cur / 1e9, 2)
            info["global_chg30"] = round((cur / max(prev, 1.0) - 1.0) * 100.0, 1)
            info["ok"] = True
    except Exception:
        pass

    try:
        req = urllib.request.Request("https://api.llama.fi/v2/historicalChainTvl/Ethereum", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if len(data) > 31:
            cur = float(data[-1]["tvl"])
            prev = float(data[-31]["tvl"])
            info["eth_tvl_mrd"] = round(cur / 1e9, 2)
            info["eth_chg30"] = round((cur / max(prev, 1.0) - 1.0) * 100.0, 1)
            info["ok"] = True
    except Exception:
        pass
    return global_series, info


def fetch_global_crypto_dominance() -> dict:
    url = "https://api.coingecko.com/api/v3/global"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8")).get("data", {})
        mcap_pct = data.get("market_cap_percentage", {})
        total_mcap_eur = data.get("total_market_cap", {}).get("eur")
        return {
            "btc_dom": round(float(mcap_pct.get("btc", 0.0)), 2) if "btc" in mcap_pct else None,
            "eth_dom": round(float(mcap_pct.get("eth", 0.0)), 2) if "eth" in mcap_pct else None,
            "total_mcap_eur": float(total_mcap_eur) if total_mcap_eur else None,
        }
    except Exception:
        return {"btc_dom": None, "eth_dom": None, "total_mcap_eur": None}


def fetch_derivatives_info() -> dict:
    info = {"btc_fr": None, "btc_ann": None, "btc_oi_mrd": None, "eth_fr": None, "source": "n/a"}
    try:
        req = urllib.request.Request("https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        rate = float(d["data"][0]["fundingRate"]) * 100.0
        info["btc_fr"] = round(rate, 4)
        info["btc_ann"] = round(rate * 3 * 365, 1)
        info["source"] = "OKX"
    except Exception:
        try:
            req = urllib.request.Request("https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            rate = float(d["lastFundingRate"]) * 100.0
            info["btc_fr"] = round(rate, 4)
            info["btc_ann"] = round(rate * 3 * 365, 1)
            info["source"] = "Binance"
        except Exception:
            pass

    try:
        req = urllib.request.Request("https://www.okx.com/api/v5/public/funding-rate?instId=ETH-USDT-SWAP", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        info["eth_fr"] = round(float(d["data"][0]["fundingRate"]) * 100.0, 4)
    except Exception:
        pass

    try:
        req = urllib.request.Request("https://www.okx.com/api/v5/public/open-interest?instType=SWAP&uly=BTC-USDT", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        oi_usd = float(d["data"][0].get("oiUsd", 0.0))
        if oi_usd > 0:
            info["btc_oi_mrd"] = round(oi_usd / 1e9, 2)
    except Exception:
        pass
    return info


def fetch_mempool_onchain() -> dict:
    info = {"fee_fast": None, "fee_half": None, "diff_change": None, "diff_progress": None}
    try:
        req = urllib.request.Request("https://mempool.space/api/v1/fees/recommended", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            fees = json.loads(resp.read().decode("utf-8"))
            info["fee_fast"] = fees.get("fastestFee")
            info["fee_half"] = fees.get("halfHourFee")
    except Exception:
        pass
    try:
        req = urllib.request.Request("https://mempool.space/api/v1/difficulty-adjustment", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            diff = json.loads(resp.read().decode("utf-8"))
            info["diff_change"] = round(float(diff.get("difficultyChange", 0.0)), 2)
            info["diff_progress"] = round(float(diff.get("progressPercent", 0.0)), 1)
    except Exception:
        pass
    return info


def fetch_stablecoin_mcap(calendar_index: pd.DatetimeIndex) -> pd.Series:
    url = "https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = []
        for item in data:
            ts = item.get("date")
            val = item.get("totalCirculatingUSD", {}).get("peggedUSD")
            if ts is not None and val is not None:
                dt = pd.to_datetime(int(ts), unit="s").normalize()
                rows.append((dt, float(val)))
        if not rows:
            return pd.Series(index=calendar_index, dtype=float)
        s = pd.Series(dict(rows)).groupby(level=0).last().sort_index()
        return s.reindex(calendar_index).ffill().bfill()
    except Exception:
        return pd.Series(index=calendar_index, dtype=float)


def fetch_fear_and_greed() -> dict:
    """Lädt den Fear & Greed Index inklusive 30-Tage-Historie für Trend-Analyse."""
    url = "https://api.alternative.me/fng/?limit=30"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8")).get("data", [])
        if not data:
            return {"value": None, "label": "n/a", "avg7": None, "avg30": None, "hist_labels": [], "hist_vals": []}
        item = data[0]
        rev = list(reversed(data))
        vals = [int(x["value"]) for x in rev]
        labels = [datetime.fromtimestamp(int(x["timestamp"])).strftime("%d.%m.") for x in rev]
        return {
            "value": int(item["value"]),
            "label": str(item["value_classification"]),
            "avg7": round(float(np.mean(vals[-7:])), 1),
            "avg30": round(float(np.mean(vals)), 1),
            "hist_labels": labels,
            "hist_vals": vals,
        }
    except Exception:
        return {"value": None, "label": "n/a", "avg7": None, "avg30": None, "hist_labels": [], "hist_vals": []}


def fetch_rss_list(feed_list: list, per_feed: int = 4, max_items: int = 6) -> list:
    pos_words = ["surge", "rally", "inflow", "approve", "bull", "gain", "record", "adoption", "cut", "rise", "rekord", "zufluss", "steigt", "chance", "bullisch", "senkt"]
    neg_words = ["crash", "drop", "outflow", "fear", "panic", "hack", "ban", "hike", "fall", "plunge", "sell-off", "absturz", "panik", "abfluss", "fällt", "warnung", "krise", "erhöht"]
    items = []
    for source, url in feed_list:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=9) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            nodes = root.findall(".//item") or root.findall(".//{http://www.w3.org/2005/Atom}entry")
            for item in nodes[:per_feed]:
                title = (item.findtext("title") or item.findtext("{http://www.w3.org/2005/Atom}title") or "").strip()
                link = (item.findtext("link") or "").strip()
                if not link:
                    link_el = item.find("{http://www.w3.org/2005/Atom}link")
                    link = link_el.attrib.get("href", "#") if link_el is not None else "#"
                if not title:
                    continue
                t_low = title.lower()
                p_cnt = sum(1 for w in pos_words if w in t_low)
                n_cnt = sum(1 for w in neg_words if w in t_low)
                if n_cnt > p_cnt:
                    mood, m_color = "Negativ", "#ef4444"
                elif p_cnt > n_cnt:
                    mood, m_color = "Positiv", "#22c55e"
                else:
                    mood, m_color = "Info", "#38bdf8"
                items.append({"source": source, "title": title, "link": link, "mood": mood, "color": m_color})
        except Exception as e:
            print(f"Hinweis RSS ({source}): {e}")
    return items[:max_items]


MACRO_EVENTS = [
    ("2026-12-10", "US-Inflation (CPI)", "USA", "Hohe Volatilität bei BTC/Aktien möglich"),
    ("2026-12-16", "Fed Zinsentscheid (FOMC)", "USA", "Leitzins & Pressekonferenz der US-Notenbank"),
    ("2026-12-17", "EZB Zinsentscheid", "Eurozone", "Leitzinsentscheid der Europäischen Zentralbank"),
    ("2027-01-13", "US-Inflation (CPI)", "USA", "Monatliche US-Verbraucherpreisdaten"),
    ("2027-01-27", "Fed Zinsentscheid (FOMC)", "USA", "Erster FOMC-Termin 2027"),
    ("2027-02-04", "EZB Zinsentscheid", "Eurozone", "Geldpolitische Sitzung der EZB"),
    ("2027-02-10", "US-Inflation (CPI)", "USA", "Monatliche US-Verbraucherpreisdaten"),
    ("2027-03-10", "US-Inflation (CPI)", "USA", "Monatliche US-Verbraucherpreisdaten"),
    ("2027-03-17", "Fed Zinsentscheid (FOMC)", "USA", "Zinsentscheid inkl. neuer Wirtschaftsprognosen"),
    ("2027-03-18", "EZB Zinsentscheid", "Eurozone", "Geldpolitische Sitzung der EZB"),
    ("2027-04-14", "US-Inflation (CPI)", "USA", "Monatliche US-Verbraucherpreisdaten"),
    ("2027-04-28", "Fed Zinsentscheid (FOMC)", "USA", "Leitzinsentscheid der US-Notenbank"),
    ("2027-04-29", "EZB Zinsentscheid", "Eurozone", "Geldpolitische Sitzung der EZB"),
    ("2027-05-12", "US-Inflation (CPI)", "USA", "Monatliche US-Verbraucherpreisdaten"),
    ("2027-06-10", "EZB Zinsentscheid", "Eurozone", "Geldpolitische Sitzung der EZB"),
    ("2027-06-16", "Fed Zinsentscheid (FOMC)", "USA", "Zinsentscheid inkl. Dot-Plot"),
    ("2027-07-28", "Fed Zinsentscheid (FOMC)", "USA", "Leitzinsentscheid der US-Notenbank"),
    ("2027-09-15", "Fed Zinsentscheid (FOMC)", "USA", "Zinsentscheid inkl. Prognosen"),
    ("2027-10-27", "Fed Zinsentscheid (FOMC)", "USA", "Leitzinsentscheid der US-Notenbank"),
    ("2027-12-15", "Fed Zinsentscheid (FOMC)", "USA", "Jahresend-Zinsentscheid der Fed"),
]


def get_upcoming_macro_events(limit: int = 4) -> list:
    today = date.today()
    upcoming = []
    for dt_str, title, region, desc in MACRO_EVENTS:
        ev_date = datetime.strptime(dt_str, "%Y-%m-%d").date()
        delta = (ev_date - today).days
        if delta >= 0:
            if delta == 0:
                cd_str, cd_col = "HEUTE", "#ef4444"
            elif delta == 1:
                cd_str, cd_col = "MORGEN", "#f59e0b"
            elif delta <= 5:
                cd_str, cd_col = f"in {delta} Tagen", "#f59e0b"
            else:
                cd_str, cd_col = f"in {delta} Tagen", "#38bdf8"
            upcoming.append({
                "date_de": ev_date.strftime("%d.%m.%Y"),
                "title": title,
                "region": region,
                "desc": desc,
                "days": delta,
                "cd_str": cd_str,
                "cd_col": cd_col,
            })
    return upcoming[:limit]


def get_halving_cycle_info() -> dict:
    last_halving = date(2024, 4, 20)
    est_next_halving = date(2028, 4, 15)
    today = date.today()
    days_since = max(0, (today - last_halving).days)
    total_days = (est_next_halving - last_halving).days
    pct = min(100.0, max(0.0, (days_since / total_days) * 100.0))
    return {"days_since": days_since, "days_left": max(0, (est_next_halving - today).days), "pct": round(pct, 1)}


def calc_power_law(btc_eur: float, eurusd: float) -> dict:
    """Bitcoin Power-Law Langfrist-Korridor seit Genesis-Block (03.01.2009)."""
    days = (date.today() - date(2009, 1, 3)).days
    fair_usd = (10 ** -17.0159) * (days ** 5.82)
    rate = eurusd if (eurusd and eurusd > 0.5) else 1.08
    fair_eur = fair_usd / rate
    support_eur = fair_eur * 0.42
    top_eur = fair_eur * 3.00
    diff_pct = (btc_eur / fair_eur - 1.0) * 100.0
    pos = (np.log(max(btc_eur, 1.0)) - np.log(support_eur)) / max(np.log(top_eur) - np.log(support_eur), 1e-6) * 100.0
    pos = round(float(np.clip(pos, 0, 100)), 0)

    if btc_eur <= fair_eur * 0.65:
        zone, z_color = "STARKE UNTERBEWERTUNG (Boden-Zone)", "#22c55e"
    elif btc_eur <= fair_eur * 1.15:
        zone, z_color = "FAIRER LANGFRIST-KORRIDOR", "#84cc16"
    elif btc_eur <= fair_eur * 2.00:
        zone, z_color = "ERHÖHTE BEWERTUNG (Bullen-Phase)", "#eab308"
    else:
        zone, z_color = "BLASEN-ZONE (Historisch stark überhitzt)", "#ef4444"

    return {
        "days": days,
        "support_eur": round(support_eur, 0),
        "fair_eur": round(fair_eur, 0),
        "top_eur": round(top_eur, 0),
        "diff_pct": round(diff_pct, 1),
        "pos_pct": pos,
        "zone": zone,
        "color": z_color,
    }


def calc_zoom_out_3y(df: pd.DataFrame) -> list:
    items = [
        ("Bitcoin (BTC €)", "BTC_EUR", "#f59e0b"),
        ("Ethereum (ETH €)", "ETH_EUR", "#38bdf8"),
        ("Gold (COMEX)", "GOLD", "#eab308"),
        ("S&P 500 (US-Aktien)", "SP500", "#a855f7"),
    ]
    sub = df.tail(1095)
    out = []
    for label, col, col_hex in items:
        if col in sub.columns and sub[col].notna().sum() > 200:
            s = sub[col].dropna()
            ret = (float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) * 100.0
            out.append({"label": label, "ret": round(ret, 1), "color": col_hex})
    return out


def fetch_all_data():
    print(f"Lade {len(TICKERS)} globale Markt- & Krypto-Quellen (inkl. OHLC Hoch/Tief & 5J Historie)...")
    close_dict, high_dict, low_dict = {}, {}, {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [
            ex.submit(fetch_yahoo_ohlc, k, sym, "5y" if k in ("BTC_EUR", "ETH_EUR") else "3y")
            for k, sym in TICKERS.items()
        ]
        for fut in as_completed(futures):
            k, sc, sh, sl = fut.result()
            if sc is not None and not sc.empty:
                close_dict[k] = sc
                if k in ("BTC_EUR", "ETH_EUR"):
                    high_dict[k] = sh
                    low_dict[k] = sl

    if "BTC_EUR" not in close_dict:
        raise RuntimeError("BTC-EUR Daten konnten nicht geladen werden. Bitte Internetverbindung prüfen.")

    btc_idx = close_dict["BTC_EUR"].index
    df = pd.DataFrame(index=btc_idx)
    for k, s in close_dict.items():
        df[k] = s.reindex(btc_idx).ffill().bfill()

    ohlc = {}
    for asset in ("BTC_EUR", "ETH_EUR"):
        if asset in close_dict:
            ohlc[asset] = pd.DataFrame({
                "close": close_dict[asset].reindex(btc_idx).ffill().bfill(),
                "high": high_dict[asset].reindex(btc_idx).ffill().bfill(),
                "low": low_dict[asset].reindex(btc_idx).ffill().bfill(),
            })

    print(f"{len(close_dict)}/{len(TICKERS)} Marktquellen erfolgreich geladen.")
    print("Lade amtliche Fed-Daten (Net Liquidity, Realzins, M2, Zinskurve, NFCI, Inflationserwartung, SOFR)...")
    fred_ids = {
        "FRED_M2": "M2SL",
        "FRED_DFF": "DFF",
        "FRED_T10Y2Y": "T10Y2Y",
        "FRED_HY": "BAMLH0A0HYM2",
        "FRED_REAL10Y": "DFII10",
        "FRED_T10YIE": "T10YIE",
        "FRED_NFCI": "NFCI",
        "FRED_SOFR": "SOFR",
        "FRED_WALCL": "WALCL",
        "FRED_TGA": "WTREGEN",
        "FRED_RRP": "RRPONTSYD",
    }
    fred_results = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_fred_series, sid, df.index): col for col, sid in fred_ids.items()}
        for fut in as_completed(futs):
            fred_results[futs[fut]] = fut.result()

    for col in ("FRED_M2", "FRED_DFF", "FRED_T10Y2Y", "FRED_HY", "FRED_REAL10Y", "FRED_T10YIE", "FRED_NFCI", "FRED_SOFR"):
        df[col] = fred_results[col]

    walcl = fred_results["FRED_WALCL"]
    tga = fred_results["FRED_TGA"]
    rrp = fred_results["FRED_RRP"] * 1000.0
    if walcl.notna().sum() > 100:
        df["FED_NET_LIQ"] = (walcl - tga.fillna(0) - rrp.fillna(0)) / 1e6
    else:
        df["FED_NET_LIQ"] = np.nan

    print("Lade Stablecoin- & DeFi-TVL-Liquiditätsdaten (DeFiLlama)...")
    df["STABLE_USD"] = fetch_stablecoin_mcap(df.index)
    defi_series, defi_info = fetch_defi_tvl(df.index)
    df["DEFI_TVL"] = defi_series

    health = {
        "yahoo_loaded": len(close_dict),
        "yahoo_total": len(TICKERS),
        "fred_ok": sum(1 for k, s in fred_results.items() if s.notna().sum() > 20),
        "fred_total": len(fred_ids),
        "stable_ok": bool(df["STABLE_USD"].notna().sum() > 20),
        "defi_ok": defi_info["ok"],
    }
    return df, ohlc, defi_info, health


def calc_price_extremes(ohlc_df: pd.DataFrame) -> list:
    cur = float(ohlc_df["close"].iloc[-1])
    periods = [
        ("Heute (24h)", 1),
        ("7 Tage (Woche)", 7),
        ("30 Tage (Monat)", 30),
        ("365 Tage (1 Jahr)", 365),
        ("5 Jahre (Zyklus)", len(ohlc_df)),
    ]
    rows = []
    for label, n in periods:
        sub = ohlc_df.tail(n)
        hi = float(sub["high"].max())
        lo = float(sub["low"].min())
        dist_hi = (cur / hi - 1.0) * 100.0 if hi > 0 else 0.0
        dist_lo = (cur / lo - 1.0) * 100.0 if lo > 0 else 0.0
        pos_pct = ((cur - lo) / max(hi - lo, 1e-9)) * 100.0
        rows.append({
            "label": label, "low": lo, "high": hi,
            "dist_hi": round(dist_hi, 1), "dist_lo": round(dist_lo, 1),
            "pos_pct": round(float(np.clip(pos_pct, 0, 100)), 0),
        })
    return rows


def group_return_30d(df: pd.DataFrame, keys: list) -> pd.Series:
    valid = [k for k in keys if k in df.columns and df[k].notna().sum() > 35]
    if not valid:
        return pd.Series(0.0, index=df.index)
    return pd.DataFrame({k: df[k].pct_change(30) * 100.0 for k in valid}).mean(axis=1).fillna(0.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    btc = df["BTC_EUR"]

    feat["SMA_200"] = btc.rolling(200).mean()
    feat["MAYER_MULTIPLE"] = btc / feat["SMA_200"]
    feat["DIST_200DMA"] = (feat["MAYER_MULTIPLE"] - 1.0) * 100.0

    btc_weekly = btc.resample("W-SUN").last()
    feat["WMA_50"] = btc_weekly.rolling(50).mean().reindex(df.index).ffill()
    feat["DIST_50WMA"] = (btc / feat["WMA_50"] - 1.0) * 100.0
    feat["WMA_200"] = btc_weekly.rolling(200, min_periods=120).mean().reindex(df.index).ffill()
    feat["DIST_200WMA"] = (btc / feat["WMA_200"] - 1.0) * 100.0

    sma20 = btc.rolling(20).mean()
    std20 = btc.rolling(20).std()
    feat["BB_WIDTH"] = ((4.0 * std20) / sma20.replace(0, np.nan)) * 100.0

    feat["RSI_14"] = calc_rsi_wilder(btc, 14)
    feat["BTC_RET_7D"] = btc.pct_change(7) * 100.0
    feat["BTC_RET_30D"] = btc.pct_change(30) * 100.0

    if "ETH_EUR" in df:
        eth = df["ETH_EUR"]
        feat["ETH_SMA_200"] = eth.rolling(200).mean()
        eth_weekly = eth.resample("W-SUN").last()
        feat["ETH_WMA_50"] = eth_weekly.rolling(50).mean().reindex(df.index).ffill()
        feat["ETH_WMA_200"] = eth_weekly.rolling(200, min_periods=120).mean().reindex(df.index).ffill()
        feat["ETH_MAYER"] = eth / feat["ETH_SMA_200"]
        feat["ETH_RSI_14"] = calc_rsi_wilder(eth, 14)
        feat["ETH_BTC_RATIO"] = eth / btc
        feat["ETH_BTC_14D"] = feat["ETH_BTC_RATIO"].pct_change(14) * 100.0
    else:
        feat["ETH_SMA_200"], feat["ETH_WMA_50"], feat["ETH_WMA_200"] = np.nan, np.nan, np.nan
        feat["ETH_MAYER"], feat["ETH_RSI_14"], feat["ETH_BTC_RATIO"], feat["ETH_BTC_14D"] = 1.0, 50.0, 0.0, 0.0

    feat["VOL_30D"] = btc.pct_change().rolling(30).std() * np.sqrt(365) * 100.0
    rolling_high = btc.rolling(365, min_periods=30).max()
    feat["DRAWDOWN_365"] = (btc / rolling_high - 1.0) * 100.0

    feat["IDX_CRYPTO_EQ"] = group_return_30d(df, ACTOR_GROUPS["Krypto-Aktien (US Vorlauf)"])
    feat["IDX_ASSET_MGR"] = group_return_30d(df, ACTOR_GROUPS["Asset Manager & ETFs"])
    feat["IDX_PE_VC"] = group_return_30d(df, ACTOR_GROUPS["Großinvestoren, PE & VC"])
    feat["IDX_BANKS"] = group_return_30d(df, ACTOR_GROUPS["Globale & Euro-Banken"])
    feat["IDX_REGIONS"] = group_return_30d(df, ACTOR_GROUPS["Wirtschaftsräume (Aktien)"])
    feat["IDX_METALS"] = group_return_30d(df, ACTOR_GROUPS["Edelmetalle & Rohstoffe"])
    feat["IDX_INFRA"] = group_return_30d(df, ACTOR_GROUPS["Marktinfrastruktur & Ratings"])
    feat["NASDAQ_RET_30D"] = df["NASDAQ"].pct_change(30).fillna(0.0) * 100.0 if "NASDAQ" in df else 0.0

    feat["VIX_LVL"] = df["VIX"].fillna(18.0) if "VIX" in df else 18.0
    feat["REAL10Y_CHG_30D"] = df["FRED_REAL10Y"].diff(30).fillna(0.0) if "FRED_REAL10Y" in df else 0.0
    feat["DXY_RET_30D"] = df["DXY"].pct_change(30).fillna(0.0) * 100.0 if "DXY" in df else 0.0
    feat["STABLE_CHG_30D"] = (
        df["STABLE_USD"].pct_change(30).fillna(0.0) * 100.0
        if "STABLE_USD" in df and df["STABLE_USD"].notna().sum() > 40 else 0.0
    )
    feat["DEFI_TVL_30D"] = (
        df["DEFI_TVL"].pct_change(30).fillna(0.0) * 100.0
        if "DEFI_TVL" in df and df["DEFI_TVL"].notna().sum() > 40 else 0.0
    )
    feat["NET_LIQ_CHG_30D"] = (
        df["FED_NET_LIQ"].pct_change(30).fillna(0.0) * 100.0
        if "FED_NET_LIQ" in df and df["FED_NET_LIQ"].notna().sum() > 40 else 0.0
    )
    feat["NET_LIQ_LAG_45D"] = feat["NET_LIQ_CHG_30D"].shift(45).fillna(0.0)
    feat["M2_YOY"] = (
        df["FRED_M2"].pct_change(365).fillna(0.0) * 100.0
        if "FRED_M2" in df and df["FRED_M2"].notna().sum() > 370 else 0.0
    )
    feat["HY_SPREAD"] = df["FRED_HY"].fillna(4.0) if "FRED_HY" in df else 4.0
    feat["NFCI_LVL"] = df["FRED_NFCI"].fillna(0.0) if "FRED_NFCI" in df else 0.0
    feat["T10Y2Y_LVL"] = df["FRED_T10Y2Y"].fillna(0.2) if "FRED_T10Y2Y" in df else 0.2
    feat["BREAKEVEN_10Y"] = df["FRED_T10YIE"].fillna(2.3) if "FRED_T10YIE" in df else 2.3
    return feat


def _ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 25.0):
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0
    X_tr_s = (X_tr - mean) / std
    X_te_s = (X_te - mean) / std
    A = X_tr_s.T @ X_tr_s + alpha * np.eye(X_tr_s.shape[1])
    w = np.linalg.solve(A, X_tr_s.T @ (y_tr - y_tr.mean()))
    return y_tr.mean() + X_te_s @ w, np.abs(w)


def train_and_predict_asset(df: pd.DataFrame, feat: pd.DataFrame, target_col: str, horizons_list: list):
    """3-fach KI-Ensemble mit sauberem Purge-Gap im Backtest und Modell-Konsens-Analyse."""
    df_t = df.tail(1095)
    feat_t = feat.tail(1095)
    feature_cols = list(FEATURE_LABELS.keys())
    clean_X = feat_t[feature_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    latest_X = clean_X.iloc[[-1]]
    current_price = float(df_t[target_col].iloc[-1])

    predictions, top_drivers = [], []
    for label, days, risk_note in horizons_list:
        target = (df_t[target_col].shift(-days) / df_t[target_col] - 1.0) * 100.0
        train_df = clean_X.copy()
        train_df["TARGET"] = target
        train_df = train_df.dropna()

        if len(train_df) < 140:
            pred_pct, p25, p75, prob_up, bt_acc = 0.0, 0.0, 0.0, 50.0, None
            rf_p, gb_p, et_p, consensus = 0.0, 0.0, 0.0, 50.0
        elif HAS_SKLEARN:
            test_len = 100
            split_idx = max(80, len(train_df) - test_len)
            purge_end = max(60, split_idx - days)
            bt_tr, bt_te = train_df.iloc[:purge_end], train_df.iloc[split_idx:]

            bt_rf = RandomForestRegressor(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)
            bt_gb = GradientBoostingRegressor(n_estimators=70, max_depth=3, learning_rate=0.05, random_state=42)
            bt_et = ExtraTreesRegressor(n_estimators=80, max_depth=7, min_samples_leaf=5, random_state=42, n_jobs=-1)
            bt_rf.fit(bt_tr[feature_cols], bt_tr["TARGET"])
            bt_gb.fit(bt_tr[feature_cols], bt_tr["TARGET"])
            bt_et.fit(bt_tr[feature_cols], bt_tr["TARGET"])
            bt_preds = (bt_rf.predict(bt_te[feature_cols]) + bt_gb.predict(bt_te[feature_cols]) + bt_et.predict(bt_te[feature_cols])) / 3.0
            bt_acc = round(float(np.mean((bt_preds > 0) == (bt_te["TARGET"].values > 0)) * 100.0), 0)

            rf = RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)
            gb = GradientBoostingRegressor(n_estimators=90, max_depth=3, learning_rate=0.05, random_state=42)
            et = ExtraTreesRegressor(n_estimators=120, max_depth=7, min_samples_leaf=5, random_state=42, n_jobs=-1)
            rf.fit(train_df[feature_cols], train_df["TARGET"])
            gb.fit(train_df[feature_cols], train_df["TARGET"])
            et.fit(train_df[feature_cols], train_df["TARGET"])

            rf_trees = np.array([t.predict(latest_X.values)[0] for t in rf.estimators_])
            et_trees = np.array([t.predict(latest_X.values)[0] for t in et.estimators_])
            all_trees = np.concatenate([rf_trees, et_trees])
            rf_p = float(np.mean(rf_trees))
            gb_p = float(gb.predict(latest_X)[0])
            et_p = float(np.mean(et_trees))

            pred_pct = 0.35 * rf_p + 0.35 * gb_p + 0.30 * et_p
            p25 = float(np.percentile(all_trees, 25))
            p75 = float(np.percentile(all_trees, 75))
            prob_up = float(np.mean(all_trees > 0) * 100.0)

            # Modell-Konsens: Richtungsübereinstimmung + geringe Streuung zwischen RF, GBR, ET
            signs = [1 if x >= 0 else -1 for x in (rf_p, gb_p, et_p)]
            same_dir = 100.0 if abs(sum(signs)) == 3 else 55.0
            spread = float(np.std([rf_p, gb_p, et_p]))
            spread_penalty = min(40.0, spread * 3.0)
            consensus = float(np.clip(same_dir - spread_penalty, 15.0, 98.0))

            if days == 28:
                comb_imp = (rf.feature_importances_ + gb.feature_importances_ + et.feature_importances_) / 3.0
                imps = sorted(zip(feature_cols, comb_imp), key=lambda x: x[1], reverse=True)[:8]
                top_drivers = [{"label": FEATURE_LABELS[k], "pct": round(float(v) * 100.0, 1)} for k, v in imps]
        else:
            test_len = 100
            split_idx = max(80, len(train_df) - test_len)
            purge_end = max(60, split_idx - days)
            bt_tr, bt_te = train_df.iloc[:purge_end], train_df.iloc[split_idx:]
            bt_preds, _ = _ridge_fit_predict(bt_tr[feature_cols].values, bt_tr["TARGET"].values, bt_te[feature_cols].values)
            bt_acc = round(float(np.mean((bt_preds > 0) == (bt_te["TARGET"].values > 0)) * 100.0), 0)
            full_pred, weights = _ridge_fit_predict(train_df[feature_cols].values, train_df["TARGET"].values, latest_X[feature_cols].values)
            pred_pct = float(np.clip(full_pred[0], -50.0, 80.0))
            rf_p, gb_p, et_p = pred_pct, pred_pct, pred_pct
            resid_std = float(np.std(bt_te["TARGET"].values - bt_preds))
            p25, p75 = pred_pct - 0.67 * resid_std, pred_pct + 0.67 * resid_std
            prob_up = float(np.clip(50.0 + (pred_pct / max(resid_std, 1.0)) * 25.0, 5.0, 95.0))
            consensus = 65.0
            if days == 28:
                w_norm = weights / max(weights.sum(), 1e-9)
                imps = sorted(zip(feature_cols, w_norm), key=lambda x: x[1], reverse=True)[:8]
                top_drivers = [{"label": FEATURE_LABELS[k], "pct": round(float(v) * 100.0, 1)} for k, v in imps]

        predictions.append({
            "label": label, "days": days,
            "pred_pct": round(pred_pct, 2),
            "pred_price_eur": round(current_price * (1.0 + pred_pct / 100.0), 0),
            "low_eur": round(current_price * (1.0 + p25 / 100.0), 0),
            "high_eur": round(current_price * (1.0 + p75 / 100.0), 0),
            "prob_up": round(prob_up, 1),
            "bt_acc": bt_acc,
            "risk_note": risk_note,
            "rf_pct": round(rf_p, 2),
            "gb_pct": round(gb_p, 2),
            "et_pct": round(et_p, 2),
            "consensus": round(consensus, 0),
        })
    return predictions, top_drivers


def classify_market_regime(f_latest: pd.Series, latest: pd.Series, fng: dict, btc_preds: list, defi_info: dict) -> dict:
    """Intelligenter Marktregime-Klassifikator für Seite 3 (Klartext-Diagnose)."""
    mayer = float(f_latest.get("MAYER_MULTIPLE", 1.0))
    rsi = float(f_latest.get("RSI_14", 50.0))
    nl30 = float(f_latest.get("NET_LIQ_CHG_30D", 0.0))
    nfci = float(latest.get("FRED_NFCI", 0.0)) if pd.notna(latest.get("FRED_NFCI", np.nan)) else 0.0
    hy = float(latest.get("FRED_HY", 4.0)) if pd.notna(latest.get("FRED_HY", np.nan)) else 4.0
    fng_v = fng.get("value") if fng.get("value") is not None else 50
    p4w = next((p for p in btc_preds if p["days"] == 28), None)
    consensus_4w = p4w["consensus"] if p4w else 60.0

    if mayer >= 1.45 and (rsi >= 68 or fng_v >= 72):
        regime = "Später Bullenmarkt / Euphorie-Phase"
        color = "#ef4444"
        summary = (
            "Bitcoin handelt weit über seinem 200-Tage-Durchschnitt bei sehr optimistischer Marktstimmung. "
            "Historisch nehmen in dieser Phase scharfe Zwischenkorrekturen und Hebel-Liquidationen deutlich zu."
        )
        focus = "Risikomanagement, Gewinn- und Volatilitätsbewusstsein sowie Beobachtung von Funding Rates & RSI."
    elif (nfci > 0.25 or hy > 5.0) and nl30 < -1.0:
        regime = "Makro-Stress / Risikoaverses Umfeld"
        color = "#f97316"
        summary = (
            "Die Finanzierungsbedingungen (NFCI / High-Yield-Spreads) sind angespannt und die Fed-Liquidität schrumpft. "
            "Krypto reagiert in solchen Phasen kurzfristig stark korreliert zu Tech-Aktien und US-Realzinsen."
        )
        focus = "Liquiditätsentwicklung (Fed Net Liquidity), US-Zinskurve und Kreditspreads eng im Blick behalten."
    elif mayer <= 0.88 and (rsi <= 42 or fng_v <= 32):
        regime = "Akkumulations- & Bodenbildungsphase"
        color = "#22c55e"
        summary = (
            "Bewertung und Marktstimmung liegen deutlich unter dem historischen Mittelwert. "
            "In der Vergangenheit gingen solche Phasen oft einer nachhaltigen Bodenbildung und langfristigen Erholungen voraus."
        )
        focus = "Langfrist-Indikatoren (200-Wochen-Linie, Power-Law, Hash Ribbons) und ruhige Zeithorizonte."
    elif mayer >= 0.98 and nl30 >= 0.0 and nfci <= 0.1:
        regime = "Konstruktiver Aufwärtstrend / Liquiditäts-Expansion"
        color = "#38bdf8"
        summary = (
            "Trendstruktur, Makro-Liquidität und Finanzierungsbedingungen wirken insgesamt unterstützend, "
            "ohne dass bereits extreme Blasen-Signale sichtbar sind."
        )
        focus = "Trendfolge-Marken (50W- & 200T-Linie), DeFi-Kapitalflüsse und ETF-Dynamik."
    else:
        regime = "Übergangs- & Konsolidierungsphase"
        color = "#eab308"
        summary = (
            "Der Markt befindet sich in einer Abwartephase mit gemischten Signalen aus Technik und Makroökonomie. "
            "Richtungsentscheidungen werden häufig durch anstehende Inflations- oder Notenbanktermine ausgelöst."
        )
        focus = "Bollinger-Squeeze (Ausbruch-Radar), Makro-Kalender und Modell-Konsens beobachten."

    defi_note = ""
    if defi_info.get("global_chg30") is not None:
        dc = defi_info["global_chg30"]
        defi_note = (
            f"Das globale DeFi-Ökosystem zeigt über 30 Tage eine Kapitalbewegung von {fmt_de_signed(dc, 1, ' %')} "
            f"(aktuell {fmt_de(defi_info['global_tvl_mrd'], 1, ' Mrd. $')} TVL)."
        )

    return {
        "regime": regime,
        "color": color,
        "summary": summary,
        "focus": focus,
        "consensus_4w": int(consensus_4w),
        "defi_note": defi_note,
    }


def build_future_scenarios(latest: pd.Series, f_latest: pd.Series, power_law: dict) -> list:
    """Berechnet 3 datenbasierte 12-Monats-Szenarien (Bär / Basis / Bulle) für BTC & ETH."""
    btc = float(latest["BTC_EUR"])
    eth = float(latest.get("ETH_EUR", 0.0))
    fair_btc = float(power_law["fair_eur"])
    vol = float(f_latest.get("VOL_30D", 55.0))
    vol_factor = float(np.clip(vol / 100.0, 0.30, 0.85))

    bear_btc = round(min(btc * (1.0 - 0.55 * vol_factor), power_law["support_eur"] * 1.15), 0)
    base_btc = round(0.55 * btc * 1.15 + 0.45 * fair_btc, 0)
    bull_btc = round(max(btc * (1.0 + 0.95 * vol_factor), fair_btc * 1.55), 0)

    bear_eth = round(eth * (bear_btc / max(btc, 1.0)) * 0.92, 0) if eth > 0 else 0
    base_eth = round(eth * (base_btc / max(btc, 1.0)) * 1.03, 0) if eth > 0 else 0
    bull_eth = round(eth * (bull_btc / max(btc, 1.0)) * 1.15, 0) if eth > 0 else 0

    return [
        {
            "name": "Defensiv / Bären-Szenario",
            "color": "#ef4444",
            "btc": bear_btc,
            "btc_pct": round((bear_btc / btc - 1.0) * 100.0, 1),
            "eth": bear_eth,
            "triggers": "Steigende US-Realzinsen (>2,5 %), schrumpfende Fed-Liquidität, Kreditstress (High-Yield >5,5 %) oder globale Rezession.",
        },
        {
            "name": "Basis- / Trend-Szenario",
            "color": "#38bdf8",
            "btc": base_btc,
            "btc_pct": round((base_btc / btc - 1.0) * 100.0, 1),
            "eth": base_eth,
            "triggers": "Stabile Geldpolitik, schrittweise Annäherung an den Power-Law Fair Value, konstante ETF- & Stablecoin-Nachfrage.",
        },
        {
            "name": "Expansions- / Bullen-Szenario",
            "color": "#22c55e",
            "btc": bull_btc,
            "btc_pct": round((bull_btc / btc - 1.0) * 100.0, 1),
            "eth": bull_eth,
            "triggers": "Zinssenkungszyklus, wachsende globale M2-Geldmenge & Net Liquidity, starke ETF-Zuflüsse und steigendes DeFi-TVL.",
        },
    ]


def calculate_buy_score(feat_latest: pd.Series, predictions: list, fng: dict, deriv: dict, hash_rib: dict):
    score = 50.0
    mayer = float(feat_latest["MAYER_MULTIPLE"])
    if mayer <= 0.75: score += 18
    elif mayer <= 0.90: score += 11
    elif mayer <= 1.05: score += 4
    elif mayer >= 1.50: score -= 18
    elif mayer >= 1.25: score -= 11

    dist_50w = float(feat_latest["DIST_50WMA"])
    if dist_50w <= -15: score += 9
    elif dist_50w <= 0: score += 5
    elif dist_50w >= 35: score -= 9

    if pd.notna(feat_latest.get("DIST_200WMA")) and float(feat_latest["DIST_200WMA"]) <= 10.0:
        score += 7

    rsi = float(feat_latest["RSI_14"])
    if rsi < 25: score += 11
    elif rsi < 35: score += 7
    elif rsi > 75: score -= 14
    elif rsi > 65: score -= 7

    fng_val = fng.get("value")
    if fng_val is not None:
        if fng_val <= 20: score += 9
        elif fng_val <= 35: score += 5
        elif fng_val >= 80: score -= 9
        elif fng_val >= 65: score -= 5

    fr = deriv.get("btc_fr")
    if fr is not None:
        if fr < 0.0: score += 5
        elif fr > 0.04: score -= 6

    if hash_rib.get("signal") == "good": score += 4
    elif hash_rib.get("signal") == "bad": score -= 3

    if float(feat_latest["NET_LIQ_CHG_30D"]) > 1.0: score += 5
    elif float(feat_latest["NET_LIQ_CHG_30D"]) < -1.5: score -= 5

    if float(feat_latest["STABLE_CHG_30D"]) > 2.0: score += 4
    elif float(feat_latest["STABLE_CHG_30D"]) < -2.0: score -= 4

    if float(feat_latest.get("NFCI_LVL", 0.0)) < -0.2: score += 3
    elif float(feat_latest.get("NFCI_LVL", 0.0)) > 0.3: score -= 4

    mid_probs = [p["prob_up"] for p in predictions if p["days"] >= 28]
    avg_mid_prob = np.mean(mid_probs) if mid_probs else 50.0
    if avg_mid_prob >= 60: score += 5
    elif avg_mid_prob <= 40: score -= 5

    score = int(np.clip(round(score), 0, 100))

    if score >= 75:
        status, color = "HISTORISCH GÜNSTIGE BEWERTUNGSZONE", "#22c55e"
        advice = "Modell-Einordnung: Mehrere Langfrist-Indikatoren (z. B. Mayer Multiple, RSI, Stimmung) liegen im historisch niedrigen Bereich. Rein statistische Auswertung – keine Anlageberatung."
    elif score >= 55:
        status, color = "MODERAT GÜNSTIGE BEWERTUNG", "#84cc16"
        advice = "Modell-Einordnung: Das statistische Verhältnis aus Trend, Bewertung und Makro-Faktoren wirkt aktuell moderat konstruktiv. Rein informativ – keine Finanzberatung."
    elif score >= 40:
        status, color = "NEUTRALE MARKTPHASE", "#eab308"
        advice = "Modell-Einordnung: Ausgeglichenes Verhältnis zwischen positiven und belastenden Indikatoren ohne extreme Über- oder Unterbewertung."
    else:
        status, color = "ERHÖHTE BEWERTUNG / ÜBERHITZT", "#ef4444"
        advice = "Modell-Einordnung: Kurs notiert deutlich über historischen Durchschnitten; statistisch erhöhtes Rücksetzer- und Volatilitätsrisiko."

    return score, status, color, advice


def calculate_eth_score(feat_latest: pd.Series, eth_preds: list, fng: dict):
    score = 50.0
    mayer = float(feat_latest.get("ETH_MAYER", 1.0))
    if mayer <= 0.75: score += 20
    elif mayer <= 0.90: score += 12
    elif mayer >= 1.40: score -= 18
    rsi = float(feat_latest.get("ETH_RSI_14", 50.0))
    if rsi < 30: score += 14
    elif rsi < 40: score += 7
    elif rsi > 70: score -= 14
    fng_val = fng.get("value")
    if fng_val is not None:
        if fng_val <= 25: score += 8
        elif fng_val >= 75: score -= 8
    if eth_preds:
        avg_p = np.mean([p["prob_up"] for p in eth_preds])
        if avg_p >= 60: score += 6
        elif avg_p <= 40: score -= 6
    score = int(np.clip(round(score), 0, 100))
    if score >= 70: return score, "NIEDRIGE BEWERTUNG", "#22c55e"
    if score >= 50: return score, "MODERAT GÜNSTIG", "#84cc16"
    if score >= 38: return score, "NEUTRAL", "#eab308"
    return score, "ÜBERHITZT", "#ef4444"


def evaluate_signals(latest: pd.Series, f_latest: pd.Series, fng: dict, onchain: dict, deriv: dict, dom: dict, hash_rib: dict, defi_info: dict) -> dict:
    sigs, good_list, bad_list = {}, [], []

    def add(key, status, badge, text):
        colors = {"good": "#22c55e", "warn": "#eab308", "bad": "#ef4444"}
        sigs[key] = {"status": status, "color": colors[status], "badge": badge, "text": text}
        if status == "good": good_list.append(f"<strong>{badge}:</strong> {text}")
        elif status == "bad": bad_list.append(f"<strong>{badge}:</strong> {text}")

    rsi = float(f_latest["RSI_14"])
    if rsi < 35: add("btc", "good", "ÜBERVERKAUFT", f"BTC RSI ({fmt_de(rsi, 1)}) im historisch überverkauften Bereich.")
    elif rsi > 70: add("btc", "bad", "ÜBERHITZT", f"BTC RSI ({fmt_de(rsi, 1)}) sehr hoch – Rücksetzer wahrscheinlich.")
    else: add("btc", "warn", "NEUTRAL", f"BTC RSI ({fmt_de(rsi, 1)}) im normalen Bereich.")

    mayer = float(f_latest["MAYER_MULTIPLE"])
    if mayer <= 0.90: add("mayer", "good", "NIEDRIG BEWERTET", f"Mayer Multiple ({fmt_de(mayer, 2)}x) deutlich unter der 200-Tage-Linie.")
    elif mayer >= 1.35: add("mayer", "bad", "TEUER / VORSICHT", f"Mayer Multiple ({fmt_de(mayer, 2)}x) stark über 200T-Linie.")
    else: add("mayer", "warn", "FAIR BEWERTET", f"Mayer Multiple ({fmt_de(mayer, 2)}x) im fairen Bereich.")

    nl_30 = float(f_latest.get("NET_LIQ_CHG_30D", 0.0))
    real10 = float(latest.get("FRED_REAL10Y", np.nan))
    if nl_30 > 1.0: add("fed", "good", "LIQUIDITÄTS-SCHUB", f"Fed Net Liquidity steigt ({fmt_de_signed(nl_30, 1, ' %')} / 30T).")
    elif nl_30 < -1.5 or (pd.notna(real10) and real10 > 2.3): add("fed", "bad", "LIQUIDITÄTS-BREMSE", f"Net Liquidity ({fmt_de_signed(nl_30, 1, ' %')}) bzw. Realzins ({fmt_de(real10, 2, ' %')}) bremsen.")
    else: add("fed", "warn", "ABWARTEND", f"Fed Net Liquidity ({fmt_de_signed(nl_30, 1, ' %')} / 30T) stabil.")

    hy = float(latest.get("FRED_HY", np.nan))
    vix = float(latest.get("VIX", np.nan))
    if pd.notna(hy) and hy < 4.2 and (pd.isna(vix) or vix < 20):
        add("hy", "good", "ENTSPANNT", f"Kreditstress ({fmt_de(hy, 2, ' %')}) & VIX ({fmt_de(vix, 1)}) niedrig.")
    elif (pd.notna(hy) and hy >= 5.0) or (pd.notna(vix) and vix >= 28):
        add("hy", "bad", "MARKT-STRESS", f"High-Yield ({fmt_de(hy, 2, ' %')}) oder VIX ({fmt_de(vix, 1)}) erhöht.")
    else:
        add("hy", "warn", "BEOBACHTEN", f"High-Yield ({fmt_de(hy, 2, ' %')}) & VIX ({fmt_de(vix, 1)}) leicht erhöht.")

    fr = deriv.get("btc_fr")
    if fr is not None:
        if fr <= 0.005: add("funding", "good", "BEREINIGT / GUT", f"Funding ({fmt_de_signed(fr, 4, ' %')}) niedrig/negativ – kaum Long-Hebel.")
        elif fr >= 0.035: add("funding", "bad", "ÜBERHEBELT", f"Funding ({fmt_de_signed(fr, 4, ' %')}) sehr hoch – Liquidationsgefahr.")
        else: add("funding", "warn", "NORMAL", f"Funding ({fmt_de_signed(fr, 4, ' %')}) ausgeglichen.")
    else:
        add("funding", "warn", "KEINE DATEN", "Derivate-Daten aktuell nicht abrufbar.")

    hr_sig = hash_rib.get("signal", "warn")
    if hr_sig == "good": add("hash", "good", "MINER STARK", f"Hash Ribbons: {hash_rib['status']}.")
    elif hr_sig == "bad": add("hash", "bad", "MINER-STRESS", f"Hash Ribbons: {hash_rib['status']}.")
    else: add("hash", "warn", "NEUTRAL", "Hash-Ribbons-Daten aktuell nicht verfügbar.")

    fee = onchain.get("fee_fast")
    if fee is not None:
        if fee <= 5: add("onchain", "good", "SEHR GÜNSTIG (UTXO)", f"Nur {fee} sat/vB – extrem niedrige Gebühr (günstig für Transfers & UTXO-Konsolidierung).")
        elif fee <= 12: add("onchain", "good", "GÜNSTIGE GEBÜHR", f"Nur {fee} sat/vB – niedrige Netzwerkgebühren für On-Chain-Transfers.")
        elif fee >= 35: add("onchain", "bad", "HOHE GEBÜHR", f"{fee} sat/vB – hohe Netzwerkauslastung, erhöhte Transaktionskosten.")
        else: add("onchain", "warn", "MODERAT", f"{fee} sat/vB – normale Auslastung im Bitcoin-Netzwerk.")
    else:
        add("onchain", "warn", "KEINE DATEN", "Mempool-Daten aktuell nicht abrufbar.")

    bb = float(f_latest.get("BB_WIDTH", 20.0))
    if bb < 12.0: add("bb", "warn", "SQUEEZE-ALARM", f"Bollinger-Breite eng ({fmt_de(bb, 1, ' %')}) – großer Ausbruch naht.")
    elif bb > 35.0: add("bb", "warn", "HOHE VOLA", f"Bollinger-Breite weit ({fmt_de(bb, 1, ' %')}) – starke Schwankungen.")
    else: add("bb", "good", "NORMALE VOLA", f"Bollinger-Breite ({fmt_de(bb, 1, ' %')}) im gesunden Bereich.")

    # Zusätzliche Signale aus neuen Quellen (NFCI & DeFi TVL)
    nfci = float(latest.get("FRED_NFCI", np.nan))
    if pd.notna(nfci):
        if nfci < -0.20:
            add("nfci", "good", "LOCKERE FINANZBEDINGUNGEN", f"Chicago Fed NFCI ({fmt_de(nfci, 2)}) signalisiert reichlich Kapital im Finanzsystem.")
        elif nfci > 0.25:
            add("nfci", "bad", "ANGESPANNTE FINANZMÄRKTE", f"Chicago Fed NFCI ({fmt_de(nfci, 2)}) zeigt erhöhten Liquiditätsstress.")
        else:
            add("nfci", "warn", "NORMAL", f"Chicago Fed NFCI ({fmt_de(nfci, 2)}) im ausgeglichenen Bereich.")
    else:
        add("nfci", "warn", "KEINE DATEN", "NFCI aktuell nicht abrufbar.")

    if defi_info.get("global_chg30") is not None:
        dc = defi_info["global_chg30"]
        if dc >= 5.0:
            add("defi", "good", "KAPITALZUFLUSS", f"Globales DeFi TVL steigt um {fmt_de_signed(dc, 1, ' %')} (30T) – steigende On-Chain-Aktivität.")
        elif dc <= -8.0:
            add("defi", "bad", "KAPITALABFLUSS", f"Globales DeFi TVL fällt um {fmt_de_signed(dc, 1, ' %')} (30T) – Risikoabbau im Ökosystem.")
        else:
            add("defi", "warn", "STABIL", f"Globales DeFi TVL ({fmt_de_signed(dc, 1, ' %')} / 30T) seitwärts.")
    else:
        add("defi", "warn", "KEINE DATEN", "DeFiLlama TVL aktuell nicht abrufbar.")

    return {"cards": sigs, "good": good_list, "bad": bad_list}


def calc_monthly_seasonality(df: pd.DataFrame) -> list:
    try:
        monthly = df["BTC_EUR"].resample("ME").last().pct_change() * 100.0
    except ValueError:
        monthly = df["BTC_EUR"].resample("M").last().pct_change() * 100.0
    names = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
    cur_month = datetime.now().month
    out = []
    for m in range(1, 13):
        vals = monthly[monthly.index.month == m].dropna()
        out.append({"month": names[m - 1], "avg": round(float(vals.mean()), 1) if len(vals) > 0 else 0.0, "is_current": (m == cur_month)})
    return out


def calc_correlations_90d(df: pd.DataFrame) -> list:
    pairs = [
        ("Ethereum (ETH)", "ETH_EUR"),
        ("Solana (SOL)", "SOL_EUR"),
        ("Strategy (MSTR)", "MSTR"),
        ("BlackRock ETF (IBIT)", "IBIT"),
        ("Nasdaq Composite", "NASDAQ"),
        ("S&P 500 (US-Aktien)", "SP500"),
        ("Gold (COMEX)", "GOLD"),
        ("US-Dollar (DXY)", "DXY"),
    ]
    sub = df.tail(95).pct_change().dropna(how="all")
    btc_r = sub["BTC_EUR"]
    res = []
    for label, col in pairs:
        if col in sub.columns:
            corr = btc_r.corr(sub[col])
            if pd.notna(corr):
                res.append({"label": label, "corr": round(float(corr), 2)})
    return res


def evaluate_past_logs(current_btc_eur: float) -> list:
    if not os.path.exists(LOG_PATH):
        return []
    try:
        log_df = pd.read_csv(LOG_PATH, sep=";")
        if "Datum" not in log_df.columns or len(log_df) < 2:
            return []
        now = datetime.now()
        summary = []
        for label, min_days, col in [("7 Tage", 7, "Prog_7T_EUR"), ("4 Wochen", 28, "Prog_4W_EUR"), ("12 Wochen", 84, "Prog_12W_EUR")]:
            if col not in log_df.columns:
                continue
            valid_rows = []
            for _, r in log_df.iterrows():
                try:
                    dt = datetime.strptime(str(r["Datum"])[:16], "%Y-%m-%d %H:%M")
                except Exception:
                    continue
                if (now - dt).total_seconds() / 86400.0 >= min_days:
                    prog_val = pd.to_numeric(r[col], errors="coerce")
                    entry_btc = pd.to_numeric(r.get("BTC_EUR", np.nan), errors="coerce")
                    if pd.notna(prog_val) and pd.notna(entry_btc) and prog_val > 0:
                        err_pct = abs(current_btc_eur - prog_val) / prog_val * 100.0
                        dir_ok = ((prog_val >= entry_btc) == (current_btc_eur >= entry_btc))
                        valid_rows.append((err_pct, dir_ok))
            if valid_rows:
                summary.append({
                    "horizon": label, "count": len(valid_rows),
                    "avg_err": round(float(np.mean([x[0] for x in valid_rows])), 1),
                    "dir_rate": round(float(np.mean([100.0 if x[1] else 0.0 for x in valid_rows])), 0),
                })
        return summary
    except Exception:
        return []


def save_log(now_str: str, df: pd.DataFrame, feat_latest: pd.Series, score: int, predictions: list):
    row = {
        "Datum": now_str,
        "BTC_EUR": round(float(df["BTC_EUR"].iloc[-1]), 2),
        "ETH_EUR": round(float(df["ETH_EUR"].iloc[-1]), 2) if "ETH_EUR" in df else "",
        "SMA_200_EUR": round(float(feat_latest["SMA_200"]), 2),
        "RSI_14": round(float(feat_latest["RSI_14"]), 1),
        "Kauf_Score": score,
        "Prog_7T_EUR": predictions[3]["pred_price_eur"],
        "Prog_4W_EUR": predictions[5]["pred_price_eur"],
        "Prog_12W_EUR": predictions[9]["pred_price_eur"],
    }
    pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", index=False, header=not os.path.exists(LOG_PATH), sep=";")


def _sig_badge(sig: dict) -> str:
    return (
        f"<div style='margin-top:10px; padding-top:10px; border-top:1px solid rgba(148,163,184,0.16);'>"
        f"<span style='display:inline-block; font-size:0.68rem; font-weight:800; letter-spacing:0.04em; padding:3px 8px; border-radius:6px; "
        f"background:{sig['color']}20; color:{sig['color']}; border:1px solid {sig['color']}55;'>{sig['badge']}</span>"
        f"<div style='font-size:0.78rem; color:#cbd5e1; margin-top:5px; line-height:1.4;'>{sig['text']}</div>"
        f"</div>"
    )


def _extremes_table_html(rows: list) -> str:
    return "".join(
        f"<tr>"
        f"<td><strong>{r['label']}</strong></td>"
        f"<td class='num' style='color:#f87171;'>{fmt_de(r['low'], 0, ' €')}<br><span style='font-size:0.72rem; color:#94a3b8;'>({fmt_de_signed(r['dist_lo'], 1, '%')})</span></td>"
        f"<td class='num' style='color:#4ade80;'>{fmt_de(r['high'], 0, ' €')}<br><span style='font-size:0.72rem; color:#94a3b8;'>({fmt_de_signed(r['dist_hi'], 1, '%')})</span></td>"
        f"<td style='min-width:84px;'>"
        f"<div style='background:#0b1220; height:8px; border-radius:99px; overflow:hidden;'>"
        f"<div style='background:linear-gradient(90deg,#f59e0b,#fbbf24); height:100%; width:{r['pos_pct']}%; border-radius:99px;'></div></div>"
        f"<div style='font-size:0.72rem; color:#cbd5e1; margin-top:3px;'>{int(r['pos_pct'])} % Spanne</div>"
        f"</td></tr>"
        for r in rows
    )


def _news_list_html(items: list, empty_msg: str) -> str:
    if not items:
        return f"<li style='color:#94a3b8;'>{empty_msg}</li>"
    return "".join(
        f"<li style='margin-bottom:10px; line-height:1.45; display:flex; align-items:flex-start; gap:8px;'>"
        f"<span style='flex-shrink:0; min-width:58px; text-align:center; font-size:0.7rem; font-weight:700; padding:3px 6px; border-radius:5px; background:{n['color']}20; color:{n['color']}; border:1px solid {n['color']}44;'>{n['mood']}</span>"
        f"<span><a href='{n['link']}' target='_blank' rel='noopener' style='color:#f1f5f9; text-decoration:none;'>{n['title']}</a> "
        f"<span style='color:#64748b; font-size:0.76rem;'>({n['source']})</span></span>"
        f"</li>"
        for n in items
    )


def build_glossary_items(latest: pd.Series, f_latest: pd.Series, fng: dict, deriv: dict, defi_info: dict, lightning: dict) -> list:
    """Erstellt ein dynamisches, durchsuchbares Erklär-Glossar mit aktuellen Live-Werten."""
    return [
        (
            "Mayer Multiple",
            f"{fmt_de(f_latest['MAYER_MULTIPLE'], 2)}x",
            "Verhältnis aus aktuellem Bitcoin-Kurs und der 200-Tage-Durchschnittslinie.",
            "Unter 0,90x gilt historisch als niedrig bewertet; über 1,40x–2,00x als stark überhitzt.",
        ),
        (
            "Wilder-RSI (14 Tage)",
            fmt_de(f_latest["RSI_14"], 1),
            "Relative-Stärke-Index nach Welles Wilder (identisch zu TradingView) zur Messung von Kursdynamik.",
            "Unter 30 = überverkauft (oft Erschöpfung der Verkäufer); über 70 = überkauft (Rücksetzer-Risiko).",
        ),
        (
            "Fed Net Liquidity",
            fmt_de(latest.get("FED_NET_LIQ", np.nan), 2, " Bio. $"),
            "Tatsächlich verfügbare US-Notenbank-Liquidität: Fed-Bilanz (WALCL) minus Staatskonto (TGA) minus Reverse Repo (RRP).",
            "Steigende Net Liquidity wirkt historisch mit ca. 30–60 Tagen Verzögerung als Rückenwind für Risiko-Assets.",
        ),
        (
            "Chicago Fed NFCI (Finanzstress)",
            fmt_de(latest.get("FRED_NFCI", np.nan), 2),
            "Wöchentlicher Gesamtindex der Federal Reserve Chicago aus über 100 Geld-, Kredit- und Aktienmarkt-Indikatoren.",
            "Werte unter 0 bedeuten lockere Finanzbedingungen (gut); Werte über 0 signalisieren zunehmenden Markt-Stress.",
        ),
        (
            "US-Zinskurve (10J − 2J / T10Y2Y)",
            fmt_de_signed(latest.get("FRED_T10Y2Y", np.nan), 2, " %"),
            "Renditedifferenz zwischen 10-jährigen und 2-jährigen US-Staatsanleihen.",
            "Negative Werte (Inversion) warnen historisch vor Konjunkturabkühlung; eine anschließende Normalisierung geht oft mit Zinssenkungen einher.",
        ),
        (
            "10J Breakeven Inflation (T10YIE)",
            fmt_de(latest.get("FRED_T10YIE", np.nan), 2, " %"),
            "Vom Anleihemarkt eingepreiste durchschnittliche US-Inflationserwartung für die nächsten 10 Jahre.",
            "Werte um 2,0–2,3 % gelten als im Fed-Zielbereich; stark steigende Werte können Zinsdruck auslösen.",
        ),
        (
            "Bollinger-Squeeze (BB-Breite)",
            fmt_de(f_latest["BB_WIDTH"], 1, " %"),
            "Misst die prozentuale Breite der 20-Tage-Bollinger-Bänder (Schwankungsbreite / Volatilität).",
            "Sehr enge Bänder (< 12 %) zeigen eine „aufgeladene Feder“ an – kurz darauf folgt oft eine kräftige Ausbruchsbewegung.",
        ),
        (
            "Hash Ribbons (Miner-Gesundheit)",
            "30T vs. 60T Hashrate",
            "Vergleicht den 30-Tage- mit dem 60-Tage-Trend der Bitcoin-Rechenleistung (Hashrate).",
            "Fällt die 30T- unter die 60T-Linie, stehen Miner unter Druck (Kapitulation). Das erneute Kreuzen nach oben gilt historisch als starkes Erholungssignal.",
        ),
        (
            "Funding Rate (Perpetual Futures)",
            fmt_de_signed(deriv.get("btc_fr"), 4, " %"),
            "Regelmäßige Ausgleichszahlung zwischen gehebelten Long- und Short-Tradern an Terminbörsen (alle 8 Stunden).",
            "Sehr hohe positive Werte (> 0,035 %) deuten auf Überhebelung (Long-Squeeze-Risiko) hin; negative Werte zeigen bereinigte oder pessimistische Märkte.",
        ),
        (
            "DeFi TVL (Total Value Locked)",
            fmt_de(defi_info.get("global_tvl_mrd"), 1, " Mrd. $"),
            "Gesamtwert aller in dezentralen Finanzprotokollen (DeFi) hinterlegten Kapitalwerte laut DeFiLlama.",
            "Steigendes TVL signalisiert wachsendes Vertrauen und realen Kapitalzufluss in das Krypto-Ökosystem (insbesondere Ethereum).",
        ),
        (
            "Lightning Network Kapazität",
            fmt_de(lightning.get("btc_capacity"), 0, " BTC"),
            "Öffentlich sichtbare Bitcoin-Menge in Zahlungskanälen des Layer-2-Lightning-Netzwerks (Mempool.space).",
            "Indikator für die langfristige Nutzung von Bitcoin als schnelles, günstiges Zahlungsnetzwerk neben der Wertspeicher-Funktion.",
        ),
        (
            "3-fach KI-Ensemble & Purge-Gap Backtest",
            "RF + GBR + ExtraTrees",
            "Kombiniert 3 verschiedene Machine-Learning-Verfahren (Random Forest, Gradient Boosting, ExtraTrees) über 26 Makro- & Markt-Merkmale.",
            "Der Purge-Gap lässt zwischen Trainings- und Testzeitraum eine Lücke in Länge des Prognosehorizonts, damit kein Datenleck (Data Leakage) die Trefferquote künstlich schönt.",
        ),
    ]


def generate_html(
    df, feat, btc_preds, eth_preds, top_drivers, corrs, score_info, eth_score_info,
    audit_summary, fng, de_news, intl_news, cb_news, halving, onchain, deriv, dom,
    hash_rib, seasonality, eval_res, btc_ext, eth_ext, power_law, zoom_out,
    macro_events, bc_fund, lightning, defi_info, regime, scenarios, health
):
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M Uhr")
    score, status, color, advice = score_info
    eth_score, eth_status, eth_color = eth_score_info
    latest = df.iloc[-1]
    f_latest = feat.iloc[-1]
    sc = eval_res["cards"]

    chart_df = pd.DataFrame({
        "btc": df["BTC_EUR"], "sma200": feat["SMA_200"], "wma50": feat["WMA_50"], "wma200": feat["WMA_200"],
        "eth": df["ETH_EUR"] if "ETH_EUR" in df else np.nan,
        "eth_sma200": feat["ETH_SMA_200"], "eth_wma50": feat["ETH_WMA_50"], "eth_wma200": feat["ETH_WMA_200"],
    }).tail(1460)

    def _to_js_list(s):
        return [None if pd.isna(v) else round(float(v), 0) for v in s]

    full_labels = [d.strftime("%d.%m.%y") for d in chart_df.index]
    chart_payload = {
        "labels": full_labels,
        "btc": {"price": _to_js_list(chart_df["btc"]), "sma200": _to_js_list(chart_df["sma200"]), "wma50": _to_js_list(chart_df["wma50"]), "wma200": _to_js_list(chart_df["wma200"]), "name": "BTC (EUR)", "color": "#f59e0b", "step": 5000},
        "eth": {"price": _to_js_list(chart_df["eth"]), "sma200": _to_js_list(chart_df["eth_sma200"]), "wma50": _to_js_list(chart_df["eth_wma50"]), "wma200": _to_js_list(chart_df["eth_wma200"]), "name": "ETH (EUR)", "color": "#38bdf8", "step": 250},
    }

    good_html = "".join(f"<li style='margin-bottom:6px;'>{g}</li>" for g in eval_res["good"]) or "<li style='color:#94a3b8;'>Aktuell keine stark positiven Einzelsignale.</li>"
    bad_html = "".join(f"<li style='margin-bottom:6px;'>{b}</li>" for b in eval_res["bad"]) or "<li style='color:#94a3b8;'>Aktuell keine akuten Warnsignale / Gegenwinde.</li>"

    actor_cards_data = [
        ("Krypto-Aktien (US Vorlauf)", "Strategy (MSTR), Coinbase, Marathon, CleanSpark", f_latest["IDX_CRYPTO_EQ"]),
        ("Asset Manager & ETFs", "BlackRock, State Street, IBIT, FBTC, BITO", f_latest["IDX_ASSET_MGR"]),
        ("Großinvestoren, PE & VC", "Buffett, Blackstone, KKR, Apollo, Carlyle, SoftBank", f_latest["IDX_PE_VC"]),
        ("Globale & Euro-Banken", "JPM, GS, MS, BofA, Citi, UBS, BNY, DB, Commerzbank", f_latest["IDX_BANKS"]),
        ("Wirtschaftsräume", "USA (S&P, Nasdaq), EU (DAX), UK (FTSE), China, Indien", f_latest["IDX_REGIONS"]),
        ("Edelmetalle & Rohstoffe", "Gold, Silber (LBMA/COMEX) & Öl", f_latest["IDX_METALS"]),
        ("Infrastruktur & Ratings", "CME/COMEX, MSCI, S&P Global, Moody's", f_latest["IDX_INFRA"]),
    ]
    actor_rows_html = "".join(
        f"<tr><td><strong>{t}</strong><br><span style='color:#94a3b8; font-size:0.75rem;'>{d}</span></td>"
        f"<td class='num' style='color:{'#22c55e' if v >= 0 else '#ef4444'}; font-weight:700;'>{fmt_de_signed(v, 2, ' %')}<br>"
        f"<span style='font-size:0.7rem; font-weight:600; opacity:0.9;'>{'Rückenwind' if v >= 1.5 else ('Gegenwind' if v <= -1.5 else 'Neutral')}</span></td></tr>"
        for t, d, v in actor_cards_data
    )

    def _pred_rows(preds):
        rows_out = []
        for p in preds:
            bt_str = f"{int(p['bt_acc'])} %" if p['bt_acc'] is not None else "n/a"
            p_col = "#22c55e" if p["pred_pct"] >= 0 else "#ef4444"
            rows_out.append(
                f"<tr><td><strong>{p['label']}</strong></td>"
                f"<td class='num'><strong>{fmt_de(p['pred_price_eur'], 0, ' €')}</strong><br>"
                f"<span style='color:#94a3b8; font-size:0.73rem;'>{fmt_de(p['low_eur'], 0)} – {fmt_de(p['high_eur'], 0, ' €')}</span></td>"
                f"<td class='num' style='color:{p_col}; font-weight:700;'>{fmt_de_signed(p['pred_pct'], 2, ' %')}</td>"
                f"<td class='num'>{fmt_de(p['prob_up'], 1, ' %')}</td>"
                f"<td class='num'>{bt_str}</td></tr>"
            )
        return "".join(rows_out)

    # Seite 3: KI-Ensemble-Transparenz (Einzelmodelle für Schlüsselhorizonte)
    key_horizons = [p for p in btc_preds if p["days"] in (7, 14, 28, 56, 84)]
    ensemble_rows_html = "".join(
        f"<tr>"
        f"<td><strong>{p['label']}</strong></td>"
        f"<td class='num' style='color:{'#4ade80' if p['rf_pct'] >= 0 else '#f87171'};'>{fmt_de_signed(p['rf_pct'], 1, ' %')}</td>"
        f"<td class='num' style='color:{'#4ade80' if p['gb_pct'] >= 0 else '#f87171'};'>{fmt_de_signed(p['gb_pct'], 1, ' %')}</td>"
        f"<td class='num' style='color:{'#4ade80' if p['et_pct'] >= 0 else '#f87171'};'>{fmt_de_signed(p['et_pct'], 1, ' %')}</td>"
        f"<td class='num'><strong>{fmt_de_signed(p['pred_pct'], 1, ' %')}</strong></td>"
        f"<td><span style='display:inline-block; padding:2px 8px; border-radius:99px; font-size:0.74rem; font-weight:700; "
        f"background:{'#22c55e22' if p['consensus'] >= 75 else ('#eab30822' if p['consensus'] >= 50 else '#ef444422')}; "
        f"color:{'#4ade80' if p['consensus'] >= 75 else ('#fde047' if p['consensus'] >= 50 else '#f87171')};'>{int(p['consensus'])} % Einigkeit</span></td>"
        f"</tr>"
        for p in key_horizons
    )

    corr_rows_html = "".join(
        f"<tr><td>{c['label']}</td>"
        f"<td class='num' style='font-weight:700; color:{'#22c55e' if c['corr'] > 0.3 else ('#ef4444' if c['corr'] < -0.3 else '#eab308')};'>{fmt_de_signed(c['corr'], 2)}</td>"
        f"<td style='color:#94a3b8; font-size:0.79rem;'>{'Gleichlauf' if c['corr'] > 0.3 else ('Gegenlauf' if c['corr'] < -0.3 else 'Entkoppelt')}</td></tr>"
        for c in corrs
    )

    season_html = "".join(
        f"<div style='text-align:center; padding:9px 4px; border-radius:10px; background:{'rgba(20,83,45,0.65)' if s['avg'] > 2 else ('rgba(127,29,29,0.65)' if s['avg'] < -2 else 'rgba(51,65,85,0.55)')}; border:{'2px solid #f59e0b' if s['is_current'] else '1px solid rgba(148,163,184,0.2)'};'>"
        f"<div style='font-size:0.74rem; color:#cbd5e1;'>{s['month']}</div>"
        f"<div class='num' style='font-size:0.86rem; font-weight:700; margin-top:2px; color:{'#4ade80' if s['avg'] >= 0 else '#f87171'};'>{fmt_de_signed(s['avg'], 1, '%')}</div></div>"
        for s in seasonality
    )

    zoom_html = "".join(
        f"<div style='background:rgba(15,23,42,0.75); padding:13px; border-radius:10px; border-left:4px solid {z['color']};'>"
        f"<div style='font-size:0.77rem; color:#94a3b8;'>{z['label']}</div>"
        f"<div class='num' style='font-size:1.22rem; font-weight:800; margin:3px 0; color:{'#4ade80' if z['ret'] >= 0 else '#f87171'};'>{fmt_de_signed(z['ret'], 1, ' %')}</div>"
        f"<div style='font-size:0.72rem; color:#64748b;'>3-Jahres-Performance</div></div>"
        for z in zoom_out
    )

    scenario_cards_html = "".join(
        f"<div style='background:rgba(15,23,42,0.78); padding:14px; border-radius:12px; border-top:4px solid {s['color']};'>"
        f"<div style='font-size:0.86rem; font-weight:800; color:{s['color']}; margin-bottom:6px;'>{s['name']}</div>"
        f"<div class='num' style='font-size:1.18rem; font-weight:800;'>BTC: {fmt_de(s['btc'], 0, ' €')} <span style='font-size:0.8rem; color:{s['color']};'>({fmt_de_signed(s['btc_pct'], 1, ' %')})</span></div>"
        f"<div class='num' style='font-size:0.88rem; color:#38bdf8; margin-top:2px;'>ETH: {fmt_de(s['eth'], 0, ' €')}</div>"
        f"<div style='font-size:0.78rem; color:#cbd5e1; margin-top:8px; line-height:1.45;'><strong>Mögliche Auslöser:</strong> {s['triggers']}</div>"
        f"</div>"
        for s in scenarios
    )

    glossary_items = build_glossary_items(latest, f_latest, fng, deriv, defi_info, lightning)
    glossary_html = "".join(
        f"<div class='glossary-item' data-search='{(title + ' ' + desc + ' ' + read).lower()}' "
        f"style='background:rgba(15,23,42,0.72); border:1px solid rgba(148,163,184,0.15); border-radius:12px; padding:13px;'>"
        f"<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:5px;'>"
        f"<strong style='color:#f8fafc; font-size:0.92rem;'>{title}</strong>"
        f"<span class='num' style='font-size:0.76rem; font-weight:700; padding:2px 8px; border-radius:6px; background:rgba(245,158,11,0.16); color:#fbbf24;'>Aktuell: {val}</span>"
        f"</div>"
        f"<div style='font-size:0.82rem; color:#cbd5e1; line-height:1.45; margin-bottom:5px;'><strong>Was ist das?</strong> {desc}</div>"
        f"<div style='font-size:0.8rem; color:#94a3b8; line-height:1.45;'><strong>Wie liest man es?</strong> {read}</div>"
        f"</div>"
        for title, val, desc, read in glossary_items
    )

    # Datenquellen-Gesundheitsmonitor (Zukunftssicherheit & Transparenz)
    source_checks = [
        ("Yahoo Finance Märkte", f"{health['yahoo_loaded']}/{health['yahoo_total']} aktiv", health["yahoo_loaded"] >= 30),
        ("US Federal Reserve (FRED)", f"{health['fred_ok']}/{health['fred_total']} Reihen", health["fred_ok"] >= 5),
        ("DeFiLlama (Stablecoins & TVL)", "Live" if (health["stable_ok"] or health["defi_ok"]) else "Offline", health["stable_ok"] or health["defi_ok"]),
        ("Mempool.space (Fees & Lightning)", "Live" if (onchain.get("fee_fast") is not None or lightning.get("ok")) else "Offline", onchain.get("fee_fast") is not None or lightning.get("ok")),
        ("Blockchain.info (On-Chain & Miner)", "Live" if (hash_rib.get("sma30") is not None or bc_fund.get("ok")) else "Offline", hash_rib.get("sma30") is not None or bc_fund.get("ok")),
        ("OKX / Binance (Derivate)", deriv["source"] if deriv.get("btc_fr") is not None else "Offline", deriv.get("btc_fr") is not None),
        ("CoinGecko (Dominanz)", "Live" if dom.get("btc_dom") is not None else "Offline", dom.get("btc_dom") is not None),
        ("Alternative.me (Fear & Greed 30T)", "Live" if fng.get("value") is not None else "Offline", fng.get("value") is not None),
        ("Notenbank- & Experten-RSS", f"{len(de_news) + len(intl_news) + len(cb_news)} Meldungen", (len(de_news) + len(intl_news) + len(cb_news)) > 0),
    ]
    health_pills_html = "".join(
        f"<div style='display:flex; justify-content:space-between; align-items:center; gap:8px; padding:8px 10px; border-radius:9px; "
        f"background:rgba(15,23,42,0.75); border:1px solid {'rgba(34,197,94,0.35)' if ok else 'rgba(239,68,68,0.35)'}; font-size:0.78rem;'>"
        f"<span style='color:#e2e8f0;'>{name}</span>"
        f"<span style='font-weight:700; color:{'#4ade80' if ok else '#f87171'};'>{ '● ' if ok else '○ ' }{st}</span></div>"
        for name, st, ok in source_checks
    )

    audit_html = (
        "<ul style='margin:0; padding-left:18px; line-height:1.6;'>" + "".join(
            f"<li><strong>{a['horizon']}</strong> ({a['count']} Vergleiche): Ø Abweichung <strong>{fmt_de(a['avg_err'], 1, ' %')}</strong> | Richtungstreffer <strong>{int(a['dir_rate'])} %</strong></li>"
            for a in audit_summary
        ) + "</ul>"
        if audit_summary else "<p style='color:#94a3b8; margin:0; font-size:0.86rem;'>Noch keine abgeschlossenen Vergleichszeiträume (7T / 4W / 12W) in <code>prognose_log.csv</code>.</p>"
    )

    nl_str = fmt_de(latest.get("FED_NET_LIQ", np.nan), 2, " Bio. $")
    real10_str = fmt_de(latest.get("FRED_REAL10Y", np.nan), 2, " %")
    hy_str = fmt_de(latest.get("FRED_HY", np.nan), 2, " %")
    vix_str = fmt_de(latest.get("VIX", np.nan), 1)
    nfci_str = fmt_de(latest.get("FRED_NFCI", np.nan), 2)
    t10y2y_str = fmt_de_signed(latest.get("FRED_T10Y2Y", np.nan), 2, " %")
    breakeven_str = fmt_de(latest.get("FRED_T10YIE", np.nan), 2, " %")
    sofr_str = fmt_de(latest.get("FRED_SOFR", np.nan), 2, " %")

    fee_str = f"{onchain['fee_fast']} sat/vB" if onchain.get("fee_fast") is not None else "n/a"
    diff_str = fmt_de_signed(onchain.get("diff_change"), 2, " %")
    fr_val = fmt_de_signed(deriv.get("btc_fr"), 4, " %")
    eth_fr_val = fmt_de_signed(deriv.get("eth_fr"), 4, " %")
    oi_str = f"OI: {fmt_de(deriv['btc_oi_mrd'], 2, ' Mrd. $')}" if deriv.get("btc_oi_mrd") is not None else f"p.a.: {fmt_de_signed(deriv.get('btc_ann'), 1, ' %')}"
    wma200_val = fmt_de(f_latest.get("WMA_200"), 0, " €")
    ki_label = "3-fach KI-Ensemble (RF + GBR + ExtraTrees)" if HAS_SKLEARN else "NumPy Ridge-KI"
    eth_btc_str = fmt_de(f_latest.get("ETH_BTC_RATIO", 0), 5)
    dom_str = f"BTC {fmt_de(dom['btc_dom'], 1, '%')} | ETH {fmt_de(dom['eth_dom'], 1, '%')}" if dom.get("btc_dom") else "n/a"
    hr_val = f"{fmt_de(hash_rib['sma30'], 1)} / {fmt_de(hash_rib['sma60'], 1)} EH/s" if hash_rib.get("sma30") is not None else "n/a"

    macro_cards_list = []
    for ev in macro_events:
        c_col = ev["cd_col"]
        macro_cards_list.append(
            f"<div style='background:rgba(15,23,42,0.75); padding:11px 12px; border-radius:10px; border-left:4px solid {c_col};'>"
            f"<div style='display:flex; justify-content:space-between; align-items:center; gap:6px;'>"
            f"<strong style='font-size:0.86rem; color:#f8fafc;'>{ev['title']}</strong>"
            f"<span style='font-size:0.72rem; font-weight:800; padding:2px 7px; border-radius:99px; background:{c_col}22; color:{c_col};'>{ev['cd_str']}</span></div>"
            f"<div style='font-size:0.76rem; color:#cbd5e1; margin-top:4px;'>{ev['date_de']} · {ev['region']}</div>"
            f"<div style='font-size:0.72rem; color:#94a3b8; margin-top:2px;'>{ev['desc']}</div></div>"
        )
    macro_events_html = "".join(macro_cards_list) if macro_cards_list else "<div style='color:#94a3b8; font-size:0.84rem;'>Aktuell keine anstehenden Makro-Termine hinterlegt.</div>"

    def _strip_tags(s: str) -> str:
        return re.sub(r"<[^>]+>", "", s).replace("&amp;", "und").replace("&lt;", "unter ").replace("&gt;", "über ")

    good_spoken = "; ".join(_strip_tags(g) for g in eval_res["good"][:3]) if eval_res["good"] else "Aktuell keine stark positiven Einzelsignale."
    bad_spoken = "; ".join(_strip_tags(b) for b in eval_res["bad"][:3]) if eval_res["bad"] else "Aktuell keine akuten Warnsignale."
    p7 = btc_preds[3] if len(btc_preds) > 3 else None
    p4w = btc_preds[5] if len(btc_preds) > 5 else None
    p12w = btc_preds[9] if len(btc_preds) > 9 else None

    speech_meta = {
        "btc_score": score,
        "btc_status": status,
        "advice": advice,
        "eth_score": eth_score,
        "eth_status": eth_status,
        "regime": regime["regime"],
        "consensus_4w": regime["consensus_4w"],
        "good": good_spoken,
        "bad": bad_spoken,
        "p7_eur": int(p7["pred_price_eur"]) if p7 else None,
        "p4w_eur": int(p4w["pred_price_eur"]) if p4w else None,
        "p12w_eur": int(p12w["pred_price_eur"]) if p12w else None,
        "pl_zone": power_law["zone"],
        "fee_fast": onchain.get("fee_fast"),
    }

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Krypto Markt- &amp; KI-Radar (v10.0)</title>
<meta name="theme-color" content="#0b1120">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="BTC KI-Radar">
<link rel="icon" type="image/png" sizes="192x192" href="data:image/png;base64,{BTC_ICON_B64}">
<link rel="apple-touch-icon" sizes="192x192" href="data:image/png;base64,{BTC_ICON_B64}">
<link rel="shortcut icon" type="image/png" href="data:image/png;base64,{BTC_ICON_B64}">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
    :root {{
        --bg: #0b1120;
        --card: rgba(30, 41, 59, 0.72);
        --border: rgba(148, 163, 184, 0.16);
        --text: #f8fafc;
        --muted: #94a3b8;
        --accent: #f59e0b;
    }}
    * {{ box-sizing: border-box; }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
        background: radial-gradient(circle at 12% 0%, #172554 0%, #0b1120 45%, #070b14 100%);
        color: var(--text);
        margin: 0;
        padding: 14px 14px 80px 14px;
        min-height: 100vh;
    }}
    .num {{ font-variant-numeric: tabular-nums; }}
    .container {{ max-width: 1380px; margin: 0 auto; }}
    .header {{
        display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
        border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 14px;
    }}
    h1 {{ margin: 0; font-size: 1.38rem; letter-spacing: -0.01em; display: flex; align-items: center; gap: 10px; }}
    .meta {{ color: var(--muted); font-size: 0.79rem; margin-top: 4px; display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .live-dot {{
        display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #22c55e;
        box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }}
        70% {{ box-shadow: 0 0 0 8px rgba(34, 197, 94, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }}
    }}
    .nav-bar {{
        position: sticky; top: 0; z-index: 100; display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px;
        background: rgba(11, 17, 32, 0.90); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px);
        padding: 10px 0 12px 0; margin-bottom: 16px; border-bottom: 1px solid var(--border);
    }}
    .nav-btn {{
        background: rgba(30, 41, 59, 0.85); color: #cbd5e1; border: 1px solid var(--border);
        border-radius: 12px; padding: 12px 10px; font-size: 0.89rem; font-weight: 700; cursor: pointer;
        text-align: center; transition: all 0.2s ease;
    }}
    .nav-btn.active {{
        background: linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%); color: #0b1120;
        border-color: #fbbf24; box-shadow: 0 4px 16px rgba(245, 158, 11, 0.32);
    }}
    .page-section {{ display: none; animation: fadeIn 0.22s ease; }}
    .page-section.active {{ display: block; }}
    @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(4px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    .btn {{
        background: rgba(51, 65, 85, 0.8); color: #f8fafc; border: 1px solid var(--border);
        border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 0.82rem; font-weight: 600; transition: all 0.15s;
    }}
    .btn:hover, .btn.active {{ background: #f59e0b; color: #0b1120; border-color: #f59e0b; }}
    .card {{
        background: var(--card); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
        border: 1px solid var(--border); border-radius: 16px; padding: 16px; margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }}
    .grid, .equal-col, .two-col, .three-col {{ display: grid; gap: 14px; margin-bottom: 16px; }}
    .grid {{ grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); }}
    .equal-col {{ grid-template-columns: 1fr 1fr; }}
    .two-col {{ grid-template-columns: 1.25fr 1fr; }}
    .three-col {{ grid-template-columns: repeat(3, 1fr); }}
    .grid .card, .equal-col .card, .two-col .card, .three-col .card {{ margin-bottom: 0; }}
    .zoom-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-top: 12px; }}
    .season-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(66px, 1fr)); gap: 8px; margin-top: 10px; }}
    .glossary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
    .health-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 8px; }}
    .kpi-label {{ color: var(--muted); font-size: 0.79rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; margin-bottom: 6px; }}
    .kpi-value {{ font-size: 1.32rem; font-weight: 800; letter-spacing: -0.01em; }}
    .kpi-sub {{ font-size: 0.78rem; margin-top: 4px; color: #cbd5e1; }}
    .ampel-box {{
        border-left: 6px solid {color}; background: linear-gradient(135deg, rgba(30,41,59,0.9), rgba(15,23,42,0.9));
        border-top: 1px solid var(--border); border-right: 1px solid var(--border); border-bottom: 1px solid var(--border);
        padding: 18px; border-radius: 16px; margin-bottom: 16px; box-shadow: 0 10px 28px rgba(0,0,0,0.3);
    }}
    .regime-box {{
        border-left: 6px solid {regime['color']}; background: linear-gradient(135deg, rgba(30,41,59,0.92), rgba(15,23,42,0.92));
        border-top: 1px solid var(--border); border-right: 1px solid var(--border); border-bottom: 1px solid var(--border);
        padding: 18px; border-radius: 16px; margin-bottom: 16px; box-shadow: 0 10px 28px rgba(0,0,0,0.3);
    }}
    .gauge-track {{
        position: relative; height: 10px; border-radius: 99px; margin: 12px 0 6px 0;
        background: linear-gradient(90deg, #ef4444 0%, #eab308 45%, #84cc16 70%, #22c55e 100%);
    }}
    .gauge-pin {{
        position: absolute; top: -4px; width: 18px; height: 18px; border-radius: 50%;
        background: #ffffff; border: 3px solid #0b1120; box-shadow: 0 0 8px rgba(0,0,0,0.6);
        transform: translateX(-50%);
    }}
    .score-badge {{ display: inline-block; background: {color}; color: #0b1120; font-weight: 800; padding: 4px 12px; border-radius: 999px; font-size: 0.9rem; }}
    .eth-badge {{ display: inline-block; background: {eth_color}; color: #0b1120; font-weight: 800; padding: 4px 12px; border-radius: 999px; font-size: 0.84rem; }}
    .tbl-wrap {{ overflow-x: auto; -webkit-overflow-scrolling: touch; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 6px; }}
    th, td {{ text-align: left; padding: 8px 6px; border-bottom: 1px solid rgba(148,163,184,0.14); font-size: 0.83rem; }}
    th {{ color: var(--muted); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .chart-wrap {{ height: 330px; position: relative; }}
    .bar-bg {{ background: #0b1220; border-radius: 999px; height: 11px; overflow: hidden; margin-top: 8px; }}
    .bar-fill {{ background: linear-gradient(90deg, #f59e0b, #22c55e); height: 100%; border-radius: 999px; }}
    input, select {{
        background: #0b1220; color: #f8fafc; border: 1px solid rgba(148,163,184,0.3);
        border-radius: 8px; padding: 8px 10px; font-size: 0.9rem; outline: none;
    }}
    input:focus, select:focus {{ border-color: #f59e0b; }}
    @media (max-width: 900px) {{
        .two-col, .equal-col, .three-col {{ grid-template-columns: 1fr; }}
        .nav-bar {{ grid-template-columns: 1fr; gap: 6px; }}
        .nav-btn {{ padding: 10px 8px; font-size: 0.84rem; }}
    }}
    @media print {{ .nav-bar, .btn {{ display: none !important; }} .page-section {{ display: block !important; }} body {{ background: #0b1120; }} }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1><img src="data:image/png;base64,{BTC_ICON_B64}" alt="BTC" style="width:34px; height:34px; border-radius:50%; box-shadow:0 0 12px rgba(247,147,26,0.45);">Krypto Markt- &amp; KI-Radar (v10.0)</h1>
            <div class="meta">
                <span><span class="live-dot"></span> <strong id="liveBadge" style="color:#4ade80;">LIVE</strong></span>
                <span>KI-Stand: {now_str}</span>
                <span>| {len(TICKERS)} Märkte + 11 Fed-Reihen + DeFi/On-Chain + {ki_label}</span>
            </div>
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <button id="speakBtn" class="btn" onclick="toggleSpeech()" style="background:rgba(245,158,11,0.18); border-color:#f59e0b; color:#fbbf24;">🔊 Vorlesen</button>
            <button class="btn" onclick="location.reload()">↻ Neu laden</button>
            <button class="btn" onclick="window.print()">PDF / Drucken</button>
        </div>
    </div>

    <div style="background:rgba(245,158,11,0.10); border:1px solid rgba(245,158,11,0.35); border-radius:10px; padding:10px 14px; margin-bottom:14px; font-size:0.79rem; color:#fde68a; line-height:1.45;">
        <strong>⚖️ Wichtiger Hinweis (Keine Finanzberatung):</strong> Dieses Dashboard dient ausschließlich zu allgemeinen Informations- und Analysezwecken. Alle angezeigten Daten, Indikatoren, Scores, Modellrechnungen und KI-Projektionen stellen <strong>keine Finanz-, Anlage-, Rechts- oder Steuerberatung</strong> und keine Aufforderung zum Kauf oder Verkauf von Kryptowährungen dar.
    </div>

    <div class="nav-bar">
        <button id="tabBtn1" class="nav-btn active" onclick="switchPage(1)">📊 Seite 1: Kurs &amp; KI-Radar</button>
        <button id="tabBtn2" class="nav-btn" onclick="switchPage(2)">🧠 Seite 2: Experten, Makro &amp; Rechner</button>
        <button id="tabBtn3" class="nav-btn" onclick="switchPage(3)">🔬 Seite 3: KI-Intelligenz, On-Chain &amp; Glossar</button>
    </div>

    <!-- ==================== SEITE 1: KURS & KI-RADAR ==================== -->
    <div id="page1" class="page-section active">
        <div class="ampel-box">
            <div style="display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-bottom:6px;">
                <span class="score-badge">BTC Markt-Index: {score} / 100</span>
                <strong style="font-size: 1.06rem; color: {color};">{status}</strong>
                <span class="eth-badge">ETH Markt-Index: {eth_score} / 100 ({eth_status})</span>
                <span style="display:inline-block; padding:4px 10px; border-radius:999px; font-size:0.78rem; font-weight:700; background:{regime['color']}22; color:{regime['color']}; border:1px solid {regime['color']}55;">Regime: {regime['regime']}</span>
            </div>
            <div class="gauge-track"><div class="gauge-pin" style="left:{score}%;"></div></div>
            <div style="display:flex; justify-content:space-between; font-size:0.7rem; color:#94a3b8; margin-bottom:10px;">
                <span>0 (Überhitzt)</span><span>50 (Neutral)</span><span>100 (Historisch niedrig)</span>
            </div>
            <p style="margin: 0; line-height: 1.55; font-size: 0.9rem; color: #e2e8f0;">{advice}</p>
        </div>

        <div class="equal-col">
            <div class="card" style="border-top: 4px solid #22c55e;">
                <h2 style="margin-top:0; font-size:1.02rem; color:#4ade80;">Positive Markt- &amp; Makro-Signale (Rückenwind)</h2>
                <ul style="margin:0; padding-left:18px; line-height:1.55; font-size:0.86rem; color:#e2e8f0;">{good_html}</ul>
            </div>
            <div class="card" style="border-top: 4px solid #ef4444;">
                <h2 style="margin-top:0; font-size:1.02rem; color:#f87171;">Belastende Signale &amp; Risikofaktoren (Gegenwind)</h2>
                <ul style="margin:0; padding-left:18px; line-height:1.55; font-size:0.86rem; color:#e2e8f0;">{bad_html}</ul>
            </div>
        </div>

        <div class="grid">
            <div class="card" style="border-top: 3px solid {sc['btc']['color']};">
                <div class="kpi-label">Bitcoin (BTC) &amp; Ethereum (ETH)</div>
                <div class="kpi-value num"><span id="liveBtc">{fmt_de(latest['BTC_EUR'], 0, ' €')}</span> <span style="font-size:0.95rem; color:#38bdf8;">| <span id="liveEth">{fmt_de(latest.get('ETH_EUR', 0), 0, ' €')}</span></span></div>
                <div class="kpi-sub">ETH/BTC: {eth_btc_str} | {dom_str}</div>
                {_sig_badge(sc['btc'])}
            </div>
            <div class="card" style="border-top: 3px solid {sc['mayer']['color']};">
                <div class="kpi-label">Mayer Multiple &amp; 200W-Boden</div>
                <div class="kpi-value num">{fmt_de(f_latest['MAYER_MULTIPLE'], 2)}x</div>
                <div class="kpi-sub">200D: {fmt_de(f_latest['SMA_200'], 0, ' €')} | 200W: {wma200_val}</div>
                {_sig_badge(sc['mayer'])}
            </div>
            <div class="card" style="border-top: 3px solid {sc['onchain']['color']};">
                <div class="kpi-label">Mempool &amp; UTXO-Gebühren</div>
                <div class="kpi-value num">{fee_str}</div>
                <div class="kpi-sub">Difficulty-Trend: {diff_str}</div>
                {_sig_badge(sc['onchain'])}
            </div>
            <div class="card" style="border-top: 3px solid {sc['bb']['color']};">
                <div class="kpi-label">Stimmung &amp; Ausbruch-Radar</div>
                <div class="kpi-value num">F&amp;G: {fng['value']}/100 | BB: {fmt_de(f_latest['BB_WIDTH'], 1, '%')}</div>
                <div class="kpi-sub">{fng['label']} | 1J-Drawdown: {fmt_de(f_latest['DRAWDOWN_365'], 1, '%')}</div>
                {_sig_badge(sc['bb'])}
            </div>
        </div>

        <div class="card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:10px;">
                <h2 style="margin:0; font-size:1.03rem; color:#f8fafc;">📅 Nächste Makro-Termine (Fed, EZB &amp; US-Inflation)</h2>
                <span style="font-size:0.74rem; color:#94a3b8;">Termine mit historisch erhöhter Markt-Volatilität</span>
            </div>
            <div class="grid" style="margin-bottom:0; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));">
                {macro_events_html}
            </div>
        </div>

        <div class="equal-col">
            <div class="card">
                <h2 style="margin-top:0; font-size:1.05rem; color:#f59e0b;">Bitcoin (BTC) – Höchst- &amp; Tiefstwerte (EUR)</h2>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Zeitraum</th><th>Tiefstwert</th><th>Höchstwert</th><th>Position</th></tr></thead>
                        <tbody>{_extremes_table_html(btc_ext)}</tbody>
                    </table>
                </div>
            </div>
            <div class="card">
                <h2 style="margin-top:0; font-size:1.05rem; color:#38bdf8;">Ethereum (ETH) – Höchst- &amp; Tiefstwerte (EUR)</h2>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Zeitraum</th><th>Tiefstwert</th><th>Höchstwert</th><th>Position</th></tr></thead>
                        <tbody>{_extremes_table_html(eth_ext)}</tbody>
                    </table>
                </div>
            </div>
        </div>

        <div class="card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
                <h2 id="chartTitle" style="margin:0; font-size:1.08rem;">Bitcoin-Verlauf vs. 200T-, 50W- &amp; 200W-Linie</h2>
                <div style="display:flex; gap:6px; flex-wrap:wrap;">
                    <button class="btn asset-btn active" onclick="setAsset('btc', this)">BTC</button>
                    <button class="btn asset-btn" onclick="setAsset('eth', this)">ETH</button>
                    <span style="width:6px;"></span>
                    <button class="btn range-btn" onclick="setRange(90, this)">90T</button>
                    <button class="btn range-btn" onclick="setRange(180, this)">180T</button>
                    <button class="btn range-btn active" onclick="setRange(365, this)">1 Jahr</button>
                    <button class="btn range-btn" onclick="setRange(1460, this)">4 Jahre</button>
                </div>
            </div>
            <div class="chart-wrap"><canvas id="btcChart"></canvas></div>
        </div>

        <div class="equal-col">
            <div class="card">
                <h2 style="margin-top:0; font-size:1.05rem; color:#f59e0b;">Bitcoin 3-fach KI-Prognose (RF + GBR + ExtraTrees)</h2>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Horizont</th><th>Zielkurs &amp; Korridor</th><th>Erw.</th><th>Steig-W.</th><th>Backtest</th></tr></thead>
                        <tbody>{_pred_rows(btc_preds)}</tbody>
                    </table>
                </div>
            </div>
            <div class="card">
                <h2 style="margin-top:0; font-size:1.05rem; color:#38bdf8;">Ethereum 3-fach KI-Prognose (7T – 12W)</h2>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Horizont</th><th>Zielkurs &amp; Korridor</th><th>Erw.</th><th>Steig-W.</th><th>Backtest</th></tr></thead>
                        <tbody>{_pred_rows(eth_preds)}</tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <!-- ==================== SEITE 2: EXPERTEN, MAKRO & RECHNER ==================== -->
    <div id="page2" class="page-section">
        <div class="equal-col">
            <div class="card" style="border-top: 4px solid {power_law['color']};">
                <h2 style="margin-top:0; font-size:1.08rem;">Bitcoin Power-Law Langfrist-Kompass</h2>
                <div style="font-size:0.84rem; color:#cbd5e1; margin-bottom:10px;">
                    Mathematisches Langfrist-Modell seit Genesis-Block (Tag {fmt_de(power_law['days'], 0)}) – Orientierung statt Tagesrauschen:
                </div>
                <div style="margin-bottom:8px;">
                    <span style="display:inline-block; padding:4px 10px; border-radius:6px; font-weight:800; font-size:0.8rem; background:{power_law['color']}22; color:{power_law['color']}; border:1px solid {power_law['color']}66;">{power_law['zone']}</span>
                </div>
                <div style="display:flex; justify-content:space-between; font-size:0.82rem; margin-top:10px; flex-wrap:wrap; gap:6px;">
                    <span>Boden: <strong class="num">{fmt_de(power_law['support_eur'], 0, ' €')}</strong></span>
                    <span>Fair Value: <strong class="num" style="color:#f59e0b;">{fmt_de(power_law['fair_eur'], 0, ' €')}</strong></span>
                    <span>Blase: <strong class="num">{fmt_de(power_law['top_eur'], 0, ' €')}</strong></span>
                </div>
                <div class="bar-bg"><div class="bar-fill" style="width:{power_law['pos_pct']}%;"></div></div>
                <div style="font-size:0.78rem; color:#94a3b8; margin-top:7px;">
                    Aktueller BTC-Kurs liegt <strong class="num">{fmt_de_signed(power_law['diff_pct'], 1, ' %')}</strong> zum historischen Power-Law Fair Value.
                </div>
            </div>

            <div class="card" style="border-top: 4px solid #f59e0b;">
                <h2 style="margin-top:0; font-size:1.08rem;">„Zoom-Out“ Langfrist-Check (3 Jahre)</h2>
                <div style="font-size:0.84rem; color:#cbd5e1;">
                    Historischer 3-Jahres-Performance-Vergleich verschiedener Anlageklassen (Vergangenheitswerte sind kein Indikator für künftige Entwicklungen):
                </div>
                <div class="zoom-grid">{zoom_html}</div>
            </div>
        </div>

        <div class="equal-col">
            <div class="card">
                <h2 style="margin-top:0; font-size:1.08rem; color:#f59e0b;">Deutschsprachige Krypto-Experten (Blocktrainer, BTC-ECHO &amp; Bitcoin2Go)</h2>
                <ul style="list-style:none; padding:0; margin:0; font-size:0.86rem;">
                    {_news_list_html(de_news, "Aktuell keine deutschsprachigen RSS-Beiträge abrufbar.")}
                </ul>
            </div>
            <div class="card">
                <h2 style="margin-top:0; font-size:1.08rem; color:#38bdf8;">Internationale Schlagzeilen (CoinDesk, Cointelegraph &amp; Bitcoin Magazine)</h2>
                <ul style="list-style:none; padding:0; margin:0; font-size:0.86rem;">
                    {_news_list_html(intl_news, "Aktuell keine internationalen Schlagzeilen abrufbar.")}
                </ul>
            </div>
        </div>

        <div class="equal-col">
            <div class="card">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                    <h2 style="margin:0; font-size:1.08rem;">Portfolio-Rechner &amp; Stresstest (100 % lokal)</h2>
                    <div style="display:flex; gap:6px;">
                        <button class="btn" onclick="exportLocalBackup()" title="Lokale Daten als JSON sichern">💾 Backup</button>
                        <button class="btn" onclick="document.getElementById('backupFile').click()" title="Backup-Datei wiederherstellen">📂 Laden</button>
                        <input type="file" id="backupFile" accept=".json" style="display:none;" onchange="importLocalBackup(event)">
                    </div>
                </div>
                <div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px;">
                    <label>BTC Bestand: <input type="number" id="myBtc" step="0.001" min="0" placeholder="z.B. 0.25" style="width:110px;"></label>
                    <label>ETH Bestand: <input type="number" id="myEth" step="0.01" min="0" placeholder="z.B. 2.5" style="width:110px;"></label>
                </div>
                <div id="portfolioResult" style="background:rgba(11,18,32,0.85); padding:14px; border-radius:10px; line-height:1.6; font-size:0.88rem; margin-bottom:12px;"></div>
                <div style="background:rgba(11,18,32,0.65); padding:12px; border-radius:10px; border:1px solid rgba(148,163,184,0.14);">
                    <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.82rem; margin-bottom:6px;">
                        <strong>Was-wäre-wenn Stresstest:</strong>
                        <span id="stressLabel" class="num" style="font-weight:800; color:#f59e0b;">0 %</span>
                    </div>
                    <input type="range" id="stressSlider" min="-60" max="150" step="5" value="0" style="width:100%; accent-color:#f59e0b; padding:0; border:none;">
                    <div style="display:flex; gap:5px; flex-wrap:wrap; margin-top:6px;">
                        <button class="btn" style="padding:3px 8px; font-size:0.74rem;" onclick="setStress(-50)">−50 %</button>
                        <button class="btn" style="padding:3px 8px; font-size:0.74rem;" onclick="setStress(-25)">−25 %</button>
                        <button class="btn" style="padding:3px 8px; font-size:0.74rem;" onclick="setStress(0)">0 %</button>
                        <button class="btn" style="padding:3px 8px; font-size:0.74rem;" onclick="setStress(50)">+50 %</button>
                        <button class="btn" style="padding:3px 8px; font-size:0.74rem;" onclick="setStress(100)">+100 %</button>
                    </div>
                    <div id="stressResult" style="font-size:0.83rem; color:#cbd5e1; margin-top:8px;"></div>
                </div>
            </div>

            <div class="card">
                <h2 style="margin-top:0; font-size:1.08rem;">Tranchen- &amp; Sparplan-Rechenbeispiel</h2>
                <div style="display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin-bottom:12px;">
                    <label>Betrag (€): <input type="number" id="budgetInput" value="2000" min="50" step="50" style="width:105px;"></label>
                    <label>Aufteilung:
                        <select id="splitSelect">
                            <option value="100">100 % BTC</option>
                            <option value="70" selected>70 % BTC / 30 % ETH</option>
                            <option value="50">50 % BTC / 50 % ETH</option>
                        </select>
                    </label>
                </div>
                <div id="trancheResult" style="background:rgba(11,18,32,0.85); padding:14px; border-radius:10px; line-height:1.6; font-size:0.88rem; margin-bottom:14px;"></div>

                <h3 style="margin:0 0 8px 0; font-size:1rem; color:#38bdf8;">Langfrist-Zukunfts-Simulator (Modellrechnung)</h3>
                <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:8px; font-size:0.82rem;">
                    <label>Start (€): <input type="number" id="simStart" value="10000" min="0" step="500" style="width:92px; padding:5px 7px;"></label>
                    <label>Monatl. (€): <input type="number" id="simMonthly" value="300" min="0" step="50" style="width:82px; padding:5px 7px;"></label>
                    <label>Jahre: <input type="number" id="simYears" value="10" min="1" max="25" style="width:60px; padding:5px 7px;"></label>
                    <button class="btn" style="padding:5px 8px; font-size:0.74rem;" onclick="usePortfolioForSim()">Bestand übernehmen</button>
                </div>
                <div id="simResult" style="background:rgba(11,18,32,0.85); padding:12px; border-radius:10px; font-size:0.83rem; line-height:1.55;"></div>
            </div>
        </div>

        <div class="card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                <h2 style="margin:0; font-size:1.08rem;">Lokaler Haltefrist- &amp; Tranchen-Tracker (100 % lokal im Browser)</h2>
                <span style="font-size:0.74rem; color:#94a3b8;">Unverbindliche Übersicht zur 1-Jahres-Frist (DE: § 23 EStG) – keine Steuerberatung</span>
            </div>
            <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin-bottom:12px; font-size:0.84rem;">
                <input type="date" id="lotDate" style="padding:6px 8px;">
                <select id="lotCoin" style="padding:6px 8px;">
                    <option value="BTC">BTC</option>
                    <option value="ETH">ETH</option>
                </select>
                <input type="number" id="lotAmount" step="0.0001" min="0" placeholder="Menge (z.B. 0.05)" style="width:130px; padding:6px 8px;">
                <input type="number" id="lotCost" step="1" min="0" placeholder="Kaufpreis ges. (€)" style="width:140px; padding:6px 8px;">
                <button class="btn" style="background:#f59e0b; color:#0b1120; border-color:#f59e0b;" onclick="addLot()">+ Tranche speichern</button>
            </div>
            <div id="lotSummary" style="font-size:0.84rem; color:#cbd5e1; margin-bottom:8px;"></div>
            <div class="tbl-wrap">
                <table>
                    <thead><tr><th>Kaufdatum</th><th>Coin</th><th>Menge</th><th>Kaufpreis</th><th>Aktuell</th><th>G/V</th><th>Haltefrist (&gt;365T)</th><th></th></tr></thead>
                    <tbody id="lotTableBody"></tbody>
                </table>
            </div>
        </div>

        <div class="grid">
            <div class="card" style="border-top: 3px solid {sc['fed']['color']};">
                <div class="kpi-label">Fed Net Liquidity &amp; Realzins</div>
                <div class="kpi-value num">{nl_str}</div>
                <div class="kpi-sub">30T: {fmt_de_signed(f_latest['NET_LIQ_CHG_30D'], 1, '%')} | Realzins 10J: {real10_str}</div>
                {_sig_badge(sc['fed'])}
            </div>
            <div class="card" style="border-top: 3px solid {sc['hy']['color']};">
                <div class="kpi-label">US Kreditstress &amp; Wall-Street VIX</div>
                <div class="kpi-value num">HY: {hy_str} | VIX: {vix_str}</div>
                <div class="kpi-sub">(&lt;4 % entspannt | &gt;5 % Stress)</div>
                {_sig_badge(sc['hy'])}
            </div>
            <div class="card" style="border-top: 3px solid {sc['funding']['color']};">
                <div class="kpi-label">Derivate: Funding &amp; Open Interest</div>
                <div class="kpi-value num">{fr_val}</div>
                <div class="kpi-sub">{oi_str} ({deriv['source']}) | ETH FR: {eth_fr_val}</div>
                {_sig_badge(sc['funding'])}
            </div>
            <div class="card" style="border-top: 3px solid {sc['hash']['color']};">
                <div class="kpi-label">On-Chain Hash Ribbons (Miner)</div>
                <div class="kpi-value num">{hr_val}</div>
                <div class="kpi-sub">30T vs. 60T Hashrate-Trend</div>
                {_sig_badge(sc['hash'])}
            </div>
        </div>

        <div class="card">
            <div style="display:flex; justify-content:space-between; flex-wrap:wrap; font-size:0.86rem; gap:6px;">
                <strong>Bitcoin-Halving-Zyklus (Halving 4: 20.04.2024)</strong>
                <span>Tag <strong>{halving['days_since']}</strong> | Fortschritt: <strong>{fmt_de(halving['pct'], 1, ' %')}</strong> | Noch ca. {halving['days_left']} Tage bis Halving 5</span>
            </div>
            <div class="bar-bg"><div class="bar-fill" style="width:{halving['pct']}%;"></div></div>
        </div>

        <div class="card">
            <h2 style="margin-top:0; font-size:1.05rem;">Historische Bitcoin-Saisonalität (Ø Monatsrendite, 5 Jahre)</h2>
            <div class="season-grid">{season_html}</div>
        </div>

        <div class="two-col">
            <div class="card">
                <h2 style="margin-top:0; font-size:1.08rem;">Globaler Akteurs-Radar (30-Tage-Trend)</h2>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Akteurs-Gruppe</th><th>30T-Index</th></tr></thead>
                        <tbody>{actor_rows_html}</tbody>
                    </table>
                </div>
            </div>
            <div class="card">
                <h2 style="margin-top:0; font-size:1.08rem;">Top-Treiber der KI (inkl. 45T Liquiditäts-Lag)</h2>
                <div style="height:230px; position:relative; margin-bottom:14px;"><canvas id="driverChart"></canvas></div>
                <h3 style="margin:12px 0 6px 0; font-size:0.96rem;">90-Tage-Korrelation mit Bitcoin</h3>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Markt / Akteur</th><th>Korr.</th><th>Regime</th></tr></thead>
                        <tbody>{corr_rows_html}</tbody>
                    </table>
                </div>
            </div>
        </div>

        <div class="card">
            <h2 style="margin-top:0; font-size:1.08rem;">Prognose-Kontrolle (Historische Selbstprüfung aus Log)</h2>
            {audit_html}
        </div>
    </div>

    <!-- ==================== SEITE 3: KI-INTELLIGENZ, ON-CHAIN & GLOSSAR ==================== -->
    <div id="page3" class="page-section">
        <div class="regime-box">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
                <span style="display:inline-block; background:{regime['color']}; color:#0b1120; font-weight:800; padding:4px 12px; border-radius:999px; font-size:0.86rem;">🤖 KI-Marktregime-Diagnose</span>
                <span style="font-size:0.82rem; color:#cbd5e1;">4W-Modell-Konsens: <strong class="num" style="color:#fbbf24;">{regime['consensus_4w']} %</strong> (RF / GBR / ExtraTrees)</span>
            </div>
            <h2 style="margin:4px 0 8px 0; font-size:1.22rem; color:{regime['color']};">{regime['regime']}</h2>
            <p style="margin:0 0 8px 0; line-height:1.55; font-size:0.9rem; color:#e2e8f0;">{regime['summary']} {regime['defi_note']}</p>
            <div style="font-size:0.83rem; color:#94a3b8;"><strong style="color:#f8fafc;">Analytischer Fokus in diesem Regime:</strong> {regime['focus']}</div>
        </div>

        <div class="equal-col">
            <div class="card">
                <h2 style="margin-top:0; font-size:1.06rem; color:#f59e0b;">🔬 KI-Ensemble-Transparenz (Einzelmodelle &amp; Einigkeit)</h2>
                <p style="font-size:0.8rem; color:#94a3b8; margin-top:0;">
                    Hier siehst du, wie stark sich die drei unabhängigen KI-Modelle einig sind. Hohe Einigkeit (&gt; 75 %) deutet auf ein klares Muster hin; geringe Einigkeit mahnt zu besonderer Vorsicht.
                </p>
                <div class="tbl-wrap">
                    <table>
                        <thead><tr><th>Horizont</th><th>Random Forest</th><th>Grad. Boost</th><th>ExtraTrees</th><th>Ensemble</th><th>Konsens</th></tr></thead>
                        <tbody>{ensemble_rows_html}</tbody>
                    </table>
                </div>
            </div>

            <div class="card">
                <h2 style="margin-top:0; font-size:1.06rem; color:#38bdf8;">📈 Fear &amp; Greed 30-Tage-Stimmungsverlauf</h2>
                <div style="font-size:0.8rem; color:#cbd5e1; margin-bottom:10px;">
                    Aktuell: <strong class="num">{fng['value']}/100</strong> ({fng['label']}) |
                    Ø 7 Tage: <strong class="num">{fmt_de(fng.get('avg7'), 1)}</strong> |
                    Ø 30 Tage: <strong class="num">{fmt_de(fng.get('avg30'), 1)}</strong>
                </div>
                <div style="height:220px; position:relative;"><canvas id="fngChart"></canvas></div>
            </div>
        </div>

        <div class="card">
            <h2 style="margin-top:0; font-size:1.08rem;">🔭 Datenbasierte 12-Monats-Szenario-Matrix (Bär / Basis / Bulle)</h2>
            <p style="font-size:0.81rem; color:#94a3b8; margin-top:0;">
                Dynamische Modellrechnung aus aktueller 30T-Volatilität ({fmt_de(f_latest['VOL_30D'], 1, ' %')}) und Power-Law-Bewertung – dient der Risikoeinschätzung möglicher Marktpfade (keine Prognosegarantie).
            </p>
            <div class="three-col" style="margin-bottom:0;">
                {scenario_cards_html}
            </div>
        </div>

        <div class="grid">
            <div class="card" style="border-top: 3px solid {sc['defi']['color']};">
                <div class="kpi-label">DeFiLlama: Globales &amp; ETH TVL</div>
                <div class="kpi-value num">{fmt_de(defi_info.get('global_tvl_mrd'), 1, ' Mrd. $')}</div>
                <div class="kpi-sub">30T: {fmt_de_signed(defi_info.get('global_chg30'), 1, ' %')} | ETH TVL: {fmt_de(defi_info.get('eth_tvl_mrd'), 1, ' Mrd. $')} ({fmt_de_signed(defi_info.get('eth_chg30'), 1, ' %')})</div>
                {_sig_badge(sc['defi'])}
            </div>
            <div class="card" style="border-top: 3px solid #f59e0b;">
                <div class="kpi-label">Blockchain.info: Aktive BTC-Adressen</div>
                <div class="kpi-value num">{fmt_de(bc_fund.get('active_addr_now'), 0)} / Tag</div>
                <div class="kpi-sub">7T-Schnitt vs. vor 30T: {fmt_de_signed(bc_fund.get('active_addr_chg30'), 1, ' %')}</div>
                <div style="font-size:0.77rem; color:#94a3b8; margin-top:8px;">Miner-Umsatz (Ø 7T): <strong class="num" style="color:#e2e8f0;">{fmt_de(bc_fund.get('miner_rev_mio'), 2, ' Mio. $/Tag')}</strong> ({fmt_de_signed(bc_fund.get('miner_rev_chg30'), 1, ' %')})</div>
            </div>
            <div class="card" style="border-top: 3px solid #a855f7;">
                <div class="kpi-label">Lightning Network (Layer-2 Adoption)</div>
                <div class="kpi-value num">{fmt_de(lightning.get('btc_capacity'), 0, ' BTC')}</div>
                <div class="kpi-sub">Aktive Nodes: {fmt_de(lightning.get('node_count'), 0)} | Kanäle: {fmt_de(lightning.get('channel_count'), 0)}</div>
                <div style="font-size:0.77rem; color:#94a3b8; margin-top:8px;">Quelle: Mempool.space Public Lightning API</div>
            </div>
            <div class="card" style="border-top: 3px solid {sc['nfci']['color']};">
                <div class="kpi-label">Makro-Tiefen-Scanner (FRED)</div>
                <div class="kpi-value num">NFCI: {nfci_str} | 10J−2J: {t10y2y_str}</div>
                <div class="kpi-sub">10J Inflationserwartung: {breakeven_str} | SOFR: {sofr_str}</div>
                {_sig_badge(sc['nfci'])}
            </div>
        </div>

        <div class="card">
            <h2 style="margin-top:0; font-size:1.06rem; color:#38bdf8;">🏛️ Offizielle Notenbank-Meldungen (US Federal Reserve &amp; EZB Direkt-Feed)</h2>
            <ul style="list-style:none; padding:0; margin:0; font-size:0.85rem;">
                {_news_list_html(cb_news, "Aktuell keine neuen Notenbank-Pressemitteilungen abrufbar.")}
            </ul>
        </div>

        <div class="card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:12px;">
                <div>
                    <h2 style="margin:0; font-size:1.08rem; color:#f59e0b;">📚 Interaktives Erklär- &amp; Indikatoren-Glossar</h2>
                    <div style="font-size:0.79rem; color:#94a3b8; margin-top:2px;">Jede Kennzahl verständlich erklärt – direkt mit dem aktuellen Live-Wert verknüpft.</div>
                </div>
                <input type="text" id="glossarySearch" placeholder="🔍 Begriff suchen (z.B. Mayer, NFCI, RSI)..." oninput="filterGlossary()" style="min-width:250px;">
            </div>
            <div class="glossary-grid" id="glossaryGrid">
                {glossary_html}
            </div>
        </div>

        <div class="card">
            <h2 style="margin-top:0; font-size:1.04rem;">🛡️ Datenquellen-Status &amp; Ausfallsicherheit (Live-Systemcheck)</h2>
            <p style="font-size:0.79rem; color:#94a3b8; margin-top:0;">
                Jede Quelle ist unabhängig abgesichert: Fällt ein externer Dienst aus, läuft das Dashboard stabil mit sicheren Fallback-Werten weiter.
            </p>
            <div class="health-grid">
                {health_pills_html}
            </div>
        </div>
    </div>

    <footer style="margin-top:22px; padding:16px; border-top:1px solid rgba(148,163,184,0.16); color:#94a3b8; font-size:0.76rem; line-height:1.55; text-align:center;">
        <strong>Haftungsausschluss &amp; Datenschutz:</strong> Dieses Dashboard stellt eine rein technische, automatisierte Aufbereitung öffentlich zugänglicher Marktdaten dar. Es erfolgt ausdrücklich <strong>keine Finanz-, Anlage-, Rechts- oder Steuerberatung</strong>. Kryptowährungen unterliegen hohen Wertschwankungen bis hin zum Totalverlust. Jede finanzielle Entscheidung erfolgt eigenverantwortlich. Alle persönlichen Eingaben (Bestände, Tranchen, Rechner) werden ausschließlich lokal im Browser des jeweiligen Nutzers (<code>localStorage</code>) gespeichert und nicht an Dritte übertragen.
    </footer>
</div>

<script>
const CHART_DATA = {json.dumps(chart_payload)};
const DRIVER_LABELS = {json.dumps([d['label'] for d in top_drivers])};
const DRIVER_DATA = {json.dumps([d['pct'] for d in top_drivers])};
const FNG_LABELS = {json.dumps(fng.get('hist_labels', []))};
const FNG_VALS = {json.dumps(fng.get('hist_vals', []))};

let btcChart = null;
let driverChart = null;
let fngChart = null;
let activeAsset = 'btc';
let activeDays = 365;

function renderMainChart() {{
    const ds = CHART_DATA[activeAsset];
    const n = Math.min(activeDays, CHART_DATA.labels.length);
    const l = CHART_DATA.labels.slice(-n);
    const p = ds.price.slice(-n);
    const s = ds.sma200.slice(-n);
    const w50 = ds.wma50.slice(-n);
    const w200 = ds.wma200.slice(-n);
    const vals = [...p, ...s, ...w50, ...w200].filter(v => v !== null);
    const step = ds.step;
    const yMin = Math.max(0, Math.floor((Math.min(...vals) * 0.92) / step) * step);
    const yMax = Math.ceil((Math.max(...vals) * 1.05) / step) * step;

    document.getElementById('chartTitle').textContent = (activeAsset === 'btc' ? 'Bitcoin' : 'Ethereum') + '-Verlauf vs. 200T-, 50W- & 200W-Linie';

    if (btcChart) btcChart.destroy();
    btcChart = new Chart(document.getElementById('btcChart'), {{
        type: 'line',
        data: {{
            labels: l,
            datasets: [
                {{ label: ds.name, data: p, borderColor: ds.color, borderWidth: 2.2, pointRadius: 0 }},
                {{ label: '200-Tage-Linie', data: s, borderColor: '#38bdf8', borderWidth: 1.8, borderDash: [6, 4], pointRadius: 0 }},
                {{ label: '50-Wochen-Linie', data: w50, borderColor: '#c084fc', borderWidth: 1.8, pointRadius: 0 }},
                {{ label: '200-Wochen-Linie (Boden)', data: w200, borderColor: '#22c55e', borderWidth: 1.8, borderDash: [3, 3], pointRadius: 0 }}
            ]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            interaction: {{ mode: 'index', intersect: false }},
            plugins: {{ legend: {{ labels: {{ color: '#e2e8f0', boxWidth: 14 }} }} }},
            scales: {{
                x: {{ ticks: {{ color: '#94a3b8', maxTicksLimit: 10 }}, grid: {{ color: 'rgba(148,163,184,0.08)' }} }},
                y: {{ min: yMin, max: yMax, ticks: {{ color: '#94a3b8' }}, grid: {{ color: 'rgba(148,163,184,0.14)' }} }}
            }}
        }}
    }});
}}

function setAsset(asset, btn) {{
    activeAsset = asset;
    document.querySelectorAll('.asset-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    renderMainChart();
}}

function setRange(days, btn) {{
    activeDays = days;
    document.querySelectorAll('.range-btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    renderMainChart();
}}

function ensureDriverChart() {{
    if (driverChart) {{ driverChart.resize(); return; }}
    driverChart = new Chart(document.getElementById('driverChart'), {{
        type: 'bar',
        data: {{
            labels: DRIVER_LABELS,
            datasets: [{{ label: 'Gewicht (%)', data: DRIVER_DATA, backgroundColor: '#38bdf8', borderRadius: 4 }}]
        }},
        options: {{
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: false }} }},
            scales: {{
                x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: 'rgba(148,163,184,0.14)' }} }},
                y: {{ ticks: {{ color: '#e2e8f0' }}, grid: {{ display: false }} }}
            }}
        }}
    }});
}}

function ensureFngChart() {{
    if (fngChart) {{ fngChart.resize(); return; }}
    if (!FNG_VALS || FNG_VALS.length === 0) return;
    fngChart = new Chart(document.getElementById('fngChart'), {{
        type: 'line',
        data: {{
            labels: FNG_LABELS,
            datasets: [{{
                label: 'Fear & Greed (0–100)',
                data: FNG_VALS,
                borderColor: '#f59e0b',
                backgroundColor: 'rgba(245, 158, 11, 0.14)',
                fill: true,
                tension: 0.25,
                borderWidth: 2.2,
                pointRadius: 2.2
            }}]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ display: false }} }},
            scales: {{
                x: {{ ticks: {{ color: '#94a3b8', maxTicksLimit: 8 }}, grid: {{ color: 'rgba(148,163,184,0.08)' }} }},
                y: {{ min: 0, max: 100, ticks: {{ color: '#94a3b8' }}, grid: {{ color: 'rgba(148,163,184,0.14)' }} }}
            }}
        }}
    }});
}}

function switchPage(num) {{
    [1, 2, 3].forEach(i => {{
        document.getElementById('page' + i).classList.toggle('active', i === num);
        document.getElementById('tabBtn' + i).classList.toggle('active', i === num);
    }});
    window.scrollTo({{ top: 0, behavior: 'smooth' }});
    if (num === 1 && btcChart) btcChart.resize();
    if (num === 2) setTimeout(ensureDriverChart, 60);
    if (num === 3) setTimeout(ensureFngChart, 60);
}}

function filterGlossary() {{
    const q = (document.getElementById('glossarySearch').value || '').toLowerCase().trim();
    document.querySelectorAll('.glossary-item').forEach(el => {{
        const txt = el.getAttribute('data-search') || '';
        el.style.display = (!q || txt.includes(q)) ? 'block' : 'none';
    }});
}}

renderMainChart();

const CURRENT_SCORE = {score};
let BTC_PRICE = {round(float(latest['BTC_EUR']), 2)};
let ETH_PRICE = {round(float(latest.get('ETH_EUR', 1)), 2)};

function updatePortfolio() {{
    const btc = parseFloat(document.getElementById('myBtc').value) || 0;
    const eth = parseFloat(document.getElementById('myEth').value) || 0;
    localStorage.setItem('dash_myBtc', btc);
    localStorage.setItem('dash_myEth', eth);
    const btcVal = btc * BTC_PRICE;
    const ethVal = eth * ETH_PRICE;
    const total = btcVal + ethVal;
    if (total <= 0) {{
        document.getElementById('portfolioResult').innerHTML = "<span style='color:#94a3b8;'>Trage oben deine Bestände ein – Berechnung erfolgt 100 % lokal im Browser.</span>";
        return;
    }}
    const btcPct = (btcVal / total) * 100;
    const ethPct = (ethVal / total) * 100;
    let rebal = "Aktuelle Gewichtung liegt im Bereich einer 70/30-Aufteilung (65–75 % BTC).";
    if (btcPct < 65) rebal = "BTC-Anteil liegt unter 65 % (rechnerisch untergewichtet gegenüber einem 70/30-Verhältnis).";
    else if (btcPct > 75) rebal = "BTC-Anteil liegt über 75 % (rechnerisch übergewichtet gegenüber einem 70/30-Verhältnis).";

    document.getElementById('portfolioResult').innerHTML = `
        <strong>Aktueller Gesamtwert:</strong> <span class="num">${{total.toLocaleString('de-DE', {{maximumFractionDigits: 0}})}} €</span><br>
        <strong>BTC:</strong> ${{btcVal.toLocaleString('de-DE', {{maximumFractionDigits: 0}})}} € (${{btcPct.toFixed(1)}} %) |
        <strong>ETH:</strong> ${{ethVal.toLocaleString('de-DE', {{maximumFractionDigits: 0}})}} € (${{ethPct.toFixed(1)}} %)<br>
        <span style="color:#38bdf8; font-size:0.82rem;">${{rebal}}</span>
    `;
    updateStressTest();
}}

function setStress(val) {{
    document.getElementById('stressSlider').value = val;
    updateStressTest();
}}

function updateStressTest() {{
    const pct = parseFloat(document.getElementById('stressSlider').value) || 0;
    const lbl = document.getElementById('stressLabel');
    lbl.textContent = (pct >= 0 ? '+' : '') + pct + ' %';
    lbl.style.color = pct > 0 ? '#4ade80' : (pct < 0 ? '#f87171' : '#f59e0b');
    const btc = parseFloat(document.getElementById('myBtc').value) || 0;
    const eth = parseFloat(document.getElementById('myEth').value) || 0;
    const total = btc * BTC_PRICE + eth * ETH_PRICE;
    const box = document.getElementById('stressResult');
    if (total <= 0) {{
        box.innerHTML = "<span style='color:#94a3b8;'>Bestände oben eintragen, um Marktszenarien zu simulieren.</span>";
        return;
    }}
    const simTotal = total * (1 + pct / 100);
    const diff = simTotal - total;
    const dCol = diff >= 0 ? '#4ade80' : '#f87171';
    box.innerHTML = `Simulierter Wert bei ${{pct >= 0 ? '+' : ''}}${{pct}} %: <strong class="num">${{Math.round(simTotal).toLocaleString('de-DE')}} €</strong> (<span class="num" style="color:${{dCol}};">${{diff >= 0 ? '+' : ''}}${{Math.round(diff).toLocaleString('de-DE')}} €</span>)`;
}}
document.getElementById('myBtc').value = localStorage.getItem('dash_myBtc') || '';
document.getElementById('myEth').value = localStorage.getItem('dash_myEth') || '';
document.getElementById('myBtc').addEventListener('input', updatePortfolio);
document.getElementById('myEth').addEventListener('input', updatePortfolio);
updatePortfolio();

function updateTrancheCalc() {{
    const budget = parseFloat(document.getElementById('budgetInput').value) || 0;
    const btcShare = parseFloat(document.getElementById('splitSelect').value) / 100;
    const ethShare = 1 - btcShare;
    let tranches = 4, rhythm = "wöchentlich über 4 Wochen";
    if (CURRENT_SCORE >= 75) {{ tranches = 3; rhythm = "gestaffelt über 3 Wochen (starke Kaufzone)"; }}
    else if (CURRENT_SCORE < 40) {{ tranches = 6; rhythm = "sehr defensiv über 6 Wochen (Markt überhitzt)"; }}

    const perTranche = budget / tranches;
    const btcEur = perTranche * btcShare;
    const ethEur = perTranche * ethShare;
    document.getElementById('trancheResult').innerHTML = `
        <strong>Rechenbeispiel bei Index ${{CURRENT_SCORE}}/100:</strong> ${{tranches}} Teilbeträge (${{rhythm}})<br>
        <strong>Pro Teilbetrag:</strong> ${{perTranche.toFixed(0)}} € &rarr;
        <strong>BTC:</strong> ${{btcEur.toFixed(0)}} € (~${{(btcEur / BTC_PRICE).toFixed(5)}} BTC)
        ${{ethShare > 0 ? ` | <strong>ETH:</strong> ${{ethEur.toFixed(0)}} € (~${{(ethEur / ETH_PRICE).toFixed(4)}} ETH)` : ""}}<br>
        <span style="color:#94a3b8; font-size:0.78rem;">Rein mathematisches Aufteilungsbeispiel – keine Anlage- oder Kaufempfehlung.</span>
    `;
}}
document.getElementById('budgetInput').addEventListener('input', updateTrancheCalc);
document.getElementById('splitSelect').addEventListener('change', updateTrancheCalc);
updateTrancheCalc();

document.getElementById('stressSlider').addEventListener('input', updateStressTest);
updateStressTest();

// === LANGFRIST-ZUKUNFTS-SIMULATOR ===
function usePortfolioForSim() {{
    const btc = parseFloat(document.getElementById('myBtc').value) || 0;
    const eth = parseFloat(document.getElementById('myEth').value) || 0;
    const total = Math.round(btc * BTC_PRICE + eth * ETH_PRICE);
    if (total > 0) {{
        document.getElementById('simStart').value = total;
        updateSimulator();
    }}
}}

function calcFV(start, monthly, annualRate, years) {{
    const r = annualRate / 12;
    const n = years * 12;
    if (r === 0) return start + monthly * n;
    return start * Math.pow(1 + r, n) + monthly * ((Math.pow(1 + r, n) - 1) / r);
}}

function updateSimulator() {{
    const start = parseFloat(document.getElementById('simStart').value) || 0;
    const monthly = parseFloat(document.getElementById('simMonthly').value) || 0;
    const years = Math.max(1, Math.min(25, parseInt(document.getElementById('simYears').value) || 10));
    const invested = start + monthly * years * 12;
    const fvCons = calcFV(start, monthly, 0.08, years);
    const fvMid = calcFV(start, monthly, 0.15, years);
    const fvOpt = calcFV(start, monthly, 0.25, years);
    document.getElementById('simResult').innerHTML = `
        <div style="color:#94a3b8; margin-bottom:6px;">Eingezahlt nach <strong>${{years}} J.</strong>: <span class="num">${{Math.round(invested).toLocaleString('de-DE')}} €</span></div>
        <div>• <strong>Konservativ (8 % p.a.):</strong> <span class="num" style="color:#cbd5e1;">${{Math.round(fvCons).toLocaleString('de-DE')}} €</span> <span style="color:#64748b;">(~${{Math.round(fvCons * 0.04 / 12).toLocaleString('de-DE')}} €/Mon. bei 4 %)</span></div>
        <div>• <strong>Mittel (15 % p.a.):</strong> <span class="num" style="color:#f59e0b; font-weight:700;">${{Math.round(fvMid).toLocaleString('de-DE')}} €</span> <span style="color:#64748b;">(~${{Math.round(fvMid * 0.04 / 12).toLocaleString('de-DE')}} €/Mon. bei 4 %)</span></div>
        <div>• <strong>Optimistisch (25 % p.a.):</strong> <span class="num" style="color:#4ade80;">${{Math.round(fvOpt).toLocaleString('de-DE')}} €</span> <span style="color:#64748b;">(~${{Math.round(fvOpt * 0.04 / 12).toLocaleString('de-DE')}} €/Mon. bei 4 %)</span></div>
        <div style="color:#64748b; font-size:0.74rem; margin-top:5px;">Unverbindliche Zinseszins-Modellrechnung ohne Gewähr (keine Renditeprognose).</div>
    `;
}}
['simStart', 'simMonthly', 'simYears'].forEach(id => document.getElementById(id).addEventListener('input', updateSimulator));
updateSimulator();

// === LOKALER HALTEFRIST- & TRANCHEN-TRACKER (100 % localStorage) ===
function getLots() {{
    try {{ return JSON.parse(localStorage.getItem('dash_lots_v1') || '[]'); }} catch (e) {{ return []; }}
}}
function saveLots(lots) {{
    localStorage.setItem('dash_lots_v1', JSON.stringify(lots));
}}
function addLot() {{
    const dt = document.getElementById('lotDate').value;
    const coin = document.getElementById('lotCoin').value;
    const amt = parseFloat(document.getElementById('lotAmount').value);
    const cost = parseFloat(document.getElementById('lotCost').value);
    if (!dt || !amt || amt <= 0 || !cost || cost <= 0) {{
        alert('Bitte Kaufdatum, Menge und Kaufpreis vollständig eingeben.');
        return;
    }}
    const lots = getLots();
    lots.push({{ id: Date.now(), date: dt, coin, amount: amt, cost }});
    lots.sort((a, b) => a.date.localeCompare(b.date));
    saveLots(lots);
    document.getElementById('lotAmount').value = '';
    document.getElementById('lotCost').value = '';
    renderLots();
}}
function deleteLot(id) {{
    saveLots(getLots().filter(l => l.id !== id));
    renderLots();
}}
function renderLots() {{
    const lots = getLots();
    const tbody = document.getElementById('lotTableBody');
    const sumBox = document.getElementById('lotSummary');
    if (lots.length === 0) {{
        tbody.innerHTML = "<tr><td colspan='8' style='color:#94a3b8;'>Noch keine Tranchen eingetragen. Alle Einträge bleiben ausschließlich lokal auf diesem Gerät.</td></tr>";
        sumBox.innerHTML = "";
        return;
    }}
    const todayMs = new Date().setHours(0, 0, 0, 0);
    let totCost = 0, totVal = 0, longTermVal = 0;
    tbody.innerHTML = lots.map(l => {{
        const px = l.coin === 'BTC' ? BTC_PRICE : ETH_PRICE;
        const curVal = l.amount * px;
        const pnl = curVal - l.cost;
        const pnlPct = (pnl / l.cost) * 100;
        const days = Math.floor((todayMs - new Date(l.date).getTime()) / 86400000);
        const isLong = days > 365;
        totCost += l.cost;
        totVal += curVal;
        if (isLong) longTermVal += curVal;
        const badge = isLong
            ? `<span style='padding:2px 7px; border-radius:5px; font-size:0.72rem; font-weight:700; background:#22c55e22; color:#4ade80; border:1px solid #22c55e55;'>&gt; 1 Jahr (${{days}}T)</span>`
            : `<span style='padding:2px 7px; border-radius:5px; font-size:0.72rem; font-weight:700; background:#eab30822; color:#fde047; border:1px solid #eab30855;'>Noch ${{Math.max(0, 366 - days)}}T</span>`;
        const pCol = pnl >= 0 ? '#4ade80' : '#f87171';
        return `<tr>
            <td class='num'>${{l.date.split('-').reverse().join('.')}}</td>
            <td><strong>${{l.coin}}</strong></td>
            <td class='num'>${{l.amount}}</td>
            <td class='num'>${{Math.round(l.cost).toLocaleString('de-DE')}} €</td>
            <td class='num'>${{Math.round(curVal).toLocaleString('de-DE')}} €</td>
            <td class='num' style='color:${{pCol}}; font-weight:700;'>${{pnl >= 0 ? '+' : ''}}${{Math.round(pnl).toLocaleString('de-DE')}} € (${{pnlPct >= 0 ? '+' : ''}}${{pnlPct.toFixed(1)}} %)</td>
            <td>${{badge}}</td>
            <td><button class='btn' style='padding:2px 7px; font-size:0.72rem;' onclick='deleteLot(${{l.id}})'>✕</button></td>
        </tr>`;
    }}).join('');
    const totPnl = totVal - totCost;
    const longShare = totVal > 0 ? (longTermVal / totVal) * 100 : 0;
    sumBox.innerHTML = `<strong>Gesamt-Einstand:</strong> ${{Math.round(totCost).toLocaleString('de-DE')}} € | <strong>Aktuell:</strong> ${{Math.round(totVal).toLocaleString('de-DE')}} € (<span style="color:${{totPnl >= 0 ? '#4ade80' : '#f87171'}}; font-weight:700;">${{totPnl >= 0 ? '+' : ''}}${{Math.round(totPnl).toLocaleString('de-DE')}} €</span>) | <strong>Anteil &gt; 1 Jahr:</strong> <span style="color:#4ade80; font-weight:700;">${{longShare.toFixed(1)}} %</span>`;
}}
renderLots();

// === EIN-KLICK-BACKUP (EXPORT / IMPORT) ===
function exportLocalBackup() {{
    const payload = {{
        version: '10.0',
        exportedAt: new Date().toISOString(),
        myBtc: localStorage.getItem('dash_myBtc') || '',
        myEth: localStorage.getItem('dash_myEth') || '',
        lots: getLots()
    }};
    const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: 'application/json' }});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'krypto_dashboard_backup.json';
    a.click();
    URL.revokeObjectURL(a.href);
}}
function importLocalBackup(evt) {{
    const file = evt.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {{
        try {{
            const d = JSON.parse(e.target.result);
            if (d.myBtc !== undefined) {{ localStorage.setItem('dash_myBtc', d.myBtc); document.getElementById('myBtc').value = d.myBtc; }}
            if (d.myEth !== undefined) {{ localStorage.setItem('dash_myEth', d.myEth); document.getElementById('myEth').value = d.myEth; }}
            if (Array.isArray(d.lots)) saveLots(d.lots);
            updatePortfolio();
            renderLots();
            alert('Lokales Backup erfolgreich wiederhergestellt!');
        }} catch (err) {{
            alert('Ungültige Backup-Datei.');
        }}
    }};
    reader.readAsText(file);
}}

// Live-Kurs-Aktualisierung (alle 60 Sekunden im Browser über CoinGecko Public API)
async function refreshLivePrices() {{
    try {{
        const r = await fetch('https://api.coingecko.com/api/v3/simple/price?ids=bitcoin,ethereum&vs_currencies=eur');
        if (!r.ok) return;
        const d = await r.json();
        if (d.bitcoin && d.bitcoin.eur) {{
            BTC_PRICE = d.bitcoin.eur;
            document.getElementById('liveBtc').textContent = Math.round(BTC_PRICE).toLocaleString('de-DE') + ' €';
        }}
        if (d.ethereum && d.ethereum.eur) {{
            ETH_PRICE = d.ethereum.eur;
            document.getElementById('liveEth').textContent = Math.round(ETH_PRICE).toLocaleString('de-DE') + ' €';
        }}
        const nowT = new Date().toLocaleTimeString('de-DE', {{hour: '2-digit', minute: '2-digit'}});
        document.getElementById('liveBadge').textContent = 'LIVE ' + nowT;
        updatePortfolio();
        updateTrancheCalc();
        renderLots();
    }} catch (e) {{}}
}}
refreshLivePrices();
setInterval(refreshLivePrices, 60000);

// Automatisches komplettes Seiten-Update alle 15 Minuten
setTimeout(() => {{ location.reload(); }}, 15 * 60 * 1000);

// === VORLESEFUNKTION (Web Speech API, Deutsch, Handy- & PC-optimiert) ===
const SPEECH_META = {json.dumps(speech_meta)};
let isSpeaking = false;
let speechQueue = [];

function buildBriefingSentences() {{
    const btcStr = Math.round(BTC_PRICE).toLocaleString('de-DE');
    const ethStr = Math.round(ETH_PRICE).toLocaleString('de-DE');
    const lines = [
        `Krypto Markt- und KI-Radar Briefing. Hinweis: Alle Angaben sind rein informativ und stellen keine Finanzberatung dar. Bitcoin steht aktuell bei ${{btcStr}} Euro, Ethereum bei ${{ethStr}} Euro.`,
        `Erkanntes KI-Marktregime: ${{SPEECH_META.regime}} bei einer Modell-Einigkeit von ${{SPEECH_META.consensus_4w}} Prozent.`,
        `Der Bitcoin Markt-Index liegt bei ${{SPEECH_META.btc_score}} von 100 Punkten: ${{SPEECH_META.btc_status}}. ${{SPEECH_META.advice}}`,
        `Ethereum liegt bei ${{SPEECH_META.eth_score}} von 100 Punkten: ${{SPEECH_META.eth_status}}.`,
        `Positiver Rückenwind: ${{SPEECH_META.good}}`,
        `Gegenwind und Vorsicht: ${{SPEECH_META.bad}}`
    ];
    if (SPEECH_META.p7_eur && SPEECH_META.p4w_eur && SPEECH_META.p12w_eur) {{
        lines.push(`KI-Prognose für Bitcoin: In 7 Tagen rund ${{SPEECH_META.p7_eur.toLocaleString('de-DE')}} Euro, in 4 Wochen ${{SPEECH_META.p4w_eur.toLocaleString('de-DE')}} Euro und in 12 Wochen ${{SPEECH_META.p12w_eur.toLocaleString('de-DE')}} Euro.`);
    }}
    lines.push(`Langfrist-Kompass Power-Law: ${{SPEECH_META.pl_zone}}.` + (SPEECH_META.fee_fast ? ` Die aktuelle Bitcoin-Netzwerkgebühr liegt bei ${{SPEECH_META.fee_fast}} Satoshis pro Byte.` : ''));
    return lines;
}}

function setSpeakBtnState(active) {{
    isSpeaking = active;
    const btn = document.getElementById('speakBtn');
    if (!btn) return;
    if (active) {{
        btn.textContent = '⏹ Stopp';
        btn.style.background = '#ef4444';
        btn.style.borderColor = '#ef4444';
        btn.style.color = '#ffffff';
    }} else {{
        btn.textContent = '🔊 Vorlesen';
        btn.style.background = 'rgba(245,158,11,0.18)';
        btn.style.borderColor = '#f59e0b';
        btn.style.color = '#fbbf24';
    }}
}}

function speakNextChunk() {{
    if (!isSpeaking || speechQueue.length === 0) {{
        setSpeakBtnState(false);
        return;
    }}
    const text = speechQueue.shift();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = 'de-DE';
    utter.rate = 1.02;
    const voices = window.speechSynthesis.getVoices() || [];
    const deVoice = voices.find(v => v.lang && v.lang.toLowerCase().startsWith('de'));
    if (deVoice) utter.voice = deVoice;
    utter.onend = () => speakNextChunk();
    utter.onerror = () => setSpeakBtnState(false);
    window.speechSynthesis.speak(utter);
}}

function toggleSpeech() {{
    if (!('speechSynthesis' in window)) {{
        alert('Dein Browser unterstützt leider keine Sprachausgabe.');
        return;
    }}
    if (isSpeaking) {{
        window.speechSynthesis.cancel();
        speechQueue = [];
        setSpeakBtnState(false);
        return;
    }}
    window.speechSynthesis.cancel();
    speechQueue = buildBriefingSentences();
    setSpeakBtnState(true);
    speakNextChunk();
}}

window.addEventListener('beforeunload', () => {{
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
}});
</script>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Krypto Markt- & KI-Radar v10.0 (3-Seiten Edition, keine Finanzberatung) erstellt: {HTML_PATH}")


def main():
    df, ohlc, defi_info, health = fetch_all_data()
    feat = build_features(df)

    # Paralleler Abruf aller Live-Zusatzquellen für maximale Geschwindigkeit
    with ThreadPoolExecutor(max_workers=8) as ex:
        fut_fng = ex.submit(fetch_fear_and_greed)
        fut_de = ex.submit(fetch_rss_list, DE_EXPERT_FEEDS, 3, 7)
        fut_intl = ex.submit(fetch_rss_list, INTL_RSS_FEEDS, 3, 7)
        fut_cb = ex.submit(fetch_rss_list, CENTRAL_BANK_FEEDS, 3, 6)
        fut_onchain = ex.submit(fetch_mempool_onchain)
        fut_deriv = ex.submit(fetch_derivatives_info)
        fut_dom = ex.submit(fetch_global_crypto_dominance)
        fut_hr = ex.submit(fetch_hash_ribbons)
        fut_bcf = ex.submit(fetch_blockchain_fundamentals)
        fut_ln = ex.submit(fetch_lightning_stats)

        fng = fut_fng.result()
        de_news = fut_de.result()
        intl_news = fut_intl.result()
        cb_news = fut_cb.result()
        onchain = fut_onchain.result()
        deriv = fut_deriv.result()
        dom = fut_dom.result()
        hash_rib = fut_hr.result()
        bc_fund = fut_bcf.result()
        lightning = fut_ln.result()

    halving = get_halving_cycle_info()
    seasonality = calc_monthly_seasonality(df)
    corrs = calc_correlations_90d(df)
    eurusd = float(df["EURUSD"].iloc[-1]) if "EURUSD" in df else 1.08
    power_law = calc_power_law(float(df["BTC_EUR"].iloc[-1]), eurusd)
    zoom_out = calc_zoom_out_3y(df)
    macro_events = get_upcoming_macro_events(4)

    print("Trainiere 3-fach KI-Ensemble für Bitcoin (BTC) mit Purge-Gap Backtest & Konsens-Analyse...")
    btc_preds, top_drivers = train_and_predict_asset(df, feat, "BTC_EUR", HORIZONS)

    eth_horizons = [h for h in HORIZONS if h[1] in (7, 14, 28, 56, 84)]
    print("Trainiere 3-fach KI-Ensemble für Ethereum (ETH)...")
    eth_preds, _ = train_and_predict_asset(df, feat, "ETH_EUR", eth_horizons) if "ETH_EUR" in df else ([], [])

    score_info = calculate_buy_score(feat.iloc[-1], btc_preds, fng, deriv, hash_rib)
    eth_score_info = calculate_eth_score(feat.iloc[-1], eth_preds, fng)
    eval_res = evaluate_signals(df.iloc[-1], feat.iloc[-1], fng, onchain, deriv, dom, hash_rib, defi_info)
    regime = classify_market_regime(feat.iloc[-1], df.iloc[-1], fng, btc_preds, defi_info)
    scenarios = build_future_scenarios(df.iloc[-1], feat.iloc[-1], power_law)
    btc_ext = calc_price_extremes(ohlc["BTC_EUR"]) if "BTC_EUR" in ohlc else []
    eth_ext = calc_price_extremes(ohlc["ETH_EUR"]) if "ETH_EUR" in ohlc else []
    audit_summary = evaluate_past_logs(float(df["BTC_EUR"].iloc[-1]))
    save_log(datetime.now().strftime("%Y-%m-%d %H:%M"), df, feat.iloc[-1], score_info[0], btc_preds)

    generate_html(
        df, feat, btc_preds, eth_preds, top_drivers, corrs, score_info, eth_score_info,
        audit_summary, fng, de_news, intl_news, cb_news, halving, onchain, deriv, dom,
        hash_rib, seasonality, eval_res, btc_ext, eth_ext, power_law, zoom_out,
        macro_events, bc_fund, lightning, defi_info, regime, scenarios, health
    )


if __name__ == "__main__":
    main()
