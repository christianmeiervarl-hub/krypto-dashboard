import os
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
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

BTC_ICON_B64 = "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"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(BASE_DIR, "dashboard.html")
LOG_PATH = os.path.join(BASE_DIR, "prognose_log.csv")

TICKERS = {
    # Kern-Assets
    "BTC_EUR": "BTC-EUR",
    "BTC_USD": "BTC-USD",
    "ETH_EUR": "ETH-EUR",
    "GOLD": "GC=F",
    "SILVER": "SI=F",
    "OIL": "CL=F",

    # Vermögensverwalter & Krypto-ETFs
    "BLK": "BLK",
    "STT": "STT",
    "IBIT": "IBIT",
    "FBTC": "FBTC",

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

    # Zentralbanken, Währungen & Wirtschaftsräume
    "US10Y": "^TNX",
    "DXY": "DX-Y.NYB",
    "EURUSD": "EURUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "SP500": "^GSPC",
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
    "Asset Manager & ETFs": ["BLK", "STT", "IBIT", "FBTC"],
    "Großinvestoren, PE & VC": ["BRK", "BX", "KKR", "APO", "CG", "SFTBY"],
    "Globale & Euro-Banken": ["JPM", "GS", "MS", "BAC", "C", "UBS", "BK", "DBK", "CBK"],
    "Wirtschaftsräume (Aktien)": ["SP500", "DAX", "FTSE", "HSI", "NIFTY"],
    "Edelmetalle & Rohstoffe": ["GOLD", "SILVER", "OIL"],
    "Marktinfrastruktur & Ratings": ["CME", "MSCI", "SPGI", "MCO"],
}

FEATURE_LABELS = {
    "DIST_200DMA": "Abstand 200-Tage-Linie",
    "DIST_50WMA": "Abstand 50-Wochen-Linie",
    "RSI_14": "RSI (14 Tage)",
    "BTC_RET_7D": "BTC Momentum (7T)",
    "BTC_RET_30D": "BTC Momentum (30T)",
    "ETH_BTC_14D": "ETH/BTC Stärke (14T)",
    "IDX_ASSET_MGR": "Asset Manager & ETFs",
    "IDX_PE_VC": "Großinvestoren / PE / VC",
    "IDX_BANKS": "Globale & Euro-Banken",
    "IDX_REGIONS": "Welt-Aktienmärkte",
    "IDX_METALS": "Gold, Silber & Öl",
    "IDX_INFRA": "Infrastruktur & Ratings",
    "US10Y_CHG_30D": "US-10J-Zinsdruck (30T)",
    "DXY_RET_30D": "US-Dollar-Index (DXY)",
    "STABLE_CHG_30D": "Stablecoin-Liquidität (30T)",
    "M2_YOY": "Fed M2-Geldmenge (YoY)",
    "HY_SPREAD": "US Kreditstress (High-Yield)",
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

RSS_FEEDS = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
]


def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = (-delta.clip(upper=0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def fetch_yahoo_direct(key: str, symbol: str, range_str: str = "3y") -> tuple:
    enc = urllib.parse.quote(symbol, safe="")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range={range_str}&interval=1d"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=14) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        result = data.get("chart", {}).get("result")
        if not result:
            return key, None
        res0 = result[0]
        timestamps = res0.get("timestamp", [])
        quotes = res0.get("indicators", {}).get("quote", [{}])[0]
        closes = quotes.get("close", [])
        if not timestamps or not closes:
            return key, None
        dates = pd.to_datetime(timestamps, unit="s").normalize()
        s = pd.Series(closes, index=dates, dtype=float).dropna()
        s = s.groupby(level=0).last().sort_index()
        return key, s
    except Exception:
        return key, None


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
    except Exception as e:
        print(f"Hinweis CoinGecko Global: {e}")
        return {"btc_dom": None, "eth_dom": None, "total_mcap_eur": None}


def fetch_funding_rate() -> dict:
    try:
        url = "https://www.okx.com/api/v5/public/funding-rate?instId=BTC-USDT-SWAP"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rate = float(data["data"][0]["fundingRate"]) * 100.0
        return {"rate_8h": round(rate, 4), "annual_pct": round(rate * 3 * 365, 1), "source": "OKX"}
    except Exception:
        pass

    try:
        url = "https://fapi.binance.com/fapi/v1/premiumIndex?symbol=BTCUSDT"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rate = float(data["lastFundingRate"]) * 100.0
        return {"rate_8h": round(rate, 4), "annual_pct": round(rate * 3 * 365, 1), "source": "Binance"}
    except Exception as e:
        print(f"Hinweis Funding-Rate API: {e}")
        return {"rate_8h": None, "annual_pct": None, "source": "n/a"}


def fetch_mempool_onchain() -> dict:
    info = {"fee_fast": None, "fee_half": None, "diff_change": None, "diff_progress": None}
    try:
        req = urllib.request.Request("https://mempool.space/api/v1/fees/recommended", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            fees = json.loads(resp.read().decode("utf-8"))
            info["fee_fast"] = fees.get("fastestFee")
            info["fee_half"] = fees.get("halfHourFee")
    except Exception as e:
        print(f"Hinweis Mempool Fees: {e}")

    try:
        req = urllib.request.Request("https://mempool.space/api/v1/difficulty-adjustment", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            diff = json.loads(resp.read().decode("utf-8"))
            info["diff_change"] = round(float(diff.get("difficultyChange", 0.0)), 2)
            info["diff_progress"] = round(float(diff.get("progressPercent", 0.0)), 1)
    except Exception as e:
        print(f"Hinweis Mempool Difficulty: {e}")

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
    except Exception as e:
        print(f"Hinweis Stablecoin-API: {e}")
        return pd.Series(index=calendar_index, dtype=float)


def fetch_fear_and_greed() -> dict:
    url = "https://api.alternative.me/fng/?limit=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        item = data["data"][0]
        return {"value": int(item["value"]), "label": str(item["value_classification"])}
    except Exception as e:
        print(f"Hinweis Fear & Greed API: {e}")
        return {"value": None, "label": "n/a"}


def fetch_crypto_news(max_items: int = 6) -> list:
    pos_words = ["surge", "rally", "inflow", "approve", "bull", "gain", "record", "adoption", "cut", "rise"]
    neg_words = ["crash", "drop", "outflow", "fear", "panic", "hack", "ban", "hike", "fall", "plunge", "quantum", "sell-off"]
    items = []
    for source, url in RSS_FEEDS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)
            for item in root.findall(".//item")[:4]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "#").strip()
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
                    mood, m_color = "Neutral", "#94a3b8"
                items.append({"source": source, "title": title, "link": link, "mood": mood, "color": m_color})
        except Exception as e:
            print(f"Hinweis RSS ({source}): {e}")
    return items[:max_items]


def get_halving_cycle_info() -> dict:
    last_halving = date(2024, 4, 20)
    est_next_halving = date(2028, 4, 15)
    today = date.today()
    days_since = max(0, (today - last_halving).days)
    total_days = (est_next_halving - last_halving).days
    pct = min(100.0, max(0.0, (days_since / total_days) * 100.0))
    return {"days_since": days_since, "days_left": max(0, (est_next_halving - today).days), "pct": round(pct, 1)}


def fetch_all_data() -> pd.DataFrame:
    print(f"Lade {len(TICKERS)} globale Markt- & Akteurs-Quellen direkt (5J BTC für 200-Wochen-Linie)...")
    series_dict = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [
            ex.submit(fetch_yahoo_direct, k, sym, "5y" if k == "BTC_EUR" else "3y")
            for k, sym in TICKERS.items()
        ]
        for fut in as_completed(futures):
            k, s = fut.result()
            if s is not None and not s.empty:
                series_dict[k] = s

    if "BTC_EUR" not in series_dict:
        raise RuntimeError("BTC-EUR Daten konnten nicht geladen werden. Bitte Internetverbindung prüfen.")

    btc_idx = series_dict["BTC_EUR"].index
    df = pd.DataFrame(index=btc_idx)
    for k, s in series_dict.items():
        df[k] = s.reindex(btc_idx).ffill().bfill()

    print(f"{len(series_dict)}/{len(TICKERS)} Marktquellen erfolgreich geladen.")
    print("Lade amtliche Fed-Daten (M2, Leitzins, Zinskurve T10Y2Y & Kreditstress High-Yield via FRED)...")
    df["FRED_M2"] = fetch_fred_series("M2SL", df.index)
    df["FRED_DFF"] = fetch_fred_series("DFF", df.index)
    df["FRED_T10Y2Y"] = fetch_fred_series("T10Y2Y", df.index)
    df["FRED_HY"] = fetch_fred_series("BAMLH0A0HYM2", df.index)

    print("Lade Stablecoin-Liquiditätsdaten (Tether/Circle via DeFiLlama)...")
    df["STABLE_USD"] = fetch_stablecoin_mcap(df.index)
    return df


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

    feat["RSI_14"] = calc_rsi(btc, 14)
    feat["BTC_RET_7D"] = btc.pct_change(7) * 100.0
    feat["BTC_RET_30D"] = btc.pct_change(30) * 100.0
    feat["ETH_BTC_14D"] = (df["ETH_EUR"] / btc).pct_change(14) * 100.0 if "ETH_EUR" in df else 0.0

    feat["VOL_30D"] = btc.pct_change().rolling(30).std() * np.sqrt(365) * 100.0
    rolling_high = btc.rolling(365, min_periods=30).max()
    feat["DRAWDOWN_365"] = (btc / rolling_high - 1.0) * 100.0

    feat["IDX_ASSET_MGR"] = group_return_30d(df, ACTOR_GROUPS["Asset Manager & ETFs"])
    feat["IDX_PE_VC"] = group_return_30d(df, ACTOR_GROUPS["Großinvestoren, PE & VC"])
    feat["IDX_BANKS"] = group_return_30d(df, ACTOR_GROUPS["Globale & Euro-Banken"])
    feat["IDX_REGIONS"] = group_return_30d(df, ACTOR_GROUPS["Wirtschaftsräume (Aktien)"])
    feat["IDX_METALS"] = group_return_30d(df, ACTOR_GROUPS["Edelmetalle & Rohstoffe"])
    feat["IDX_INFRA"] = group_return_30d(df, ACTOR_GROUPS["Marktinfrastruktur & Ratings"])

    feat["US10Y_CHG_30D"] = df["US10Y"].diff(30).fillna(0.0) if "US10Y" in df else 0.0
    feat["DXY_RET_30D"] = df["DXY"].pct_change(30).fillna(0.0) * 100.0 if "DXY" in df else 0.0
    feat["STABLE_CHG_30D"] = (
        df["STABLE_USD"].pct_change(30).fillna(0.0) * 100.0
        if "STABLE_USD" in df and df["STABLE_USD"].notna().sum() > 40
        else 0.0
    )
    feat["M2_YOY"] = (
        df["FRED_M2"].pct_change(365).fillna(0.0) * 100.0
        if "FRED_M2" in df and df["FRED_M2"].notna().sum() > 370
        else 0.0
    )
    feat["HY_SPREAD"] = df["FRED_HY"].fillna(4.0) if "FRED_HY" in df else 4.0
    return feat


def evaluate_signals(latest: pd.Series, f_latest: pd.Series, fng: dict, onchain: dict, funding: dict, dom: dict) -> dict:
    """Bewertet jeden einzelnen Kennwert klar für die Langfrist- & DCA-Strategie (gut / neutral / Gegenwind)."""
    sigs = {}
    good_list = []
    bad_list = []

    def add(key, status, badge, text):
        # status: 'good' | 'warn' | 'bad'
        colors = {"good": "#22c55e", "warn": "#eab308", "bad": "#ef4444"}
        sigs[key] = {"status": status, "color": colors[status], "badge": badge, "text": text}
        if status == "good":
            good_list.append(f"<strong>{badge}:</strong> {text}")
        elif status == "bad":
            bad_list.append(f"<strong>{badge}:</strong> {text}")

    # 1. BTC & RSI
    rsi = float(f_latest["RSI_14"])
    if rsi < 35:
        add("btc", "good", "GUT FÜR NACHKAUF", f"RSI ({rsi:.1f}) stark überverkauft – historisch gute DCA-Zone.")
    elif rsi > 70:
        add("btc", "bad", "ÜBERHITZT", f"RSI ({rsi:.1f}) sehr hoch – Rücksetzer wahrscheinlich, kein FOMO.")
    else:
        add("btc", "warn", "NEUTRAL", f"RSI ({rsi:.1f}) im normalen Bereich – Sparplan normal weiterlaufen lassen.")

    # 2. Mayer Multiple & 200W-Linie
    mayer = float(f_latest["MAYER_MULTIPLE"])
    if mayer <= 0.90:
        add("mayer", "good", "SEHR GÜNSTIG", f"Mayer Multiple ({mayer:.2f}x) deutlich unter 200T-Linie – Top-Akkumulationszone.")
    elif mayer >= 1.35:
        add("mayer", "bad", "TEUER / VORSICHT", f"Mayer Multiple ({mayer:.2f}x) stark über 200T-Linie – erhöhtes Korrekturrisiko.")
    else:
        add("mayer", "warn", "FAIR BEWERTET", f"Mayer Multiple ({mayer:.2f}x) im fairen Bereich um die 200T-Linie.")

    # 3. Fed M2 & Zinsen
    m2_yoy = float(f_latest.get("M2_YOY", 0.0))
    dff = float(latest.get("FRED_DFF", np.nan))
    if m2_yoy > 1.5:
        add("fed", "good", "LIQUIDITÄTS-RÜCKENWIND", f"US-Geldmenge M2 wächst ({m2_yoy:+.1f} % YoY) – historisch positiv für BTC.")
    elif m2_yoy < -0.5 or (pd.notna(dff) and dff >= 5.0):
        add("fed", "bad", "ZINS-GEGENWIND", f"Straffe Geldpolitik (M2 {m2_yoy:+.1f} %, Zins {dff:.2f} %) bremst Risiko-Assets.")
    else:
        add("fed", "warn", "ABWARTEND", f"Geldmenge M2 ({m2_yoy:+.1f} %) stabil, aber noch kein starker Schub.")

    # 4. US Kreditstress (High-Yield)
    hy = float(latest.get("FRED_HY", np.nan))
    if pd.notna(hy):
        if hy < 4.2:
            add("hy", "good", "ENTSPANNT", f"High-Yield-Spread ({hy:.2f} %) niedrig – kein akuter Stress im Kreditsystem.")
        elif hy >= 5.0:
            add("hy", "bad", "KREDITSTRESS", f"High-Yield-Spread ({hy:.2f} %) erhöht – Risiko für plötzliche Abverkäufe.")
        else:
            add("hy", "warn", "BEOBACHTEN", f"High-Yield-Spread ({hy:.2f} %) leicht angezogen, noch kein Krisenmodus.")
    else:
        add("hy", "warn", "KEINE DATEN", "High-Yield-Spread aktuell nicht abrufbar.")

    # 5. Derivate Funding Rate
    fr = funding.get("rate_8h")
    if fr is not None:
        if fr <= 0.005:
            add("funding", "good", "BEREINIGT / GUT", f"Funding Rate ({fr:+.4f} %) niedrig/negativ – kaum überhitzter Long-Hebel.")
        elif fr >= 0.035:
            add("funding", "bad", "ÜBERHEBELT", f"Funding Rate ({fr:+.4f} %) sehr hoch – Gefahr von Long-Liquidationen.")
        else:
            add("funding", "warn", "NORMAL", f"Funding Rate ({fr:+.4f} %) ausgeglichen – gesunder Terminmarkt.")
    else:
        add("funding", "warn", "KEINE DATEN", "Funding Rate aktuell nicht abrufbar.")

    # 6. BTC-Dominanz
    bdom = dom.get("btc_dom")
    if bdom is not None:
        if bdom >= 54.0:
            add("dom", "good", "BTC STARK", f"Hohe BTC-Dominanz ({bdom:.1f} %) – Kapital sucht Sicherheit im Kern-Asset (gut für 70% BTC).")
        elif bdom <= 45.0:
            add("dom", "warn", "ALTCOIN-PHASE", f"Niedrigere BTC-Dominanz ({bdom:.1f} %) – Kapital rotiert stärker in ETH & Altcoins.")
        else:
            add("dom", "warn", "AUSGEGLICHEN", f"BTC-Dominanz ({bdom:.1f} %) im gesunden Gleichgewicht.")
    else:
        add("dom", "warn", "KEINE DATEN", "Markt-Dominanz aktuell nicht abrufbar.")

    # 7. On-Chain Mempool (BitBox02 Auszahlung)
    fee = onchain.get("fee_fast")
    if fee is not None:
        if fee <= 12:
            add("onchain", "good", "GÜNSTIGE GEBÜHR", f"Nur {fee} sat/vB – ideal für günstige Auszahlungen auf die BitBox02.")
        elif fee >= 35:
            add("onchain", "bad", "HOHE GEBÜHR", f"{fee} sat/vB – mit kleinen Auszahlungen auf BitBox02 besser kurz warten.")
        else:
            add("onchain", "warn", "MODERAT", f"{fee} sat/vB – normale Netzwerk-Auslastung.")
    else:
        add("onchain", "warn", "KEINE DATEN", "Mempool-Daten aktuell nicht abrufbar.")

    # 8. Fear & Greed + Stablecoins
    fng_v = fng.get("value")
    st_30 = float(f_latest.get("STABLE_CHG_30D", 0.0))
    if (fng_v is not None and fng_v <= 30) or st_30 >= 1.5:
        add("fng", "good", "GUT FÜR DCA", f"Panik/Angst (F&G: {fng_v}) bzw. Stablecoin-Zufluss ({st_30:+.1f} %) – gutes Chancen-Risiko.")
    elif (fng_v is not None and fng_v >= 72) or st_30 <= -1.5:
        add("fng", "bad", "GEGENWIND / GIER", f"Hohe Gier (F&G: {fng_v}) oder Stablecoin-Abfluss ({st_30:+.1f} %) – Vorsicht bei Einmalkäufen.")
    else:
        add("fng", "warn", "NEUTRAL", f"Stimmung (F&G: {fng_v}) und Stablecoins ({st_30:+.1f} %) ausgeglichen.")

    return {"cards": sigs, "good": good_list, "bad": bad_list}


def calc_monthly_seasonality(df: pd.DataFrame) -> list:
    monthly = df["BTC_EUR"].resample("ME").last().pct_change() * 100.0
    names = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
    cur_month = datetime.now().month
    out = []
    for m in range(1, 13):
        vals = monthly[monthly.index.month == m].dropna()
        avg = round(float(vals.mean()), 1) if len(vals) > 0 else 0.0
        out.append({"month": names[m - 1], "avg": avg, "is_current": (m == cur_month)})
    return out


def calc_correlations_90d(df: pd.DataFrame) -> list:
    pairs = [
        ("Ethereum (ETH)", "ETH_EUR"),
        ("S&P 500 (US-Aktien)", "SP500"),
        ("Gold (COMEX)", "GOLD"),
        ("US-Dollar (DXY)", "DXY"),
        ("US-10J-Zinsen", "US10Y"),
        ("BlackRock ETF (IBIT)", "IBIT"),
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


def _ridge_fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, alpha: float = 25.0):
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0
    X_tr_s = (X_tr - mean) / std
    X_te_s = (X_te - mean) / std
    A = X_tr_s.T @ X_tr_s + alpha * np.eye(X_tr_s.shape[1])
    w = np.linalg.solve(A, X_tr_s.T @ (y_tr - y_tr.mean()))
    preds = y_tr.mean() + X_te_s @ w
    return preds, np.abs(w)


def train_and_predict(df: pd.DataFrame, feat: pd.DataFrame):
    df_train = df.tail(1095)
    feat_train = feat.tail(1095)

    feature_cols = list(FEATURE_LABELS.keys())
    clean_X = feat_train[feature_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill()
    latest_X = clean_X.iloc[[-1]]
    current_btc_eur = float(df_train["BTC_EUR"].iloc[-1])

    predictions = []
    top_drivers = []
    if HAS_SKLEARN:
        print("Trainiere Doppel-KI Ensemble (RandomForest + GradientBoosting) inkl. Backtest...")
    else:
        print("Trainiere leichtgewichtiges NumPy-Regressionsmodell (scikit-learn nicht installiert)...")

    for label, days, risk_note in HORIZONS:
        target = (df_train["BTC_EUR"].shift(-days) / df_train["BTC_EUR"] - 1.0) * 100.0
        train_df = clean_X.copy()
        train_df["TARGET"] = target
        train_df = train_df.dropna()

        if len(train_df) < 120:
            pred_pct, p25, p75, prob_up, bt_acc = 0.0, 0.0, 0.0, 50.0, None
        elif HAS_SKLEARN:
            split_idx = max(60, len(train_df) - 120)
            bt_train, bt_test = train_df.iloc[:split_idx], train_df.iloc[split_idx:]
            bt_rf = RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)
            bt_gb = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
            bt_rf.fit(bt_train[feature_cols], bt_train["TARGET"])
            bt_gb.fit(bt_train[feature_cols], bt_train["TARGET"])
            bt_preds = 0.5 * bt_rf.predict(bt_test[feature_cols]) + 0.5 * bt_gb.predict(bt_test[feature_cols])
            bt_acc = round(float(np.mean((bt_preds > 0) == (bt_test["TARGET"].values > 0)) * 100.0), 0)

            rf = RandomForestRegressor(n_estimators=150, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)
            gb = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
            rf.fit(train_df[feature_cols], train_df["TARGET"])
            gb.fit(train_df[feature_cols], train_df["TARGET"])

            tree_preds = np.array([tree.predict(latest_X.values)[0] for tree in rf.estimators_])
            gb_pred = float(gb.predict(latest_X)[0])

            pred_pct = 0.55 * float(np.mean(tree_preds)) + 0.45 * gb_pred
            p25 = float(np.percentile(tree_preds, 25))
            p75 = float(np.percentile(tree_preds, 75))
            prob_up = float(np.mean(tree_preds > 0) * 100.0)

            if days == 28:
                comb_imp = 0.5 * rf.feature_importances_ + 0.5 * gb.feature_importances_
                imps = sorted(zip(feature_cols, comb_imp), key=lambda x: x[1], reverse=True)[:6]
                top_drivers = [{"label": FEATURE_LABELS[k], "pct": round(float(v) * 100.0, 1)} for k, v in imps]
        else:
            split_idx = max(60, len(train_df) - 120)
            bt_train, bt_test = train_df.iloc[:split_idx], train_df.iloc[split_idx:]
            bt_preds, _ = _ridge_fit_predict(bt_train[feature_cols].values, bt_train["TARGET"].values, bt_test[feature_cols].values)
            bt_acc = round(float(np.mean((bt_preds > 0) == (bt_test["TARGET"].values > 0)) * 100.0), 0)

            full_pred, weights = _ridge_fit_predict(train_df[feature_cols].values, train_df["TARGET"].values, latest_X[feature_cols].values)
            pred_pct = float(np.clip(full_pred[0], -50.0, 80.0))
            resid_std = float(np.std(bt_test["TARGET"].values - bt_preds))
            p25 = pred_pct - 0.67 * resid_std
            p75 = pred_pct + 0.67 * resid_std
            prob_up = float(np.clip(50.0 + (pred_pct / max(resid_std, 1.0)) * 25.0, 5.0, 95.0))

            if days == 28:
                w_norm = weights / max(weights.sum(), 1e-9)
                imps = sorted(zip(feature_cols, w_norm), key=lambda x: x[1], reverse=True)[:6]
                top_drivers = [{"label": FEATURE_LABELS[k], "pct": round(float(v) * 100.0, 1)} for k, v in imps]

        predictions.append({
            "label": label,
            "days": days,
            "pred_pct": round(pred_pct, 2),
            "pred_price_eur": round(current_btc_eur * (1.0 + pred_pct / 100.0), 0),
            "low_eur": round(current_btc_eur * (1.0 + p25 / 100.0), 0),
            "high_eur": round(current_btc_eur * (1.0 + p75 / 100.0), 0),
            "prob_up": round(prob_up, 1),
            "bt_acc": bt_acc,
            "risk_note": risk_note,
        })

    return predictions, top_drivers


def calculate_buy_score(feat_latest: pd.Series, predictions: list, fng: dict, funding: dict):
    score = 50.0
    mayer = float(feat_latest["MAYER_MULTIPLE"])
    if mayer <= 0.75: score += 20
    elif mayer <= 0.90: score += 12
    elif mayer <= 1.05: score += 4
    elif mayer >= 1.50: score -= 20
    elif mayer >= 1.25: score -= 12

    dist_50w = float(feat_latest["DIST_50WMA"])
    if dist_50w <= -15: score += 10
    elif dist_50w <= 0: score += 5
    elif dist_50w >= 35: score -= 10

    if pd.notna(feat_latest.get("DIST_200WMA")) and float(feat_latest["DIST_200WMA"]) <= 10.0:
        score += 8

    rsi = float(feat_latest["RSI_14"])
    if rsi < 25: score += 12
    elif rsi < 35: score += 8
    elif rsi > 75: score -= 15
    elif rsi > 65: score -= 7

    fng_val = fng.get("value")
    if fng_val is not None:
        if fng_val <= 20: score += 10
        elif fng_val <= 35: score += 5
        elif fng_val >= 80: score -= 10
        elif fng_val >= 65: score -= 5

    fr = funding.get("rate_8h")
    if fr is not None:
        if fr < 0.0: score += 5
        elif fr > 0.04: score -= 6

    if float(feat_latest["STABLE_CHG_30D"]) > 2.0: score += 4
    elif float(feat_latest["STABLE_CHG_30D"]) < -2.0: score -= 4

    if float(feat_latest["M2_YOY"]) > 2.0: score += 4
    elif float(feat_latest["M2_YOY"]) < -1.0: score -= 4

    mid_probs = [p["prob_up"] for p in predictions if p["days"] >= 28]
    avg_mid_prob = np.mean(mid_probs) if mid_probs else 50.0
    if avg_mid_prob >= 60: score += 5
    elif avg_mid_prob <= 40: score -= 5

    score = int(np.clip(round(score), 0, 100))

    if score >= 75:
        status, color = "STARKE AKKUMULATIONSZONE", "#22c55e"
        advice = (
            "Historisch attraktive Bewertungszone (niedriges Mayer Multiple & hohe Marktpanik). "
            "Laufenden Sparplan (DCA) beibehalten und Zusatzkapital in 3–4 Tranchen staffeln. "
            "Langfristige Bestände in Self-Custody (BitBox02) sichern (> 1 Jahr Haltefrist nach § 23 EStG beachten)."
        )
    elif score >= 55:
        status, color = "ATTRAKTIVE KAUFZONE (DCA)", "#84cc16"
        advice = "Solides Chancen-Risiko-Verhältnis. Regulären Sparplan (DCA) konsequent fortführen."
    elif score >= 40:
        status, color = "NEUTRAL / ABWARTEN", "#eab308"
        advice = "Ausgeglichene Marktphase. Sparplan weiterlaufen lassen, keine impulsiven Einmalkäufe."
    else:
        status, color = "ÜBERHITZT / VORSICHT", "#ef4444"
        advice = "Kurs weit über den gleitenden Durchschnitten. Keine FOMO-Käufe; Cash-Reserve für Korrekturen halten."

    return score, status, color, advice


def generate_ai_briefing(df, feat, predictions, score_info, fng, onchain, funding, dom) -> str:
    latest = df.iloc[-1]
    f = feat.iloc[-1]
    score, _, color, _ = score_info

    btc_eur = float(latest["BTC_EUR"])
    mayer = float(f["MAYER_MULTIPLE"])
    dist_200 = float(f["DIST_200DMA"])
    rsi = float(f["RSI_14"])
    dd = float(f["DRAWDOWN_365"])
    dff = float(latest.get("FRED_DFF", np.nan))
    hy = float(latest.get("FRED_HY", np.nan))
    t10y2y = float(latest.get("FRED_T10Y2Y", np.nan))
    m2_yoy = float(f.get("M2_YOY", 0.0))
    stable_30d = float(f.get("STABLE_CHG_30D", 0.0))
    fng_str = f"{fng['value']}/100 ({fng['label']})" if fng.get("value") is not None else "n/a"
    dff_str = f"{dff:.2f} %" if pd.notna(dff) else "n/a"
    hy_str = f"{hy:.2f} %" if pd.notna(hy) else "n/a"
    hy_note = "erhöhter Kreditstress" if pd.notna(hy) and hy >= 5.0 else "ruhige Kreditmärkte"
    t_str = f"{t10y2y:+.2f} %" if pd.notna(t10y2y) else "n/a"

    if mayer < 0.80 and rsi < 30:
        regime = "Extreme Panik- & Historische Bodenbildungszone"
        regime_text = (
            f"Mit einem <strong>Mayer Multiple von {mayer:.2f}</strong> ({dist_200:.1f} % unter der 200-Tage-Linie), "
            f"einem 1J-Drawdown von <strong>{dd:.1f} %</strong> und einem RSI von <strong>{rsi:.1f}</strong> "
            f"(Fear &amp; Greed: <strong>{fng_str}</strong>) befindet sich Bitcoin in einer historisch seltenen Kapitulationszone."
        )
    elif mayer > 1.40 and rsi > 68:
        regime = "Überhitzte Euphorie-Phase"
        regime_text = f"Das Mayer Multiple liegt bei <strong>{mayer:.2f}</strong> (RSI: {rsi:.1f}). Rückschläge durch Gewinnmitnahmen sind wahrscheinlich."
    elif mayer >= 1.0:
        regime = "Intakter Aufwärtstrend"
        regime_text = f"Bitcoin handelt stabil über der 200-Tage-Linie (Mayer Multiple: <strong>{mayer:.2f}</strong>, RSI: {rsi:.1f})."
    else:
        regime = "Korrektur- und Konsolidierungsphase"
        regime_text = f"Bitcoin notiert bei <strong>{btc_eur:,.0f} €</strong> unterhalb der 200-Tage-Linie (Mayer Multiple: <strong>{mayer:.2f}</strong>, RSI: {rsi:.1f})."

    p7, p4w, p12w = predictions[3], predictions[5], predictions[9]
    fr_str = f"{funding['rate_8h']:+.4f} %/8h ({funding['annual_pct']:+.1f} % p.a.)" if funding.get("rate_8h") is not None else "n/a"
    dom_str = f"BTC {dom['btc_dom']:.1f} % / ETH {dom['eth_dom']:.1f} %" if dom.get("btc_dom") else "n/a"

    return f"""
    <div style="border-left: 4px solid {color}; padding-left: 16px; line-height: 1.6; color: #e2e8f0;">
        <div style="font-size: 1.05rem; font-weight: 700; color: {color}; margin-bottom: 8px;">Aktuelles Marktregime: {regime}</div>
        <p style="margin: 0 0 10px 0;">{regime_text}</p>
        <ul style="margin: 0 0 12px 18px; padding: 0;">
            <li><strong>Makro &amp; Systemrisiko (FRED):</strong> Fed-Leitzins <strong>{dff_str}</strong> | M2 (YoY): <strong>{m2_yoy:+.2f} %</strong> | Zinskurve (10J-2J): <strong>{t_str}</strong> | High-Yield-Spread: <strong>{hy_str}</strong> ({hy_note}).</li>
            <li><strong>Derivate &amp; Kapitalfluss:</strong> Perpetual Funding Rate: <strong>{fr_str}</strong> | Markt-Dominanz: <strong>{dom_str}</strong> | Stablecoin-Flow (30T): <strong>{stable_30d:+.2f} %</strong>.</li>
            <li><strong>KI-Zielkorridor:</strong> 7T <strong>{p7['pred_price_eur']:,.0f} €</strong> ({p7['low_eur']:,.0f}–{p7['high_eur']:,.0f} €) |
                4W <strong>{p4w['pred_price_eur']:,.0f} €</strong> ({p4w['low_eur']:,.0f}–{p4w['high_eur']:,.0f} €) |
                12W <strong>{p12w['pred_price_eur']:,.0f} €</strong> ({p12w['low_eur']:,.0f}–{p12w['high_eur']:,.0f} €).</li>
        </ul>
    </div>
    """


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
                    "horizon": label,
                    "count": len(valid_rows),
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
        "BTC_USD": round(float(df["BTC_USD"].iloc[-1]), 2) if "BTC_USD" in df else "",
        "SMA_200_EUR": round(float(feat_latest["SMA_200"]), 2),
        "WMA_50_EUR": round(float(feat_latest["WMA_50"]), 2),
        "RSI_14": round(float(feat_latest["RSI_14"]), 1),
        "Kauf_Score": score,
        "Prog_7T_EUR": predictions[3]["pred_price_eur"],
        "Prog_4W_EUR": predictions[5]["pred_price_eur"],
        "Prog_12W_EUR": predictions[9]["pred_price_eur"],
    }
    pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", index=False, header=not os.path.exists(LOG_PATH), sep=";")


def _sig_badge(sig: dict) -> str:
    return (
        f"<div style='margin-top:8px; padding-top:8px; border-top:1px solid #334155;'>"
        f"<span style='display:inline-block; font-size:0.7rem; font-weight:800; padding:2px 7px; border-radius:4px; "
        f"background:{sig['color']}22; color:{sig['color']}; border:1px solid {sig['color']}55;'>{sig['badge']}</span>"
        f"<div style='font-size:0.75rem; color:#cbd5e1; margin-top:4px; line-height:1.35;'>{sig['text']}</div>"
        f"</div>"
    )


def generate_html(df, feat, predictions, top_drivers, corrs, score_info, audit_summary, fng, news, halving, onchain, funding, dom, seasonality, eval_res):
    now_str = datetime.now().strftime("%d.%m.%Y %H:%M Uhr")
    score, status, color, advice = score_info
    latest = df.iloc[-1]
    f_latest = feat.iloc[-1]
    sc = eval_res["cards"]

    chart_df = pd.DataFrame({
        "btc": df["BTC_EUR"],
        "sma200": feat["SMA_200"],
        "wma50": feat["WMA_50"],
        "wma200": feat["WMA_200"],
    }).tail(1460)
    full_labels = [d.strftime("%d.%m.%y") for d in chart_df.index]
    full_btc = [None if pd.isna(v) else round(float(v), 0) for v in chart_df["btc"]]
    full_sma200 = [None if pd.isna(v) else round(float(v), 0) for v in chart_df["sma200"]]
    full_wma50 = [None if pd.isna(v) else round(float(v), 0) for v in chart_df["wma50"]]
    full_wma200 = [None if pd.isna(v) else round(float(v), 0) for v in chart_df["wma200"]]

    good_html = "".join(f"<li style='margin-bottom:6px;'>{g}</li>" for g in eval_res["good"]) or "<li style='color:#94a3b8;'>Aktuell keine stark positiven Einzelsignale.</li>"
    bad_html = "".join(f"<li style='margin-bottom:6px;'>{b}</li>" for b in eval_res["bad"]) or "<li style='color:#94a3b8;'>Aktuell keine akuten Warnsignale / Gegenwinde.</li>"

    actor_cards_data = [
        ("Asset Manager & ETFs", "BlackRock, State Street, IBIT, FBTC", f_latest["IDX_ASSET_MGR"]),
        ("Großinvestoren, PE & VC", "Buffett, Blackstone, KKR, Apollo, Carlyle, SoftBank", f_latest["IDX_PE_VC"]),
        ("Globale & Euro-Banken", "JPM, GS, MS, BofA, Citi, UBS, BNY, DB, Commerzbank", f_latest["IDX_BANKS"]),
        ("Wirtschaftsräume", "USA (S&P), EU (DAX), UK (FTSE), China (HSI), Indien", f_latest["IDX_REGIONS"]),
        ("Edelmetalle & Staatsfonds", "Gold, Silber (LBMA/COMEX) & Öl (NBIM, ADIA, PIF)", f_latest["IDX_METALS"]),
        ("Infrastruktur & Ratings", "CME/COMEX, MSCI, S&P Global, Moody's", f_latest["IDX_INFRA"]),
    ]

    actor_rows_html = "".join(
        f"""<tr>
            <td><strong>{t}</strong><br><span style="color:#94a3b8; font-size:0.78rem;">{d}</span></td>
            <td style="color:{'#22c55e' if v >= 0 else '#ef4444'}; font-weight:bold;">{v:+.2f} %<br>
                <span style="font-size:0.72rem; font-weight:600;">{'Rückenwind' if v >= 1.5 else ('Gegenwind' if v <= -1.5 else 'Neutral')}</span>
            </td>
        </tr>"""
        for t, d, v in actor_cards_data
    )

    single_rows = []
    for key in TICKERS.keys():
        if key in df.columns and df[key].notna().sum() > 32:
            cur_v = float(df[key].iloc[-1])
            ret_30 = float(df[key].pct_change(30).iloc[-1] * 100.0)
            c = "#22c55e" if ret_30 >= 0 else "#ef4444"
            single_rows.append(f"<tr><td><strong>{key}</strong></td><td>{cur_v:,.2f}</td><td style='color:{c}; font-weight:bold;'>{ret_30:+.2f} %</td></tr>")
    single_table_html = "".join(single_rows)

    pred_rows_html = "".join(
        f"""<tr>
            <td><strong>{p['label']}</strong></td>
            <td><strong>{p['pred_price_eur']:,.0f} €</strong><br><span style="color:#94a3b8; font-size:0.76rem;">Korridor: {p['low_eur']:,.0f} – {p['high_eur']:,.0f} €</span></td>
            <td style="color:{'#22c55e' if p['pred_pct'] >= 0 else '#ef4444'}; font-weight:bold;">{p['pred_pct']:+.2f} %</td>
            <td>{p['prob_up']:.1f} %</td>
            <td>{f"{p['bt_acc']:.0f} %" if p['bt_acc'] is not None else "n/a"}</td>
        </tr>"""
        for p in predictions
    )

    corr_rows_html = "".join(
        f"""<tr>
            <td>{c['label']}</td>
            <td style="font-weight:bold; color:{'#22c55e' if c['corr'] > 0.3 else ('#ef4444' if c['corr'] < -0.3 else '#eab308')};">{c['corr']:+.2f}</td>
            <td style="color:#94a3b8; font-size:0.8rem;">{'Gleichlauf' if c['corr'] > 0.3 else ('Gegenlauf' if c['corr'] < -0.3 else 'Entkoppelt')}</td>
        </tr>"""
        for c in corrs
    )

    season_html = "".join(
        f"""<div style="text-align:center; padding:8px 4px; border-radius:8px; background:{'#14532d' if s['avg'] > 2 else ('#7f1d1d' if s['avg'] < -2 else '#334155')}; border:{'2px solid #f59e0b' if s['is_current'] else '1px solid #475569'};">
            <div style="font-size:0.75rem; color:#cbd5e1;">{s['month']}</div>
            <div style="font-size:0.88rem; font-weight:700; color:{'#4ade80' if s['avg'] >= 0 else '#f87171'};">{s['avg']:+.1f}%</div>
        </div>"""
        for s in seasonality
    )

    news_html = (
        "".join(
            f"""<li style="margin-bottom:8px;">
                <span style="display:inline-block; min-width:62px; text-align:center; font-size:0.74rem; font-weight:700; padding:2px 6px; border-radius:4px; background:{n['color']}22; color:{n['color']}; margin-right:8px;">{n['mood']}</span>
                <a href="{n['link']}" target="_blank" style="color:#e2e8f0; text-decoration:none;">{n['title']}</a>
                <span style="color:#64748b; font-size:0.78rem;"> ({n['source']})</span>
            </li>"""
            for n in news
        )
        if news else "<li style='color:#94a3b8;'>Aktuell keine RSS-Nachrichten abrufbar.</li>"
    )

    audit_html = (
        "<ul>" + "".join(
            f"<li><strong>{a['horizon']}</strong> ({a['count']} Vergleiche): Ø Abweichung <strong>{a['avg_err']:.1f} %</strong> | Richtungstreffer <strong>{a['dir_rate']:.0f} %</strong></li>"
            for a in audit_summary
        ) + "</ul>"
        if audit_summary else
        "<p style='color:#94a3b8; margin:0;'>Noch keine abgeschlossenen Vergleichszeiträume (7T / 4W / 12W) in <code>prognose_log.csv</code> vorhanden.</p>"
    )

    stable_val = float(latest.get("STABLE_USD", 0.0))
    stable_str = f"{stable_val / 1e9:,.1f} Mrd. $" if stable_val > 0 else "n/a"
    m2_val = float(latest.get("FRED_M2", np.nan))
    m2_str = f"{m2_val / 1000:,.2f} Bio. $" if pd.notna(m2_val) and m2_val > 0 else "n/a"
    dff_val = float(latest.get("FRED_DFF", np.nan))
    dff_str = f"{dff_val:.2f} %" if pd.notna(dff_val) else "n/a"
    hy_val = float(latest.get("FRED_HY", np.nan))
    hy_str = f"{hy_val:.2f} %" if pd.notna(hy_val) else "n/a"
    t10_val = float(latest.get("FRED_T10Y2Y", np.nan))
    t10_str = f"{t10_val:+.2f} %" if pd.notna(t10_val) else "n/a"
    fee_str = f"{onchain['fee_fast']} sat/vB" if onchain.get("fee_fast") is not None else "n/a"
    diff_str = f"{onchain['diff_change']:+.2f} % ({onchain['diff_progress']} %)" if onchain.get("diff_change") is not None else "n/a"
    fr_val = f"{funding['rate_8h']:+.4f} %" if funding.get("rate_8h") is not None else "n/a"
    fr_sub = f"p.a.: {funding['annual_pct']:+.1f} % ({funding['source']})" if funding.get("annual_pct") is not None else "n/a"
    dom_val = f"{dom['btc_dom']:.1f} %" if dom.get("btc_dom") is not None else "n/a"
    dom_sub = f"ETH: {dom['eth_dom']:.1f} % | Gesamt: {dom['total_mcap_eur']/1e12:.2f} Bio. €" if dom.get("total_mcap_eur") else "n/a"
    wma200_val = f"{f_latest['WMA_200']:,.0f} €" if pd.notna(f_latest.get("WMA_200")) else "n/a"
    ki_label = "Doppel-KI Ensemble (RF + GBR)" if HAS_SKLEARN else "NumPy Ridge-KI (Handy-Modus)"

    briefing_html = generate_ai_briefing(df, feat, predictions, score_info, fng, onchain, funding, dom)

    html = f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>BTC KI-Radar (v7.2)</title>
<meta name="theme-color" content="#0f172a">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-title" content="BTC KI-Radar">
<link rel="icon" type="image/png" sizes="192x192" href="data:image/png;base64,{BTC_ICON_B64}">
<link rel="apple-touch-icon" sizes="192x192" href="data:image/png;base64,{BTC_ICON_B64}">
<link rel="shortcut icon" type="image/png" href="data:image/png;base64,{BTC_ICON_B64}">
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }}
    .container {{ max-width: 1420px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; border-bottom: 1px solid #334155; padding-bottom: 14px; margin-bottom: 20px; }}
    h1 {{ margin: 0; font-size: 1.55rem; }}
    .meta {{ color: #94a3b8; font-size: 0.85rem; }}
    .btn {{ background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 0.85rem; }}
    .btn:hover, .btn.active {{ background: #f59e0b; color: #0f172a; border-color: #f59e0b; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 20px; }}
    .season-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(75px, 1fr)); gap: 8px; margin-top: 10px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }}
    .kpi-label {{ color: #94a3b8; font-size: 0.82rem; margin-bottom: 6px; }}
    .kpi-value {{ font-size: 1.35rem; font-weight: 700; }}
    .kpi-sub {{ font-size: 0.79rem; margin-top: 4px; color: #cbd5e1; }}
    .ampel-box {{ border-left: 6px solid {color}; background: #1e293b; padding: 18px; border-radius: 12px; margin-bottom: 20px; }}
    .score-badge {{ display: inline-block; background: {color}; color: #0f172a; font-weight: 800; padding: 4px 12px; border-radius: 999px; font-size: 0.95rem; margin-right: 10px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
    th, td {{ text-align: left; padding: 8px 8px; border-bottom: 1px solid #334155; font-size: 0.86rem; }}
    th {{ color: #94a3b8; font-size: 0.76rem; text-transform: uppercase; }}
    .chart-wrap {{ height: 340px; position: relative; }}
    .two-col {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 18px; margin-bottom: 20px; }}
    .equal-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 20px; }}
    .bar-bg {{ background: #0f172a; border-radius: 999px; height: 12px; overflow: hidden; margin-top: 8px; }}
    .bar-fill {{ background: linear-gradient(90deg, #f59e0b, #22c55e); height: 100%; width: {halving['pct']}%; }}
    input, select {{ background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 7px 10px; font-size: 0.9rem; }}
    details summary {{ cursor: pointer; color: #38bdf8; font-weight: 600; margin-top: 10px; }}
    @media (max-width: 960px) {{ .two-col, .equal-col {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div>
            <h1 style="display:flex; align-items:center; gap:10px;"><img src="data:image/png;base64,{BTC_ICON_B64}" alt="BTC" style="width:34px; height:34px; border-radius:50%;">Globaler Akteurs- &amp; Bitcoin KI-Radar (v7.2)</h1>
            <div class="meta">Stand: {now_str} | {len(TICKERS)} Märkte + FRED + Derivate + On-Chain + Persönliche Ampel-Bewertung</div>
        </div>
        <button class="btn" onclick="window.print()">Bericht drucken / PDF</button>
    </div>

    <div class="ampel-box">
        <div style="margin-bottom: 8px;">
            <span class="score-badge">Kauf-Score: {score} / 100</span>
            <strong style="font-size: 1.15rem; color: {color};">{status}</strong>
        </div>
        <p style="margin: 0; line-height: 1.5; color: #e2e8f0;">{advice}</p>
    </div>

    <div class="card" style="margin-bottom: 20px;">
        <h2 style="margin-top:0; font-size:1.15rem;">KI-Lagebericht &amp; Strategische Auswertung</h2>
        {briefing_html}
    </div>

    <div class="equal-col">
        <div class="card" style="border-top: 4px solid #22c55e;">
            <h2 style="margin-top:0; font-size:1.08rem; color:#22c55e;">Was aktuell GUT für dich ist (Rückenwind / Kaufchance)</h2>
            <ul style="margin:0; padding-left:18px; line-height:1.5; font-size:0.88rem; color:#e2e8f0;">{good_html}</ul>
        </div>
        <div class="card" style="border-top: 4px solid #ef4444;">
            <h2 style="margin-top:0; font-size:1.08rem; color:#ef4444;">Was sich aktuell NICHT so gut entwickelt (Gegenwind / Vorsicht)</h2>
            <ul style="margin:0; padding-left:18px; line-height:1.5; font-size:0.88rem; color:#e2e8f0;">{bad_html}</ul>
        </div>
    </div>

    <div class="grid">
        <div class="card" style="border-top: 3px solid {sc['btc']['color']};">
            <div class="kpi-label">Bitcoin (BTC)</div>
            <div class="kpi-value">{latest['BTC_EUR']:,.0f} €</div>
            <div class="kpi-sub">USD: {latest.get('BTC_USD', 0):,.0f} $ | RSI(14): {f_latest['RSI_14']:.1f}</div>
            {_sig_badge(sc['btc'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['mayer']['color']};">
            <div class="kpi-label">Mayer Multiple &amp; 200W-Boden</div>
            <div class="kpi-value">{f_latest['MAYER_MULTIPLE']:.2f}x</div>
            <div class="kpi-sub">200D: {f_latest['SMA_200']:,.0f} € | 200W: {wma200_val}</div>
            {_sig_badge(sc['mayer'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['fed']['color']};">
            <div class="kpi-label">Fed-Liquidität &amp; Zinskurve</div>
            <div class="kpi-value">Zins: {dff_str}</div>
            <div class="kpi-sub">M2: {m2_str} ({f_latest['M2_YOY']:+.1f}%) | 10J-2J: {t10_str}</div>
            {_sig_badge(sc['fed'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['hy']['color']};">
            <div class="kpi-label">US Kreditstress (High-Yield)</div>
            <div class="kpi-value">{hy_str}</div>
            <div class="kpi-sub">(&lt;4% entspannt | &gt;5% Stress | &gt;7% Krise)</div>
            {_sig_badge(sc['hy'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['funding']['color']};">
            <div class="kpi-label">Derivate: Funding Rate (8h)</div>
            <div class="kpi-value">{fr_val}</div>
            <div class="kpi-sub">{fr_sub}</div>
            {_sig_badge(sc['funding'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['dom']['color']};">
            <div class="kpi-label">BTC-Dominanz &amp; Gesamtmarkt</div>
            <div class="kpi-value">{dom_val}</div>
            <div class="kpi-sub">{dom_sub}</div>
            {_sig_badge(sc['dom'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['onchain']['color']};">
            <div class="kpi-label">On-Chain Netzwerk (Mempool)</div>
            <div class="kpi-value">{fee_str}</div>
            <div class="kpi-sub">Difficulty-Trend: {diff_str}</div>
            {_sig_badge(sc['onchain'])}
        </div>
        <div class="card" style="border-top: 3px solid {sc['fng']['color']};">
            <div class="kpi-label">Fear &amp; Greed / Stablecoins</div>
            <div class="kpi-value">{f"{fng['value']} / 100" if fng.get('value') is not None else "n/a"}</div>
            <div class="kpi-sub">Stable: {stable_str} ({f_latest['STABLE_CHG_30D']:+.1f}%) | ETH: {latest.get('ETH_EUR', 0):,.0f} €</div>
            {_sig_badge(sc['fng'])}
        </div>
    </div>

    <div class="card" style="margin-bottom: 20px;">
        <div style="display:flex; justify-content:space-between; flex-wrap:wrap; font-size:0.9rem;">
            <strong>Bitcoin-Halving-Zyklus (Halving 4: 20.04.2024)</strong>
            <span>Tag <strong>{halving['days_since']}</strong> | Fortschritt: <strong>{halving['pct']} %</strong> | Noch ca. {halving['days_left']} Tage bis Halving 5</span>
        </div>
        <div class="bar-bg"><div class="bar-fill"></div></div>
    </div>

    <div class="card" style="margin-bottom: 20px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">
            <h2 style="margin:0; font-size:1.15rem;">Bitcoin-Verlauf vs. 200-Tage-, 50-Wochen- &amp; 200-Wochen-Linie</h2>
            <div style="display:flex; gap:6px;">
                <button class="btn" onclick="setRange(90, this)">90T</button>
                <button class="btn" onclick="setRange(180, this)">180T</button>
                <button class="btn active" onclick="setRange(365, this)">1 Jahr</button>
                <button class="btn" onclick="setRange(1460, this)">4 Jahre</button>
            </div>
        </div>
        <div class="chart-wrap"><canvas id="btcChart"></canvas></div>
    </div>

    <div class="card" style="margin-bottom: 20px;">
        <h2 style="margin-top:0; font-size:1.1rem;">Historische Bitcoin-Saisonalität (Ø Monatsrendite, 5 Jahre – aktueller Monat markiert)</h2>
        <div class="season-grid">{season_html}</div>
    </div>

    <div class="two-col">
        <div class="card">
            <h2 style="margin-top:0; font-size:1.15rem;">KI-Prognose-Matrix ({ki_label})</h2>
            <table>
                <thead><tr><th>Horizont</th><th>Zielkurs &amp; 25–75% Korridor</th><th>Erwartung</th><th>Steig-W.</th><th>Backtest</th></tr></thead>
                <tbody>{pred_rows_html}</tbody>
            </table>
        </div>
        <div class="card">
            <h2 style="margin-top:0; font-size:1.15rem;">Top-Treiber der KI (4-Wochen-Modell)</h2>
            <div style="height:240px; position:relative; margin-bottom:16px;"><canvas id="driverChart"></canvas></div>
            <h3 style="margin:12px 0 6px 0; font-size:1rem;">90-Tage-Korrelation mit Bitcoin</h3>
            <table>
                <thead><tr><th>Markt / Akteur</th><th>Korr.</th><th>Regime</th></tr></thead>
                <tbody>{corr_rows_html}</tbody>
            </table>
        </div>
    </div>

    <div class="two-col">
        <div class="card">
            <h2 style="margin-top:0; font-size:1.15rem;">Mein Portfolio- &amp; 70/30-Rebalancing-Check (100 % lokal)</h2>
            <div style="display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px;">
                <label>BTC Bestand: <input type="number" id="myBtc" step="0.001" min="0" placeholder="z.B. 0.25" style="width:105px;"></label>
                <label>ETH Bestand: <input type="number" id="myEth" step="0.01" min="0" placeholder="z.B. 2.5" style="width:105px;"></label>
            </div>
            <div id="portfolioResult" style="background:#0f172a; padding:14px; border-radius:8px; line-height:1.6; font-size:0.9rem; margin-bottom:18px;"></div>

            <h2 style="margin-top:0; font-size:1.1rem;">Interaktiver Tranchen- &amp; DCA-Rechner</h2>
            <div style="display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-bottom:12px;">
                <label>Budget (€): <input type="number" id="budgetInput" value="2000" min="50" step="50" style="width:105px;"></label>
                <label>Aufteilung:
                    <select id="splitSelect">
                        <option value="100">100 % BTC</option>
                        <option value="70" selected>70 % BTC / 30 % ETH</option>
                    </select>
                </label>
            </div>
            <div id="trancheResult" style="background:#0f172a; padding:14px; border-radius:8px; line-height:1.6; font-size:0.9rem;"></div>
        </div>
        <div class="card">
            <h2 style="margin-top:0; font-size:1.15rem;">Globaler Akteurs-Radar (30-Tage-Trend)</h2>
            <table>
                <thead><tr><th>Akteurs-Gruppe</th><th>30T-Index</th></tr></thead>
                <tbody>{actor_rows_html}</tbody>
            </table>
            <details>
                <summary>Alle {len(TICKERS)} Einzelquellen anzeigen (30T-Performance)</summary>
                <table>
                    <thead><tr><th>Ticker</th><th>Aktuell</th><th>30T</th></tr></thead>
                    <tbody>{single_table_html}</tbody>
                </table>
            </details>
            <h3 style="margin:18px 0 10px 0; font-size:1rem;">Aktuelle Markt-Schlagzeilen (RSS-Scanner)</h3>
            <ul style="list-style:none; padding:0; margin:0; font-size:0.86rem;">{news_html}</ul>
        </div>
    </div>

    <div class="card" style="margin-bottom: 20px;">
        <h2 style="margin-top:0; font-size:1.15rem;">KI-Wissensdatenbank &amp; Entscheidungs-Regelwerk</h2>
        <details open>
            <summary>Gesichertes Grundlagenwissen zu Kennzahlen, Makro &amp; Sicherheit ein-/ausblenden</summary>
            <ul style="line-height:1.65; color:#cbd5e1; margin-top:10px;">
                <li><strong>200-Wochen-Linie (200-WMA) &amp; Mayer Multiple:</strong> Die 200-Wochen-Linie war in der gesamten Bitcoin-Historie der härteste Langfrist-Boden. Ein Mayer Multiple unter <strong>0,80</strong> markierte fast immer extrem günstige Akkumulationszonen.</li>
                <li><strong>High-Yield-Spread &amp; Zinskurve (FRED):</strong> Steigt der High-Yield-Risikoaufschlag sprunghaft über <strong>5–6 %</strong>, herrscht akuter Stress im US-Kreditsystem – dann verkaufen Institutionen kurzfristig alle Risiko-Assets (Cash-Beschaffung), bevor Zentralbanken gegensteuern.</li>
                <li><strong>Perpetual Funding Rate (Derivate):</strong> Negative Funding Rates bedeuten, dass Leerverkäufer (Shorts) überwiegen – oft ein starkes Zeichen für eine bereinigte Bodenbildung. Werte über +0,05 %/8h warnen vor überhitztem Hebel.</li>
                <li><strong>Steuer &amp; Self-Custody (Deutschland):</strong> Nach <strong>§ 23 EStG</strong> sind private Veräußerungsgewinne bei BTC und ETH nach <strong>über 1 Jahr Haltefrist steuerfrei</strong>. Bestände zügig auf die BitBox02 auszahlen, Adresse auf dem Hardware-Display prüfen und Transaktionen lückenlos in Blockpit dokumentieren.</li>
            </ul>
        </details>
    </div>

    <div class="card" style="margin-bottom: 20px;">
        <h2 style="margin-top:0; font-size:1.15rem;">Prognose-Kontrolle (Historische Selbstprüfung aus Log)</h2>
        {audit_html}
    </div>
</div>

<script>
const FULL_LABELS = {json.dumps(full_labels)};
const FULL_BTC = {json.dumps(full_btc)};
const FULL_SMA200 = {json.dumps(full_sma200)};
const FULL_WMA50 = {json.dumps(full_wma50)};
const FULL_WMA200 = {json.dumps(full_wma200)};

let btcChart = null;
function setRange(days, btn) {{
    document.querySelectorAll('.header ~ .card .btn').forEach(b => b.classList.remove('active'));
    if (btn) btn.classList.add('active');
    const n = Math.min(days, FULL_LABELS.length);
    const l = FULL_LABELS.slice(-n);
    const b = FULL_BTC.slice(-n);
    const s = FULL_SMA200.slice(-n);
    const w50 = FULL_WMA50.slice(-n);
    const w200 = FULL_WMA200.slice(-n);
    const vals = [...b, ...s, ...w50, ...w200].filter(v => v !== null);
    const yMin = Math.max(0, Math.floor((Math.min(...vals) * 0.92) / 5000) * 5000);
    const yMax = Math.ceil((Math.max(...vals) * 1.05) / 5000) * 5000;

    if (btcChart) btcChart.destroy();
    btcChart = new Chart(document.getElementById('btcChart'), {{
        type: 'line',
        data: {{
            labels: l,
            datasets: [
                {{ label: 'BTC (EUR)', data: b, borderColor: '#f59e0b', borderWidth: 2, pointRadius: 0 }},
                {{ label: '200-Tage-Linie', data: s, borderColor: '#38bdf8', borderWidth: 2, borderDash: [6, 4], pointRadius: 0 }},
                {{ label: '50-Wochen-Linie', data: w50, borderColor: '#c084fc', borderWidth: 2, pointRadius: 0 }},
                {{ label: '200-Wochen-Linie (Boden)', data: w200, borderColor: '#22c55e', borderWidth: 2, borderDash: [3, 3], pointRadius: 0 }}
            ]
        }},
        options: {{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {{ legend: {{ labels: {{ color: '#e2e8f0' }} }} }},
            scales: {{
                x: {{ ticks: {{ color: '#94a3b8', maxTicksLimit: 12 }}, grid: {{ color: '#1e293b' }} }},
                y: {{ min: yMin, max: yMax, ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }}
            }}
        }}
    }});
}}
setRange(365, null);

new Chart(document.getElementById('driverChart'), {{
    type: 'bar',
    data: {{
        labels: {json.dumps([d['label'] for d in top_drivers])},
        datasets: [{{ label: 'Gewicht (%)', data: {json.dumps([d['pct'] for d in top_drivers])}, backgroundColor: '#38bdf8' }}]
    }},
    options: {{
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{
            x: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }},
            y: {{ ticks: {{ color: '#e2e8f0' }}, grid: {{ display: false }} }}
        }}
    }}
}});

const CURRENT_SCORE = {score};
const BTC_PRICE = {round(float(latest['BTC_EUR']), 2)};
const ETH_PRICE = {round(float(latest.get('ETH_EUR', 1)), 2)};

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
    let rebal = "Gewichtung liegt sauber im 70/30-Zielkorridor.";
    if (btcPct < 65) rebal = "BTC ist untergewichtet (< 65 %) → Nächsten Sparplan verstärkt in <strong>Bitcoin</strong> lenken.";
    else if (btcPct > 75) rebal = "BTC ist übergewichtet (> 75 %) → Nächsten Sparplan verstärkt in <strong>Ethereum</strong> lenken (ohne steuerschädlichen Verkauf).";

    document.getElementById('portfolioResult').innerHTML = `
        <strong>Gesamtwert:</strong> ${{total.toLocaleString('de-DE', {{maximumFractionDigits: 0}})}} €<br>
        <strong>BTC:</strong> ${{btcVal.toLocaleString('de-DE', {{maximumFractionDigits: 0}})}} € (${{btcPct.toFixed(1)}} %) |
        <strong>ETH:</strong> ${{ethVal.toLocaleString('de-DE', {{maximumFractionDigits: 0}})}} € (${{ethPct.toFixed(1)}} %)<br>
        <span style="color:#38bdf8; font-size:0.84rem;">${{rebal}}</span>
    `;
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
        <strong>Empfehlung bei Score ${{CURRENT_SCORE}}/100:</strong> ${{tranches}} Tranchen (${{rhythm}})<br>
        <strong>Pro Tranche:</strong> ${{perTranche.toFixed(0)}} € &rarr;
        <strong>BTC:</strong> ${{btcEur.toFixed(0)}} € (~${{(btcEur / BTC_PRICE).toFixed(5)}} BTC)
        ${{ethShare > 0 ? ` | <strong>ETH:</strong> ${{ethEur.toFixed(0)}} € (~${{(ethEur / ETH_PRICE).toFixed(4)}} ETH)` : ""}}<br>
        <span style="color:#94a3b8; font-size:0.8rem;">Hinweis: Nach Kauf auf BitBox02 auszahlen und Transaktion für &gt;1 Jahr steuerfreie Haltefrist dokumentieren.</span>
    `;
}}
document.getElementById('budgetInput').addEventListener('input', updateTrancheCalc);
document.getElementById('splitSelect').addEventListener('change', updateTrancheCalc);
updateTrancheCalc();
</script>
</body>
</html>
"""
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Dashboard v7.2 erstellt: {HTML_PATH}")


def main():
    df = fetch_all_data()
    feat = build_features(df)
    fng = fetch_fear_and_greed()
    news = fetch_crypto_news()
    halving = get_halving_cycle_info()
    onchain = fetch_mempool_onchain()
    funding = fetch_funding_rate()
    dom = fetch_global_crypto_dominance()
    seasonality = calc_monthly_seasonality(df)
    corrs = calc_correlations_90d(df)
    predictions, top_drivers = train_and_predict(df, feat)
    score_info = calculate_buy_score(feat.iloc[-1], predictions, fng, funding)
    eval_res = evaluate_signals(df.iloc[-1], feat.iloc[-1], fng, onchain, funding, dom)
    audit_summary = evaluate_past_logs(float(df["BTC_EUR"].iloc[-1]))
    save_log(datetime.now().strftime("%Y-%m-%d %H:%M"), df, feat.iloc[-1], score_info[0], predictions)
    generate_html(df, feat, predictions, top_drivers, corrs, score_info, audit_summary, fng, news, halving, onchain, funding, dom, seasonality, eval_res)


if __name__ == "__main__":
    main()
