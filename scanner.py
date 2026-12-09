"""Live data + signal engine: volume screen -> options-flow screen -> contract picker."""
from __future__ import annotations

import datetime as dt
import math
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

ET = ZoneInfo("America/New_York")

ETFS = [
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "IVV", "XLK", "XLF", "XLE", "XLV", "XLY",
    "XLP", "XLI", "XLU", "XLB", "XLC", "XLRE", "SMH", "SOXX", "ARKK", "GLD", "SLV", "TLT",
    "HYG", "LQD", "EEM", "EFA", "VWO", "XBI", "KRE", "XOP", "USO", "TQQQ", "SQQQ", "SOXL",
]

FALLBACK_SP500 = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "AVGO", "JPM", "LLY", "V",
    "UNH", "XOM", "MA", "COST", "HD", "PG", "JNJ", "NFLX", "BAC", "ABBV", "CRM", "ORCL", "AMD",
    "WMT", "CVX", "KO", "MRK", "PEP", "ADBE", "TMO", "CSCO", "ACN", "MCD", "LIN", "ABT", "DIS",
    "WFC", "INTC", "QCOM", "TXN", "IBM", "GE", "CAT", "UBER", "PFE", "AMAT", "MU", "PLTR",
]


def get_sp500() -> list[str]:
    try:
        t = pd.read_html(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            storage_options={"User-Agent": "Mozilla/5.0"},
        )[0]
        return t["Symbol"].str.replace(".", "-", regex=False).tolist()
    except Exception:
        return FALLBACK_SP500


# ---------- market-hours helpers ----------
def session_fraction() -> float:
    """Fraction of the regular US session elapsed (1.0 when closed)."""
    now = dt.datetime.now(ET)
    if now.weekday() >= 5:
        return 1.0
    open_ = now.replace(hour=9, minute=30, second=0, microsecond=0)
    close = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if open_ <= now < close:
        return max((now - open_).total_seconds() / (390 * 60), 0.03)
    return 1.0


def market_is_open() -> bool:
    return session_fraction() < 1.0


# ---------- stage 1: volume ----------
def _metrics(ticker: str, d: pd.DataFrame):
    d = d.dropna(subset=["Close", "Volume"])
    if len(d) < 25:
        return None
    last, prev = d.iloc[-1], d.iloc[-2]
    avg = float(d["Volume"].iloc[-21:-1].mean())
    if avg <= 0:
        return None
    frac = session_fraction() if d.index[-1].date() == dt.datetime.now(ET).date() else 1.0
    proj = float(last["Volume"]) / frac
    close = d["Close"]
    price = float(last["Close"])
    sma20 = float(close.iloc[-20:].mean())
    sma50 = float(close.iloc[-50:].mean()) if len(close) >= 50 else float("nan")
    hv20 = float(np.log(close).diff().dropna().iloc[-20:].std() * math.sqrt(252))
    return dict(
        uptrend=bool(price > sma20 and (math.isnan(sma50) or price > sma50)),
        sma20=sma20, sma50=sma50, hv20=hv20,
        ticker=ticker,
        price=float(last["Close"]),
        change_pct=float((last["Close"] / prev["Close"] - 1) * 100),
        volume=float(last["Volume"]),
        avg_volume=avg,
        rel_volume=proj / avg,
        dollar_vol=float(last["Close"] * last["Volume"]),
    )


def volume_screen(tickers: list[str], chunk: int = 100) -> pd.DataFrame:
    rows = []
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        try:
            df = yf.download(batch, period="3mo", interval="1d", group_by="ticker",
                             auto_adjust=True, progress=False, threads=True)
        except Exception:
            continue
        for t in batch:
            try:
                part = df[t] if len(batch) > 1 or t in getattr(df.columns, "levels", [[]])[0] else df
                m = _metrics(t, part)
                if m:
                    rows.append(m)
            except Exception:
                continue
    return pd.DataFrame(rows)


# ---------- stage 2: options flow ----------
def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


MAX_SPREAD_PCT = 20.0          # skip contracts whose bid/ask spread is wider than this % of the mid
DELTA_RANGE = (0.25, 0.75)     # trader's sweet spot: not lottery tickets, not deep in the money


def _evaluate_calls(c: pd.DataFrame, price: float, min_contract_vol: int) -> pd.DataFrame:
    c = c.copy()
    c["volume"] = c["volume"].fillna(0)
    c["openInterest"] = c["openInterest"].fillna(0)
    mid = (c["bid"] + c["ask"]) / 2
    quoted = (c["bid"] > 0) & (c["ask"] > 0)
    c["premium"] = np.where(quoted, mid, c["lastPrice"])
    c["spread_pct"] = np.where(quoted, (c["ask"] - c["bid"]) / mid.where(mid > 0) * 100, np.nan)
    # Quotes are often empty outside market hours, so only demand a tight spread while the market is open.
    spread_ok = (c["spread_pct"] <= MAX_SPREAD_PCT) | (c["spread_pct"].isna() & (not market_is_open()))
    c = c[(c["strike"].between(price * 0.97, price * 1.10)) & (c["premium"] > 0.05)
          & (c["volume"] >= min_contract_vol) & (c["impliedVolatility"] > 0.05) & spread_ok]
    if c.empty:
        return c
    S, K, p = price, c["strike"], c["premium"]
    sig, T = c["impliedVolatility"], c["dte"].clip(lower=1) / 365
    d1 = (np.log(S / K) + 0.5 * sig**2 * T) / (sig * np.sqrt(T))
    c["delta"] = [_phi(x) for x in d1]
    c = c[c["delta"].between(*DELTA_RANGE)]
    if c.empty:
        return c
    S, K, p = price, c["strike"], c["premium"]
    sig, T = c["impliedVolatility"], c["dte"].clip(lower=1) / 365
    be = K + p
    d2 = (np.log(be / S) - 0.5 * sig**2 * T) / (sig * np.sqrt(T))
    c["breakeven"] = be
    c["move_needed_pct"] = (be / S - 1) * 100
    c["prob_profit_pct"] = [(1 - _phi(x)) * 100 for x in d2]
    target = S * (1 + 0.5 * sig * np.sqrt(T))          # +1/2 of the 1-sigma expected move
    c["target_price"] = target
    c["roi_at_target_pct"] = (np.maximum(target - K, 0) - p) / p * 100
    c["vol_oi"] = c["volume"] / c["openInterest"].clip(lower=1)
    c["contract_score"] = (
        40 * c["prob_profit_pct"] / 100
        + 25 * np.minimum(c["vol_oi"] / 3, 1)
        + 20 * np.minimum(np.log10(c["volume"] + 1) / 4, 1)
        + 15 * np.clip(c["roi_at_target_pct"] / 100, 0, 1)
    )
    cols = ["expiry", "dte", "strike", "delta", "premium", "spread_pct", "breakeven", "move_needed_pct",
            "prob_profit_pct", "target_price", "roi_at_target_pct", "volume",
            "openInterest", "vol_oi", "impliedVolatility", "contract_score"]
    return c[cols].sort_values("contract_score", ascending=False)


def option_activity(ticker, price, min_dte=2, max_dte=45, min_contract_vol=100, max_expiries=4):
    try:
        tk = yf.Ticker(ticker)
        exps = tk.options
    except Exception:
        return None
    today = dt.date.today()
    call_vol = put_vol = call_oi = call_prem = 0.0
    frames, used = [], 0
    for e in exps:
        dte = (dt.date.fromisoformat(e) - today).days
        if dte < min_dte or dte > max_dte:
            continue
        if used >= max_expiries:
            break
        try:
            ch = tk.option_chain(e)
        except Exception:
            continue
        used += 1
        c = ch.calls.copy()
        call_vol += c["volume"].fillna(0).sum()
        call_oi += c["openInterest"].fillna(0).sum()
        call_prem += (c["volume"].fillna(0) * c["lastPrice"].fillna(0) * 100).sum()
        put_vol += ch.puts["volume"].fillna(0).sum()
        c["expiry"], c["dte"] = e, dte
        frames.append(c)
    if not used:
        return None
    contracts = _evaluate_calls(pd.concat(frames), price, min_contract_vol)
    return dict(
        call_vol=call_vol, put_vol=put_vol, call_oi=call_oi, call_premium=call_prem,
        cp_ratio=call_vol / max(put_vol, 1),
        call_vol_oi=call_vol / max(call_oi, 1),
        contracts=contracts,
    )


def next_earnings_days(ticker):
    """Days until the next earnings date (None if unknown, e.g. ETFs)."""
    try:
        cal = yf.Ticker(ticker).calendar
        if isinstance(cal, dict):
            ds = cal.get("Earnings Date") or []
        else:
            ds = list(cal.loc["Earnings Date"]) if "Earnings Date" in cal.index else []
        today = dt.date.today()
        fut = sorted(d for d in (pd.Timestamp(x).date() for x in ds) if d >= today)
        return (fut[0] - today).days if fut else None
    except Exception:
        return None


def most_active(tickers, n=10) -> pd.DataFrame:
    """Highest dollar-volume tickers right now (stage-1 data only, no options calls)."""
    s1 = volume_screen(list(tickers))
    if s1.empty:
        return s1
    return s1.sort_values("dollar_vol", ascending=False).head(n).reset_index(drop=True)


def scan(tickers, shortlist=40, min_dte=2, max_dte=45, min_contract_vol=100,
         min_dollar_vol=2e7, watchlist=False) -> dict:
    """Raw live scan (cacheable). Signals/thresholds are applied separately.
    watchlist=True analyzes every given ticker (no volume cut-off, keeps tickers without options)."""
    tickers = list(tickers)
    s1 = volume_screen(tickers)
    found = set(s1["ticker"]) if not s1.empty else set()
    missing = [t for t in tickers if t not in found]
    if s1.empty:
        return dict(rows=[], ts=dt.datetime.now(ET), scanned=0, missing=missing, active=pd.DataFrame())
    active = s1.sort_values("dollar_vol", ascending=False).head(10).reset_index(drop=True)
    if not watchlist:
        s1 = s1[s1["dollar_vol"] >= min_dollar_vol].sort_values("rel_volume", ascending=False).head(shortlist)

    def work(r):
        o = option_activity(r["ticker"], r["price"], min_dte, max_dte, min_contract_vol)
        if o:
            return {**r, **o, "earnings_days": next_earnings_days(r["ticker"])}
        if watchlist:
            return {**r, "call_vol": 0.0, "put_vol": 0.0, "call_oi": 0.0, "call_premium": 0.0,
                    "cp_ratio": 0.0, "call_vol_oi": 0.0, "contracts": pd.DataFrame(), "no_options": True,
                    "earnings_days": None}
        return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        out = list(ex.map(work, s1.to_dict("records")))
    return dict(rows=[o for o in out if o], ts=dt.datetime.now(ET), scanned=len(s1), missing=missing, active=active)


def apply_signals(rows, thr_rel_vol=1.5, thr_cp=1.5, min_call_vol=1000,
                  require_uptrend=True, avoid_earnings=True) -> pd.DataFrame:
    """Score every row and flag BUY. Returns a DataFrame sorted by score."""
    recs = []
    for r in rows:
        rv = min(r["rel_volume"] / 3, 1)
        cp = min(r["cp_ratio"] / 4, 1)
        uo = min(r["call_vol_oi"], 1)
        mom = float(np.clip(r["change_pct"] / 3, 0, 1))
        cv = min(math.log10(r["call_vol"] + 1) / 5, 1)
        score = 100 * (0.30 * rv + 0.25 * cp + 0.15 * uo + 0.15 * mom + 0.15 * cv)
        contracts = r["contracts"]
        ed = r.get("earnings_days")
        earn_block = False
        if avoid_earnings and ed is not None and not (isinstance(ed, float) and math.isnan(ed)) \
                and not contracts.empty:
            contracts = contracts[contracts["dte"] < ed]      # keep only contracts that expire before earnings
            earn_block = contracts.empty
        no_contracts = contracts.empty
        uptrend = bool(r.get("uptrend", True))
        trend_ok = uptrend or not require_uptrend
        buy = (r["rel_volume"] >= thr_rel_vol and r["cp_ratio"] >= thr_cp
               and r["call_vol"] >= min_call_vol and r["change_pct"] >= 0
               and trend_ok and not no_contracts)
        iv_hv = float("nan")
        if not contracts.empty and r.get("hv20"):
            iv_hv = float(contracts.iloc[0]["impliedVolatility"] / r["hv20"])
        why = []
        if r["rel_volume"] < thr_rel_vol:
            why.append(f"volume {r['rel_volume']:.1f}x < {thr_rel_vol}x")
        if r.get("no_options"):
            why.append("no options data")
        else:
            if r["cp_ratio"] < thr_cp:
                why.append(f"call/put {r['cp_ratio']:.1f} < {thr_cp}")
            if r["call_vol"] < min_call_vol:
                why.append("light call volume")
            if earn_block:
                why.append(f"earnings in {int(ed)}d, before any liquid contract expires")
            elif no_contracts:
                why.append("no liquid call contracts")
        if not trend_ok:
            why.append("below 20/50-day trend")
        if r["change_pct"] < 0:
            why.append("price down today")
        if buy:
            sig = "BUY"
        elif r["change_pct"] < -1 and 0 < r["cp_ratio"] < 1:
            sig = "AVOID"
        else:
            sig = "WATCH"
        note = "meets all BUY rules"
        if buy and iv_hv == iv_hv and iv_hv > 1.5:
            note += f"; options pricey (IV {iv_hv:.1f}x realized vol)"
        recs.append({**r, "contracts": contracts, "uptrend": uptrend, "earnings_days": ed, "iv_hv": iv_hv,
                     "score": score, "buy": buy, "signal": sig,
                     "reason": note if buy else "; ".join(why)})
    df = pd.DataFrame(recs)
    return df.sort_values("score", ascending=False).reset_index(drop=True) if len(df) else df


def live_snapshot(ticker: str) -> dict:
    """Single-ticker live snapshot (used by the crewAI tool)."""
    d = yf.Ticker(ticker).history(period="3mo", interval="1d", auto_adjust=True)
    m = _metrics(ticker, d)
    if not m:
        return {"ticker": ticker, "error": "no data"}
    m["earnings_days"] = next_earnings_days(ticker)
    o = option_activity(ticker, m["price"])
    if o:
        top = o.pop("contracts").head(3)
        o["top_contracts"] = top.round(3).to_dict("records")
    return {**m, **(o or {})}