import re
import sys
import time

import streamlit as st

if sys.version_info < (3, 10):
    st.error(f"This app needs Python 3.10 or newer (you are on {sys.version.split()[0]}). "
             "Recreate your virtual environment with Python 3.11 or 3.12 and reinstall.")
    st.stop()

from crew import PROVIDERS, ping_llm, run_review
from scanner import ETFS, apply_signals, get_sp500, market_is_open, most_active, scan

st.set_page_config(page_title="Live Stock & ETF Analyzer", page_icon="📈", layout="wide")
st.title("📈 Live Stock & ETF Analyzer")
st.caption("Flashes BUY on high volume and heavy call buying · scan the market or analyze your own watchlist")

DEFAULT_WATCH = "AAPL, MSFT, NVDA, TSLA, AMZN, SPY, QQQ"

# ---------------- sidebar ----------------
with st.sidebar:
    mode = st.radio("Mode", ["⭐ My watchlist", "🌎 Market scan (top 5)"])

    if mode.startswith("⭐"):
        st.header("My favorite stocks / ETFs")
        raw = st.text_area("Tickers (comma, space or line separated)",
                           value=st.query_params.get("w", DEFAULT_WATCH).replace(",", ", "), height=110)
        watch = tuple(dict.fromkeys(t for t in re.split(r"[,\s;]+", raw.upper()) if t))
        watch = tuple(t.replace(".", "-") for t in watch)[:40]
        st.query_params["w"] = ",".join(watch)   # bookmark the URL to keep your list
        st.caption(f"{len(watch)} tickers (max 40). Bookmark this page to keep your list.")
    else:
        st.header("Universe")
        universe = st.radio("Scan", ["S&P 500 + ETFs", "S&P 500 only", "ETFs only"])
        shortlist = st.slider("Deep-scan options on top N by volume", 20, 80, 40, 5)

    show_active = st.checkbox("Show 🔥 most-active card", value=True)

    st.header("BUY rules")
    thr_rv = st.slider("Min relative volume (x avg)", 1.0, 5.0, 1.5, 0.1)
    thr_cp = st.slider("Min call/put volume ratio", 1.0, 6.0, 1.5, 0.1)
    min_call_vol = st.number_input("Min total call volume", 100, 100000, 1000, 100)
    min_contract_vol = st.number_input("Min volume per contract", 10, 5000, 100, 10)
    require_uptrend = st.checkbox("Require uptrend (price above 20 & 50-day average)", value=True)
    avoid_earnings = st.checkbox("Skip contracts that expire after the next earnings date", value=True)
    dte_min, dte_max = st.slider("Option expiry window (days)", 1, 90, (2, 45))

    st.header("Live refresh")
    auto = st.toggle("Auto-refresh", value=True)
    every = st.select_slider("Every", [60, 120, 300, 600], value=120, format_func=lambda s: f"{s//60} min")

    st.header("crewAI LLM")
    provider = st.selectbox("Provider", list(PROVIDERS))
    pcfg = PROVIDERS[provider]
    model = st.text_input("Model", pcfg["model"], key=f"model_{provider}_v2")
    api_key = st.text_input("API key", type="password", help=f"Or set the {pcfg['env']} environment variable")
    st.caption(f"{pcfg['hint']}  \n[Get a key]({pcfg['url']})")
    if st.button("Test LLM connection"):
        try:
            with st.spinner("Calling the model…"):
                reply = ping_llm(provider, model, api_key or None)
            st.success(f"Connected. Model replied: {reply[:80]}")
        except Exception as e:
            st.error(f"Connection failed: {str(e)[:500]}")

@st.cache_data(ttl=86400, show_spinner=False)
def cached_sp500():
    return get_sp500()


is_watch = mode.startswith("⭐")
if is_watch:
    universe_list = watch
else:
    universe_list = []
    if universe != "ETFs only":
        universe_list += cached_sp500()
    if universe != "S&P 500 only":
        universe_list += ETFS
    universe_list = tuple(dict.fromkeys(universe_list))


@st.cache_data(ttl=60, show_spinner=False)
def cached_scan(tickers, shortlist, dte_min, dte_max, min_contract_vol, watchlist, bucket):
    # `bucket` changes every refresh window so the cache expires on schedule
    return scan(tickers, shortlist, dte_min, dte_max, min_contract_vol, watchlist=watchlist)


@st.cache_data(ttl=60, show_spinner=False)
def cached_active(bucket):
    return most_active(tuple(dict.fromkeys(cached_sp500() + ETFS)), 10)


def fmt_money(x):
    return f"${x/1e9:.1f}B" if x >= 1e9 else f"${x/1e6:.0f}M"


def active_card(act):
    st.subheader("🔥 Most actively traded right now")
    st.caption("Ranked by dollar volume (price × shares traded today) across S&P 500 + ETFs." if is_watch
               else "Ranked by dollar volume (price × shares traded today) in the scanned universe.")
    with st.container(border=True):
        cols = st.columns(5)
        for col, (_, r) in zip(cols, act.head(5).iterrows()):
            col.metric(r["ticker"], fmt_money(r["dollar_vol"]), f"{r['change_pct']:+.2f}%")
            col.caption(f"{r['rel_volume']:.1f}x avg volume")
        t = act[["ticker", "price", "change_pct", "volume", "rel_volume"]].copy()
        t["dollar_vol"] = act["dollar_vol"].map(fmt_money)
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "ticker": "Ticker",
            "price": st.column_config.NumberColumn("Price", format="$%.2f"),
            "change_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
            "volume": st.column_config.NumberColumn("Shares traded", format="%d"),
            "dollar_vol": "$ Volume",
            "rel_volume": st.column_config.NumberColumn("Rel. vol (today pace)", format="%.1fx"),
        })


run_every = f"{every}s" if auto else None
CONTRACT_COLS = {
    "expiry": "Expiry date", "dte": "Days",
    "strike": st.column_config.NumberColumn("Strike", format="$%.2f"),
    "premium": st.column_config.NumberColumn("Premium", format="$%.2f"),
    "breakeven": st.column_config.NumberColumn("Breakeven", format="$%.2f"),
    "move_needed_pct": st.column_config.NumberColumn("Move needed", format="%.1f%%"),
    "prob_profit_pct": st.column_config.NumberColumn("Prob. profit", format="%.0f%%"),
    "target_price": st.column_config.NumberColumn("Target", format="$%.2f"),
    "roi_at_target_pct": st.column_config.NumberColumn("ROI @ target", format="%.0f%%"),
    "volume": "Vol", "openInterest": "OI",
    "vol_oi": st.column_config.NumberColumn("Vol/OI", format="%.1f"),
    "impliedVolatility": st.column_config.NumberColumn("IV", format="%.2f"),
    "delta": st.column_config.NumberColumn("Delta", format="%.2f"),
    "spread_pct": st.column_config.NumberColumn("Bid/ask spread", format="%.0f%%"),
    "contract_score": st.column_config.ProgressColumn("Contract score", min_value=0, max_value=100, format="%.0f"),
}


def buy_card(r):
    with st.container(border=True):
        h1, h2, h3, h4, h5, h6 = st.columns([1.2, 1, 1, 1, 1, 1])
        h1.markdown(f"### {r['ticker']}  \n:green-background[**BUY**]")
        h2.metric("Price", f"${r['price']:.2f}", f"{r['change_pct']:+.2f}%")
        h3.metric("Rel. volume", f"{r['rel_volume']:.1f}x")
        h4.metric("Calls traded", f"{int(r['call_vol']):,}")
        h5.metric("Call/Put", f"{r['cp_ratio']:.1f}")
        h6.metric("Score", f"{r['score']:.0f}/100")
        st.dataframe(r["contracts"].head(5), hide_index=True, width="stretch",
                     column_config=CONTRACT_COLS)


def signal_table(d):
    table = d[["ticker", "signal", "score", "price", "change_pct", "rel_volume",
               "call_vol", "cp_ratio", "uptrend", "earnings_days", "iv_hv", "reason"]].copy()
    table["uptrend"] = table["uptrend"].map({True: "↑", False: "↓"})
    table["signal"] = table["signal"].map({"BUY": "🟢 BUY", "WATCH": "🟡 WATCH", "AVOID": "🔴 AVOID"})
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "ticker": "Ticker", "signal": "Signal",
        "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"),
        "price": st.column_config.NumberColumn("Price", format="$%.2f"),
        "change_pct": st.column_config.NumberColumn("Day %", format="%+.2f%%"),
        "rel_volume": st.column_config.NumberColumn("Rel. vol", format="%.1fx"),
        "call_vol": st.column_config.NumberColumn("Call vol", format="%d"),
        "cp_ratio": st.column_config.NumberColumn("Call/Put", format="%.1f"),
        "uptrend": "Trend",
        "earnings_days": st.column_config.NumberColumn("Earnings in (days)", format="%d"),
        "iv_hv": st.column_config.NumberColumn("IV / realized vol", format="%.1f"),
        "reason": "Why",
    })


@st.fragment(run_every=run_every)
def live_panel():
    with st.spinner("Scanning live market data…"):
        data = cached_scan(universe_list, 0 if is_watch else shortlist, dte_min, dte_max,
                           int(min_contract_vol), is_watch, int(time.time() // every) if auto else 0)
    df = apply_signals(data["rows"], thr_rv, thr_cp, int(min_call_vol),
                       require_uptrend, avoid_earnings)

    c1, c2, c3 = st.columns(3)
    c1.metric("Market", "OPEN 🟢" if market_is_open() else "CLOSED ⚪")
    c2.metric("Tickers analyzed", data["scanned"])
    c3.metric("Last update", data["ts"].strftime("%H:%M:%S ET"))
    if not market_is_open():
        st.info("Market is closed — numbers reflect the last session's volume and option activity.")
    if is_watch and data.get("missing"):
        st.warning("No data found for: " + ", ".join(data["missing"]) + " (check the symbols).")

    if show_active:
        act = cached_active(int(time.time() // every) if auto else 0) if is_watch else data.get("active")
        if act is not None and len(act):
            active_card(act)

    if df.empty:
        st.warning("No data returned. Check your tickers/connection or widen the filters.")
        st.session_state["top5"] = []
        return

    buys = df[df["buy"]] if is_watch else df[df["buy"]].head(5)
    cols = ["ticker", "signal", "reason", "price", "change_pct", "rel_volume",
            "call_vol", "put_vol", "cp_ratio", "uptrend", "earnings_days", "iv_hv", "score"]
    pool = buys if not buys.empty else df          # no BUY? fall back to the closest candidates
    st.session_state["top5"] = pool.head(5)[cols].round(2).to_dict("records")
    st.session_state["picks_are_buy"] = not buys.empty

    if is_watch:
        st.subheader("⭐ Your watchlist — session recommendation")
        if buys.empty:
            st.warning("None of your tickers meet all BUY rules this session. See reasons below, "
                       "or loosen the thresholds in the sidebar.")
        else:
            st.success("**Buy candidates this session:** " + ", ".join(buys["ticker"]))
        signal_table(df)
        for _, r in buys.iterrows():
            buy_card(r)
    else:
        if buys.empty:
            st.warning("No ticker meets all BUY rules right now. Closest candidates and what each is missing "
                       "are below; you can also loosen the thresholds in the sidebar.")
            signal_table(df.head(10))
            return
        st.subheader(f"🟢 Top {len(buys)} BUY signals")
        for _, r in buys.iterrows():
            buy_card(r)

    with st.expander("🧭 Suggested trade playbook (defaults, not advice)"):
        st.markdown(
            "- **Setup:** unusual volume + call-heavy flow, with the stock in an uptrend and no earnings before expiry.\n"
            "- **Contract:** 3 to 6 weeks to expiry, delta about 0.30 to 0.65, tight bid/ask spread. Buy near the mid price, "
            "never a market order on a wide spread.\n"
            "- **Size:** risk a small fixed amount per trade (many traders use 1% to 2% of the account). A long call can lose 100%.\n"
            "- **Exit plan before you enter:** for example take partial profit near +50% to +100% on the premium, "
            "cut if the premium falls about 40% to 50% or the stock closes below its 20-day average, "
            "and don't hold into the last 1 to 2 weeks when time decay speeds up.\n"
            "- **Check live:** data here can be about 15 minutes old, so confirm price and spread in your broker first."
        )

    with st.expander("How the numbers are computed"):
        st.markdown(
            "- **Rel. volume**: today's volume (projected to a full session while the market is open) ÷ 20-day average.\n"
            "- **BUY** = rel. volume, call/put ratio and total call volume above your thresholds, price not down, "
            "at least one liquid call contract, and (if enabled) an uptrend and no earnings before that contract expires. "
            "Contracts must have a delta of about 0.25 to 0.75 and a bid/ask spread under 20% while the market is open. "
            "**AVOID** = down more than 1% with put volume above call volume. "
            "Everything else is **WATCH**.\n"
            "- **Prob. profit**: Black-Scholes-style chance of finishing above breakeven using the contract's implied volatility.\n"
            "- **Target / ROI**: stock rises by ½ of its 1σ expected move to expiry.\n"
            "- Option volume can't tell buyer-initiated from seller-initiated trades, so heavy call volume is a proxy, not proof."
        )


live_panel()

st.divider()
st.subheader("🤖 crewAI review")
st.caption("Three agents (Order-Flow Analyst → Options Strategist → Risk Manager) review the current BUY picks (or the closest candidates if none qualify).")
if st.button("Run crewAI analysis"):
    picks = st.session_state.get("top5", [])
    if not picks:
        st.warning("No scan results yet. Wait for the scan above to finish, then try again.")
    else:
        if not st.session_state.get("picks_are_buy", True):
            st.info("No ticker meets all BUY rules right now, so the agents will review the 5 "
                    "highest-scoring candidates and explain what each is missing.")
        with st.spinner("Agents are working…"):
            try:
                st.markdown(run_review(picks, provider, model, api_key or None))
            except Exception as e:
                msg = str(e)
                if "429" in msg or "rate" in msg.lower():
                    st.error("Rate limit hit on the free tier. Wait a minute and retry, or switch to "
                             "openai/gpt-oss-20b, which has higher per-minute limits.")
                else:
                    st.error(f"crewAI run failed: {msg}")

st.caption("⚠️ Educational tool, not financial advice. yfinance data can be delayed ~15 min and may be incomplete. Options can expire worthless.")