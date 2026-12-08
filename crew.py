"""Review team for the top picks: Order-Flow Analyst -> Options Strategist -> Risk Manager.
Uses crewAI when it is installed. If crewAI can't be installed (e.g. a failed build), the same three
roles run on the plain `openai` SDK, so the app still works. Provider presets (Groq is free) live here too."""
import json
import os
from functools import lru_cache

from scanner import live_snapshot

PROVIDERS = {
    "Groq (free)": {
        "env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b",
        "base_url": "https://api.groq.com/openai/v1", "strip": "groq/",
        "url": "https://console.groq.com/keys",
        "hint": "Free tier, no credit card. Lighter/faster alternative: openai/gpt-oss-20b",
    },
    "Google Gemini": {
        "env": "GEMINI_API_KEY", "model": "gemini/gemini-2.0-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "strip": "gemini/",
        "url": "https://aistudio.google.com/apikey",
        "hint": "Has a free tier. Check the model name in Google AI Studio.",
    },
    "OpenAI (paid)": {
        "env": "OPENAI_API_KEY", "model": "gpt-4o-mini",
        "base_url": None, "strip": "",
        "url": "https://platform.openai.com/api-keys", "hint": "Paid.",
    },
    "Custom (LiteLLM model string)": {
        "env": "LLM_API_KEY", "model": "provider/model-name",
        "base_url": None, "strip": "",
        "url": "https://docs.litellm.ai/docs/providers",
        "hint": "Any LiteLLM-style model id. Needs crewAI installed.",
    },
}


@lru_cache(maxsize=1)
def _load_crewai():
    """Return crewAI classes if it imports cleanly, else None."""
    try:
        from crewai import Agent, Crew, LLM, Process, Task
        from crewai.tools import tool
        return dict(Agent=Agent, Crew=Crew, LLM=LLM, Process=Process, Task=Task, tool=tool)
    except Exception:
        return None


def _key(cfg, api_key):
    key = api_key or os.environ.get(cfg["env"])
    if not key:
        raise ValueError(f"No API key. Paste one in the sidebar or set {cfg['env']}.")
    os.environ[cfg["env"]] = key
    return key


# ---------------- engine 1: crewAI ----------------
def _crewai_llm(c, provider, model, api_key):
    cfg = PROVIDERS[provider]
    key = _key(cfg, api_key)
    model = model or cfg["model"]
    kw = dict(api_key=key, temperature=0.2, max_tokens=2500)
    if "gpt-oss" in model:
        kw["reasoning_effort"] = "low"
    if provider == "Groq (free)":                  # Groq speaks the OpenAI protocol
        return c["LLM"](model="openai/" + model.removeprefix("groq/"), base_url=cfg["base_url"], **kw)
    return c["LLM"](model=model, **kw)


def _run_crewai(c, picks, provider, model, api_key):
    Agent, Crew, Process, Task = c["Agent"], c["Crew"], c["Process"], c["Task"]
    llm = _crewai_llm(c, provider, model, api_key)

    @c["tool"]("Live ticker snapshot")
    def live_snapshot_tool(ticker: str) -> str:
        """Fetch live price, volume vs average, call/put flow and best call contracts for a ticker."""
        return json.dumps(live_snapshot(ticker), default=str)

    flow = Agent(role="Order-Flow Analyst",
                 goal="Confirm whether unusual volume and call buying are real, bullish signals.",
                 backstory="You read tape and options flow for a living and distrust hype.",
                 tools=[live_snapshot_tool], llm=llm, verbose=False)
    strat = Agent(role="Options Strategist",
                  goal="Choose the call contract (strike + expiry date) with the best risk/reward for each pick.",
                  backstory="You size trades by breakeven, probability and liquidity.",
                  llm=llm, verbose=False)
    risk = Agent(role="Risk Manager",
                 goal="Flag traps (earnings, illiquidity, hedged flow) and give a final ranked list.",
                 backstory="You protect capital first and always state the downside.",
                 llm=llm, verbose=False)

    t1 = Task(description=("Here are the scanner's top picks as JSON: {data}\n"
                           "For each ticker, call the live snapshot tool to refresh the numbers, then judge "
                           "whether the volume/call-flow signal is credible. Each pick has a 'signal' "
                           "(BUY/WATCH/AVOID) and a 'reason'. One short paragraph per ticker, including its "
                           "best call contract from the tool output."),
              expected_output="Per-ticker verdict: credible / doubtful, with the key numbers.", agent=flow)
    t2 = Task(description=("Using the picks {data} and the flow review, pick ONE call contract per ticker "
                           "(strike, expiry date, premium, breakeven, target). Explain why in one line."),
              expected_output="A table: ticker | expiry | strike | premium | breakeven | target | rationale.",
              agent=strat, context=[t1])
    t3 = Task(description=("Review everything. Flag risks per ticker and output a final ranked list with a "
                           "one-line risk note each. Only call a ticker a BUY if its signal is BUY; for "
                           "WATCH/AVOID tickers say what is missing. End with: 'Not financial advice.'"),
              expected_output="Markdown ranked list with risks.", agent=risk, context=[t1, t2])
    crew = Crew(agents=[flow, strat, risk], tasks=[t1, t2, t3],
                process=Process.sequential, verbose=False, max_rpm=20)
    data = json.dumps(picks[:5], default=str, separators=(",", ":"))
    return str(crew.kickoff(inputs={"data": data}))


# ---------------- engine 2: plain openai SDK (no crewAI) ----------------
def _openai_client(provider, model, api_key):
    if provider.startswith("Custom"):
        raise ValueError("Custom models need crewAI installed. Pick Groq, Gemini or OpenAI.")
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    key = _key(cfg, api_key)
    return OpenAI(api_key=key, base_url=cfg["base_url"]), (model or cfg["model"]).removeprefix(cfg["strip"])


def _extra(model):
    return {"extra_body": {"reasoning_effort": "low"}} if "gpt-oss" in model else {}


def _ask(client, model, system, user):
    r = client.chat.completions.create(
        model=model, temperature=0.2, max_tokens=2500, **_extra(model),
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return (r.choices[0].message.content or "").strip()


def _run_plain(picks, provider, model, api_key):
    client, m = _openai_client(provider, model, api_key)
    picks = picks[:5]
    pj = json.dumps(picks, default=str, separators=(",", ":"))
    snaps = {}
    for p in picks:                                   # fresh live data for every pick
        try:
            snaps[p["ticker"]] = live_snapshot(p["ticker"])
        except Exception as e:
            snaps[p["ticker"]] = {"error": str(e)[:100]}
    sj = json.dumps(snaps, default=str, separators=(",", ":"))

    flow = _ask(client, m,
                "You are an Order-Flow Analyst who reads tape and options flow and distrusts hype.",
                f"Scanner picks (each has signal BUY/WATCH/AVOID and a reason): {pj}\n"
                f"Fresh live snapshots incl. best call contracts: {sj}\n"
                "For each ticker write one short paragraph: is the volume/call-flow signal credible? "
                "Mention its best call contract from the snapshot.")
    strat = _ask(client, m,
                 "You are an Options Strategist who sizes trades by breakeven, probability and liquidity.",
                 f"Picks: {pj}\nLive snapshots: {sj}\nFlow review:\n{flow}\n\n"
                 "Choose ONE call contract per ticker (strike, expiry date, premium, breakeven, target) as a "
                 "markdown table with a one-line rationale. Only use contracts present in the snapshots.")
    risk = _ask(client, m,
                "You are a Risk Manager. You protect capital first and always state the downside.",
                f"Flow review:\n{flow}\n\nContract choices:\n{strat}\n\n"
                "Flag risks per ticker (earnings, illiquidity, hedged flow) and give a final ranked list with a "
                "one-line risk note each. Only call a ticker a BUY if its signal is BUY; for WATCH/AVOID say "
                "what is missing. End with: 'Not financial advice.'")
    return (f"### 🔎 Order-Flow Analyst\n{flow}\n\n### 🎯 Options Strategist\n{strat}\n\n"
            f"### 🛡️ Risk Manager\n{risk}")


# ---------------- public API used by app.py ----------------
def engine():
    """Which engine will run the review."""
    return "crewAI" if _load_crewai() else "lightweight 3-agent mode (crewAI not installed)"


def ping_llm(provider="Groq (free)", model=None, api_key=None):
    """One tiny call to prove the key, model name and network work."""
    c = _load_crewai()
    if c:
        reply = str(_crewai_llm(c, provider, model, api_key).call("Reply with exactly: OK")).strip()
        return f"{reply} (crewAI)"
    client, m = _openai_client(provider, model, api_key)
    r = client.chat.completions.create(model=m, max_tokens=300, **_extra(m),
                                       messages=[{"role": "user", "content": "Reply with exactly: OK"}])
    return f"{(r.choices[0].message.content or 'OK').strip()} (crewAI not installed: lightweight mode)"


def run_review(picks, provider="Groq (free)", model=None, api_key=None):
    c = _load_crewai()
    if c:
        return _run_crewai(c, picks, provider, model, api_key)
    return _run_plain(picks, provider, model, api_key)