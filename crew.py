"""crewAI review team for the top picks: Order-Flow Analyst -> Options Strategist -> Risk Manager.
crewAI is required. Provider presets (Groq is free) live here too."""
import json
import os
from functools import lru_cache

from scanner import live_snapshot

PROVIDERS = {
    "Groq (free)": {
        "env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b",
        "base_url": "https://api.groq.com/openai/v1",
        "url": "https://console.groq.com/keys",
        "hint": "Free tier, no credit card. Lighter/faster alternative: openai/gpt-oss-20b",
    },
    "Google Gemini": {
        "env": "GEMINI_API_KEY", "model": "gemini/gemini-2.0-flash", "base_url": None,
        "url": "https://aistudio.google.com/apikey",
        "hint": "Has a free tier. Check the model name in Google AI Studio.",
    },
    "OpenAI (paid)": {
        "env": "OPENAI_API_KEY", "model": "gpt-4o-mini", "base_url": None,
        "url": "https://platform.openai.com/api-keys", "hint": "Paid.",
    },
    "Custom (LiteLLM model string)": {
        "env": "LLM_API_KEY", "model": "provider/model-name", "base_url": None,
        "url": "https://docs.litellm.ai/docs/providers",
        "hint": "Any LiteLLM-style model id.",
    },
}


@lru_cache(maxsize=1)
def _load_crewai():
    """Import crewAI once. Raises a clear error if it is not usable."""
    try:
        from crewai import Agent, Crew, LLM, Process, Task
        from crewai.tools import tool
    except Exception as e:
        raise RuntimeError(
            f"crewAI could not be imported ({type(e).__name__}: {e}). "
            "Install it in the same environment that runs the app: python -m pip install crewai "
            "(Python 3.10+ required)."
        ) from e
    return dict(Agent=Agent, Crew=Crew, LLM=LLM, Process=Process, Task=Task, tool=tool)


def engine():
    _load_crewai()
    return "crewAI"


def _llm(c, provider, model, api_key):
    cfg = PROVIDERS[provider]
    key = api_key or os.environ.get(cfg["env"])
    if not key:
        raise ValueError(f"No API key. Paste one in the sidebar or set {cfg['env']}.")
    os.environ[cfg["env"]] = key
    model = model or cfg["model"]
    kw = dict(api_key=key, temperature=0.2, max_tokens=2500)
    if "gpt-oss" in model:                       # reasoning models: keep thinking short
        kw["reasoning_effort"] = "low"
    if cfg["base_url"]:                          # Groq speaks the OpenAI protocol
        return c["LLM"](model="openai/" + model.removeprefix("groq/"), base_url=cfg["base_url"], **kw)
    return c["LLM"](model=model, **kw)


def ping_llm(provider="Groq (free)", model=None, api_key=None):
    """One tiny call to prove crewAI, the key, the model name and the network all work."""
    c = _load_crewai()
    reply = str(_llm(c, provider, model, api_key).call("Reply with exactly: OK")).strip()
    return f"{reply} (crewAI)"


def run_review(picks, provider="Groq (free)", model=None, api_key=None):
    c = _load_crewai()
    Agent, Crew, Process, Task = c["Agent"], c["Crew"], c["Process"], c["Task"]
    llm = _llm(c, provider, model, api_key)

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