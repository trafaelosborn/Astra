"""Replay the same verified historical candle sample; no live execution."""

import json
from pathlib import Path

import pandas as pd

from astra.paper import run_paper_replay

base = Path("data/transition")
out = base / "market-replay"
out.mkdir(exist_ok=True)
quotes = pd.read_csv("data/user-archive/verified-market-quotes.csv")
summary = json.loads((base / "music-upload/summary.json").read_text())
selected = summary["selected_probability"]
pred = pd.read_csv(base / "music-upload" / f"test-{selected}-probabilities.csv.gz")
f = (
    pred[pred.origin.isin(quotes.origin)]
    .rename(columns={"track_id": "candidate_id", "y": "observed_yes", "target": "target_end"})
    .copy()
)
f["target_start"] = f.target_end
f["scope"] = "track_next_day"
f["chart_market"] = "spotify-us-daily"
f["data_kind"] = "observed"
f["model"] = "transition:" + selected
keys = [
    "scope",
    "chart_market",
    "data_kind",
    "origin",
    "target_start",
    "target_end",
    "candidate_id",
]
joined = quotes.merge(f, on=keys, validate="many_to_one")
assert len(joined) == len(quotes)
assert joined.observed_yes.eq(joined.settlement_yes).all()
joined["market_mid"] = (joined.yes_bid + joined.yes_ask) / 2
joined["model_brier"] = (joined.probability - joined.settlement_yes) ** 2
joined["mid_brier"] = (joined.market_mid - joined.settlement_yes) ** 2
ledger, replay = run_paper_replay(f, quotes, allow_indicative=True)
ledger.to_csv(out / "ledger.csv", index=False)
joined.to_csv(out / "matched.csv", index=False)
report = {
    "scope": "Repeated exploratory historical sample; same original quotes, no independent market data.",
    "quotes": len(joined),
    "dates": int(joined.origin.nunique()),
    "positive_contracts": int(joined.settlement_yes.sum()),
    "model": selected,
    "model_brier": float(joined.model_brier.mean()),
    "market_mid_brier": float(joined.mid_brier.mean()),
    "equal_date_model_brier": float(joined.groupby("origin").model_brier.mean().mean()),
    "equal_date_mid_brier": float(joined.groupby("origin").mid_brier.mean().mean()),
    "paper_replay": replay,
}
(out / "summary.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
