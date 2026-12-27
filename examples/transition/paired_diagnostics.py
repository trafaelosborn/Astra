"""Paired day-block bootstrap and same-alert, rank-only challenger diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

base = Path("data/transition")
out = {}
for cohort in ["music-upload", "music-2017-21"]:
    d = pd.read_csv(base / cohort / "test-daily.csv")
    s = json.loads((base / cohort / "summary.json").read_text())
    b = d[d.model.eq(s["selected_probability"])].reset_index(drop=True)
    rng = np.random.default_rng(42)
    n = len(b)
    k = 14
    starts = rng.integers(0, n - k + 1, size=(2000, int(np.ceil(n / k))))
    ix = (starts[:, :, None] + np.arange(k)[None, None, :]).reshape(2000, -1)[:, :n]
    out[cohort] = {}
    for name in ["persistence_prior", "previous_evolution"]:
        a = d[d.model.eq(name)].reset_index(drop=True)
        assert b.origin.equals(a.origin)
        z = a.log_loss.to_numpy() - b.log_loss.to_numpy()
        changed = b.changed.to_numpy(dtype=bool)
        mask = changed[ix]
        valid = mask.sum(axis=1) > 0
        diffs = (z[ix] * mask).sum(axis=1)[valid] / mask.sum(axis=1)[valid]
        all_diffs = z[ix].mean(axis=1)
        out[cohort][name] = {
            "all_improvement": float(z.mean()),
            "all_ci_low": float(np.quantile(all_diffs, 0.025)),
            "all_ci_high": float(np.quantile(all_diffs, 0.975)),
            "changed_improvement": float(z[changed].mean()),
            "change_ci_low": float(np.quantile(diffs, 0.025)),
            "change_ci_high": float(np.quantile(diffs, 0.975)),
        }
    alert = d[d.model.eq(s["selected_alert"])]
    dates = set(alert.origin[alert.h.ge(s["selected_alert_validation"]["threshold"])])
    prior = d[d.model.eq("persistence_prior")]
    old = d[d.model.eq("previous_evolution")]
    out[cohort]["same_alert_diagnostic"] = {
        "dates": len(dates),
        "rank2_named_hits": int(prior[prior.origin.isin(dates)].named_hit.sum()),
        "previous_evolution_named_hits": int(old[old.origin.isin(dates)].named_hit.sum()),
        "transition_actual_named_hits": s["selected_alert_test"]["named_changed_hits"],
    }
(base / "paired-diagnostics.json").write_text(json.dumps(out, indent=2))
