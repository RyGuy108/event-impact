"""Plain-language and markdown summaries of a study."""
from __future__ import annotations

from typing import Optional

from .study import Config, StudyResult


def _fmt(x: float, kind: str) -> str:
    return f"{x * 1e4:+.1f} bp" if kind == "log" else f"{x:+.4f}"


def markdown(res: StudyResult, cfg: Config, dsr: Optional[dict] = None) -> str:
    unit = "basis points of log return" if cfg.returns == "log" else "price points"
    L = [f"## Event study: {res.instrument}", ""]
    L.append(f"{res.events_used} of {res.events_in} events used, compared with {res.control_n} random normal times "
             f"({unit}, {cfg.mode} prices).")
    if res.dropped:
        L.append("Dropped: " + ", ".join(f"{v} {k}" for k, v in sorted(res.dropped.items())) + ".")
    L += ["", "| Horizon | Events | Mean abnormal | 95% CI | t | Placebo p | Hit rate | Sharpe/event | Surprise beta (t, R²) |",
          "|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for h in res.horizons:
        beta = "n/a"
        if h.surprise_beta is not None:
            beta = f"{h.surprise_beta:.3g} ({h.surprise_t:.1f}, {h.surprise_r2:.2f})"
        L.append(f"| {h.horizon_min:g} min | {h.n} | {_fmt(h.mean_abnormal, cfg.returns)} | "
                 f"{_fmt(h.ci_low, cfg.returns)} to {_fmt(h.ci_high, cfg.returns)} | {h.t_stat:.1f} | "
                 f"{h.placebo_p:.3f} | {h.hit_rate:.0%} | {h.strategy_sharpe:.2f} | {beta} |")
    if dsr:
        n = dsr["trials"]
        tried = "1 configuration" if n == 1 else f"{n} configurations"
        L += ["", f"Best strategy Sharpe {dsr['sharpe']:.2f} per event. You have tried {tried}; "
                  f"the best of that many pure-luck tries would score about {dsr['luck_benchmark']:.2f}. "
                  f"Chance the true Sharpe is above that: {dsr['dsr']:.0%} "
                  f"({dsr['psr']:.0%} if this had been the only try)."]
    L.append("")
    return "\n".join(L)
