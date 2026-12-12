"""The event study: how did prices move after each event, compared with normal?

No-lookahead rules, enforced here and tested:
* the reference price is the last price strictly before the event time, since a
  trade stamped at the release second may already reflect the news;
* a tradeable entry is the first quote at or after event time + latency;
* a price at horizon h is the last one at or before that moment.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Dict, List, Optional, Sequence

from .data import Event, Series
from .overfit import moments, sharpe


@dataclass
class Config:
    horizons: List[float] = field(default_factory=lambda: [5.0, 30.0, 120.0])  # minutes
    returns: str = "log"  # "log", or "diff" for prices that are probabilities
    mode: str = "mid"  # "mid", or "tradeable": cross the spread on entry and exit
    side: str = "surprise"  # tradeable/strategy direction: "long", "short", "surprise" (with its sign) or "fade" (against it)
    latency_s: float = 1.0  # tradeable: seconds between seeing the event and trading
    max_stale_min: float = 60.0  # drop events whose reference price is older than this
    max_spread: Optional[float] = None  # tradeable: skip entries with a wider spread
    control_samples: int = 1000  # random non-event times that define "normal"
    bootstrap: int = 2000
    seed: int = 7

    def key(self) -> dict:
        d = asdict(self)
        for k in ("control_samples", "bootstrap", "seed"):
            d.pop(k)
        return d


@dataclass
class HorizonResult:
    horizon_min: float
    n: int
    mean_abnormal: float
    median_abnormal: float
    t_stat: float
    ci_low: float
    ci_high: float
    placebo_p: float  # share of random same-size samples of normal times with a mean at least this large
    hit_rate: float  # share moving the expected way (sign of surprise, or up)
    strategy_sharpe: float  # per event, trading `side`
    surprise_beta: Optional[float] = None
    surprise_t: Optional[float] = None
    surprise_r2: Optional[float] = None


@dataclass
class StudyResult:
    instrument: str
    events_in: int
    events_used: int
    dropped: Dict[str, int]
    control_n: int
    horizons: List[HorizonResult]
    per_event: List[dict]

    def to_dict(self) -> dict:
        return asdict(self)


def _ret(p0: float, p1: float, kind: str) -> Optional[float]:
    if kind == "diff":
        return p1 - p0
    if p0 <= 0 or p1 <= 0:
        return None
    return math.log(p1 / p0)


def _direction(cfg: Config, ev: Optional[Event]) -> int:
    if cfg.side == "long":
        return 1
    if cfg.side == "short":
        return -1
    if ev is not None and ev.surprise:
        sign = 1 if ev.surprise > 0 else -1
        return -sign if cfg.side == "fade" else sign
    return 1


def _move(s: Series, t0, h: float, cfg: Config):
    """(price move, trading cost) at horizon h after t0, or a string naming why it can't be measured.

    The move is always in the price's own direction, so events and normal times
    are measured the same way. In tradeable mode it runs mid to mid from the
    first quote we could act on, and the cost is crossing half the spread on the
    way in and on the way out; the strategy's side is applied later, once.
    """
    i0 = s.before(t0)
    if i0 < 0:
        return "no price before event"
    if (t0 - s.times[i0]).total_seconds() > cfg.max_stale_min * 60:
        return "stale price before event"
    end = t0 + timedelta(minutes=h)
    if end > s.times[-1]:
        return "horizon past end of data"
    if cfg.mode == "mid":
        r = _ret(s.price[i0], s.price[s.at_or_before(end)], cfg.returns)
        return None if r is None else (r, 0.0)
    ie = s.at_or_after(t0 + timedelta(seconds=cfg.latency_s))
    if ie >= len(s) or s.times[ie] > end:
        return "no quote to trade on"
    bid, ask = s.bid[ie], s.ask[ie]
    if bid is None or ask is None:
        return "no bid/ask"
    if cfg.max_spread is not None and ask - bid > cfg.max_spread:
        return "spread too wide"
    ix = s.at_or_before(s.times[ie] + timedelta(minutes=h))
    xb, xa = s.bid[ix], s.ask[ix]
    if xb is None or xa is None:
        return "no bid/ask"
    r = _ret((bid + ask) / 2, (xb + xa) / 2, cfg.returns)
    if r is None or bid <= 0 or xb <= 0:
        return None
    if cfg.returns == "log":
        cost = math.log(ask / bid) / 2 + math.log(xa / xb) / 2
    else:
        cost = (ask - bid) / 2 + (xa - xb) / 2
    return (r, cost)


def _control_times(s: Series, events: Sequence[Event], cfg: Config, rng: random.Random):
    pad = timedelta(minutes=max(cfg.horizons) + cfg.max_stale_min)
    start, stop = s.times[0] + pad, s.times[-1] - timedelta(minutes=max(cfg.horizons))
    if stop <= start:
        return []
    span = (stop - start).total_seconds()
    ev_times = sorted(e.time for e in events)
    out, tries = [], 0
    while len(out) < cfg.control_samples and tries < cfg.control_samples * 20:
        tries += 1
        t = start + timedelta(seconds=rng.random() * span)
        # Keep normal times away from real events, so "normal" is not contaminated.
        k = bisect.bisect_left(ev_times, t - pad)
        if k < len(ev_times) and ev_times[k] <= t + pad:
            continue
        out.append(t)
    return out


def _ols(x: Sequence[float], y: Sequence[float]):
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0:
        return None
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    a0 = my - b * mx
    resid = [c - (a0 + b * a) for a, c in zip(x, y)]
    sse = sum(r * r for r in resid)
    sst = sum((c - my) ** 2 for c in y)
    se = math.sqrt(sse / (n - 2) / sxx) if n > 2 else float("inf")
    return b, (b / se if se else float("inf")), (1 - sse / sst if sst else 0.0)


def run(series: Series, events: Sequence[Event], cfg: Optional[Config] = None) -> StudyResult:
    cfg = cfg or Config()
    rng = random.Random(cfg.seed)
    evs = [e for e in events if not e.instrument or e.instrument == series.instrument]
    dropped: Dict[str, int] = {}
    used: List[Event] = []
    moves: Dict[float, List[float]] = {h: [] for h in cfg.horizons}
    costs: Dict[float, List[float]] = {h: [] for h in cfg.horizons}
    for e in evs:
        got = [_move(series, e.time, h, cfg) for h in cfg.horizons]
        reason = next((g for g in got if isinstance(g, str)), None)
        if reason is None and any(g is None for g in got):
            reason = "non-positive price"
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
            continue
        used.append(e)
        for h, g in zip(cfg.horizons, got):
            moves[h].append(g[0])
            costs[h].append(g[1])

    ctrl_times = _control_times(series, evs, cfg, rng)
    ctrl: Dict[float, List[float]] = {h: [] for h in cfg.horizons}
    for t in ctrl_times:
        got = [_move(series, t, h, cfg) for h in cfg.horizons]
        if all(isinstance(g, tuple) for g in got):
            for h, g in zip(cfg.horizons, got):
                ctrl[h].append(g[0])

    per_event = [{"time": e.time.isoformat(), "kind": e.kind, "label": e.label, "surprise": e.surprise} for e in used]
    results: List[HorizonResult] = []
    for h in cfg.horizons:
        normal = sum(ctrl[h]) / len(ctrl[h]) if ctrl[h] else 0.0
        ab = [m - normal for m in moves[h]]
        ctrl_ab = [c - normal for c in ctrl[h]]
        for row, a in zip(per_event, ab):
            row[f"abnormal_{h:g}m"] = a
        n = len(ab)
        if n == 0:
            results.append(HorizonResult(h, 0, 0, 0, 0, 0, 0, 1.0, 0, 0))
            continue
        mean, sd, _, _ = moments(ab)
        t = mean / (sd / math.sqrt(n)) if sd and n > 1 else 0.0
        boots = sorted(sum(rng.choice(ab) for _ in range(n)) / n for _ in range(cfg.bootstrap))
        lo, hi = boots[int(0.025 * (len(boots) - 1))], boots[int(0.975 * (len(boots) - 1))]
        if ctrl_ab:
            k = 500
            hits = sum(1 for _ in range(k) if abs(sum(rng.choice(ctrl_ab) for _ in range(n)) / n) >= abs(mean))
            placebo_p = (hits + 1) / (k + 1)
        else:
            placebo_p = 1.0
        dirs = [_direction(cfg, e) for e in used]
        pnl = [d * a - c for d, a, c in zip(dirs, ab, costs[h])]
        for row, p in zip(per_event, pnl):
            row[f"pnl_{h:g}m"] = p
        hit = sum(1 for p in pnl if p > 0) / n
        res = HorizonResult(h, n, mean, sorted(ab)[n // 2], t, lo, hi, placebo_p, hit, sharpe(pnl))
        sur = [(e.surprise, a) for e, a in zip(used, ab) if e.surprise is not None]
        fit = _ols([s for s, _ in sur], [a for _, a in sur]) if sur else None
        if fit:
            res.surprise_beta, res.surprise_t, res.surprise_r2 = fit
        results.append(res)
    return StudyResult(series.instrument, len(evs), len(used), dropped, len(ctrl_times), results, per_event)
