"""event-impact study | jumps | calendar | serve | tool"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date, timezone
from typing import List, Optional
from zoneinfo import ZoneInfo

from . import __version__, api, sources
from .data import load_events, load_prices
from .overfit import TrialLog, deflated_sharpe
from .report import markdown
from .study import Config, run


def _tz(name: Optional[str]):
    return None if not name else (timezone.utc if name.upper() == "UTC" else ZoneInfo(name))


def cmd_study(a) -> int:
    tz = _tz(a.tz)
    prices = load_prices(a.prices, tz)
    events = load_events(a.events, tz)
    if a.kind:
        events = [e for e in events if e.kind in a.kind]
    cfg = Config(horizons=[float(x) for x in a.horizons.split(",")], returns=a.returns, mode=a.mode, side=a.side,
                 latency_s=a.latency, max_stale_min=a.max_stale, max_spread=a.max_spread, bootstrap=a.bootstrap,
                 seed=a.seed)
    log = TrialLog(a.trial_log)
    out = []
    for name, series in sorted(prices.items()):
        if a.instrument and name != a.instrument:
            continue
        res = run(series, events, cfg)
        best, dsr = None, None
        for h in res.horizons:
            log.add({**cfg.key(), "instrument": name, "horizon": h.horizon_min, "kinds": a.kind or []},
                    h.strategy_sharpe, h.n)
            if h.n and (best is None or h.strategy_sharpe > best.strategy_sharpe):
                best = h
        if best is not None:
            pnl = [row[f"pnl_{best.horizon_min:g}m"] for row in res.per_event]
            dsr = deflated_sharpe(pnl, log.sharpes())
        print(markdown(res, cfg, dsr))
        out.append({**res.to_dict(), "deflated": dsr})
    if not out:
        print("event-impact: no instrument matched", file=sys.stderr)
        return 2
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=str)
    return 0


def _write_events(events, path: Optional[str]) -> None:
    rows = sources.to_csv_rows(events)
    f = open(path, "w", newline="", encoding="utf-8") if path else sys.stdout
    try:
        csv.writer(f).writerows(rows)
    finally:
        if path:
            f.close()


def cmd_jumps(a) -> int:
    prices = load_prices(a.prices, _tz(a.tz))
    evs = []
    for name, s in sorted(prices.items()):
        if a.instrument and name != a.instrument:
            continue
        evs += sources.jumps(s, a.threshold, a.within, a.cooldown, relative=a.relative)
    evs.sort(key=lambda e: e.time)
    _write_events(evs, a.out)
    print(f"{len(evs)} jumps", file=sys.stderr)
    return 0


def cmd_calendar(a) -> int:
    evs = sources.weekly_release_times(date.fromisoformat(a.start), date.fromisoformat(a.end), kind=a.kind)
    _write_events(evs, a.out)
    return 0


def cmd_serve(a) -> int:
    srv = api.serve(a.host, a.port, a.trial_log)
    print(f"Listening on http://{a.host}:{a.port} (POST /study, GET /tool)", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def cmd_tool(a) -> int:
    print(json.dumps(api.TOOL_SCHEMA, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="event-impact", description="Honest event studies for prices and prediction markets.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("study", help="measure moves after events against normal times")
    s.add_argument("--prices", required=True, help="CSV: time, price[, instrument, bid, ask]")
    s.add_argument("--events", required=True, help="CSV: time[, kind, instrument, surprise, label]")
    s.add_argument("--instrument")
    s.add_argument("--kind", action="append", help="only events of this kind (repeatable)")
    s.add_argument("--horizons", default="5,30,120", help="minutes, comma separated")
    s.add_argument("--returns", choices=["log", "diff"], default="log", help="use diff for probabilities")
    s.add_argument("--mode", choices=["mid", "tradeable"], default="mid")
    s.add_argument("--side", choices=["surprise", "fade", "long", "short"], default="surprise")
    s.add_argument("--latency", type=float, default=1.0, help="seconds before a tradeable entry")
    s.add_argument("--max-stale", type=float, default=60.0, help="minutes a reference price may be old")
    s.add_argument("--max-spread", type=float)
    s.add_argument("--bootstrap", type=int, default=2000)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--tz", help="zone for times without one, e.g. America/New_York")
    s.add_argument("--trial-log", default="trials.jsonl", help="every configuration tried, for the deflated Sharpe")
    s.add_argument("--json")
    s.set_defaults(func=cmd_study)

    j = sub.add_parser("jumps", help="turn sudden price moves into events")
    j.add_argument("--prices", required=True)
    j.add_argument("--instrument")
    j.add_argument("--threshold", type=float, required=True, help="e.g. 0.10 for ten probability points")
    j.add_argument("--within", type=float, default=15.0, help="minutes")
    j.add_argument("--cooldown", type=float)
    j.add_argument("--relative", action="store_true", help="threshold is a fraction of price")
    j.add_argument("--tz")
    j.add_argument("--out")
    j.set_defaults(func=cmd_jumps)

    c = sub.add_parser("calendar", help="weekly release times, e.g. EIA petroleum report (Wed 10:30 ET)")
    c.add_argument("--start", required=True)
    c.add_argument("--end", required=True)
    c.add_argument("--kind", default="eia_wpsr")
    c.add_argument("--out")
    c.set_defaults(func=cmd_calendar)

    v = sub.add_parser("serve", help="JSON API for agents")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=8787)
    v.add_argument("--trial-log", default="trials.jsonl")
    v.set_defaults(func=cmd_serve)

    t = sub.add_parser("tool", help="print the tool definition for an agent")
    t.set_defaults(func=cmd_tool)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except (ValueError, FileNotFoundError) as e:
        print(f"event-impact: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
