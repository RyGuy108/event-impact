"""Synthetic crude-oil-like prices with a known reaction to weekly inventory surprises.

Every Wednesday at 10:30 a.m. New York time an inventory number comes out. The
price moves by -40 basis points per unit of surprise over the next five minutes,
plus noise. A study should recover a negative surprise beta of about -0.004.

    python examples/make_demo_data.py demo/   # writes demo/prices.csv and demo/events.csv
    event-impact study --prices demo/prices.csv --events demo/events.csv --horizons 5,30,120
"""
import csv
import math
import os
import random
import sys
from datetime import date, datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eventimpact.sources import weekly_release_times  # noqa: E402

BETA = -0.004


def make(days=120, step_min=5, seed=3):
    rng = random.Random(seed)
    start = datetime(2026, 6, 1, tzinfo=timezone.utc)
    events = weekly_release_times(start.date(), (start + timedelta(days=days - 2)).date())
    for e in events:
        e.surprise = round(rng.gauss(0, 1.5), 2)
        e.time = e.time.astimezone(timezone.utc)
    shocks = {}
    for e in events:
        for k in range(1, 6):  # spread over five minutes after the release
            shocks[e.time + timedelta(minutes=k)] = BETA * e.surprise / 5
    rows, logp, t = [], math.log(75.0), start
    end = start + timedelta(days=days)
    minute = timedelta(minutes=1)
    while t < end:
        logp += rng.gauss(0, 0.0004) + shocks.get(t, 0.0)
        if (t.minute % step_min) == 0 or t in shocks:
            p = math.exp(logp)
            rows.append((t.isoformat(), "CL", f"{p:.4f}", f"{p - 0.01:.4f}", f"{p + 0.01:.4f}"))
        t += minute
    return rows, events


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows, events = make()
    with open(os.path.join(out_dir, "prices.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "instrument", "price", "bid", "ask"])
        w.writerows(rows)
    with open(os.path.join(out_dir, "events.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "kind", "surprise", "label"])
        for e in events:
            w.writerow([e.time.isoformat(), e.kind, e.surprise, e.label])
    print(f"wrote {len(rows)} prices and {len(events)} events to {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "demo")
