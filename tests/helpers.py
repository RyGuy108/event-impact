import math
import random
from datetime import datetime, timedelta, timezone

from eventimpact.data import Event, Series

T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)


def walk(days=60, beta=0.0, n_events=40, seed=1, spread=0.0, vol=0.0005):
    """A one-minute random walk with events every ~1.4 days. Each event moves the
    log price by beta * surprise one minute later."""
    rng = random.Random(seed)
    minutes = days * 24 * 60
    gap = minutes // (n_events + 1)
    events = []
    for k in range(1, n_events + 1):
        t = T0 + timedelta(minutes=k * gap, seconds=30)
        events.append(Event(t, "release", surprise=round(rng.gauss(0, 1), 3), label=f"e{k}"))
    jump = {}
    for e in events:
        jump[int((e.time - T0).total_seconds() // 60) + 1] = beta * e.surprise
    s = Series("X")
    logp = math.log(100.0)
    for m in range(minutes):
        logp += rng.gauss(0, vol) + jump.get(m, 0.0)
        p = math.exp(logp)
        s.times.append(T0 + timedelta(minutes=m))
        s.price.append(p)
        s.bid.append(p - spread / 2)
        s.ask.append(p + spread / 2)
    return s, events
