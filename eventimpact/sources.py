"""Ways to get events: a release calendar, or jumps in a market itself."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Iterable, List, Optional
from zoneinfo import ZoneInfo

from .data import Event, Series

NEW_YORK = ZoneInfo("America/New_York")


def weekly_release_times(start: date, end: date, weekday: int = 2, at: time = time(10, 30),
                         tz: ZoneInfo = NEW_YORK, moved: Optional[dict] = None,
                         kind: str = "eia_wpsr") -> List[Event]:
    """A weekly release calendar, e.g. EIA's Weekly Petroleum Status Report
    (normally Wednesday 10:30 a.m. Eastern; weekday 2).

    Holiday weeks move the release, so pass `moved` as {usual_date: actual_datetime}
    from the agency's own schedule. Times are built in the local zone, so daylight
    saving time is handled.
    """
    moved = moved or {}
    out, d = [], start + timedelta(days=(weekday - start.weekday()) % 7)
    while d <= end:
        when = moved.get(d) or datetime.combine(d, at, tzinfo=tz)
        out.append(Event(when, kind, label=d.isoformat()))
        d += timedelta(days=7)
    return out


def jumps(s: Series, threshold: float, within_min: float, cooldown_min: Optional[float] = None,
          relative: bool = False) -> List[Event]:
    """Times where the price moved by at least `threshold` within `within_min` minutes.

    Each event is stamped at the trade that completed the jump, and its surprise
    is the signed size of the jump, so a study of what follows measures
    continuation (positive) or reversal (negative). For prediction markets use
    absolute moves in probability (e.g. 0.10); for prices, relative=True.
    """
    cooldown = timedelta(minutes=cooldown_min if cooldown_min is not None else within_min)
    win = timedelta(minutes=within_min)
    out: List[Event] = []
    last: Optional[datetime] = None
    lo = 0
    for i, t in enumerate(s.times):
        while s.times[lo] < t - win:
            lo += 1
        if last is not None and t - last < cooldown:
            continue
        window = s.price[lo : i + 1]
        p = s.price[i]
        # Compare with both extremes in the window, so a move made of several trades counts.
        lo_p, hi_p = min(window), max(window)
        ref = lo_p if p - lo_p >= hi_p - p else hi_p
        move = (p - ref) / ref if relative and ref else p - ref
        if abs(move) >= threshold:
            out.append(Event(t, "jump", s.instrument, move, f"{ref:g} to {p:g}"))
            last = t
    return out


def to_csv_rows(events: Iterable[Event]) -> List[List[str]]:
    rows = [["time", "kind", "instrument", "surprise", "label"]]
    for e in events:
        rows.append([e.time.isoformat(), e.kind, e.instrument, "" if e.surprise is None else f"{e.surprise:g}", e.label])
    return rows
