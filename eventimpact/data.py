"""Price and event tables, with time zones checked up front."""
from __future__ import annotations

import bisect
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


def parse_time(text: str, default_tz: Optional[timezone] = None) -> datetime:
    """ISO 8601 or Unix seconds. A time without a zone is an error unless a default is
    given, because a silent zone mix-up shifts every event by hours."""
    t = text.strip()
    if t.replace(".", "", 1).isdigit():
        return datetime.fromtimestamp(float(t), tz=timezone.utc)
    d = datetime.fromisoformat(t.replace("Z", "+00:00"))
    if d.tzinfo is None:
        if default_tz is None:
            raise ValueError(f"time {text!r} has no time zone; add one or pass --tz")
        d = d.replace(tzinfo=default_tz)
    return d.astimezone(timezone.utc)


@dataclass
class Series:
    """One instrument's prices, sorted by time. Bid and ask are optional."""
    instrument: str
    times: List[datetime] = field(default_factory=list)
    price: List[float] = field(default_factory=list)
    bid: List[Optional[float]] = field(default_factory=list)
    ask: List[Optional[float]] = field(default_factory=list)

    def sort(self) -> None:
        order = sorted(range(len(self.times)), key=self.times.__getitem__)
        for name in ("times", "price", "bid", "ask"):
            col = getattr(self, name)
            setattr(self, name, [col[i] for i in order])

    def before(self, t: datetime) -> int:
        """Index of the last observation strictly before t, or -1."""
        return bisect.bisect_left(self.times, t) - 1

    def at_or_before(self, t: datetime) -> int:
        """Index of the last observation at or before t, or -1."""
        return bisect.bisect_right(self.times, t) - 1

    def at_or_after(self, t: datetime) -> int:
        """Index of the first observation at or after t, or len()."""
        return bisect.bisect_left(self.times, t)

    def after(self, t: datetime) -> int:
        """Index of the first observation strictly after t, or len()."""
        return bisect.bisect_right(self.times, t)

    def __len__(self) -> int:
        return len(self.times)


@dataclass
class Event:
    time: datetime
    kind: str = "event"
    instrument: str = ""  # empty: applies to every instrument
    surprise: Optional[float] = None  # e.g. actual minus consensus
    label: str = ""


def _f(x: Optional[str]) -> Optional[float]:
    return float(x) if x not in (None, "") else None


def load_prices(path: str, default_tz: Optional[timezone] = None) -> Dict[str, Series]:
    """CSV columns: time, price, and optionally instrument, bid, ask."""
    out: Dict[str, Series] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if not row.get("time") or row.get("price") in (None, ""):
                raise ValueError(f"{path}: row {i + 2} needs time and price")
            s = out.setdefault(row.get("instrument") or "default", Series(row.get("instrument") or "default"))
            s.times.append(parse_time(row["time"], default_tz))
            s.price.append(float(row["price"]))
            s.bid.append(_f(row.get("bid")))
            s.ask.append(_f(row.get("ask")))
    for s in out.values():
        s.sort()
    return out


def load_events(path: str, default_tz: Optional[timezone] = None) -> List[Event]:
    """CSV columns: time, and optionally kind, instrument, surprise, label."""
    evs = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if not row.get("time"):
                raise ValueError(f"{path}: row {i + 2} needs time")
            evs.append(Event(parse_time(row["time"], default_tz), row.get("kind") or "event",
                             row.get("instrument") or "", _f(row.get("surprise")), row.get("label") or ""))
    evs.sort(key=lambda e: e.time)
    return evs
