"""A small JSON API, so an agent can call the study as a tool.

POST /study  {"prices": [{"time", "price", "bid"?, "ask"?}], "events": [{"time", "surprise"?, "kind"?}],
              "config": {...Config fields}}
GET  /health
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from .data import Event, Series, parse_time
from .overfit import TrialLog, deflated_sharpe
from .study import Config, run

MAX_BODY = 20 * 1024 * 1024
TOOL_SCHEMA = {
    "name": "event_study",
    "description": "Measure how a price moved after a list of events, against random normal times, "
                   "with bootstrap confidence intervals, a placebo test and a deflated Sharpe ratio.",
    "input_schema": {
        "type": "object",
        "required": ["prices", "events"],
        "properties": {
            "prices": {"type": "array", "items": {"type": "object", "required": ["time", "price"]}},
            "events": {"type": "array", "items": {"type": "object", "required": ["time"]}},
            "config": {"type": "object", "description": "horizons (minutes), returns (log|diff), mode (mid|tradeable), "
                                                        "side (long|short|surprise|fade), latency_s, max_spread"},
        },
    },
}


def study_from_json(body: dict, log: Optional[TrialLog] = None) -> dict:
    s = Series(body.get("instrument") or "default")
    for p in body["prices"]:
        s.times.append(parse_time(str(p["time"])))
        s.price.append(float(p["price"]))
        s.bid.append(None if p.get("bid") is None else float(p["bid"]))
        s.ask.append(None if p.get("ask") is None else float(p["ask"]))
    s.sort()
    if len(s) < 2:
        raise ValueError("need at least two prices")
    evs = [Event(parse_time(str(e["time"])), e.get("kind") or "event", "", e.get("surprise"), e.get("label") or "")
           for e in body["events"]]
    allowed = set(Config().__dict__)
    cfg = Config(**{k: v for k, v in (body.get("config") or {}).items() if k in allowed})
    res = run(s, evs, cfg)
    out = res.to_dict()
    if log is not None:
        best = None
        for h in res.horizons:
            log.add({**cfg.key(), "horizon": h.horizon_min}, h.strategy_sharpe, h.n)
            if h.n and (best is None or h.strategy_sharpe > best.strategy_sharpe):
                best = h
        if best is not None:
            pnl = [row[f"pnl_{best.horizon_min:g}m"] for row in res.per_event]
            out["deflated"] = {"horizon_min": best.horizon_min, **deflated_sharpe(pnl, log.sharpes())}
    return out


def make_handler(log: TrialLog):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send(200, {"ok": True})
            elif self.path == "/tool":
                self._send(200, TOOL_SCHEMA)
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/study":
                return self._send(404, {"error": "not found"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "body missing or too large"})
            try:
                body = json.loads(self.rfile.read(n))
                self._send(200, study_from_json(body, log))
            except (KeyError, ValueError, TypeError) as e:
                self._send(400, {"error": str(e)})

        def log_message(self, *args):  # keep test output quiet
            pass

    return Handler


def serve(host: str = "127.0.0.1", port: int = 8787, trial_log: Optional[str] = None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), make_handler(TrialLog(trial_log)))
