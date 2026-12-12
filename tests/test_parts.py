import contextlib
import io
import json
import os
import random
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

from eventimpact import api, cli
from eventimpact.data import Series, load_events, load_prices, parse_time
from eventimpact.overfit import TrialLog, deflated_sharpe, expected_max_sharpe, probabilistic_sharpe, sharpe
from eventimpact.sources import jumps, weekly_release_times

from .helpers import T0, walk


class TimeTest(unittest.TestCase):
    def test_naive_times_are_refused(self):
        with self.assertRaises(ValueError):
            parse_time("2026-01-05 10:30")

    def test_naive_time_with_default_zone(self):
        t = parse_time("2026-01-05 10:30", timezone.utc)
        self.assertEqual(t.tzinfo, timezone.utc)

    def test_unix_seconds_and_offsets(self):
        self.assertEqual(parse_time("0"), datetime(1970, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(parse_time("2026-01-05T10:30:00-05:00"), datetime(2026, 1, 5, 15, 30, tzinfo=timezone.utc))


class OverfitTest(unittest.TestCase):
    def test_more_trials_raise_the_bar(self):
        rng = random.Random(2)
        rets = [rng.gauss(0.2, 1) for _ in range(60)]
        few = [rng.gauss(0, 0.15) for _ in range(3)]
        many = few + [rng.gauss(0, 0.15) for _ in range(200)]
        self.assertLess(expected_max_sharpe(few), expected_max_sharpe(many))
        self.assertGreater(deflated_sharpe(rets, few)["dsr"], deflated_sharpe(rets, many)["dsr"])

    def test_psr_is_a_probability(self):
        self.assertAlmostEqual(probabilistic_sharpe(0.0, 50, 0, 3), 0.5)
        self.assertGreater(probabilistic_sharpe(0.3, 200, 0, 3), 0.99)

    def test_sharpe_of_constant_is_zero(self):
        self.assertEqual(sharpe([1, 1, 1]), 0.0)

    def test_trial_log_appends(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            TrialLog(path).add({"a": 1}, 0.5, 10)
            log = TrialLog(path)
            log.add({"a": 2}, -0.1, 10)
            self.assertEqual(log.sharpes(), [0.5, -0.1])


class SourcesTest(unittest.TestCase):
    def test_weekly_calendar_follows_daylight_saving(self):
        evs = weekly_release_times(date(2026, 3, 1), date(2026, 3, 20))
        utc = [e.time.astimezone(timezone.utc).hour for e in evs]
        self.assertEqual([e.label for e in evs], ["2026-03-04", "2026-03-11", "2026-03-18"])
        self.assertEqual(utc, [15, 14, 14])  # clocks moved on March 8

    def test_moved_release(self):
        moved = {date(2026, 3, 11): datetime(2026, 3, 12, 11, 0, tzinfo=timezone.utc)}
        evs = weekly_release_times(date(2026, 3, 1), date(2026, 3, 20), moved=moved)
        self.assertEqual(evs[1].time.day, 12)

    def test_jumps_in_probability(self):
        s = Series("market")
        path = [0.40, 0.41, 0.40, 0.45, 0.53, 0.54, 0.54, 0.40, 0.40]
        for i, p in enumerate(path):
            s.times.append(T0 + timedelta(minutes=5 * i))
            s.price.append(p)
            s.bid.append(None)
            s.ask.append(None)
        evs = jumps(s, threshold=0.10, within_min=15, cooldown_min=10)
        self.assertEqual(len(evs), 2)
        self.assertAlmostEqual(evs[0].surprise, 0.13)
        self.assertEqual(evs[0].time, T0 + timedelta(minutes=20))
        self.assertLess(evs[1].surprise, 0)


class ApiTest(unittest.TestCase):
    def body(self):
        s, evs = walk(days=20, beta=0.004, n_events=15)
        return {
            "instrument": "X",
            "prices": [{"time": t.isoformat(), "price": p} for t, p in zip(s.times, s.price)],
            "events": [{"time": e.time.isoformat(), "surprise": e.surprise} for e in evs],
            "config": {"horizons": [5], "control_samples": 200, "bootstrap": 200, "nonsense": 1},
        }

    def test_study_from_json_logs_trials(self):
        with tempfile.TemporaryDirectory() as d:
            log = TrialLog(os.path.join(d, "t.jsonl"))
            out = api.study_from_json(self.body(), log)
            self.assertEqual(out["events_used"], 15)
            self.assertIn("dsr", out["deflated"])
            self.assertEqual(len(log.sharpes()), 1)

    def test_http_round_trip(self):
        srv = api.serve(port=0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        with urllib.request.urlopen(base + "/health") as r:
            self.assertEqual(json.load(r), {"ok": True})
        req = urllib.request.Request(base + "/study", data=json.dumps(self.body()).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            out = json.load(r)
        self.assertGreater(out["horizons"][0]["surprise_t"], 5)
        bad = urllib.request.Request(base + "/study", data=b'{"prices": []}')
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        self.assertEqual(e.exception.code, 400)
        e.exception.close()


class CliTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        s, evs = walk(days=20, beta=0.004, n_events=15, spread=0.02)
        self.prices = os.path.join(d, "p.csv")
        self.events = os.path.join(d, "e.csv")
        with open(self.prices, "w") as f:
            f.write("time,instrument,price,bid,ask\n")
            for t, p, b, a in zip(s.times, s.price, s.bid, s.ask):
                f.write(f"{t.isoformat()},X,{p},{b},{a}\n")
        with open(self.events, "w") as f:
            f.write("time,kind,surprise\n")
            for e in evs:
                f.write(f"{e.time.isoformat()},release,{e.surprise}\n")

    def test_loaders(self):
        self.assertEqual(len(load_prices(self.prices)["X"]), 20 * 24 * 60)
        self.assertEqual(len(load_events(self.events)), 15)

    def test_study_writes_json_and_trials(self):
        d = self.dir.name
        out, log = os.path.join(d, "r.json"), os.path.join(d, "t.jsonl")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["study", "--prices", self.prices, "--events", self.events, "--horizons", "5",
                             "--mode", "tradeable", "--bootstrap", "200", "--trial-log", log, "--json", out])
        self.assertIn("1 configuration;", buf.getvalue())
        self.assertEqual(code, 0)
        with open(out) as f:
            self.assertEqual(json.load(f)[0]["events_used"], 15)
        self.assertEqual(len(TrialLog(log).sharpes()), 1)

    def test_unknown_instrument(self):
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli.main(["study", "--prices", self.prices, "--events", self.events, "--instrument", "Z",
                             "--trial-log", os.path.join(self.dir.name, "t.jsonl")])
        self.assertEqual(code, 2)

    def test_calendar_and_jumps(self):
        d = self.dir.name
        cal = os.path.join(d, "cal.csv")
        self.assertEqual(cli.main(["calendar", "--start", "2026-03-01", "--end", "2026-03-31", "--out", cal]), 0)
        with open(cal) as f:
            self.assertEqual(len(f.readlines()), 5)
        jp = os.path.join(d, "jumps.csv")
        self.assertEqual(cli.main(["jumps", "--prices", self.prices, "--threshold", "0.003", "--relative",
                                   "--within", "5", "--out", jp]), 0)
        self.assertGreater(len(load_events(jp)), 0)


if __name__ == "__main__":
    unittest.main()
