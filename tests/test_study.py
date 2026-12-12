import unittest
from datetime import timedelta

from eventimpact.data import Event, Series
from eventimpact.study import Config, run

from .helpers import T0, walk


def small(**kw):
    base = dict(horizons=[5, 30], control_samples=300, bootstrap=400)
    base.update(kw)
    return Config(**base)


class EffectTest(unittest.TestCase):
    def test_recovers_surprise_beta(self):
        s, evs = walk(beta=0.004)
        res = run(s, evs, small())
        h = res.horizons[0]
        self.assertEqual(h.n, 40)
        self.assertAlmostEqual(h.surprise_beta, 0.004, delta=0.0006)
        self.assertGreater(h.surprise_t, 10)
        # Trading with the surprise wins; the placebo can't match it.
        self.assertGreater(h.strategy_sharpe, 0.7)
        self.assertGreater(h.hit_rate, 0.8)

    def test_one_way_effect_shows_in_mean_and_placebo(self):
        s, evs = walk(beta=0.0)
        # Add a fixed upward jump after every event.
        idx = {int((e.time - T0).total_seconds() // 60) + 1 for e in evs}
        bump = 0.0
        for i in range(len(s)):
            if i in idx:
                bump += 0.003
            s.price[i] *= 1 + bump
        res = run(s, evs, small())
        h = res.horizons[0]
        self.assertGreater(h.ci_low, 0)
        self.assertLess(h.placebo_p, 0.01)

    def test_null_is_not_significant(self):
        s, evs = walk(beta=0.0, seed=4)
        h = run(s, evs, small()).horizons[0]
        self.assertGreater(h.placebo_p, 0.05)
        self.assertLess(abs(h.surprise_t), 3)

    def test_fade_flips_the_strategy(self):
        s, evs = walk(beta=0.004)
        with_ = run(s, evs, small(side="surprise")).horizons[0].strategy_sharpe
        fade = run(s, evs, small(side="fade")).horizons[0].strategy_sharpe
        self.assertAlmostEqual(with_, -fade, places=6)


class NoLookaheadTest(unittest.TestCase):
    def series(self, points):
        s = Series("X")
        for m, p in points:
            s.times.append(T0 + timedelta(minutes=m))
            s.price.append(p)
            s.bid.append(p - 0.5)
            s.ask.append(p + 0.5)
        return s

    def test_price_stamped_at_event_is_not_the_reference(self):
        # A print at the event second may already contain the news.
        s = self.series([(0, 100), (10, 110), (15, 110), (40, 110), (60, 110)])
        ev = Event(T0 + timedelta(minutes=10), "x", surprise=1.0)
        res = run(s, [ev], small(horizons=[5], returns="diff", control_samples=0))
        self.assertEqual(res.per_event[0]["abnormal_5m"], 10)

    def test_tradeable_enters_after_latency_and_pays_spread(self):
        s = self.series([(0, 100), (10, 100), (10.01, 104), (11, 106), (20, 108), (40, 108)])
        ev = Event(T0 + timedelta(minutes=10), "x", surprise=1.0)
        cfg = small(horizons=[5], returns="diff", mode="tradeable", latency_s=60, control_samples=0)
        row = run(s, [ev], cfg).per_event[0]
        # First quote at or after event + 60 s is the 106 at minute 11; exit five minutes on is still 106.
        self.assertEqual(row["abnormal_5m"], 0)
        self.assertEqual(row["pnl_5m"], -1.0)  # half a point in, half a point out

    def test_drop_reasons(self):
        s = self.series([(0, 100), (5, 101), (200, 102), (205, 102)])
        evs = [Event(T0 + timedelta(minutes=150), "x"), Event(T0 + timedelta(minutes=203), "x"),
               Event(T0 - timedelta(minutes=5), "x")]
        res = run(s, evs, small(horizons=[5], control_samples=0))
        self.assertEqual(res.events_used, 0)
        self.assertEqual(res.dropped, {"stale price before event": 1, "horizon past end of data": 1,
                                       "no price before event": 1})

    def test_wide_spread_is_skipped(self):
        s = self.series([(0, 100), (10, 100), (11, 100), (30, 100)])
        ev = Event(T0 + timedelta(minutes=10), "x")
        res = run(s, [ev], small(horizons=[5], mode="tradeable", max_spread=0.5, control_samples=0))
        self.assertEqual(res.dropped, {"spread too wide": 1})

    def test_events_for_other_instruments_are_ignored(self):
        s, evs = walk(days=10, n_events=5)
        evs[0].instrument = "Y"
        self.assertEqual(run(s, evs, small()).events_in, 4)


if __name__ == "__main__":
    unittest.main()
