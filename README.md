# event-impact

How did a price move after a set of events, and how much of that was luck?

`event-impact` runs event studies on minute or tick data: oil after the weekly EIA
inventory report, a prediction market after a poll, a stock after earnings. It
compares each move with the same window at random normal times, and it keeps a log
of every configuration you try so the final Sharpe ratio can be deflated for how
many times you looked.

Plain Python 3.9+, no dependencies.

## Why

Event backtests usually go wrong in the same few ways:

- **Lookahead.** The "price at the event" is a print stamped at the release second,
  which may already contain the news. Here the reference is the last price
  strictly before the event.
- **Untradeable entries.** Mid prices at the event second can't be traded. In
  `tradeable` mode the entry is the first quote at or after the event plus your
  latency, and the trade pays half the spread in and half out.
- **No baseline.** A 20 bp move means little if the market moves 20 bp in any
  five minutes. Abnormal moves subtract the average move at random non-event times,
  and the placebo p-value asks how often random times look this good.
- **Silent multiple testing.** Try 200 horizons, thresholds and sides and one will
  look great. Every study appends to `trials.jsonl`, and the report gives the
  [deflated Sharpe ratio](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)
  (Bailey and López de Prado) against everything tried so far.
- **Stale and missing data.** Events with an old reference price, no quote or a
  horizon past the end of the data are dropped and counted by reason.

## See it run

Two studies on the synthetic crude data from `examples/make_demo_data.py`, run one after the other with a fresh `trials.jsonl`.

![Terminal output of the demo study on mid prices](docs/images/study-surprise.png)

1. **Demo data:** four months of prices and 17 weekly inventory releases.
2. **Baseline:** each event is compared with 1000 random normal times.
3. **Five minutes:** the surprise beta comes back as -0.00405 (t -15.7, R² 0.94), close to the -0.004 the data was built with. Trading with the surprise wins only 18% of the time.
4. **Two hours:** the placebo p-value rises to 0.126, so the move is no longer clearly different from normal times.
5. **Overfitting check:** after 3 configurations the best Sharpe is -1.05, below the 0.03 that luck alone would give.

![Terminal output of the fade study with tradeable entries](docs/images/study-fade.png)

1. **Tradeable mode:** entries use the first quote after the event and pay the spread.
2. **Fade side:** selling a bigger build wins 82% of the time, with a Sharpe of 1.16 per event at five minutes.
3. **Two hours:** still 82% hits, but a lower Sharpe of 0.94.
4. **Deflated Sharpe:** the log now holds 6 configurations, and the best of 6 lucky tries would score about 1.56, so the chance that the true Sharpe beats that is 12% (100% had this been the only try).

![Scatter of each event's abnormal move against its surprise](docs/images/surprise-beta.png)

This chart was drawn for this README from the `per_event` and `horizons` fields of `--json mid.json`; the tool itself prints tables and writes JSON.

1. **Fitted slope:** the surprise beta from the five-minute horizon.
2. **Largest draw:** a surprise of -2 was followed by a 60 bp abnormal rise.
3. **Largest build:** a surprise of +2.85 was followed by a 107 bp abnormal drop.

Reproduce with `python examples/make_demo_data.py demo`, then the two `event-impact study` commands shown above.

## Try it

```
pip install .
python examples/make_demo_data.py demo
event-impact study --prices demo/prices.csv --events demo/events.csv --horizons 5,30,120
```

The demo builds four months of synthetic crude prices where each weekly release
moves the price by -40 bp per unit of inventory surprise. The study recovers a
surprise beta of about -0.004 at five minutes. Trading with the surprise loses;
`--side fade` (bigger build, sell) is the strategy that works.

## Inputs

`prices.csv`: `time, price` and optionally `instrument, bid, ask`.
`events.csv`: `time` and optionally `kind, instrument, surprise, label`.

Times need a zone (`2026-03-04T10:30:00-05:00`, `...Z`, or Unix seconds). Times
without one are refused unless you pass `--tz America/New_York`, because a silent
UTC guess shifts every event by hours.

## Commands

```
event-impact study     --prices P --events E [--horizons 5,30,120] [--mode mid|tradeable]
                       [--side surprise|fade|long|short] [--returns log|diff] [--latency 1]
                       [--max-stale 60] [--max-spread S] [--kind K] [--json out.json]
event-impact calendar  --start 2026-01-01 --end 2026-12-31          # EIA weekly report times
event-impact jumps     --prices P --threshold 0.10 --within 15      # sudden moves as events
event-impact serve     [--port 8787]                                # JSON API for agents
event-impact tool                                                   # tool definition for an agent
```

Use `--returns diff` for prediction markets, where prices are probabilities and a
move of 0.05 means five points.

`jumps` turns the market's own sudden moves into events, signed by size, so a
study of what follows measures continuation (positive beta) or reversal
(negative). That is often the first question on a prediction market with no
clean news feed.

`calendar` builds weekly release times in New York time, so daylight saving is
handled. Holiday weeks move the release; pass those from the agency's schedule.

## As a tool for an agent

`event-impact serve` exposes `POST /study` with the prices, events and config as
JSON and returns the full result, including the deflated Sharpe. Every call is
logged as a trial. `event-impact tool` prints the schema to register it as a tool.

## Reading the report

| Column | Meaning |
|---|---|
| Mean abnormal | Average move after events minus the average move at normal times |
| 95% CI | Bootstrap interval for that mean |
| Placebo p | Share of random groups of normal times whose mean was at least as large |
| Hit rate | Share of events where the strategy side made money |
| Sharpe/event | Mean over standard deviation of the strategy's per-event result, after costs in tradeable mode |
| Surprise beta | Slope of the abnormal move on the surprise, with its t and R² |

## Tests

```
python -m unittest discover -s tests -t .
```

## License

MIT
