"""Guards against strategies that only look good because many were tried.

Implements the Probabilistic and Deflated Sharpe Ratio of Bailey and Lopez de
Prado ("The Deflated Sharpe Ratio", Journal of Portfolio Management, 2014).
"""
from __future__ import annotations

import json
import math
import os
from statistics import NormalDist
from typing import List, Optional, Sequence, Tuple

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def moments(xs: Sequence[float]) -> Tuple[float, float, float, float]:
    """Mean, sample sd, skewness, kurtosis (normal = 3)."""
    n = len(xs)
    if n < 2:
        return (xs[0] if xs else 0.0), 0.0, 0.0, 3.0
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    sd = math.sqrt(var)
    if sd == 0:
        return m, 0.0, 0.0, 3.0
    pop = sum((x - m) ** 2 for x in xs) / n
    skew = sum((x - m) ** 3 for x in xs) / n / pop ** 1.5
    kurt = sum((x - m) ** 4 for x in xs) / n / pop ** 2
    return m, sd, skew, kurt


def sharpe(xs: Sequence[float]) -> float:
    m, sd, _, _ = moments(xs)
    return m / sd if sd else 0.0


def expected_max_sharpe(trial_sharpes: Sequence[float]) -> float:
    """Sharpe the best of N unrelated, skill-free trials would show by luck."""
    n = len(trial_sharpes)
    if n < 2:
        return 0.0
    m = sum(trial_sharpes) / n
    sd = math.sqrt(sum((s - m) ** 2 for s in trial_sharpes) / (n - 1))
    return sd * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1.0 / n) + EULER_GAMMA * _N.inv_cdf(1 - 1.0 / (n * math.e)))


def probabilistic_sharpe(sr: float, n_obs: int, skew: float, kurt: float, benchmark: float = 0.0) -> float:
    """Probability that the true Sharpe beats `benchmark`, given fat tails and skew."""
    if n_obs < 2:
        return 0.5
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr * sr
    if denom <= 0:
        return 0.5
    return _N.cdf((sr - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom))


def deflated_sharpe(returns: Sequence[float], trial_sharpes: Sequence[float]) -> dict:
    _, _, skew, kurt = moments(returns)
    sr = sharpe(returns)
    sr0 = expected_max_sharpe(trial_sharpes)
    return {
        "sharpe": sr,
        "trials": len(trial_sharpes),
        "luck_benchmark": sr0,
        "psr": probabilistic_sharpe(sr, len(returns), skew, kurt, 0.0),
        "dsr": probabilistic_sharpe(sr, len(returns), skew, kurt, sr0),
    }


class TrialLog:
    """Append-only record of every configuration tried, kept in a JSONL file.

    The deflation is only honest if failures are logged too, so every study
    run writes here, not just the one that gets reported.
    """

    def __init__(self, path: Optional[str]):
        self.path = path
        self.trials: List[dict] = []
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.trials = [json.loads(line) for line in f if line.strip()]

    def add(self, config: dict, sharpe_value: float, n: int) -> None:
        rec = {"config": config, "sharpe": sharpe_value, "n": n}
        self.trials.append(rec)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, sort_keys=True) + "\n")

    def sharpes(self) -> List[float]:
        return [t["sharpe"] for t in self.trials]
