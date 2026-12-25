"""How many times as fast one reader is as another, with a range that the noise of the machine explains."""

import numpy as np

RESAMPLES = 2000


def by_round(times):
    """The median of each round. One value per round, so that a reader with many quick calls does not count more."""
    return np.array([np.median(calls) for calls in times])


def speedup(old, new):
    """(old / new, lower end, upper end) from the times of both in the same rounds.

    The range holds 95% of what comes out when the rounds are drawn again with replacement. Both readers get the same
    rounds in each draw, so whatever slowed the machine down for a whole round cancels out.
    """
    old, new = by_round(old), by_round(new)
    ratio = float(np.median(old) / np.median(new))
    if len(old) < 3:
        return ratio, 0.0, float("inf")
    drawn = np.random.default_rng(0).integers(0, len(old), (RESAMPLES, len(old)))
    ratios = np.median(old[drawn], axis=1) / np.median(new[drawn], axis=1)
    low, high = np.quantile(ratios, [0.025, 0.975])
    return ratio, float(low), float(high)


def geometric_mean(values):
    return float(np.exp(np.mean(np.log(list(values)))))
