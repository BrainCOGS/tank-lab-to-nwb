"""Put ViRMEn's counter writes back in order when a NIDQ recorded every one of them, but some in the wrong order. numpy only.

Each iteration sets the counter's six lines from a thread of its own (nidaqSync2.cpp). When the writes are held up the
threads queue, by up to 0.15 s, and don't always leave the queue in the order they came. The lines then change once per
iteration as usual, but the values are swapped, and bit 0 alone, which the pipeline counts, changes too few times.

The nth change of the lines is given to the nth iteration, so every change keeps its measured time and the times stay in
order. Where the values are out of order the iterations waited together, and any of them can have been sent earlier than
its change, or have its own value written later. They are uncertain, by as much as that.
"""

import numpy as np

from .pulse_gaps import PulseMatch

COUNTS = 64  # the counter's six bits
SAME_WRITE = 0.0003  # s: lines changing closer than this are one write; the closest two writes seen are 0.6 ms apart
AT_TRIAL_PULSE = 0.001  # s: iteration 1 raises the trial line in the same write
BEFORE_TRIAL = 0.003  # s: a trial's writes start at most this long before its pulse


class CounterOrderError(ValueError):
    """The counter's writes aren't one per logged iteration."""


def counter_writes(counter, rate):
    """(value after, sample) of each write to the counter, given its value at every sample.

    The sample is where bit 0 changed if the write changed it, as the pipeline has it, or else the first line to change.
    """
    counter = np.asarray(counter)
    changes = np.flatnonzero(counter[1:] != counter[:-1]) + 1
    if not changes.size:
        return np.zeros(0, dtype=np.int64), changes
    start = np.flatnonzero(np.concatenate([[True], np.diff(changes) > SAME_WRITE * rate]))
    stop = np.append(start[1:], changes.size)
    sample = changes[start].copy()
    of_write = np.repeat(np.arange(start.size), stop - start)
    bit0 = ((counter[changes] ^ counter[changes - 1]) & 1).astype(bool)
    sample[of_write[bit0][::-1]] = changes[bit0][::-1]
    return counter[changes[stop - 1]].astype(np.int64), sample


def restore_order(values, samples, trial_samples, logged, rate):
    """A PulseMatch giving each logged iteration its write, and the sample of every iteration's edge.

    `values`, `samples`: the writes (`counter_writes`). `trial_samples`: the trial line's rise per logged trial, which
    times iteration 1. `logged`: per trial, each iteration's logged time in seconds. Raises CounterOrderError unless
    every trial has exactly one write per iteration, each value once.
    """
    values, samples, trial_samples = (np.asarray(x, dtype=np.int64) for x in (values, samples, trial_samples))
    if trial_samples.size != len(logged):
        raise CounterOrderError(f"{trial_samples.size} trial pulses for {len(logged)} logged trials")
    bounds = np.append(np.searchsorted(samples, trial_samples - int(BEFORE_TRIAL * rate)), samples.size)
    edges, earliest, latest, uncertain, trials = [], [], [], [], []
    for t, times in enumerate(logged):
        times, n, name = np.asarray(times, dtype="float64"), len(times), f"trial {t + 1}"
        v, at = values[bounds[t] : bounds[t + 1]], samples[bounds[t] : bounds[t + 1]]
        own_first = v.size and v[0] == 1 and abs(at[0] - trial_samples[t]) <= AT_TRIAL_PULSE * rate
        if own_first:
            v, at = v[1:], at[1:]
        elif v.size and at[0] - trial_samples[t] <= AT_TRIAL_PULSE * rate:
            raise CounterOrderError(f"{name}: the counter is set to {v[0]} at the trial's pulse, not to 1")
        if t == len(logged) - 1 and v.size == n and v[-1] == 0:
            v, at = v[:-1], at[:-1]  # ViRMEn clears the lines when it ends
        if v.size != n - 1:
            raise CounterOrderError(f"{name}: {v.size + 1} counter writes for {n} logged iterations, so some are missing or extra, not only out of order")
        place = np.arange(2, n + 1)
        written = place + (v - place + COUNTS // 2) % COUNTS - COUNTS // 2  # the iteration of each write's value
        if not np.array_equal(np.sort(written), place):
            wrong = int(place[np.sort(written) != place][0])
            raise CounterOrderError(f"{name}: the counter's values aren't each iteration once (first at iteration {wrong}), so some writes are missing or misread, not only out of order")
        edge = np.append(trial_samples[t], at)
        seconds = (edge - 0.5) / rate
        # A stretch out of order lasts until everything before a point is something written before it.
        settled = np.append(True, np.maximum.accumulate(written) == place)
        waiting = ~settled | ~np.append(True, settled[:-1])
        low, high = seconds.copy(), seconds.copy()
        if waiting.any():
            trials.append(t)
            own = seconds.copy()
            own[written - 1] = seconds[1:]
            due = times + np.percentile(seconds - times, 10)  # when it would have been written had nothing waited
            low[waiting] = np.minimum(np.minimum(low - 1 / rate, own), due)[waiting]  # never 0, which means not uncertain
            high[waiting] = np.maximum(high, own)[waiting]
        edges.append(edge)
        earliest.append(low)
        latest.append(high)
        uncertain.append(waiting)
    edge = np.concatenate(edges)
    if np.any(np.diff(edge) <= 0):
        raise CounterOrderError("the iterations' edges don't increase")
    seconds, n = (edge - 0.5) / rate, edge.size
    return PulseMatch(np.arange(n), seconds, np.concatenate(earliest), np.concatenate(latest), np.concatenate(uncertain), np.zeros(n, dtype=bool), trials), edge
