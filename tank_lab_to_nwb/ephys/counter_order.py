"""Match ViRMEn's counter writes to the log when a NIDQ recorded them out of order, or missed some. numpy only.

Out of order (`restore_order`):
Each iteration sets the counter's six lines from a thread of its own (nidaqSync2.cpp). When the writes are held up the
threads queue, by up to 0.15 s, and don't always leave the queue in the order they came. The lines then change once per
iteration as usual, but the values are swapped, and bit 0 alone, which the pipeline counts, changes too few times.

The nth change of the lines is given to the nth iteration, so every change keeps its measured time and the times stay in
order. Where the values are out of order the iterations waited together, and any of them can have been sent earlier than
its change, or have its own value written later. They are uncertain, by as much as that.

Missing (`fill_gaps`): the counter's value names the iteration, so a value that is skipped says exactly which one has no write.
Every write keeps its time and only those iterations are estimated, as a OneBox's are (pulse_gaps.py). There is nothing to
choose between, so no other iteration is uncertain. Values both missing and out of order aren't resolved. All of this
takes the recorded value at its word: a write that was lost and a neighbour's that carried its number would look the same.

The last 0 (`_terminal_zero`): ViRMEn can clear the lines when it ends, which looks like the write of iteration 64, 128, ...
Its time tells the two apart, or else the iteration is flagged.
"""

import numpy as np

from .pulse_gaps import EARLY, FRAME, MAX_MISSING_FRACTION, MIN_ON_TIME_FRACTION, STALL, PulseMatch, _held_up, _place

COUNTS = 64  # the counter's six bits
SAME_WRITE = 0.0003  # s: lines changing closer than this are one write; the closest two writes seen are 0.6 ms apart
AT_TRIAL_PULSE = 0.001  # s: iteration 1 raises the trial line in the same write
BEFORE_TRIAL = 0.003  # s: a trial's writes start at most this long before its pulse
# s: a 0 that comes this long after the next logged iteration was due is a clear. In 35,257 trials of 127 NIDQ sessions no
# write but a session's last was more than 0.19 s late; the one clear among them came 37 s after the log.
CLEARED = 0.25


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


def _by_trial(values, samples, trial_samples, logged, rate):
    """Per trial: its name, logged times, trial pulse, and the values and samples of the writes after iteration 1's.

    A last 0 that is one write too many is left out: ViRMEn clears the lines when it ends."""
    if trial_samples.size != len(logged):
        raise CounterOrderError(f"{trial_samples.size} trial pulses for {len(logged)} logged trials")
    bounds = np.append(np.searchsorted(samples, trial_samples - int(BEFORE_TRIAL * rate)), samples.size)
    for t, times in enumerate(logged):
        times, name = np.asarray(times, dtype="float64"), f"trial {t + 1}"
        v, at = values[bounds[t] : bounds[t + 1]], samples[bounds[t] : bounds[t + 1]]
        if v.size and v[0] == 1 and abs(at[0] - trial_samples[t]) <= AT_TRIAL_PULSE * rate:
            v, at = v[1:], at[1:]
        elif v.size and at[0] - trial_samples[t] <= AT_TRIAL_PULSE * rate:
            raise CounterOrderError(f"{name}: the counter is set to {v[0]} at the trial's pulse, not to 1")
        if t == len(logged) - 1 and v.size and v[-1] == 0 and v.size == times.size:
            v, at = v[:-1], at[:-1]
        yield name, times, trial_samples[t], v, at


def _terminal_zero(name, times, trial_sample, v, at, rate):
    """Is the session's last write, a 0, an iteration's own or ViRMEn clearing the lines? Returns (number of the iteration it
    would be, whether to keep it, when that iteration was due in seconds, or NaN if the time is that of its write)."""
    before = 1 + np.cumsum((np.diff(np.append(1, v[:-1])) - 1) % COUNTS + 1)
    last = int(before[-1]) if before.size else 1
    number, n = last + (-last - 1) % COUNTS + 1, times.size
    seconds, known = (np.append(trial_sample, at) - 0.5) / rate, np.append(1, before)
    if known[-1] > n:
        return number, True, np.nan  # the values before it are already off, which the caller refuses
    own = (seconds[:-1] - times[known - 1])[1:] if known.size > 1 else seconds[:1] - times[0]
    due = times + np.median(own)
    if number > n:
        if seconds[-1] < due[-1] - EARLY:
            raise CounterOrderError(f"{name}: the counter returns to 0 before the log's last iteration, which isn't one its values lead to")
        return number, False, np.nan
    if number < n and seconds[-1] > max(due[number] + CLEARED, due[-1] - EARLY):
        return number, False, np.nan
    return number, True, due[number - 1] if seconds[-1] - due[number - 1] > FRAME else np.nan


def restore_order(values, samples, trial_samples, logged, rate):
    """A PulseMatch giving each logged iteration its write, and the sample of every iteration's edge.

    `values`, `samples`: the writes (`counter_writes`). `trial_samples`: the trial line's rise per logged trial, which
    times iteration 1. `logged`: per trial, each iteration's logged time in seconds. Raises CounterOrderError unless
    every trial has exactly one write per iteration, each value once.
    """
    values, samples, trial_samples = (np.asarray(x, dtype=np.int64) for x in (values, samples, trial_samples))
    edges, earliest, latest, uncertain, trials = [], [], [], [], []
    for t, (name, times, trial_sample, v, at) in enumerate(_by_trial(values, samples, trial_samples, logged, rate)):
        n = times.size
        if v.size != n - 1:
            raise CounterOrderError(f"{name}: {v.size + 1} counter writes for {n} logged iterations, so some are missing or extra, not only out of order")
        place = np.arange(2, n + 1)
        written = place + (v - place + COUNTS // 2) % COUNTS - COUNTS // 2  # the iteration of each write's value
        if not np.array_equal(np.sort(written), place):
            wrong = int(place[np.sort(written) != place][0])
            raise CounterOrderError(f"{name}: the counter's values aren't each iteration once (first at iteration {wrong}), so some writes are missing or misread, not only out of order")
        edge = np.append(trial_sample, at)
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
        if t == len(logged) - 1 and v.size and v[-1] == 0:
            due = times[-1] + np.median(seconds[1:] - times[1:])
            if seconds[-1] - due > FRAME:  # it could be ViRMEn clearing the lines, with the last write lost
                waiting[-1], low[-1] = True, min(low[-1], due - EARLY)
        edges.append(edge)
        earliest.append(low)
        latest.append(high)
        uncertain.append(waiting)
    edge = np.concatenate(edges)
    if np.any(np.diff(edge) <= 0):
        raise CounterOrderError("the iterations' edges don't increase")
    seconds, n = (edge - 0.5) / rate, edge.size
    return PulseMatch(np.arange(n), seconds, np.concatenate(earliest), np.concatenate(latest), np.concatenate(uncertain), np.zeros(n, dtype=bool), trials), edge


def fill_gaps(values, samples, trial_samples, logged, rate, end):
    """A PulseMatch giving each logged iteration the write of its own number, or an estimate if it has none, and each edge (-1 for those).

    Arguments as in `restore_order`; `end` is when the recording stops, in seconds. Raises CounterOrderError unless the
    values account for every logged iteration of every trial, in order.
    """
    values, samples, trial_samples = (np.asarray(x, dtype=np.int64) for x in (values, samples, trial_samples))
    matched, trials, unsettled = [], [], None
    for t, (name, times, trial_sample, v, at) in enumerate(_by_trial(values, samples, trial_samples, logged, rate)):
        if t == len(logged) - 1 and v.size and v[-1] == 0:
            number, own, due = _terminal_zero(name, times, trial_sample, v, at, rate)
            if not own:
                v, at = v[:-1], at[:-1]
            elif np.isfinite(due):
                unsettled = (number, due)
        n, n_missing = times.size, times.size - 1 - v.size
        if n_missing < 0:
            raise CounterOrderError(f"{name}: {v.size + 1} counter writes for {n} logged iterations")
        # Fewer than 64 are missing, so the values, which repeat every 64, leave one number for each write.
        if n_missing >= COUNTS - 1 or n_missing > MAX_MISSING_FRACTION * n:
            raise CounterOrderError(f"{name}: {n_missing} of {n} logged iterations have no counter write, too many to tell which")
        number = 1 + np.cumsum((np.diff(np.append(1, v)) - 1) % COUNTS + 1)
        if number.size and number[-1] > n:
            raise CounterOrderError(f"{name}: the counter's values skip more iterations than the {n_missing} that are missing, so they are also out of order or misread")
        seconds = np.full(n, np.nan)
        seconds[np.append(0, number - 1)] = (np.append(trial_sample, at) - 0.5) / rate
        if n_missing:
            trials.append(t)
        matched.append(seconds)
    sizes = np.array([len(times) for times in logged])
    begins = np.concatenate([[0], np.cumsum(sizes)])
    measured = np.concatenate(matched)
    edge = np.where(np.isfinite(measured), np.rint(np.nan_to_num(measured) * rate + 0.5), -1).astype(np.int64)
    if np.any(np.diff(edge[edge >= 0]) <= 0):
        raise CounterOrderError("the iterations' edges don't increase")
    # How late each write was, and the gap to the next logged iteration, over the whole session.
    usual = [np.asarray(times, dtype="float64") + np.nanmedian(seconds - times) for times, seconds in zip(logged, matched)]
    late = measured - np.concatenate(usual)
    following = [usual[t + 1][0] if t + 1 < len(usual) and usual[t + 1][0] > usual[t][-1] else np.nan for t in range(len(usual))]
    gap = np.concatenate([np.diff(np.append(due, after)) for due, after in zip(usual, following)])
    is_last = np.zeros(measured.size, dtype=bool)
    is_last[begins[1:] - 1] = True
    seconds, earliest, latest = measured.copy(), measured.copy(), measured.copy()
    for t in trials:
        name, at, due = f"trial {t + 1}", slice(begins[t], begins[t + 1]), usual[t]
        chosen = np.flatnonzero(np.isfinite(matched[t]))
        own = late[at][chosen][1:]  # not iteration 1's, which is timed by the trial pulse
        if own.size and (np.mean(np.abs(own) <= EARLY) < MIN_ON_TIME_FRACTION or own.min() < -EARLY):
            raise CounterOrderError(f"{name}: its counter writes don't follow the log, so the ones missing can't be placed")
        held = np.full((3, due.size), np.nan)
        for kind in (is_last, ~is_last):
            seen = kind & np.isfinite(late) & (gap > STALL)
            wanted = np.flatnonzero(np.isnan(matched[t]) & kind[at])
            held[:, wanted] = _held_up(gap[at][wanted], gap[seen], late[seen])
        # Nothing is logged after the session's last iteration. ViRMEn is shutting down, and writes that do come can be
        # over 30 s late, so only the end of the recording bounds a missing one.
        after = following[t] if np.isfinite(following[t]) else np.inf
        possible = np.column_stack([np.arange(chosen.size), chosen])
        first = np.full(due.size, np.nan)
        first[0] = matched[t][0]
        found = _place(due, held, chosen, possible, matched[t][chosen], first, after, end)
        if isinstance(found, str):
            raise CounterOrderError(f"{name}: {found}")
        _, seconds[at], earliest[at], latest[at], _ = found
    if np.any(np.diff(seconds) <= 0):
        raise CounterOrderError("the iterations' times don't increase")
    uncertain = np.zeros(measured.size, dtype=bool)
    if unsettled is not None:
        # Its write is kept. If it is ViRMEn's clear instead, this iteration and those after it came when they were due.
        number, due = unsettled
        at = slice(begins[-2] + number - 1, begins[-1])
        uncertain[at] = True
        earliest[at] = np.minimum(earliest[at], due - EARLY + np.asarray(logged[-1])[number - 1 :] - logged[-1][number - 1])
        trials = sorted({*trials, len(logged) - 1})
    pulse = np.where(edge >= 0, np.cumsum(edge >= 0) - 1, -1)
    return PulseMatch(pulse, seconds, earliest, latest, uncertain, np.zeros(measured.size, dtype=bool), trials), edge
