"""Do a sorting's spikes sit on the raw voltage of this recording, at their own samples, from start to end?

For a sorting that doesn't say which file it read. In a few short windows along the file, each large unit's raw voltage is
projected on that unit's template and averaged at its spike times shifted by every lag from -300 to 300 samples. On the file
that was sorted, the average is largest at lag 0. On another recording, or with a moved sample 0, it is largest anywhere.
Between those windows a short check every few seconds, over all large units together, looks for a stretch that is moved by itself.

Only independent units count: one per channel, and units that fire at the same moments count once, because one artifact can
make many templates. The verdict is evidence, not proof: whatever it says is provisional in the file.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .spikeglx import open_memmap

SECONDS = 20.0  # length of a window
MARGIN_SECONDS = 60.0  # the first and last window start / end this far from the file's ends
POSITIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
UNITS = 20  # the largest units of a window
MIN_SPIKES = 25  # a unit needs this many spikes in the window
LAGS = 300  # samples to each side
AT_ZERO = 3  # samples: a unit's largest average may sit this far from its spike times
HALF = 15  # samples of the template used to each side of its extremum
SMOOTH = 61  # samples: the running mean taken off the voltage
# Limits, from the lab's sortings (docs/ephys-timing.md): right pairs reach 0.6 to 1 of the units in every window, wrong ones at most 0.55, highest when
# sample 0 is only 5 samples off. A weak stretch of a right pair can fail too: the check then can't tell, and says no.
MIN_UNITS = 10
MIN_FRACTION = 0.6
SAME_MOMENT = 0.0003  # seconds: spikes this close are one event
MAX_SHARED = 0.5  # a unit with more of its spikes than this at another's moments isn't a second witness
MIN_SPREAD = 150.0  # um along the probe between a window's units, if the sites' positions are known
# The short checks from the file's first sample to its last.
CHECK_SECONDS, CHECK_EVERY = 1.0, 10.0
CHECK_UNITS = 40
MIN_EVENTS = 20  # fewer spikes than this can't tell
AGREES, DISAGREES = 5.0, 7.0  # standard errors of the average over a check's events: at the spike times, or elsewhere
# A check whose average peaks this few samples away doesn't fail the probe, but isn't evidence for it: spike shapes change for a while in right sortings too.
NEARLY = 10
LIMITS = (
    f"Every window needs {MIN_UNITS} units or more, with {MIN_FRACTION:.0%} of them at their spike times"
    f" and spread over {MIN_SPREAD:.0f} um or more of the probe, and no short check may put the spikes elsewhere."
)
METHOD = (
    f"In {len(POSITIONS)} windows of {SECONDS:.0f} s from start to end, the raw voltage at each of the window's {UNITS} largest units (with {MIN_SPIKES} spikes or more, one per channel, units that fire together counted once) is projected on the "
    f"unit's template and averaged at its spike times moved by every lag up to {LAGS} samples to each side. A unit counts if its largest average is within {AT_ZERO} samples of its spike times; by chance {(2 * AT_ZERO + 1) / (2 * LAGS + 1):.1%} do. "
    f"The same average over the spikes of up to {CHECK_UNITS} units together is checked for {CHECK_SECONDS:.0f} s out of every {CHECK_EVERY:.0f} s of the file. A shift that lasts less than {CHECK_EVERY:.0f} s, or of {AT_ZERO} samples or less, can go unseen; a passing one of up to {NEARLY} samples is only listed."
)


@dataclass(frozen=True)
class Window:
    start: int  # first sample
    stop: int
    units: int  # units tested
    found: int  # units whose largest average sits at their spike times
    lag: float  # median lag of the largest averages, samples
    strength: float  # median over units of the average at the spike times, in standard errors
    spread: float = float("nan")  # um between the outermost units' sites; NaN if the positions aren't known

    @property
    def fraction(self):
        return self.found / self.units if self.units else 0.0


@dataclass(frozen=True)
class Check:
    """A short stretch of the file, judged by all its large units' spikes together."""

    start: int
    stop: int
    events: int  # spikes used, those at the same moment counted once
    strength: float  # the average at the spike times, in standard errors
    lag: int  # where the average is largest, samples
    best: float  # the average there

    @property
    def result(self):
        if self.events < MIN_EVENTS:
            return "too few spikes to tell"
        if abs(self.lag) <= AT_ZERO and self.strength >= AGREES:
            return "at the spike times"
        if abs(self.lag) > NEARLY and self.best >= DISAGREES and self.best > 2 * self.strength:
            return "NOT at the spike times"
        if AT_ZERO < abs(self.lag) <= NEARLY and self.best >= DISAGREES:
            return f"within {NEARLY} samples of the spike times"
        return "too weak to tell"


def window_starts(n_samples, rate):
    """(first sample of each window, their length). A short file gets shorter windows, never fewer."""
    length = min(int(SECONDS * rate), n_samples // len(POSITIONS))
    margin = min(int(MARGIN_SECONDS * rate), (n_samples - len(POSITIONS) * length) // 2)
    room = n_samples - length - 2 * margin
    return [margin + int(round(p * room)) for p in POSITIONS], length


def _unit_table(templates, channels):
    """Per template: size, and its largest channel and shape there."""
    size = np.ptp(np.asarray(templates), axis=1)
    peak = size.argmax(axis=1)
    return size[np.arange(len(size)), peak], channels[peak], peak


def _voltage(raw, start, stop, neural, wanted, block=30000):
    """The wanted channels minus the median across channels and a running mean. Shape samples x wanted."""
    out = np.empty((stop - start, len(wanted)), dtype=np.float32)
    for at in range(start, stop, block):
        part = np.asarray(raw[at: min(at + block, stop)])[:, neural]
        middle = np.median(part[:, ::4], axis=1)
        out[at - start: at - start + len(part)] = part[:, wanted] - middle[:, None]
    kernel = np.ones(SMOOTH) / SMOOTH
    for i in range(out.shape[1]):
        out[:, i] -= np.convolve(out[:, i], kernel, "same")
    return out


def _independent(units, column, trains, together, most):
    """The first `most` of `units` (largest first) that are witnesses of their own: one per channel, and none that fires with one already taken."""
    taken, seen = [], set()
    for unit in units:
        if column[unit] in seen or any(max(np.mean(_near(trains[unit], trains[u], together)), np.mean(_near(trains[u], trains[unit], together))) > MAX_SHARED for u in taken):
            continue
        taken.append(unit)
        seen.add(column[unit])
        if len(taken) == most:
            break
    return taken


def _near(at, others, together):
    """Whether each of `at` has one of the sorted `others` within `together` samples."""
    i = np.searchsorted(others, at)
    before = np.abs(at - others[np.maximum(i - 1, 0)])
    return np.minimum(before, np.abs(others[np.minimum(i, others.size - 1)] - at)) <= together


class _Sorting:
    """Spikes in time order, and per template its size, its largest channel (the raw file's column) and its shape there."""

    def __init__(self, samples, names, templates, channels, positions, shift):
        self.samples = np.asarray(samples).ravel().astype(np.int64) + shift
        self.names = np.asarray(names).ravel().astype(np.int64)
        if np.any(np.diff(self.samples) < 0):
            order = np.argsort(self.samples, kind="stable")
            self.samples, self.names = self.samples[order], self.names[order]
        self.templates = templates
        self.size, self.column, self.peak = _unit_table(templates, channels)
        self.positions = None if positions is None else np.asarray(positions, dtype=np.float64)[self.peak]

    def trains(self, start, stop, fewest):
        """{unit: its spikes, from `start`}, largest unit first, of the units with `fewest` spikes or more between start and stop."""
        lo, hi = np.searchsorted(self.samples, [start, stop])
        here, which = self.samples[lo:hi] - start, self.names[lo:hi]
        counts = np.bincount(which, minlength=len(self.size))
        good = np.flatnonzero((counts >= fewest) & (self.size > 0))
        order = np.argsort(which, kind="stable")
        ends = np.cumsum(counts)
        return {int(u): here[order[ends[u] - counts[u]: ends[u]]] for u in good[np.argsort(-self.size[good], kind="stable")]}

    def match(self, voltage, unit):
        """The voltage of the unit's channel projected on its template, in standard deviations."""
        shape = np.asarray(self.templates[unit][:, self.peak[unit]], dtype=np.float64)
        top = int(np.abs(shape).argmax())
        shape = np.pad(shape, HALF)[top: top + 2 * HALF + 1]
        match = np.correlate(voltage.astype(np.float64), shape, "same")
        return (match - match.mean()) / (match.std() or 1.0)


def _at_lags(match, at):
    """The sum of `match` at the samples `at` moved by every lag."""
    return match[at[:, None] + np.arange(-LAGS, LAGS + 1)].sum(axis=0)


def raw_evidence(raw, n_samples, rate, spike_samples, spike_templates, templates, channels, n_neural, shift=0, positions=None):
    """(a Window per place in the file, a Check every CHECK_EVERY seconds). `raw` is samples x channels; `channels` maps a template's channel to the raw file's column.

    `positions` are the sites of the template's channels, in um. `shift` moves every spike, for testing that a wrong origin is caught."""
    sorting = _Sorting(spike_samples, spike_templates, templates, channels, positions, shift)
    together, edge, neural = max(1, int(SAME_MOMENT * rate)), LAGS + 2 * HALF, np.arange(n_neural)
    starts, length = window_starts(n_samples, rate)
    return [_window(raw, start, length, edge, neural, sorting, together) for start in starts], [_check(raw, start, stop, edge, neural, sorting, together) for start, stop in check_places(n_samples, rate)]


def _window(raw, start, length, edge, neural, sorting, together):
    trains = sorting.trains(start + edge, start + length - edge, MIN_SPIKES)
    good = _independent(trains, sorting.column, trains, together, UNITS)
    if not good:
        return Window(int(start), int(start + length), 0, 0, float("nan"), float("nan"))
    wanted, where = np.unique(sorting.column[good], return_inverse=True)
    voltage = _voltage(raw, int(start), int(start + length), neural, wanted)
    lags, strengths = [], []
    for unit, col in zip(good, where):
        at = trains[unit] + edge
        average = _at_lags(sorting.match(voltage[:, col], unit), at) / np.sqrt(at.size)
        lags.append(int(average.argmax()) - LAGS)
        strengths.append(average[LAGS - AT_ZERO: LAGS + AT_ZERO + 1].max())
    lags = np.array(lags)
    spread = float("nan") if sorting.positions is None else float(np.linalg.norm(np.ptp(sorting.positions[good], axis=0)))
    return Window(int(start), int(start + length), len(good), int((np.abs(lags) <= AT_ZERO).sum()), float(np.median(lags)), float(np.median(strengths)), spread)


def check_places(n_samples, rate):
    """(first sample, end) of every short check: one per CHECK_EVERY seconds, the first at the file's start and the last at its end."""
    length = int(CHECK_SECONDS * rate)
    if n_samples < length:
        return []
    n = int(np.ceil((n_samples - length) / (CHECK_EVERY * rate))) + 1
    return [(int(s), int(s) + length) for s in np.round(np.linspace(0, n_samples - length, n))]


def _check(raw, start, stop, edge, neural, sorting, together):
    trains = sorting.trains(start + edge, stop - edge, 1)
    seen, moments, used = set(), np.zeros(0, dtype=np.int64), {}
    for unit, at in trains.items():
        if sorting.column[unit] in seen:
            continue
        if moments.size:  # an event that several units share is one event
            at = at[~_near(at, moments, together)]
        if at.size:
            seen.add(sorting.column[unit])
            used[unit] = at
            moments = np.sort(np.concatenate([moments, at]))
        if len(used) == CHECK_UNITS:
            break
    if moments.size < MIN_EVENTS:
        return Check(start, stop, int(moments.size), float("nan"), 0, float("nan"))
    wanted, where = np.unique(sorting.column[list(used)], return_inverse=True)
    voltage = _voltage(raw, start, stop, neural, wanted)
    total = sum(_at_lags(sorting.match(voltage[:, col], unit), at + edge) for (unit, at), col in zip(used.items(), where)) / np.sqrt(moments.size)
    lag = int(total.argmax()) - LAGS
    return Check(start, stop, int(moments.size), float(total[LAGS - AT_ZERO: LAGS + AT_ZERO + 1].max()), lag, float(total.max()))


@dataclass(frozen=True)
class Verdict:
    """Whether the raw voltage shows that a sorting's sample 0 is the raw file's."""

    windows: tuple
    checks: tuple
    limits: str
    problems: tuple  # why not, one line per window or check that fails; empty if it holds

    @property
    def holds(self):
        return not self.problems

    @property
    def silent(self):
        """[first sample, end] of every stretch whose short checks can't tell, from the check before it to the one after it."""
        stretches, told = [], 0
        for check in self.checks:
            if check.result == "at the spike times":
                if stretches and stretches[-1][1] is None:
                    stretches[-1][1] = check.start
                told = check.stop
            elif not stretches or stretches[-1][1] is not None:
                stretches.append([told, None])
        if stretches and stretches[-1][1] is None:
            stretches[-1][1] = self.checks[-1].stop
        return stretches

    def __str__(self):
        said = ", ".join(f"{w.found} of {w.units}" for w in self.windows)
        agree = sum(c.result == "at the spike times" for c in self.checks)
        text = f"units whose averaged raw voltage peaks at their spike times, in {len(self.windows)} windows from start to end: {said}. {agree} of {len(self.checks)} short checks, one per {CHECK_EVERY:.0f} s, find the spikes at their own samples"
        if silent := self.silent:
            shown = ", ".join(f"{a} to {b}" for a, b in silent[:10])
            text += f"; the others can't tell, so nothing shows it for samples {shown}" + (f" and {len(silent) - 10} more stretches" if len(silent) > 10 else "")
        return text


def judge(windows, checks=()):
    """The Verdict on `raw_evidence`'s windows and checks: every window has to hold by itself, and no check may contradict it."""
    problems = []
    for i, w in enumerate(windows, start=1):
        where = f"window {i} (samples {w.start} to {w.stop})"
        if w.units < MIN_UNITS:
            problems.append(f"{where}: only {w.units} independent units have {MIN_SPIKES} spikes, too few to tell")
        elif w.fraction < MIN_FRACTION:
            problems.append(f"{where}: {w.found} of {w.units} units peak at their spike times, under {MIN_FRACTION:.0%}")
        elif w.spread < MIN_SPREAD:
            problems.append(f"{where}: its units sit within {w.spread:.0f} um of the probe, too close together to be independent")
    moved = [c for c in checks if c.result == "NOT at the spike times"]
    if moved:
        shown = ", ".join(f"{c.start} to {c.stop} (by {c.lag})" for c in moved[:10])
        problems.append(f"in {len(moved)} of {len(checks)} short checks the spikes fit the voltage better at other samples: {shown}" + (" and more" if len(moved) > 10 else ""))
    return Verdict(tuple(windows), tuple(checks), LIMITS, tuple(problems))


def check_raw_voltage(folder, stream, channels, shift=0):
    """`judge` a sorter folder against the raw AP file of `stream`. `channels` is raw_channels' saved column per sorter channel."""
    folder = Path(folder)
    positions = folder / "channel_positions.npy"
    return judge(*raw_evidence(
        open_memmap(stream), stream.n_samples, stream.rate, np.load(folder / "spike_times.npy", mmap_mode="r"), np.load(folder / "spike_templates.npy", mmap_mode="r"),
        np.load(folder / "templates.npy", mmap_mode="r"), np.asarray(channels), min(stream.n_channels, 384), shift, np.load(positions) if positions.exists() else None))
