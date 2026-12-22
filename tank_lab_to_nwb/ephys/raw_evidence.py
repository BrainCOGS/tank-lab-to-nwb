"""Do a sorting's spikes sit on the raw voltage of this recording, at their own samples, from start to end?

For a sorting that doesn't say which file it read. In a few short windows along the file, each large unit's raw voltage is
projected on that unit's template and averaged at its spike times shifted by every lag from -300 to 300 samples. On the file
that was sorted, the average is largest at lag 0. On another recording, or with a moved sample 0, it is largest anywhere.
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
# Limits, from the lab's sortings (docs/ephys-timing.md): right pairs reach 0.6 to 1 of the units in every window, wrong ones at most 0.4, or 0.45 when
# sample 0 is only 5 samples off. A weak stretch of a right pair can fail too: the check then can't tell, and says no.
MIN_UNITS = 10
MIN_FRACTION = 0.6
LIMITS = f"Every window needs {MIN_UNITS} units or more, with {MIN_FRACTION:.0%} of them at their spike times."
METHOD = (
    f"In {len(POSITIONS)} windows of {SECONDS:.0f} s from start to end, the raw voltage at each of the window's {UNITS} largest units (with {MIN_SPIKES} spikes or more) is projected on the "
    f"unit's template and averaged at its spike times moved by every lag up to {LAGS} samples to each side. A unit counts if its largest average is within {AT_ZERO} samples of its spike times; by chance {(2 * AT_ZERO + 1) / (2 * LAGS + 1):.1%} do."
)


@dataclass(frozen=True)
class Window:
    start: int  # first sample
    stop: int
    units: int  # units tested
    found: int  # units whose largest average sits at their spike times
    lag: float  # median lag of the largest averages, samples
    strength: float  # median over units of the average at the spike times, in standard errors

    @property
    def fraction(self):
        return self.found / self.units if self.units else 0.0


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


def raw_evidence(raw, n_samples, rate, spike_samples, spike_templates, templates, channels, n_neural, shift=0):
    """A Window per place in the file. `raw` is samples x channels; `channels` maps a template's channel to the raw file's column.

    `shift` moves every spike, for testing that a wrong origin is caught."""
    starts, length = window_starts(n_samples, rate)
    size, column, peak = _unit_table(templates, channels)
    spikes = np.asarray(spike_samples).ravel().astype(np.int64) + shift
    names = np.asarray(spike_templates).ravel().astype(np.int64)
    if np.any(np.diff(spikes) < 0):
        order = np.argsort(spikes, kind="stable")
        spikes, names = spikes[order], names[order]
    edge = LAGS + 2 * HALF
    result = []
    for start in starts:
        lo, hi = np.searchsorted(spikes, [start + edge, start + length - edge])
        here, which = spikes[lo:hi] - start, names[lo:hi]
        counts = np.bincount(which, minlength=len(size))
        good = np.flatnonzero((counts >= MIN_SPIKES) & (size > 0))
        good = good[np.argsort(-size[good], kind="stable")][:UNITS]
        if not good.size:
            result.append(Window(int(start), int(start + length), 0, 0, float("nan"), float("nan")))
            continue
        wanted, where = np.unique(column[good], return_inverse=True)
        voltage = _voltage(raw, int(start), int(start + length), np.arange(n_neural), wanted)
        lags, strengths = [], []
        for unit, col in zip(good, where):
            shape = np.asarray(templates[unit][:, peak[unit]], dtype=np.float64)
            top = int(np.abs(shape).argmax())
            shape = np.pad(shape, HALF)[top: top + 2 * HALF + 1]
            match = np.correlate(voltage[:, col].astype(np.float64), shape, "same")
            match = (match - match.mean()) / (match.std() or 1.0)
            at = here[which == unit]
            average = np.array([match[at + lag].mean() for lag in range(-LAGS, LAGS + 1)]) * np.sqrt(at.size)
            lags.append(int(average.argmax()) - LAGS)
            strengths.append(average[LAGS - AT_ZERO: LAGS + AT_ZERO + 1].max())
        lags = np.array(lags)
        result.append(Window(int(start), int(start + length), len(good), int((np.abs(lags) <= AT_ZERO).sum()), float(np.median(lags)), float(np.median(strengths))))
    return result


@dataclass(frozen=True)
class Verdict:
    """Whether the raw voltage shows that a sorting's sample 0 is the raw file's."""

    windows: tuple
    limits: str
    problems: tuple  # why not, one line per window that fails; empty if it holds

    @property
    def holds(self):
        return not self.problems

    def __str__(self):
        said = ", ".join(f"{w.found} of {w.units}" for w in self.windows)
        return f"units whose averaged raw voltage peaks at their spike times, in {len(self.windows)} windows from start to end: {said}"


def judge(windows):
    """The Verdict on `raw_evidence`'s windows: every one of them has to hold by itself."""
    problems = []
    for i, w in enumerate(windows, start=1):
        where = f"window {i} (samples {w.start} to {w.stop})"
        if w.units < MIN_UNITS:
            problems.append(f"{where}: only {w.units} units have {MIN_SPIKES} spikes, too few to tell")
        elif w.fraction < MIN_FRACTION:
            problems.append(f"{where}: {w.found} of {w.units} units peak at their spike times, under {MIN_FRACTION:.0%}")
    return Verdict(tuple(windows), LIMITS, tuple(problems))


def check_raw_voltage(folder, stream, channels, shift=0):
    """`judge` a sorter folder against the raw AP file of `stream`. `channels` is raw_channels' saved column per sorter channel."""
    folder = Path(folder)
    windows = raw_evidence(
        open_memmap(stream), stream.n_samples, stream.rate, np.load(folder / "spike_times.npy", mmap_mode="r"), np.load(folder / "spike_templates.npy", mmap_mode="r"),
        np.load(folder / "templates.npy", mmap_mode="r"), np.asarray(channels), min(stream.n_channels, 384), shift)
    return judge(windows)
