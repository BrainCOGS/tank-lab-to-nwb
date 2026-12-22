"""Read one ephys session's sync files and behavior log, and build its clock. No DB is needed. See docs/ephys-timing.md.

Libraries do the reading where they read correctly:

- The NIDQ or OneBox digital word comes from SpikeInterface's SpikeGLX reader (neo), which returns the saved int16 word
  as is. `read_sync_word` checks it against a direct read of the same channel on the first and last million samples.
- A OneBox that saves no digital word (Ryan Cho's rig: `snsXaDwSy=12,0,1`) carries the trial and iteration TTLs on its
  analog inputs XA1 and XA2. `read_behavior_lines` reads them the same way and thresholds them at half the positive
  input range, as U19's `load_trial_iteration_signals` does; `BehaviorLines` overrides the source, channels and threshold.
- A probe's SY word comes from SpikeInterface's `<stream>-SYNC` stream, read in short windows.
- The geometry comes from neuroconv and probeinterface (`probe.py`).

The hand-written `spikeglx.py` is kept for the meta checks and for that cross-check, so a disagreement with the DB can't
come from the reader unnoticed.

Decoding the lines into the pipeline's vectors and fitting each probe's clock to the sync stream are `u19_alignment.ephys`
(the U19 repo's `packages/u19-alignment`), the code U19's BehaviorSync runs too. What stays here is reading the files and
putting the result into the NWB file.
"""

import re
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path

import numpy as np

from u19_alignment.ephys import pulses
from u19_alignment.ephys.clock import (
    ITERATION_TIME,
    PROBE_CLOCK,
    EphysClock,
    behavior_timestamps,
    identity_sync,
    iteration_edges,
    iteration_times,
    probe_sync,
)

from ..corrections import AFTER_BEHAVIOR, ESTIMATED, Correction
from ..virmen.interface import aligned_session
from ..virmen.loader import load_log, ran_trials, records
from ..virmen.session import normalize_log
from . import spikeglx as sg
from .counter_order import COUNTS, CounterOrderError, counter_writes, fill_gaps, restore_order
from .pulse_gaps import PulseGapError, match_pulses

# Pipeline rule (BehaviorSync.make): before this date the iteration count is a digital word, which U19 no longer supports.
DIGITAL_WORD_SYNC_BEFORE = "2021-06-01"
CROSS_CHECK_SAMPLES = 1_000_000
LINE_SOURCES = ("digital", "analog")
# U19 load_trial_iteration_signals: OneBox analog TTLs, (trial, iteration) as saved XA indices.
ONEBOX_ANALOG_CHANNELS = (1, 2)
ONE_PULSE_EACH = 0.7  # a line with fewer rises per logged iteration isn't one pulse per iteration; a counter's bit 0 has 0.5


class SessionSyncError(ValueError):
    """The session's sync can't be built, for a reason stated in the message."""


def saved_trials(log):
    """Each saved trial's (start, per-iteration times) on the elapsed clock, in session order, as the pipeline fetches them."""
    out = []
    for block in records(log["block"]):
        # Not the never-run slots after a block's last trial, which the NWB trials table leaves out too.
        for trial in ran_trials(block):
            out.append((float(np.asarray(trial["start"]).item()), np.asarray(trial["time"], dtype="float64").ravel()))
    return out


def behavior_time_vector(trials):
    """The trials' times as the pipeline's `behavior_time`: an object array of (iterations, 1) float arrays."""
    out = np.empty(len(trials), dtype=object)
    for i, (_, times) in enumerate(trials):
        out[i] = np.asarray(times, dtype=np.float32).reshape(-1, 1)
    return out


def _neo_stream_id(stream):
    return "nidq" if stream.kind == "nidq" else re.sub(r"^.*\.(obx\d+)\.obx\.bin$", r"\1", stream.bin_path.name)



def read_sync_word(stream, word=0):
    """The digital word of a NIDQ or OneBox file, through SpikeInterface, checked against a direct read."""
    import spikeinterface.extractors as se

    channel = sg.digital_channel(stream, word)
    try:
        recording = se.read_spikeglx(sg.isolated_stream_folder(stream.bin_path), stream_id=_neo_stream_id(stream))
    except Exception as error:  # noqa: BLE001
        raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface can't read the {stream.kind} stream: {error}") from error
    # By name: neo puts a OneBox's SY word in a stream of its own, so positions shift.
    name = f"{_neo_stream_id(stream)}#XD{word}"
    if name not in set(recording.get_channel_ids()) or recording.get_num_samples() != stream.n_samples:
        raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface has no channel {name} or sees {recording.get_num_samples()} samples; the meta says {stream.n_samples}")
    traces = _read_column(recording, name, stream.n_samples)
    if traces.dtype != np.int16:
        raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface returned the digital word as {traces.dtype}, not int16")
    for start in (0, max(0, stream.n_samples - CROSS_CHECK_SAMPLES)):
        direct = sg.read_channel(stream, channel, start, start + CROSS_CHECK_SAMPLES)
        if not np.array_equal(direct, traces[start : start + direct.size]):
            raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface's digital word differs from the file's bytes near sample {start}")
    return traces


@dataclass(frozen=True)
class BehaviorLines:
    """Where the sync file carries ViRMEn's trial and iteration pulses. Each None is chosen as U19 chooses it.

    `source` is "digital" (bits of digital word 0) or "analog" (XA inputs of a OneBox or NIDQ, thresholded). By default a
    OneBox that saves no digital word is analog, everything else digital, as U19 chooses; a NIDQ is read analog only when
    asked (Ryan Cho's Rig1 NIDQ has its TTLs on XA1 and XA2 and a silent digital word). `channels` is (trial,
    iteration): bits of the word for digital, XA indices for analog (default XA1, XA2). `threshold_volts` is the analog
    TTL threshold (default half of obAiRangeMax or niAiRangeMax).
    """

    source: str | None = None
    channels: tuple | None = None
    threshold_volts: float | None = None

    def __post_init__(self):
        if self.source is not None and self.source not in LINE_SOURCES:
            raise ValueError(f"behavior line source must be one of {LINE_SOURCES}, not {self.source!r}")
        if self.channels is not None:
            channels = tuple(int(c) for c in self.channels)
            if len(channels) != 2 or channels[0] == channels[1] or min(channels) < 0:
                raise ValueError(f"behavior line channels must be two distinct (trial, iteration) numbers, not {self.channels!r}")
            object.__setattr__(self, "channels", channels)
        if self.threshold_volts is not None and self.source == "digital":
            raise ValueError("threshold_volts only applies to analog behavior lines")

    @classmethod
    def of(cls, value):
        """None, a BehaviorLines, or a dict of its fields."""
        if value is None:
            return cls()
        return value if isinstance(value, cls) else cls(**value)


def _analog_counts(stream, lines):
    """The int16 count an analog TTL must exceed, and the volts it stands for."""
    range_max, max_int, key = sg.analog_range(stream)
    volts = range_max / 2 if lines.threshold_volts is None else float(lines.threshold_volts)
    if not 0 < volts < range_max:
        raise sg.SpikeGLXError(f"{stream.bin_path}: an analog TTL threshold must be between 0 and {key} ({range_max} V), not {volts} V")
    return volts * max_int / range_max, volts


def read_behavior_lines(stream, lines=None):
    """(trial line, iteration line, digital word or None, how) of a NIDQ or OneBox file, as 0/1 uint8 arrays.

    `lines` is a BehaviorLines (or a dict of its fields). `how` says which channels were read and why, for the file. The
    word is returned when it was read, so the NIDQ's sync wave can be taken from it without a second read.
    """
    lines = BehaviorLines.of(lines)
    if stream.kind == "nidq":
        _, _, n_xa, n_words = sg.counts(stream.meta, "snsMnMaXaDw")
    elif stream.kind == "obx":
        n_xa, n_words, _ = sg.counts(stream.meta, "snsXaDwSy")
    else:
        raise sg.SpikeGLXError(f"{stream.bin_path}: a {stream.kind} file carries no behavior lines")
    key = "snsMnMaXaDw" if stream.kind == "nidq" else "snsXaDwSy"
    source = lines.source
    if source is None:
        source = "analog" if stream.kind == "obx" and not n_words else "digital"
        why = [f"source automatic: {key}={stream.meta[key]}" + (", a OneBox with no digital word, so its TTLs are on analog inputs" if source == "analog" else ", the digital word")]
    else:
        why = ["source asked for"]
    why.append("channels asked for" if lines.channels is not None else "default channels")
    if lines.threshold_volts is not None:
        why.append("threshold asked for")
    why = "; ".join(why)
    if source == "analog":
        trial, iteration = lines.channels or ONEBOX_ANALOG_CHANNELS
        if max(trial, iteration) >= n_xa:
            raise sg.SpikeGLXError(f"{stream.bin_path}: no XA{max(trial, iteration)}; the file saves {n_xa} analog inputs ({key}={stream.meta[key]})")
        threshold, volts = _analog_counts(stream, lines)
        traces = read_analog_channels(stream, (trial, iteration))
        trial_line, iteration_line = (np.greater(column, threshold).astype(np.uint8) for column in traces)
        del traces
        how = dict(source="analog", trial=f"XA{trial}", iteration=f"XA{iteration}", threshold_volts=volts, threshold_counts=threshold, chosen=why)
        return trial_line, iteration_line, None, how
    if not n_words:
        raise sg.SpikeGLXError(f"{stream.bin_path}: no digital word saved ({key}={stream.meta[key]}); a OneBox like this one carries its TTLs on analog inputs (source 'analog')")
    word = read_sync_word(stream)
    trial_line, iteration_line = pulses.pipeline_lines(word, stream.kind, stream.rate, stream.meta["fileTimeSecs"], lines.channels)
    if lines.channels is not None:
        bits = lines.channels
    elif stream.kind == "nidq":
        bits = (1, 2)
    else:
        # pulses.pipeline_lines takes the busier of bits 0 and 1 as the iteration line. Its lines can end a sample before the
        # word does, because rate * fileTimeSecs is rounded down.
        bits = (0, 1) if np.array_equal(trial_line, pulses.digital_line(word[: trial_line.size], 0)) else (1, 0)
    how = dict(source="digital", trial=f"XD0 bit {bits[0]}", iteration=f"XD0 bit {bits[1]}", threshold_volts=None, threshold_counts=None, chosen=why)
    return trial_line, iteration_line, word, how


def read_analog_channels(stream, channels):
    """XA inputs (by XA index) of a OneBox or NIDQ file as int16, through SpikeInterface, checked against a direct read."""
    import spikeinterface.extractors as se

    stream_id = _neo_stream_id(stream)
    try:
        recording = se.read_spikeglx(sg.isolated_stream_folder(stream.bin_path), stream_id=stream_id)
    except Exception as error:  # noqa: BLE001
        raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface can't read the {stream.kind} stream: {error}") from error
    names = [f"{stream_id}#XA{channel}" for channel in channels]
    missing = sorted(set(names) - set(recording.get_channel_ids()))
    if missing or recording.get_num_samples() != stream.n_samples:
        raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface has no channel {', '.join(missing) or names} or sees {recording.get_num_samples()} samples; the meta says {stream.n_samples}")
    traces = _read_columns(recording, names, stream.n_samples)
    if traces.dtype != np.int16:
        raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface returned the analog inputs as {traces.dtype}, not int16")
    for column, channel in zip(traces, channels, strict=True):
        for start in (0, max(0, stream.n_samples - CROSS_CHECK_SAMPLES)):
            direct = sg.read_channel(stream, sg.analog_channel(stream, channel), start, start + CROSS_CHECK_SAMPLES)
            if not np.array_equal(direct, column[start : start + direct.size]):
                raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface's XA{channel} differs from the file's bytes near sample {start}")
    return traces


def read_probe_sync_edges(ap_bin, windows):
    """Rising edges of bit 6 of a probe's SY word, through SpikeInterface's SYNC stream, in the given sample windows."""
    import spikeinterface.extractors as se

    name = Path(ap_bin).name
    probe = re.search(r"\.(imec\d+)\.ap\.bin$", name)[1]
    recording = se.read_spikeglx(sg.isolated_stream_folder(ap_bin), stream_id=f"{probe}.ap-SYNC")
    edges = []
    for start, stop in windows:
        word = recording.get_traces(start_frame=start, end_frame=stop, return_in_uV=False).ravel()
        edges.append(sg.rising_edges(sg.bit(word, sg.SY_SYNC_BIT)) + start)
    return np.unique(np.concatenate(edges)).astype(np.int64)


@dataclass(frozen=True)
class ProbeCut:
    """Where a probe's AP file stops being used, because it is damaged from there on."""

    sample: int  # first sample left out
    reason: str


def _checked_cuts(cuts, streams):
    """`probe_cuts` as {probe: ProbeCut}, each inside its AP file and with a reason."""
    checked = {}
    for name, cut in (cuts or {}).items():
        cut = cut if isinstance(cut, ProbeCut) else ProbeCut(int(cut[0]), str(cut[1]))
        if name not in streams:
            raise SessionSyncError(f"a cut was given for {name}, which isn't one of the session's probes ({', '.join(sorted(streams))})")
        if not 0 < cut.sample < streams[name].n_samples:
            raise SessionSyncError(f"{name}: a cut at sample {cut.sample} isn't inside {streams[name].bin_path.name} ({streams[name].n_samples} samples)")
        if not cut.reason.strip():
            raise SessionSyncError(f"{name}: a cut needs a reason, which the file records")
        checked[name] = cut
    return checked


@dataclass(frozen=True)
class PulseLine:
    """A one-pulse-per-iteration line matched to the log (pulse_gaps.py)."""

    match: object  # PulseMatch
    rises: np.ndarray  # every pulse's rise
    starts: np.ndarray  # the pipeline's index of each trial pulse
    counts: list  # logged iterations per trial
    rate: float

    @property
    def clean(self):
        """Every logged iteration has its own pulse, and nothing else fits nearly as well."""
        return not self.match.missing.any() and not self.match.uncertain.any()

    @property
    def unlogged(self):
        """The rises of the last pulses, which belong to no logged iteration."""
        return self.rises[self.rises.size - self.match.unlogged :]

    @property
    def vectors(self):
        """(indices, edges, match), the first two per trial as the pipeline and `iteration_edges` give them."""
        edges = np.where(self.match.missing, -1, self.rises[self.match.pulse])
        # As the pipeline stores them: the sample before each edge, and the trial pulse for a trial's first iteration.
        indices = np.rint(self.match.seconds * self.rate + 0.5).astype(np.int64) - 1
        ends = np.cumsum(self.counts)
        indices[ends - self.counts] = self.starts
        return np.split(indices, ends[:-1]), np.split(edges, ends[:-1]), self.match


def _match_pulse_line(trial_line, iteration_line, rate, trials, may_end_early):
    """The PulseLine of a line with one pulse per iteration, or None if it isn't one (ViRMEn's counter, whose bit 0 rises
    every other iteration) or the trial pulses don't match the log, which the pipeline's own checks deal with.

    With `may_end_early` the last pulses may be past the end of the log. Raises PulseGapError if the pulses can't be matched.
    """
    counts = [np.size(times) for _, times in trials]
    starts, _ = pulses.get_idx_trial_start(trial_line)
    rises = pulses.rising_edges(iteration_line)
    if starts.size != len(counts) or rises.size < ONE_PULSE_EACH * sum(counts):
        return None
    found = [e.size for e in pulses.pulse_iteration_edges(trial_line, iteration_line, rate, counts)]
    falls = pulses.rising_edges(1 - np.asarray(iteration_line))
    falls = falls[falls > rises[0]]
    if falls.size < rises.size:
        falls = np.append(falls, len(iteration_line))  # still high when the recording stops
    seconds = [(samples - 0.5) / rate for samples in (rises, falls, starts + 1)]
    match = match_pulses([start + times for start, times in trials], *seconds, found, len(iteration_line) / rate, may_end_early)
    return PulseLine(match, rises, starts, counts, rate)


def _match_out_of_order(trial_line, counter, rate, trials):
    """Match a NIDQ's counter writes to the log when some are out of order: (indices, edges, PulseMatch), as above."""
    starts, _ = pulses.get_idx_trial_start(trial_line)
    match, edge = restore_order(*counter_writes(counter, rate), starts + 1, [start + times for start, times in trials], rate)
    first_lag, later_lag = pulses.pipeline_index_lag("counter_bit0", rate)
    ends = np.cumsum([times.size for _, times in trials])
    indices = edge - later_lag
    indices[ends - [times.size for _, times in trials]] = starts + 1 - first_lag
    return np.split(indices, ends[:-1]), np.split(edge, ends[:-1]), match


def _match_counter_gaps(trial_line, counter, rate, trials):
    """Match a NIDQ's counter writes to the log by all six bits: (indices, edges, PulseMatch), or None if every iteration
    has its own write, with no doubt about the last."""
    starts, _ = pulses.get_idx_trial_start(trial_line)
    match, edge = fill_gaps(*counter_writes(counter, rate), starts + 1, [start + times for start, times in trials], rate, counter.size / rate)
    if not match.missing.any() and not match.uncertain.any():
        return None
    first_lag, later_lag = pulses.pipeline_index_lag("counter_bit0", rate)
    ends = np.cumsum([times.size for _, times in trials])
    indices = np.rint(match.seconds * rate + 0.5).astype(np.int64) - later_lag
    indices[ends - [times.size for _, times in trials]] = starts + 1 - first_lag
    return np.split(indices, ends[:-1]), np.split(edge, ends[:-1]), match


def _counter_gap_correction(match, counts):
    n, error = int(match.missing.sum()), match.possible_error
    return Correction(
        f"{n} of {match.missing.size} logged iterations have no write of ViRMEn's iteration counter in the NIDQ recording, and their times are estimates, not measurements, "
        "from ViRMEn's logged times and the usual delay to the write. The counter's value names the iteration, so it says which ones are missing, provided every value was recorded as sent. Every recorded write keeps its measured time. "
        f"Possible error: median {np.median(error[match.missing]) * 1e3:.1f} ms, at most {error.max() * 1e3:.1f} ms (time_source and possible_error in ephys_iteration_edges). "
        f"Estimated: {_listed(match.missing, counts)}"
        + (f". The session's last value, a 0, came late, so it may be ViRMEn clearing the counter and not an iteration's own; uncertain: {_listed(match.uncertain, counts)}" if match.uncertain.any() else ""),
        f"{n} iterations",
        "the counter skips these values, or stops before the log does. Every trial has its own pulse, and every recorded write follows the log",
    )


def _doubt_correction(match, counts):
    n = int(match.uncertain.sum())
    return Correction(
        f"no iteration lacks its pulse, but {n} of {match.missing.size} are uncertain: another reading of the recording fits nearly as well. All keep the measured time that fits best. "
        f"Possible error: at most {match.possible_error.max() * 1e3:.1f} ms (uncertain and possible_error in ephys_iteration_edges). Uncertain: {_listed(match.uncertain, counts)}",
        f"{n} iterations",
        "a pulse or counter value was too late to say for certain which iteration sent it, or whether ViRMEn sent it while it was shutting down",
    )


def _order_correction(match, counts):
    n, error = int(match.uncertain.sum()), match.possible_error
    return Correction(
        f"ViRMEn's iteration counter was recorded once per logged iteration, but in {len(match.trials)} trials some values are out of order. "
        f"Each iteration keeps the time of a measured change of the counter's lines, taken in order: the nth change is the nth iteration. "
        f"The {n} iterations in the stretches out of order are uncertain: their writes waited in a queue, so the iteration can be earlier than its change, or its own value was written at another. "
        f"Possible error: median {np.median(error[match.uncertain]) * 1e3:.1f} ms, at most {error.max() * 1e3:.1f} ms (uncertain and possible_error in ephys_iteration_edges). "
        f"Uncertain: {_listed(match.uncertain, counts)}",
        f"{n} iterations",
        "every counter value of these trials was recorded exactly once, so nothing is missing; ViRMEn sends each value from a thread of its own, and held-up threads don't always write in order",
    )


def _listed(missing, counts):
    """'trial 3: 14, 20-22; trial 9: 1' for the flagged iterations of a session, counted from 1."""
    out = []
    for trial, flags in enumerate(np.split(missing, np.cumsum(counts)[:-1]), start=1):
        at = np.flatnonzero(flags) + 1
        if at.size:
            runs = np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)
            out.append(f"trial {trial}: " + ", ".join(str(r[0]) if r.size == 1 else f"{r[0]}-{r[-1]}" for r in runs))
    return "; ".join(out)


def _gap_correction(match, counts):
    n, error = int(match.missing.sum()), match.possible_error
    from_trial = int(match.from_trial_pulse.sum())
    return Correction(
        f"{n} of {match.missing.size} logged iterations have no pulse in the OneBox recording, and their times are estimates, not measurements: "
        f"{n - from_trial} from ViRMEn's logged times and the measured pulses around them, {from_trial} (a trial's first) from the trial's own pulse. "
        f"Possible error: median {np.median(error[match.missing]) * 1e3:.1f} ms, at most {error[match.missing].max() * 1e3:.1f} ms. Every recorded pulse keeps its measured time. "
        f"{int(match.uncertain.sum())} iterations, estimated or not, are uncertain: another placement of the gap fits nearly as well. "
        "ephys_iteration_edges says which are which (time_source, uncertain, possible_error). "
        f"Estimated: {_listed(match.missing, counts)}",
        f"{n} iterations",
        "the rig lost these pulses, because its writes to the line were held up and pulses ran into each other. Every trial has its own pulse, and every recorded pulse follows the log",
        ESTIMATED,
    )


@dataclass(frozen=True)
class SessionSync:
    """A session's clock, its behavior on that clock, and everything that shows how they were found."""

    clock: EphysClock
    session: object  # the normalized behavior session, its times moved onto the recording's clock
    sync_stream: sg.Stream
    probe_streams: dict  # name -> Stream of the raw AP file
    pipeline: pulses.PipelineSync
    vectors: str  # which pipeline vectors timed the iterations: "regular", "fixed", "estimated_gaps", "restored_order" or "virmen_borrowed"
    iteration_time: str
    iteration_idx_vector: np.ndarray  # the vectors used, per trial
    edges: list  # per trial, the edge sample of each iteration, -1 if there's none at the index
    iteration_seconds: list  # per trial, each iteration's time in the file
    trials: list
    probe_edges: dict = field(default_factory=dict)
    shift_microseconds: int = 0
    recording_start: object = None  # the sync file's fileCreateTime: when its first sample was taken, to the second
    lines: dict = field(default_factory=dict)  # which channels carried the trial and iteration pulses, and why (read_behavior_lines)
    probe_cuts: dict = field(default_factory=dict)  # name -> ProbeCut, for a probe used only up to a sample
    # The PulseMatch, if iterations without a pulse were estimated (vectors "estimated_gaps") or counter values out of
    # order were put back (vectors "restored_order").
    match: object = None

    @property
    def lag_seconds(self):
        first, later = pulses.pipeline_index_lag(self.pipeline.mode, self.sync_stream.rate)
        return first / self.sync_stream.rate, later / self.sync_stream.rate

    def iteration_seconds_on_probe(self, probe):
        """Per trial, each iteration's time on a probe's own clock: seconds since its AP file's first sample, by
        sample / imSampRate, through the inverse of the probe's sync map. What a spike_times.npy sample over that rate
        should be compared with."""
        return [self.on_probe(probe, np.asarray(t, dtype="float64") - self.clock.shift) for t in self.iteration_seconds]

    def on_probe(self, probe, sync_seconds):
        """Sync-stream seconds on a probe's own clock, NaN from the probe's cut on: its clock isn't known there."""
        seconds = self.clock.probes[probe].to_probe(sync_seconds)
        return np.where(seconds < self.used_samples(probe) / self.clock.probe_rates[probe], seconds, np.nan) if probe in self.probe_cuts else seconds

    def used_samples(self, probe):
        """How many samples of a probe's AP file are used: all, or those before its cut."""
        return self.probe_cuts[probe].sample if probe in self.probe_cuts else self.probe_streams[probe].n_samples


def recording_start_time(stream):
    """The wall-clock time of the sync file's first sample, from its fileCreateTime, on the rig's clock in Eastern time."""
    from datetime import datetime

    from ..virmen.timebase import EASTERN

    return datetime.fromisoformat(stream.meta["fileCreateTime"]).replace(tzinfo=EASTERN)


def _frame_times(session):
    """The behavior's time of every logged frame (iteration): its longest series, the one on the "all" clock."""
    found = next((s.timestamps for s in session.series if s.clock == "all"), None)
    if found is None:
        raise SessionSyncError(f"{session.file}: the log has no per-iteration series to align")
    return np.asarray(found, dtype="float64")


def build_session_sync(
    session_folder,
    log_path,
    probes=None,
    sync_bin=None,
    every_seconds=30.0,
    session_date=None,
    file=None,
    probe_clock=PROBE_CLOCK,
    iteration_time=ITERATION_TIME,
    allow_virmen_borrowed=False,
    behavior_lines=None,
    probe_cuts=None,
    round_float32=None,
    drop_unlogged_pulses=True,
    estimate_missing_pulses=True,
    restore_counter_order=False,
):
    """Build the clock of one session from its raw folder and behavior log, by the lab's rule. See docs/ephys-timing.md.

    `log_path` is a path or an already decoded log; `file` names the log in the NWB file when it's decoded. `probes`
    limits the probes synced. When the pipeline's pulse matching fails (regular and fixed status 0), the session is
    refused unless `allow_virmen_borrowed`, which times iterations by the ViRMEn-borrowed vectors and says so in the file.
    `behavior_lines` (a BehaviorLines or a dict of its fields) says where the trial and iteration pulses are, when the
    default (U19's choice from the meta file) is wrong for the rig.

    Three corrections are off by default. `restore_counter_order` lets a NIDQ session through whose counter was written
    once per iteration but with values out of order, and flags the iterations that makes uncertain. `probe_cuts`, {probe: (sample, reason)}, uses a probe damaged near its
    end only before that sample: later sync edges and spikes are left out, and later iterations have no time on that probe.
    `round_float32` is normalize_log's.
    The end of behavior is the end of the session: if the log stops before the recording does, the last trial's pulses
    after its last logged iteration are left out and noted, provided every other pulse matches the log. Pulses are matched
    by time, to the log and to each trial's own pulse, even where the counts agree: a pulse lost and one unlogged leave the count right.
    `drop_unlogged_pulses=False` refuses such a session instead.
    A OneBox loses some iteration pulses. When every trial has its pulse, the iterations without one get an estimated
    time and are flagged; `estimate_missing_pulses=False` refuses such a session instead. The same holds
    for a NIDQ that records ViRMEn's iteration counter, whose values say which iterations are missing. A NIDQ with one
    pulse per iteration is never estimated. All six bits of a counter are compared with the log, whatever its bit 0 says.
    """
    session_folder = Path(session_folder)
    if isinstance(log_path, (str, Path)):
        file = file or Path(log_path)
        log = load_log(log_path)
    else:
        log, log_path = log_path, file or "log"
    session = normalize_log(log, file=file, round_float32=round_float32)
    if session_date is not None and str(session_date) < DIGITAL_WORD_SYNC_BEFORE:
        raise SessionSyncError(f"{session_folder}: recorded {session_date}, before {DIGITAL_WORD_SYNC_BEFORE}, when the sync used a digital-word frame counter. U19 refuses these sessions too ('Old sessions < 2022 not suported anymore'), and so does this converter.")
    sync_stream = sg.open_stream(sync_bin or sg.find_sync_stream(session_folder))
    trial_line, iteration_line, word, lines = read_behavior_lines(sync_stream, behavior_lines)
    # A OneBox's sync wave is in its SY word, read later; the digital word isn't needed after this.
    sync_edges = _nidq_sync_edges(sync_stream, word) if sync_stream.kind == "nidq" else None
    counter = None
    if sync_stream.kind == "nidq" and lines["source"] == "digital":
        counter = ((word >> int(lines["iteration"].rsplit(" ", 1)[1])) & (COUNTS - 1)).astype(np.uint8)
    del word
    trials = saved_trials(log)
    if not trials:
        raise SessionSyncError(f"{log_path}: no saved trials")
    unlogged, gaps, line, unmatched = np.zeros(0, dtype=np.int64), None, None, None
    try:
        try:
            line = _match_pulse_line(trial_line, iteration_line, sync_stream.rate, trials, drop_unlogged_pulses)
        except PulseGapError as error:
            unmatched = str(error)
        if line is not None and line.unlogged.size:
            unlogged = line.unlogged
            iteration_line = np.array(iteration_line)
            iteration_line[unlogged[0] :] = 0
        result = pulses.pipeline_sync(trial_line, iteration_line, sync_stream.rate, behavior_time_vector(trials))
    except (IndexError, ValueError) as error:
        n_pulses = pulses.get_idx_trial_start(trial_line)[0].size
        if n_pulses == 0:
            why = f"the trial line ({lines['trial']}) has no pulse at all, so it carries no trial signal in this file: name the channels that do (behavior_lines, --line-channels; --line-source analog for TTLs on XA inputs, as on a NIDQ wired like Ryan Cho's Rig1), or the rig didn't record them"
        elif n_pulses < len(trials):
            why = f"the sync file has {n_pulses} trial pulses and the log {len(trials)} saved trials, so the log isn't the one this recording synced (or holds blocks the recording missed)"
        else:
            why = "are the trial and iteration lines wired as the pipeline expects?"
        read = f"trial {lines['trial']}, iteration {lines['iteration']}; {lines['chosen']}"
        raise SessionSyncError(f"{sync_stream.bin_path}: the pipeline's iteration detection failed on these lines ({read}): {type(error).__name__}: {error}; {why}") from error
    counts_match = [np.size(v) for v in result.iteration_idx_vector] == [times.size for _, times in trials]
    regular, vectors = result.regular_sync_status == 1 and counts_match, "estimated_gaps"
    if result.mode == "pulse_signal" and (unmatched or line is not None and not line.clean):
        # Only a OneBox's missing pulses are estimated. Where nothing is missing, a doubt about a pulse is only flagged.
        if line is not None and (sync_stream.kind == "obx" and estimate_missing_pulses or not line.match.missing.any()):
            gaps = line.vectors
        elif not allow_virmen_borrowed and (regular or sync_stream.kind == "obx" and estimate_missing_pulses):
            why = unmatched or f"iterations {_listed(line.match.missing, line.counts)} have no pulse, and as many pulses belong to other iterations or to none in the log"
            raise SessionSyncError(f"{sync_stream.bin_path}: the iteration pulses can't be matched to the log: {why}")
        regular = False
    if counter is not None and result.mode == "counter_bit0" and np.any(counter > 1):
        # Bit 0 alone doesn't show values that are out of order with the same parity, so all six bits are always compared.
        refused = []
        for wanted, label, resolve in ((estimate_missing_pulses or regular, vectors, _match_counter_gaps), (restore_counter_order, "restored_order", _match_out_of_order)):
            if not wanted:
                continue
            try:
                gaps = resolve(trial_line, counter, sync_stream.rate, trials)
                if gaps is not None and gaps[2].missing.any() and not estimate_missing_pulses:
                    gaps = None
                    raise CounterOrderError("some iterations have no write")
                vectors, refused = label, []
                break
            except CounterOrderError as error:
                refused.append(str(error))
        if refused and not allow_virmen_borrowed:
            hint = "" if restore_counter_order else ". If its values are only out of order, --restore-counter-order puts them back"
            fails = "bit 0 of the iteration counter changes as often as it should, but its six bits don't follow the log" if regular else "the pipeline's pulse matching fails, and the iteration counter doesn't settle it"
            raise SessionSyncError(f"{sync_stream.bin_path}: {fails}: {'; '.join(refused)}{hint}. allow_virmen_borrowed=True (--allow-virmen-borrowed) converts with ViRMEn's logged times instead, at lower accuracy; the file then says so.")
        regular = regular and not refused
    del counter
    if gaps is not None:
        if iteration_time != "edge":
            raise SessionSyncError(f"{sync_stream.bin_path}: iteration pulses are missing, out of order or in doubt. That is resolved only with iteration_time 'edge', not {iteration_time!r}")
        indices = gaps[0]
    elif regular or result.fixed_sync_status == 1:
        vectors, indices = ("regular" if regular else "fixed"), result.iteration_idx_vector
    elif allow_virmen_borrowed:
        vectors, indices = "virmen_borrowed", result.iteration_idx_vector_from_virmen
    else:
        raise SessionSyncError(f"{sync_stream.bin_path}: the pipeline's pulse matching fails on this session (regular {result.regular_sync_status}, fixed {result.fixed_sync_status}; trial {lines['trial']}, iteration {lines['iteration']}). Only the ViRMEn-borrowed vectors exist: each trial's start pulse plus ViRMEn's logged times, which the pipeline marks lower accuracy. Pass allow_virmen_borrowed=True (--allow-virmen-borrowed) to convert with them; the file then says so.")
    edges = gaps[1] if gaps is not None else iteration_edges(indices, trial_line, iteration_line, result.mode, sync_stream.rate)
    if vectors == "virmen_borrowed":
        # ViRMEn's logged times aren't measurements, even where one lands on an edge by chance: only the trial pulse is.
        edges = [np.where(np.arange(e.size) == 0, e, -1) for e in edges]
    del trial_line, iteration_line
    if gaps is not None:
        match = gaps[2]
        seconds = np.split(match.seconds, np.cumsum([e.size for e in edges])[:-1])
    else:
        match, seconds = None, iteration_times(indices, edges, sync_stream.rate, iteration_time)
    try:
        aligned = behavior_timestamps(seconds, [times.size for _, times in trials])
    except ValueError as error:
        raise SessionSyncError(f"{sync_stream.bin_path}: {error}. The lab's rule gives these iterations no time, so this converter stops rather than guess.") from error
    original = _frame_times(session)
    if original.size != aligned.size or np.any(np.diff(original) < 0):
        raise SessionSyncError(f"{log_path}: {original.size} logged frames in the behavior series but {aligned.size} iterations in the saved trials")
    if sync_edges is None:
        sync_edges = _obx_sync_edges(sync_stream)
    probe_files = sg.find_ap_files(session_folder)
    if probes is not None:
        missing = sorted(set(probes) - {f"imec{n}" for n in probe_files})
        if missing:
            raise SessionSyncError(f"{session_folder}: no raw AP file for {', '.join(missing)}")
        probe_files = {n: p for n, p in probe_files.items() if f"imec{n}" in probes}
    fits, rates, streams, paired = {sync_stream.kind: identity_sync(sync_edges.size)}, {sync_stream.kind: sync_stream.rate}, {}, {}
    ap_streams = {f"imec{number}": sg.open_stream(ap_bin) for number, ap_bin in probe_files.items()}
    cuts = _checked_cuts(probe_cuts, ap_streams)
    for name, stream in ap_streams.items():
        used = replace(stream, n_samples=cuts[name].sample) if name in cuts else stream
        probe_edges = read_probe_sync_edges(stream.bin_path, sg.sampling_windows(used, every_seconds=every_seconds))
        fits[name] = probe_sync(probe_edges, stream.rate, stream.first_sample, sync_edges, sync_stream.rate, sync_stream.first_sample)
        rates[name], streams[name], paired[name] = stream.rate, stream, probe_edges
    clock = EphysClock(sync_stream.kind, sync_stream.rate, probe_clock, fits, rates)
    # t = 0 is the sync file's first sample. A probe mapped onto it can start a little earlier; nothing may be negative.
    starts = [0.0, float(aligned.min())] + [clock.probe_samples_to_session(name, [0])[0] for name in streams]
    shift = int(np.ceil(-min(starts) * 1e6)) if min(starts) < 0 else 0
    clock = clock.shifted(shift / 1e6)
    session = aligned_session(session, original, aligned + shift / 1e6)
    start = recording_start_time(sync_stream) - timedelta(microseconds=shift)
    session = replace(session, session_start_time=start, settings=[*session.settings, *_clock_settings(session, sync_stream, shift)])
    seconds = [t + shift / 1e6 for t in seconds]
    if unlogged.size:
        first, last = (unlogged[[0, -1]] - 0.5) / sync_stream.rate + shift / 1e6
        session.corrections.append(Correction(
            f"the last iteration pulses of trial {len(trials)}, the last one, were left out: the log holds {trials[-1][1].size} iterations of it and the recording {unlogged.size} pulses that come after them. The pulses left out run from {first:.6f} s to {last:.6f} s in this file, and no behavior is known there",
            f"{unlogged.size} pulses",
            "the behavior log stops before the recording does. Every trial's pulses follow its own trial pulse and its logged times, and these come after the log's last iteration was due"
            + ("" if match is None else ". The recording also lacks some pulses, which was settled together with this; see the other correction"),
            AFTER_BEHAVIOR,
        ))
    if match is not None:
        counts = [e.size for e in edges]
        if vectors == "restored_order":
            session.corrections.append(_order_correction(match, counts))
        elif not match.missing.any():
            session.corrections.append(_doubt_correction(match, counts))
        else:
            session.corrections.append((_gap_correction if result.mode == "pulse_signal" else _counter_gap_correction)(match, counts))
    return SessionSync(clock, session, sync_stream, streams, result, vectors, iteration_time, indices, edges, seconds, trials, paired, shift, start, lines, cuts, match)


def _clock_settings(session, stream, shift):
    meaning = "How this file's times relate to ViRMEn's: see processing/ecephys/ephys_sync_alignment."
    return [
        ("derived.file_clock", f"recording: seconds since the first sample of {stream.bin_path.name}" + (f", plus {shift / 1e6} s" if shift else ""), "Every time in this file is on the ephys recording's clock, as the lab's pipeline defines it; derived.clock_offset and the other derived.clock_* rows describe ViRMEn's own clock, which the iteration times replaced."),
        ("derived.virmen_session_start", session.session_start_time.isoformat(), "ViRMEn's session.start. session_start_time is the sync file's fileCreateTime instead. " + meaning),
    ]


def _nidq_sync_edges(stream, word):
    """The NIDQ's sync edges, on the line its meta names: from the digital word already read (None if the behavior lines
    were analog), or from an analog input over syncNiThresh, as SpikeGLX itself thresholds it."""
    analog = sg.nidq_analog_sync(stream)
    if analog is not None:
        index, threshold = analog
        column = read_analog_channels(stream, (index,))[0]
        return sg.rising_edges(np.greater(column, threshold)).astype(np.int64)
    channel, line = sg.sync_line_of_nidq(stream)
    if word is None or channel != sg.digital_channel(stream, 0):
        word = read_sync_word(stream, word=channel - sg.digital_channel(stream, 0))
    return sg.rising_edges(sg.bit(word, line)).astype(np.int64)


def _obx_sync_edges(stream):
    """A OneBox's own sync edges: bit 6 of its SY word, through SpikeInterface's SYNC stream, checked against a direct read."""
    import spikeinterface.extractors as se

    channel = sg.sync_channel(stream)
    recording = se.read_spikeglx(sg.isolated_stream_folder(stream.bin_path), stream_id=f"{_neo_stream_id(stream)}-SYNC")
    word = _read_column(recording, recording.get_channel_ids()[0], stream.n_samples)
    for start in (0, max(0, stream.n_samples - CROSS_CHECK_SAMPLES)):
        direct = sg.read_channel(stream, channel, start, start + CROSS_CHECK_SAMPLES)
        if not np.array_equal(direct, word[start : start + direct.size]):
            raise sg.SpikeGLXError(f"{stream.bin_path}: SpikeInterface's SY word differs from the file's bytes near sample {start}")
    return sg.rising_edges(sg.bit(word, sg.SY_SYNC_BIT)).astype(np.int64)


def _read_column(recording, channel_id, n_samples, chunk=2_000_000):
    """One channel of a recording, a chunk at a time: neo reads every channel of a block before picking one."""
    return _read_columns(recording, [channel_id], n_samples, chunk)[0]


def _read_columns(recording, channel_ids, n_samples, chunk=2_000_000):
    """Channels of a recording as (channel, sample), in one pass, a chunk at a time."""
    out = None
    for start in range(0, n_samples, chunk):
        piece = recording.get_traces(start_frame=start, end_frame=min(start + chunk, n_samples), channel_ids=list(channel_ids), return_in_uV=False)
        if out is None:
            out = np.empty((len(channel_ids), n_samples), dtype=piece.dtype)
        out[:, start : start + piece.shape[0]] = piece.T
    return out


def compare_with_db(pipeline, row):
    """Exact-match counts between this converter's pipeline vectors and a BehaviorSync row's `sync_data`."""
    data = row["sync_data"]
    report = dict(regular_sync_status=(pipeline.regular_sync_status, int(row["regular_sync_status"])), fixed_sync_status=(pipeline.fixed_sync_status, int(row["fixed_sync_status"])))
    for name in ("trial_idx_vector", "trial_idx_vector_from_virmen"):
        ours, theirs = np.asarray(getattr(pipeline, name)), np.asarray(data[name])
        report[name] = dict(ours=int(ours.size), db=int(theirs.size), equal=bool(ours.shape == theirs.shape and np.array_equal(ours, theirs)))
    for name in ("iteration_idx_vector", "iteration_idx_vector_from_virmen"):
        ours, theirs = getattr(pipeline, name), data[name]
        n = min(len(ours), len(theirs))
        same_trials = sum(1 for i in range(n) if np.array_equal(np.asarray(ours[i]).ravel(), np.asarray(theirs[i]).ravel()))
        values = sum(int(min(np.size(ours[i]), np.size(theirs[i]))) for i in range(n))
        equal_values = sum(int(np.sum(np.asarray(ours[i]).ravel()[: min(np.size(ours[i]), np.size(theirs[i]))] == np.asarray(theirs[i]).ravel()[: min(np.size(ours[i]), np.size(theirs[i]))])) for i in range(n))
        report[name] = dict(trials_ours=len(ours), trials_db=len(theirs), trials_identical=same_trials, values_compared=values, values_equal=equal_values)
    return report

