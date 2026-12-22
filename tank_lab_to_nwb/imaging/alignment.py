"""Put imaging frames on the behavior clock using the I2C packets ViRMEn sends. See docs/imaging-timing.md.

The clock fit, the packet matching and the frame labels are u19_alignment's (BrainCOGS/U19-pipeline-python,
packages/u19-alignment), the same code the U19 pipeline uses. What stays here is NWB-specific: the time-zero shift, the
trial in progress as series, and the rows that tell a reader how the alignment was made.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from datetime import timedelta

import numpy as np
from u19_alignment.behavior import IterationClock, iteration_clock
from u19_alignment.imaging import clock as _clock
from u19_alignment.imaging.clock import (
    MAX_RATE_DIFFERENCE_PPM,
    MAX_REJECTED_FRACTION,
    MAX_RESIDUAL_SECONDS,
    MIN_PACKETS,
    RESIDUAL_PERCENTILES,
    AlignmentError,
    ClockFit,
    FrameTimes,
    fit_clock,
    fit_frame_times,
    match_packets,
)
from u19_alignment.imaging.labels import frame_labels, trial_fully_imaged

from ..virmen.loader import records
from ..virmen.session import Series, encode_setting
from .scanimage import SPLIT_SOURCE, STACK_SOURCE

__all__ = [
    "AlignmentError",
    "ClockFit",
    "FrameTimes",
    "ImagingAlignment",
    "IterationClock",
    "align",
    "alignment_rows",
    "fit_clock",
    "frame_labels",
    "iteration_clock",
    "match_packets",
    "trial_fully_imaged",
]

# SyncImagingBehavior warns about interior stretches without packets longer than this (cfg.minBehaviorSecs).
PACKET_GAP_SECONDS = 2.0

METHOD = (
    _clock.METHOD + " One line per ScanImage acquisition and per ViRMEn clock run (a block whose first iteration is "
    "earlier than the previous block's last starts a new run, because ViRMEn was restarted)."
)
QC = (
    f"A line is accepted only if the clocks differ in rate by at most {MAX_RATE_DIFFERENCE_PPM:g} ppm and at least "
    f"{MIN_PACKETS} matched packets are eligible after excluding each trial's first iteration. At most "
    f"{MAX_REJECTED_FRACTION:.0%} of eligible packets may be rejected. The {RESIDUAL_PERCENTILES[0]}st and "
    f"{RESIDUAL_PERCENTILES[1]}th percentiles of residuals across eligible packets, including packets rejected from the line, "
    f"must both be within {MAX_RESIDUAL_SECONDS * 1e3:g} ms of zero."
)
SEND_LATENCY = (
    "A constant, not corrected: the fit can't see the delay between the logged iteration time and the packet's arrival, so frame times run early by "
    "that delay. It wasn't measured, and the ViRMEn source sets no upper bound, because packets go out from a separate thread after the iteration's work."
)


@dataclass(frozen=True)
class ImagingAlignment:
    """u19_alignment's answer for one acquisition: what prepare_session needs, and what a caller may compute beforehand.

    `packet_elapsed` is per packet of the acquisition (its iteration's time on its run's elapsed clock), `frame_times`
    the fits and per-frame times on each run's elapsed clock, and `labels` the output of u19_alignment's frame_labels.
    Use `align` to bind the result to its TIFF timing and log.
    """

    clock: IterationClock
    packet_elapsed: np.ndarray
    frame_times: FrameTimes
    labels: dict
    source_digest: str = ""
    packet_range: tuple | None = None  # (first, stop) of the packets used, when that isn't all of them


def alignment_input_digest(acquisition, clock):
    """Record the frame times, I2C packets and iteration clock the fits and labels depend on."""
    digest = hashlib.sha256()

    def add(values, dtype):
        data = np.asarray(values, dtype=dtype).tobytes()
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    add(acquisition.frames["timestamp"], "<f8")
    add(acquisition.frames["acquisition_number"], "<i8")
    add(acquisition.packets["timestamp"], "<f8")
    for key in ("frame_index", "block", "trial", "iteration"):
        add(acquisition.packets[key], "<i8")
    add(clock.trials_per_block, "<i8")
    add(clock.block_runs, "<i8")
    add(clock.in_progress or (), "<i8")
    for key in sorted(clock):
        start, times = clock[key]
        add(key, "<i8")
        add(start, "<f8")
        add(times, "<f8")
    return digest.hexdigest()


def align(acquisition, log, packet_range=None):
    """Align one acquisition to its log with u19_alignment, strictly: a wrong log or a failed quality check raises.

    `packet_range`, (first, stop), aligns on those packets only, for an acquisition that also holds packets this log can't
    account for, such as those of the session before it. The packets in the range get every check. The others get no
    elapsed time, aren't fit and label no frame.
    """
    clock = iteration_clock(log)
    digest = alignment_input_digest(acquisition, clock)
    n_packets = acquisition.packets["timestamp"].size
    first, stop = packet_range or (0, n_packets)
    if packet_range is not None:
        if not 0 <= first < stop <= n_packets:
            raise AlignmentError(f"the packet range {first}:{stop} doesn't lie in the acquisition's {n_packets} packets")
        acquisition = replace(acquisition, packets={name: column[first:stop] for name, column in acquisition.packets.items()})
    packets = acquisition.packets
    elapsed = np.full(n_packets, np.nan)
    elapsed[first:stop] = match_packets(packets, clock)
    found = fit_frame_times(acquisition.frames["timestamp"], acquisition.frames["acquisition_number"], packets, clock)
    labels = frame_labels(acquisition, clock.trials_per_block, clock)
    return ImagingAlignment(clock, elapsed, found, labels, digest, None if packet_range is None else (first, stop))


def gate_residuals_ms(fit, times, elapsed, iterations):
    """The residual percentiles the quality check gates on: over eligible packets, including those rejected from the fit."""
    residual = np.asarray(times) - (fit.slope * np.asarray(elapsed) + fit.intercept)
    low, high = np.percentile(residual[np.asarray(iterations) > 1], RESIDUAL_PERCENTILES) * 1e3
    return float(low), float(high)


_IN_PROGRESS_FIELDS = {
    "time": ("seconds", "Seconds since this trial started."),
    "position": ("n.a.", "x (cm), y (cm) and view angle (radians, unwrapped) in the virtual maze."),
    "velocity": ("n.a.", "x (cm/s), y (cm/s) and angular (radians/s) velocity."),
    "collision": ("n.a.", "Whether the animal was colliding with a wall."),
    "sensorDots": ("dots", "Raw motion sensor readings."),
}


def _saved_iterations(log):
    """How many iterations of the trial in progress were saved, and its fields, or (0, None) if there's no such trial."""
    trial = log.get("currentTrial")
    count = log.get("currentIt")
    if not isinstance(trial, dict) or count is None or np.size(count) != 1:
        return 0, None
    count = int(np.asarray(count).item())
    return (count, trial) if count > 0 else (0, None)


SOURCE_MEANING = {
    STACK_SOURCE: "The pages ScanImage wrote, pixel for pixel.",
    SPLIT_SOURCE: "Copies the lab's ScanInfo splitter made from the original stack. Pixels were converted to uint16 with negative values set to 0, as the lab intends. Frame times were rounded to 0.1 ms, and the splitter's replace also rounded any I2C packet stamped with exactly its frame's time. The original stack, if it exists, is the better source.",
}
TIME_OFFSET = {
    STACK_SOURCE: "Seconds from the frame's start to this field's first row, from its row position and the line period. Its series timestamps include this.",
    SPLIT_SOURCE: "The lag the splitter added to this ROI's frame times, which its series timestamps include. The splitter's lag is the fly-to time per ROI, not the row position, so it understates when a later ROI was scanned. The original stack gives the row position.",
}


def _in_progress_trial(blocks):
    """The block and trial numbers of the trial running at save, which comes after the block's saved trials."""
    return len(blocks), len(records(blocks[-1]["trial"])) + 1


def session_start_shift(frame_times):
    """Whole microseconds to move session_start_time back so that no frame has a negative time. 0 if none would."""
    if not np.size(frame_times) or np.min(frame_times) >= 0:
        return 0
    return int(np.ceil(-float(np.min(frame_times)) * 1e6))


def _moved(columns, names, seconds):
    return [replace(column, data=column.data + seconds) if column.name in names else column for column in columns]


def shifted_session(session, shift_microseconds):
    """A copy of the session with session_start_time earlier by the shift and every stored time later by it."""
    seconds = shift_microseconds / 1e6
    settings, shifted_rows = [], []
    for key, value, meaning in session.settings:
        if key == "derived.clock_offset":
            value = json.dumps([offset + seconds for offset in json.loads(value)])
        settings.append((key, value, meaning))
    shifted_rows.append(("derived.session_start_shift_seconds", json.dumps(seconds), "Seconds session_start_time was moved back from ViRMEn's session.start, so that the first imaging frame has no negative time. derived.clock_offset includes this shift."))
    shifted_rows.append(("derived.virmen_session_start", session.session_start_time.isoformat(), "ViRMEn's session.start, before the shift."))
    return replace(
        session,
        session_start_time=session.session_start_time - timedelta(microseconds=shift_microseconds),
        trials=_moved(session.trials, ("start_time", "stop_time"), seconds),
        epochs=_moved(session.epochs, ("start_time", "stop_time", "wall_clock_start"), seconds),
        series=[replace(series, timestamps=series.timestamps + seconds) for series in session.series],
        settings=settings + shifted_rows,
    )


def _is_written(tail):
    return np.any(tail != 0) if tail.dtype.kind != "f" else np.any((tail != 0) & ~np.isnan(tail))


def in_progress_series(log, offset):
    """The trial running when ViRMEn saved the log, at full precision, and what else was recorded about it.

    Later iterations of its preallocated arrays must still be zero; `offset` moves its elapsed times to the session clock.
    """
    count, trial = _saved_iterations(log)
    if not count:
        return [], None
    blocks = records(log["block"])
    time = np.asarray(trial["time"], dtype="float64").ravel()
    allocated = time.size
    start = float(np.asarray(trial["start"]).item())
    timestamps = start + offset + time[:count]
    series, other, empty = [], {}, []
    for name, value in trial.items():
        if isinstance(value, np.ndarray) and value.dtype != object and value.ndim and value.shape[0] == allocated and allocated >= count and name in _IN_PROGRESS_FIELDS:
            if _is_written(value[count:]):
                raise AlignmentError(f"currentTrial.{name} has values past iteration {count}, the saved count")
            unit, description = _IN_PROGRESS_FIELDS[name]
            data = value[:count, 0] if value.ndim == 2 and value.shape[1] == 1 else value[:count]
            series.append(Series(f"in_progress_{name}", data, timestamps, unit, description, "in_progress"))
        elif np.size(value) if not isinstance(value, str) else value:
            other[name] = value.item() if isinstance(value, np.ndarray) and value.size == 1 and value.dtype != object else value
        else:
            empty.append(name)
    block, trial_number = _in_progress_trial(blocks)
    record = dict(other, block=block, trial=trial_number, saved_iterations=count)
    if empty:
        record["empty_fields"] = sorted(empty)
    return series, record


def in_progress_settings(record):
    """Settings rows describing the trial in progress, one per field."""
    meaning = "The trial running when ViRMEn saved the log. It isn't in the trials table; its per-iteration data is in processing/behavior, in the in_progress_* series."
    return [(f"derived.in_progress_trial.{name}", encode_setting(value), meaning) for name, value in record.items()]


def packet_gaps(acquisition):
    """Seconds spanned by each interior stretch of frames with no packet, measured as SyncImagingBehavior measures them."""
    times = acquisition.frames["timestamp"]
    with_packet = np.unique(acquisition.packets["frame_index"])
    if with_packet.size < 2:
        return np.zeros(0)
    jumps = np.flatnonzero(np.diff(with_packet) > 1)
    return times[with_packet[jumps + 1]] - times[with_packet[jumps] + 1]


def _fit_rows(prepared):
    """The rows of each clock fit: under fit. when there's one, under fit.run<N>. per ViRMEn clock run when there are several."""
    packets = prepared.acquisition.packets
    several = len(prepared.fits) > 1
    rows = [("fit.runs", json.dumps(sorted(prepared.fits)), "ViRMEn clock runs this acquisition's packets reach, each fit separately because ViRMEn's elapsed clock restarted. A frame uses the run of the latest packet at or before it. Frames before the first packet use that packet's run (scanimage_frames.clock_run).")] if several else []
    for run, fit in prepared.fits.items():
        these = (prepared.packet_run == run) & np.isfinite(prepared.packet_elapsed)
        low, high = gate_residuals_ms(fit, packets["timestamp"][these], prepared.packet_elapsed[these], packets["iteration"][these])
        key = f"fit.run{run}." if several else "fit."
        which = f" Of ViRMEn clock run {run}." if several else ""
        rows += [
            (key + "slope", repr(fit.slope), "ScanImage seconds per ViRMEn elapsed second." + which),
            (key + "intercept", repr(fit.intercept), "ScanImage clock reading when ViRMEn's elapsed clock read zero, in seconds." + which),
            (key + "clock_offset", repr(prepared.clock_offsets[run]), "Seconds added to elapsed time to get this file's time. Frame time = (frameTimestamps_sec - intercept) / slope + clock_offset." + which),
            (key + "n_packets", str(fit.n_packets), "Packets matched to logged iterations." + which),
            (key + "n_first_iteration", str(fit.n_first_iteration), "Packets from a trial's first iteration, which aren't fit because they're always sent late."),
            (key + "n_rejected", str(fit.n_rejected), "Packets rejected from the fit as off the line."),
            (key + "gate_residual_p1_ms", repr(low), "1st percentile of residuals across eligible packets, including rejected packets. A trial's first iteration is ineligible."),
            (key + "gate_residual_p95_ms", repr(high), "95th percentile of residuals across eligible packets, including rejected packets. A trial's first iteration is ineligible."),
            (key + "residual_min_ms", repr(fit.residual_ms["min"]), "Lowest packet residual, over all packets."),
            (key + "residual_p1_ms", repr(fit.residual_ms["p1"]), "1st percentile of packet residuals, over all packets."),
            (key + "residual_p50_ms", repr(fit.residual_ms["p50"]), "Median packet residual, over all packets."),
            (key + "residual_p95_ms", repr(fit.residual_ms["p95"]), "95th percentile of packet residuals, over all packets."),
            (key + "residual_p99_ms", repr(fit.residual_ms["p99"]), "99th percentile of packet residuals, over all packets. Stalls make up about 1 % of packets on some rigs, so this can pass 10 ms on a good line."),
            (key + "residual_max_ms", repr(fit.residual_ms["max"]), "Highest packet residual, over all packets. Packets are sent late, not early, so this says how late, not how wrong the frame times are."),
            (key + "kept_std_ms", repr(fit.kept_std_ms), "Standard deviation of the residuals of the fit packets. Residuals show how far packets sit from the line, not frame-time error."),
            (key + "within_5ms_fraction", repr(fit.within_5ms_fraction), "Fraction of all packets within 5 ms of the line."),
        ]
    return rows


def alignment_rows(prepared):
    """(key, value, meaning) for everything a reader needs to judge the alignment."""
    acquisition = prepared.acquisition
    gaps = packet_gaps(acquisition)
    rois = [] if len(acquisition.fields) <= acquisition.layout.n_planes and len({field.number for field in acquisition.fields}) == 1 else [
        row
        for field in acquisition.fields
        for row in (
            (f"roi.{field.label}.name", field.name, "This field's ROI name in the header, or its folder's if the split files kept no header."),
            (f"roi.{field.label}.rows", f"{field.rows[0]}:{field.rows[1]}", "The rows of a stored page holding this field, as start:stop."),
            (f"roi.{field.label}.time_offset_seconds", repr(field.time_offset), TIME_OFFSET[acquisition.source]),
        )
    ]
    source_meaning = SOURCE_MEANING[acquisition.source]
    if acquisition.gating_offsets is not None:
        source_meaning = "Channel 1 pages, pixel for pixel. Channel 2 is stored as the per-page mean in PhotostimGating."
    return [
        ("acquisition.source", acquisition.source, source_meaning),
        ("acquisition.completeness", acquisition.completeness, "Whether these TIFFs are the whole acquisition, as far as they can show."),
        *rois,
        *([("acquisition.idle_packets", json.dumps(acquisition.idle_packet_times), "ScanImage seconds of the I2C packets ViRMEn sent before its first trial, with block, trial and iteration all 0. They name no iteration, so they are not in the packet table or the fit.")] if acquisition.idle_packet_times else []),
        *([("acquisition.split_packet_changes", str(acquisition.split_packet_changes), "I2C packets whose time the splitter changed, because they shared their frame's time. The lowest ROI's rounded value is the one stored and fit.")] if acquisition.source == SPLIT_SOURCE else []),
        ("labels.partly_imaged_trials", json.dumps([f"{block}/{trial}" for block, trial in prepared.labels["partly_imaged"]]), "Logged trials (block/trial) that imaging started or stopped partway through, or that span two acquisitions. Their frames get no behavior labels, as in the pipeline's SyncImagingBehavior since U19-pipeline-matlab#72. Each is judged over its frames from its first labelled frame to its last. Their behavior is still in the trials table."),
        ("labels.aborted_trials", json.dumps([f"{block}/{trial}" for block, trial in prepared.labels.get("aborted", [])]), "Trials (block/trial) whose packets name the trial after the block's last logged one: the trial running when ViRMEn stopped the block. Their frames get no behavior labels. As in the pipeline's MATLAB, this is checked in each contiguous run of a block's frames, not over the whole block."),
        ("fit.method", METHOD, "How frames were put on the behavior clock. No wall clock is involved. The fit and the labels are u19_alignment's, the code the U19 pipeline uses."),
        ("fit.quality_check", QC, "What a line had to pass to be written."),
        *([] if prepared.alignment.packet_range is None else [("fit.packet_range", "{}:{} of {}".format(*prepared.alignment.packet_range, acquisition.packets["timestamp"].size), "The rows of scanimage_i2c_packets this alignment uses, as start:stop, chosen by whoever ran the conversion because the log can't account for the others. Those have no elapsed time, aren't in the fit, and label no frame.")]),
        *_fit_rows(prepared),
        ("fit.send_latency", "not measured", SEND_LATENCY),
        ("fit.frame_time_meaning", "start of frame", "Each timestamp marks the start of a frame; later lines in it were scanned up to one frame period later. The animal saw each iteration after a display delay that isn't measured."),
        ("labels.gaps_over_2s", str(int(np.sum(gaps > PACKET_GAP_SECONDS))), "Interior stretches of frames with no packet lasting over 2 s, which SyncImagingBehavior warns about. The frame label columns repeat the last packet across these. The clock fit doesn't use those labels."),
        ("labels.longest_gap_seconds", repr(float(gaps.max())) if gaps.size else "0.0", "The longest interior stretch of frames with no packet, in seconds on the ScanImage clock."),
        ("scanimage.epoch", acquisition.epoch, "ScanImage's wall clock at its clock's zero, on its own computer. Not used for alignment."),
        ("scanimage.aux_triggers", "empty", "auxTrigger0-3 were empty in every frame, so they aren't stored per frame."),
    ]
