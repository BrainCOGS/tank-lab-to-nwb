"""Write a ViRMEn session and its spike-sorted units to one NWB file, both on the ephys recording's clock. Nothing here uploads."""

import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from hdmf.backends.hdf5.h5_utils import H5DataIO
from hdmf.common import DynamicTable, DynamicTableRegion, VectorData, VectorIndex
from hdmf.data_utils import AbstractDataChunkIterator, DataChunk
from pynwb import NWBHDF5IO
from pynwb.misc import Units
from u19_alignment.ephys.pulses import pipeline_index_lag

from ..corrections import AFTER_BEHAVIOR, PROVISIONAL, Correction, record_corrections
from ..virmen.convert import KEYWORDS, PLACEHOLDER_METADATA, build_nwbfile
from .probe import add_probe_electrodes, probe_geometry, raw_channels
from .raw_evidence import AGREES, CHECK_EVERY, DISAGREES, METHOD, NEARLY, check_raw_voltage
from .sorting import read_sorting

# Allen's term for the whole brain, the most these files can honestly claim; the pipeline's probe locations aren't used yet.
LOCATION = "root"
COMPRESSION = dict(compression="gzip", compression_opts=4)
TIME_MEANING = (
    "Seconds on the recording's clock, from the sync stream's first sample (session_start_time): the spike's sample over the probe's rate, "
    "through the probe's sync map if ephys_sync_alignment's probe_clock is sync_edges. See ephys_sync_alignment."
)


class SampleOriginError(ValueError):
    """The sorted samples can't be shown to start where the raw AP file starts."""


class UnrecordedOriginError(SampleOriginError):
    """The sorter's files don't settle it, but don't contradict it either: the raw voltage can (raw_evidence.py)."""


@dataclass(frozen=True)
class ProbeUnits:
    name: str
    sorted: object  # SortedProbe
    electrodes: object  # ProbeElectrodes
    times_of: object  # () -> every unit's spike times in the file, unit after unit, made again from the sorter's files
    counts: np.ndarray  # spikes per unit
    position_check: tuple
    electrodes_rate: float  # the AP file's imSampRate: one sample is the units' resolution
    peak_channel: np.ndarray  # per unit, the saved AP channel of its peak
    departure: dict  # what the probe clock changed: spikes in behavior, and how many land in another iteration than sample / imSampRate puts them
    observed: tuple = ()  # first and last second in the file its AP samples cover, up to its cut if it has one
    dropped: int = 0  # spikes from the probe's cut on, left out


class ProbeSpikeTimes(AbstractDataChunkIterator):
    """Every probe's spike times, unit after unit, made one probe at a time while HDF5 writes them.

    `times_of(i)` makes probe i's times; chunks never cross a probe boundary, so only one probe's times are held.
    """

    def __init__(self, counts, times_of, chunk=1_000_000):
        self._counts = [int(c) for c in counts]
        self._times_of = times_of
        self._chunk = int(chunk)
        self._total = sum(self._counts)
        self.peak_held = 0
        self._chunks = None

    def __iter__(self):
        self._chunks = self._generate()
        return self

    def __next__(self):
        if self._chunks is None:
            self._chunks = self._generate()
        return next(self._chunks)

    def _generate(self):
        start = 0
        for i, count in enumerate(self._counts):
            if not count:
                continue
            times = np.asarray(self._times_of(i), dtype="float64")
            if times.size != count:
                raise ValueError(f"probe {i}: {times.size} spike times for {count} spikes")
            self.peak_held = max(self.peak_held, times.size)
            for offset in range(0, count, self._chunk):
                piece = times[offset : offset + self._chunk]
                yield DataChunk(data=piece, selection=np.s_[start + offset : start + offset + piece.size])
            start += count
            del times

    def __len__(self):
        # hdmf's tables check a column's length against its index before anything is written.
        return self._total

    def recommended_chunk_shape(self):
        return (min(self._chunk, max(self._total, 1)),)

    def recommended_data_shape(self):
        return (self._total,)

    @property
    def chunk_shape(self):
        return self.recommended_chunk_shape()

    @property
    def dtype(self):
        return np.dtype("float64")

    @property
    def maxshape(self):
        return (self._total,)


def _compressed(data):
    return H5DataIO(data=data, **COMPRESSION) if np.size(data) else data


def _table(name, description, columns):
    built = [VectorData(name=column, description=text, data=_compressed(np.asarray(data))) for column, text, data in columns]
    return DynamicTable(name=name, description=description, columns=built, id=np.arange(len(columns[0][2])))


def _rows_table(name, description, rows):
    return _table(name, description, [
        ("key", "Name of the value.", np.array([row[0] for row in rows], dtype=object)),
        ("value", "The value, as text.", np.array([str(row[1]) for row in rows], dtype=object)),
        ("meaning", "What the value means.", np.array([row[2] for row in rows], dtype=object)),
    ])


def _length_reason(bounds, stream):
    """Why the sorter may have read another number of samples than the raw file has."""
    saved = stream.n_channels
    if bounds[0] <= stream.n_samples * saved // (saved - 1) <= bounds[1]:
        return (f"That is the length the file has when its {saved} channels are read as {saved - 1}, which mixes up all channels: "
                "if so, this sorting is unusable, and the recording has to be sorted again.")
    return "A trimmed or concatenated input moves sample 0, and nothing here says by how much."


def check_sample_origin(sorted_probe, stream, cut=False):
    """Refuse a sorting whose sample 0 can't be shown to be sample 0 of the raw AP file. Returns how it was shown.

    With `cut`, the probe's spikes near the end of its file are left out on request, so spikes past the end are a reason
    to look at the raw voltage (UnrecordedOriginError), not to refuse."""
    origin, bounds = sorted_probe.sample_origin, sorted_probe.n_sorted_samples
    if origin.startswith("unknown") and bounds is None:
        raise UnrecordedOriginError(f"{sorted_probe.folder}: nothing says which binary was sorted or how many samples it had, so its spike samples can't be put on the raw file's clock")
    if bounds is not None and not bounds[0] <= stream.n_samples <= bounds[1]:
        told = f"{bounds[0]} samples" if bounds[0] == bounds[1] else f"{bounds[0]} to {bounds[1]} samples"
        raise SampleOriginError(f"{sorted_probe.folder}: the sorter read {told}, but {stream.bin_path.name} has {stream.n_samples}. {_length_reason(bounds, stream)}")
    last = max((int(train[-1]) for train in sorted_probe.spike_samples if train.size), default=0)
    past = ""
    if last >= stream.n_samples:
        over, allowed = last - (stream.n_samples - 1), sorted_probe.padded_end_samples
        if allowed is None or over > allowed:
            limit = "" if allowed is None else f"; Kilosort 4 can time a spike at most nt0min = {allowed} samples past the end"
            kind = UnrecordedOriginError if cut else SampleOriginError
            raise kind(f"{sorted_probe.folder}: a spike at sample {last} is past the end of {stream.bin_path.name} ({stream.n_samples} samples){limit}")
        n_past = sum(int(np.count_nonzero(train >= stream.n_samples)) for train in sorted_probe.spike_samples)
        past = (f"; {n_past} spike{'s' if n_past != 1 else ''} up to {over} samples past the end of the file kept as sorted: Kilosort 4 fills its last "
                f"batch by holding the last sample and times a spike at its template's trough, nt0min = {allowed} samples into a template that starts in the file")
    if bounds is None:
        return f"{origin}; nothing records how many samples were sorted{past}"
    exact = "exactly" if bounds[0] == bounds[1] else f"within one batch ({bounds[0]} to {bounds[1]})"
    return f"{origin}; the sorter read {exact} as many samples as {stream.bin_path.name} has ({stream.n_samples}){past}"


def probe_spike_times(folder, to_seconds, stop=None):
    """A sorter folder's spike times in the file, unit after unit in cluster-id order, each unit's in file order.

    Spikes at sample `stop` (a probe's cut) or later are left out."""
    folder = Path(folder)
    spike_times = np.load(folder / "spike_times.npy").ravel()
    name = "spike_clusters.npy" if (folder / "spike_clusters.npy").is_file() else "spike_templates.npy"
    order = np.argsort(np.load(folder / name).ravel(), kind="stable")
    samples = spike_times[order].astype(np.int64)
    return to_seconds(samples if stop is None else samples[samples < stop])


@dataclass(frozen=True)
class OriginEvidence:
    """A probe whose sorting doesn't show where its sample 0 is, and what the raw voltage said about it."""

    probe: str
    folder: Path
    why: str  # what the sorter's files leave open
    verdict: object  # raw_evidence.Verdict
    units: int
    spikes: int


def _origin(sorted_probe, stream, cut, raw_voltage_check):
    """`cut` is the probe's ProbeCut or None. Returns (how sample 0 was shown, OriginEvidence or None). `how` is None if the raw voltage doesn't show it."""
    try:
        return check_sample_origin(sorted_probe, stream, cut is not None), None
    except UnrecordedOriginError as error:
        if not raw_voltage_check:
            raise
        why = str(error)
    channels = raw_channels(probe_geometry(stream.bin_path), sorted_probe.channel_map, sorted_probe.channel_positions)[0]
    verdict = check_raw_voltage(sorted_probe.folder, stream if cut is None else replace(stream, n_samples=cut.sample), channels)
    evidence = OriginEvidence(stream.bin_path.name.split(".")[-3], sorted_probe.folder, why, verdict, sorted_probe.unit_ids.size, sorted_probe.n_spikes)
    return f"the raw voltage, because the sorter's files leave it open ({why}). {verdict}; see raw_voltage_check_{evidence.probe}" if verdict.holds else None, evidence


def prepare_units(nwbfile, sync, sorter_folders, bombcell_folders=None, raw_voltage_check=True, evidence=None):
    """Read each probe's sorting, add its electrodes, and put its spikes on the file's clock. `sorter_folders` maps probe name to folder.

    `raw_voltage_check` lets the raw voltage settle a sample 0 the sorter's files leave open. A probe it doesn't settle is
    left out; SampleOriginError if that leaves none. The `evidence` list, if given, gets every OriginEvidence."""
    prepared, judged = [], []
    iterations = np.concatenate(sync.iteration_seconds)
    for name, folder in sorter_folders.items():
        if name not in sync.probe_streams:
            raise KeyError(f"{folder}: sorted probe {name} has no raw AP file in the session folder")
        stream = sync.probe_streams[name]
        sorted_probe = read_sorting(folder, (bombcell_folders or {}).get(name))
        how, found = _origin(sorted_probe, stream, sync.probe_cuts.get(name), raw_voltage_check)
        if found is not None:
            judged.append(found)
        if how is None:
            continue
        electrodes = add_probe_electrodes(nwbfile, stream.bin_path, location=LOCATION)
        channels, channel_source, difference, offset = raw_channels(electrodes, sorted_probe.channel_map, sorted_probe.channel_positions)
        position_check = (difference, offset, channel_source)
        peak = channels[sorted_probe.peak_channel]
        stop = sync.probe_cuts[name].sample if name in sync.probe_cuts else None
        sorted_spikes = sorted_probe.n_spikes
        if stop is not None:
            sorted_probe = replace(sorted_probe, spike_samples=[train[: np.searchsorted(train, stop)] for train in sorted_probe.spike_samples])
        counts = np.array([train.size for train in sorted_probe.spike_samples], dtype=np.int64)
        # Under "params_rate" a spike is its sample over params.py's sample_rate, as the DB's CuratedClustering stores it.
        rate = sorted_probe.sample_rate_params if sync.clock.probe_clock == "params_rate" else None
        changed = within = 0
        for train in sorted_probe.spike_samples:
            times = sync.clock.probe_samples_to_session(name, train, rate=rate)
            plain = train / stream.rate + sync.clock.shift
            inside = (plain >= iterations[0]) & (plain < iterations[-1])
            changed += int(np.count_nonzero(np.searchsorted(iterations, times[inside], side="right") != np.searchsorted(iterations, plain[inside], side="right")))
            within += int(inside.sum())
        # Neither samples nor times are kept: the writer makes each probe's times again when HDF5 asks for them.
        sorted_probe = replace(sorted_probe, spike_samples=[], n_spikes_read=int(counts.sum()))
        departure = dict(spikes_in_behavior=within, spikes_changing_iteration=changed, sample_rate_used=repr(rate or stream.rate))
        times_of = partial(probe_spike_times, sorted_probe.folder, lambda samples, name=name, rate=rate: sync.clock.probe_samples_to_session(name, samples, rate=rate), stop)
        observed = tuple(sync.clock.probe_samples_to_session(name, [0, sync.used_samples(name)], rate=rate))
        prepared.append((ProbeUnits(name, sorted_probe, electrodes, times_of, counts, position_check, stream.rate, peak, departure, observed, sorted_spikes - int(counts.sum())), how))
    if not prepared and judged:
        raise SampleOriginError(" ".join(f"{e.why}. The raw voltage doesn't show it either: {'; '.join(e.verdict.problems)}." for e in judged))
    if evidence is not None:
        evidence += judged
    return prepared


def origin_corrections(evidence):
    """What the raw voltage says for or against each probe, for the file. Provisional either way: the data's owner may know which file was sorted."""
    return [
        Correction(f"{e.probe}'s sorting was taken as made from this recording because its spikes fit the raw voltage", f"{e.units} units, {e.spikes} spikes", f"{e.why}. {e.verdict}. See processing/ecephys/raw_voltage_check_{e.probe}")
        if e.verdict.holds else
        Correction(f"{e.probe}'s units were left out", f"{e.units} units, {e.spikes} spikes", f"{e.why}, and the raw voltage doesn't show it either: {'; '.join(e.verdict.problems)}. See processing/ecephys/raw_voltage_check_{e.probe}")
        for e in evidence
    ]


def _evidence_tables(e):
    """The windows, and the short checks between them."""
    w, c = e.verdict.windows, e.verdict.checks
    about = f"Does {e.probe}'s sorting belong to this recording? {'Its spikes fit, so its units are here, provisionally' if e.verdict.holds else 'NOT SHOWN, so its units were left out'}."
    yield _table(f"raw_voltage_check_{e.probe}", f"{about} {METHOD} {e.verdict.limits} Sorter folder: {e.folder}.", [
        ("start_sample", "First sample of the window in the AP file.", np.array([x.start for x in w])),
        ("stop_sample", "End of the window, not included.", np.array([x.stop for x in w])),
        ("units_tested", "The window's largest independent units with enough spikes.", np.array([x.units for x in w])),
        ("units_at_spike_times", "Of those, units whose average peaks at their spike times.", np.array([x.found for x in w])),
        ("median_lag", "Median over units of where the average peaks, in samples after the spike time.", np.array([x.lag for x in w])),
        ("median_strength", "Median over units of the average at the spike times, in standard errors.", np.array([x.strength for x in w])),
        ("spread", "Distance between the outermost units' sites, in um.", np.array([x.spread for x in w])),
    ])
    if c:
        yield _table(f"raw_voltage_stretches_{e.probe}", f"The short checks of raw_voltage_check_{e.probe}, one per {CHECK_EVERY:.0f} s of the AP file. Where `result` isn't 'at the spike times', nothing shows that the spikes there are at their own samples.", [
            ("start_sample", "First sample of the check in the AP file.", np.array([x.start for x in c])),
            ("stop_sample", "End of the check, not included.", np.array([x.stop for x in c])),
            ("events", "Spikes used; those at the same moment count once.", np.array([x.events for x in c])),
            ("strength", "The average at the spike times, in standard errors.", np.array([x.strength for x in c])),
            ("best_lag", "Where the average is largest, in samples after the spike times.", np.array([x.lag for x in c])),
            ("best_strength", "The average there.", np.array([x.best for x in c])),
            ("result", f"At the spike times: {AGREES:.0f} standard errors or more there. NOT: {DISAGREES:.0f} or more over {NEARLY} samples away, and twice as much as there.", np.array([x.result for x in c], dtype=object)),
        ])


def cut_corrections(sync, prepared):
    """What each probe's cut left out, for the file."""
    corrections = []
    for probe, _ in prepared:
        if probe.name not in sync.probe_cuts:
            continue
        cut, stream = sync.probe_cuts[probe.name], sync.probe_streams[probe.name]
        lost = int(np.isnan(np.concatenate(sync.iteration_seconds_on_probe(probe.name))).sum())
        corrections.append(Correction(
            f"{probe.name} is used only before sample {cut.sample} of its {stream.n_samples}-sample AP file ({cut.sample / stream.rate:.6f} s on its own clock, {probe.observed[1]:.6f} s in this file). "
            f"Spikes from there on are left out, its later sync edges are not used, its units' obs_intervals end there, and {lost} later iterations have no time on it (NaN in time_on_{probe.name}). "
            "Behavior is complete. Per-unit metrics and labels are the sorter's, from the whole file",
            f"{probe.dropped} spikes",
            cut.reason,
            PROVISIONAL if lost else AFTER_BEHAVIOR,
        ))
    return corrections


def _units_columns(prepared):
    """Columns of the units table across probes; a column one probe lacks is NaN or empty there."""
    names, descriptions, kinds = [], {}, {}
    for probe, _ in prepared:
        for column in probe.sorted.columns:
            if column.name not in descriptions:
                names.append(column.name)
                descriptions[column.name] = column.description
                kinds[column.name] = "f" if np.asarray(column.data).dtype.kind in "fiu" else "U"
    values = {name: [] for name in names}
    for probe, _ in prepared:
        own = {column.name: column.data for column in probe.sorted.columns}
        n = probe.sorted.unit_ids.size
        for name in names:
            if name in own:
                values[name].append(np.asarray(own[name], dtype="float64") if kinds[name] == "f" else np.asarray(own[name]).astype(str))
            else:
                values[name].append(np.full(n, np.nan) if kinds[name] == "f" else np.full(n, "", dtype=object).astype(str))
    return [(name, descriptions[name], np.concatenate(values[name]) if kinds[name] == "f" else np.concatenate(values[name]).astype(object)) for name in names]


def add_units(nwbfile, prepared, with_observed=False):
    """One units table for every probe, built from whole columns so a long session's spikes stay numpy arrays.

    `with_observed` adds obs_intervals, for a session with a cut probe."""
    resolution = 1 / min(probe.electrodes_rate for probe, _ in prepared) if prepared else -1.0
    counts = np.concatenate([probe.counts for probe, _ in prepared])
    flat = ProbeSpikeTimes([int(probe.counts.sum()) for probe, _ in prepared], lambda i: prepared[i][0].times_of())
    peak = np.concatenate([probe.peak_channel for probe, _ in prepared])
    rows = np.concatenate([probe.electrodes.rows[probe.peak_channel] for probe, _ in prepared])
    groups = [nwbfile.electrode_groups[probe.electrodes.group_names[int(channel)]] for probe, _ in prepared for channel in probe.peak_channel]
    spike_times = VectorData(name="spike_times", description=TIME_MEANING, data=H5DataIO(data=flat, **COMPRESSION))
    electrodes = DynamicTableRegion(name="electrodes", description="The electrode of the unit's peak channel.", data=rows, table=nwbfile.electrodes)
    # The index goes first: hdmf leaves a column written from an iterator out of its length check, and would then
    # not find the index's target.
    columns = [
        VectorIndex(name="spike_times_index", data=np.cumsum(counts), target=spike_times),
        spike_times,
        electrodes,
        VectorIndex(name="electrodes_index", data=np.arange(1, counts.size + 1), target=electrodes),
        VectorData(name="electrode_group", description="Electrode group (probe shank) of the peak channel.", data=groups),
        VectorData(name="probe", description="The probe this unit was sorted from: imec<N>, as in the SpikeGLX file names.", data=np.concatenate([np.full(probe.counts.size, probe.name, dtype=object) for probe, _ in prepared])),
        VectorData(name="cluster_id", description="The cluster's id in the sorter's spike_clusters.npy, unique within its probe.", data=np.concatenate([probe.sorted.unit_ids for probe, _ in prepared])),
        VectorData(name="peak_channel", description="Saved AP channel of the AP file (0-383) where the unit's most frequent template has its largest peak-to-peak. See sorting_<probe> channel_source for how sorter channels were matched to saved ones.", data=peak),
        *[VectorData(name=name, description=description, data=data) for name, description, data in _units_columns(prepared)],
    ]
    if with_observed:
        observed = VectorData(name="obs_intervals", description="When the unit's probe was recorded and used, in this file's seconds; it ends at the cut of a probe that has one.", data=np.concatenate([np.tile(probe.observed, (probe.counts.size, 1)) for probe, _ in prepared]))
        columns += [VectorIndex(name="obs_intervals_index", data=np.arange(1, counts.size + 1), target=observed), observed]
    nwbfile.units = Units(
        name="units",
        resolution=resolution,
        description=f"Spike-sorted units of every probe, one row per cluster. spike_times: {TIME_MEANING}",
        id=np.arange(counts.size),
        columns=columns,
    )


RULE = (
    "The lab's rule (U19 BehaviorSync; SYNC_DATA_PLAN.md): the file's clock is the recording's, t = 0 at the sync stream's first sample. "
    "Each logged ViRMEn iteration takes the time of its own pulse, one for one (see iteration_time), and the behavior's frames are "
    "those times. Nothing is fitted to ViRMEn's clock. Spikes are their sample over the probe's rate."
)
PROBE_CLOCK_MEANING = {
    "sync_edges": "Departure from the rule: probe seconds (sample / imSampRate) go through a piecewise-linear map fitted to the 1 Hz sync edges, which removes the drift between the probe's and the sync stream's crystals that the calibrated rates leave. The rule itself is meta_rates.",
    "meta_rates": "The rule: sample / imSampRate, the calibrated rate in the AP meta file, with no drift correction.",
    "params_rate": "sample / params.py sample_rate (the nominal 30000), what the DB's CuratedClustering stores; neither calibrated nor drift-corrected.",
}
ITERATION_TIME_MEANING = {
    "pipeline_index": "The pipeline's stored index over the rate, as BehaviorSync stores it. In counter_bit0 mode that index is pipeline.index_lag_seconds before the line's edge; in pulse_signal mode the first iteration's index is the trial pulse, a few ms from its own pulse.",
    "edge": "The default (u19_alignment's one method): each iteration at the edge of its own pulse, half a sample before its first high sample, the first iteration's own pulse included in pulse_signal mode. An index with no edge there keeps the index plus the trial's lag.",
}


def alignment_rows(sync, prepared=()):
    clock, stream, pipeline = sync.clock, sync.sync_stream, sync.pipeline
    first_lag, later_lag = pipeline_index_lag(pipeline.mode, stream.rate)
    n_edges = sum(int(np.sum(np.asarray(e) >= 0)) for e in sync.edges)
    n_iterations = sum(np.asarray(e).size for e in sync.edges)
    seconds = np.concatenate(sync.iteration_seconds)
    rows = [
        ("rule", "pulse per iteration, recording clock", RULE + (" EXCEPT the iterations the recording has no pulse for, whose times are estimated: see gaps.method." if sync.vectors == "estimated_gaps" else "")),
        ("probe_clock", clock.probe_clock, PROBE_CLOCK_MEANING[clock.probe_clock]),
        ("iteration_time", sync.iteration_time, ITERATION_TIME_MEANING[sync.iteration_time]),
        ("vectors", sync.vectors, {"regular": "The pipeline's regular pulse matching (BehaviorSync.regular_sync_status 1).", "fixed": "The pipeline's fix path (fixed_sync_status 1), which u19_alignment no longer lets succeed: where pulses were missing it filled in ViRMEn's logged times; see iterations.with_edge.", "estimated_gaps": "Every recorded pulse times its iteration, as under regular, but the recording lacks some: those iterations have no edge and an estimated time. See the gaps.* rows, and time_source in ephys_iteration_edges.", "restored_order": "Every iteration takes a measured change of the counter's lines, but some of the counter's values were recorded out of order, so the pipeline's count of bit 0 fails. See the order.* rows, and uncertain in ephys_iteration_edges.", "virmen_borrowed": "LOWER ACCURACY, converted only because it was asked for: the pipeline's pulse matching failed, so each iteration is its trial's start pulse plus ViRMEn's logged time (iteration_idx_vector_from_virmen), with no drift correction within a trial."}[sync.vectors]),
        ("sync.file", stream.bin_path.name, f"The {stream.kind} file whose lines carry ViRMEn's trial and iteration signals and the 1 Hz sync wave. Its first sample is t = 0."),
        *_line_rows(sync.lines),
        ("sync.rate", repr(stream.rate), f"Its calibrated rate from the meta file ({'niSampRate' if stream.kind == 'nidq' else 'obSampRate'}), which divides the indices. The DB stores it rounded to a float, which the pipeline didn't compute with."),
        ("sync.file_create_time", stream.meta.get("fileCreateTime", ""), "The sync file's fileCreateTime on the rig's clock: session_start_time, to the second."),
        ("pipeline.mode", pipeline.mode, "How the pipeline read the iteration line: counter_bit0, bit 0 of ViRMEn's iteration counter, which changes every iteration; or pulse_signal, one pulse per iteration."),
        ("pipeline.regular_sync_status", str(pipeline.regular_sync_status), "As BehaviorSync.regular_sync_status, recomputed from the raw file."),
        ("pipeline.fixed_sync_status", str(pipeline.fixed_sync_status), "As BehaviorSync.fixed_sync_status, recomputed from the raw file."),
        ("pipeline.index_lag_seconds", repr(later_lag / stream.rate), f"The pipeline stores each later iteration's index {later_lag} samples before the line's edge (the first iteration's {first_lag} before), because it adds the trial's start rather than its search window's."),
        ("iterations", str(n_iterations), "Logged iterations given a time, every one of the saved trials."),
        ("iterations.with_edge", str(n_edges), "Of those, iterations whose index sits at an edge of the line."),
        ("iterations.first_time", repr(float(seconds[0])), "The first iteration's time in this file: when behavior began in the recording."),
        ("iterations.last_time", repr(float(seconds[-1])), "The last iteration's time."),
        *(_order_rows(sync.match) if sync.vectors == "restored_order" else _gap_rows(sync.match, pipeline.mode == "counter_bit0")),
        ("between_iterations", "interpolated", "A time that isn't an iteration's, such as a trial's stop or a block's start, is placed linearly between the iterations around it, or keeps its distance from the first or last one outside them (VirmenDataInterface's rule). Trials the pipeline didn't sync, or with a different iteration count, stop the conversion."),
    ]
    for name, sync_fit in clock.probes.items():
        if name == clock.sync_kind:
            continue
        x = np.array([0.0, sync.used_samples(name) / 2, sync.used_samples(name)]) / clock.probe_rates[name]
        correction = (sync_fit(x) - x) * 1e3
        rows += [
            (f"{name}.rate", repr(clock.probe_rates[name]), "Calibrated imSampRate from the AP meta file."),
            (f"{name}.sync_edges", str(sync_fit.n_edges), "Paired 1 Hz sync edges, read from short windows of the AP file's SY channel."),
            (f"{name}.sync_correction_ms", f"start {correction[0]:.3f}, middle {correction[1]:.3f}, end {correction[2]:.3f}", "How far the sync map moves this probe's samples from sample / imSampRate, at the AP file's start, middle and end, in ms. Applied only if probe_clock is sync_edges."),
            (f"{name}.rate_difference_ppm", repr((sync_fit.linear_slope - 1) * 1e6), "Drift of this probe's clock against the sync stream left after the calibrated rates, in parts per million (1 ppm is 3.6 ms per hour): the slope of the map from probe seconds to sync-stream seconds, minus 1. Negative means the probe's sample / imSampRate clock runs fast (counts more seconds between the same sync edges), so its times are ahead and the map moves them earlier, as sync_correction_ms shows."),
            (f"{name}.line_residual_max_us", repr(sync_fit.linear_residual_us["max"]), "Largest edge residual of the best single line, in microseconds: the wander the piecewise map follows."),
            (f"{name}.map_residual_max_us", repr(sync_fit.residual_us["max"]), "Largest edge residual of the piecewise-linear map, in microseconds. Mostly the sync stream's sampling step."),
            (f"{name}.map_residual_std_us", repr(sync_fit.residual_us["std"]), "Standard deviation of those residuals, in microseconds; a 5 kHz NIDQ step alone gives 58."),
            (f"{name}.map_knots", str(sync_fit.knots.size), "Knots of the piecewise-linear map; see ephys_sync_maps."),
        ]
    for name in sync.probe_streams:
        flat = np.concatenate(sync.iteration_seconds_on_probe(name))
        sync_seconds = np.concatenate(sync.iteration_seconds) - clock.shift
        moved = (flat - sync_seconds)[np.isfinite(flat)] * 1e3
        if not moved.size:
            continue  # the probe's cut is before the first iteration
        rows.append((f"{name}.iteration_on_probe_ms", f"first {moved[0]:.3f}, middle {moved[moved.size // 2]:.3f}, last {moved[-1]:.3f}", f"How far the inverse of {name}'s sync map moves the iterations from sync-stream seconds onto {name}'s own seconds (sample / imSampRate since its AP file's first sample), in ms; ephys_iteration_edges' time_on_{name} holds every one."))
    for probe, _ in prepared:
        d = probe.departure
        fraction = d["spikes_changing_iteration"] / d["spikes_in_behavior"] if d["spikes_in_behavior"] else 0.0
        rows += [
            (f"{probe.name}.spikes_in_behavior", str(d["spikes_in_behavior"]), "Spikes between the first and last iteration, by sample / imSampRate."),
            (f"{probe.name}.spikes_changing_iteration", f"{d['spikes_changing_iteration']} ({fraction:.2%})", "Of those, spikes this file's probe_clock puts in another iteration than sample / imSampRate does: the size of the departure, 0 under meta_rates."),
        ]
    for name, cut in sync.probe_cuts.items():
        rows += [
            (f"{name}.cut_sample", str(cut.sample), "The first sample of this probe's AP file left out. Nothing of the probe is used from there on; see provisional_corrections in scratch."),
            (f"{name}.cut_reason", cut.reason, "Why the probe was cut."),
        ]
    if sync.shift_microseconds:
        rows.append(("shift_seconds", repr(sync.shift_microseconds / 1e6), "Seconds added to every time so that nothing is negative: a probe mapped onto the sync stream started before it. session_start_time is earlier by the same amount."))
    return rows


GAP_METHOD = (
    "In a trial the pulse follows ViRMEn's logged time by a nearly constant delay, except that a stall after the logging holds it up. The recorded pulses are matched "
    "to the logged iterations in order, exactly (dynamic programming), at the least cost by how often pulses are early, late or lost, a late pulse or one of odd length being where writes were held up. A trial's first pulse is matched by the trial's own pulse. "
    "A pulse a whole frame late whose successor was lost can't be told from the successor's own pulse, so the iterations beside most gaps are flagged as uncertain. "
    "An iteration left without a pulse is timed at its logged time plus its trial's usual delay, plus how late the pulse is after this session's stalls of the same length if ViRMEn stalled after it, moved only as far as needed to stay strictly between its measured neighbours; a trial's first iteration "
    "is timed at the trial's own pulse, which the same call sends. Pulses are never moved."
)


COUNTER_GAP_METHOD = (
    "The iteration counter's six bits name the iteration (its number modulo 64), so a skipped value says which iteration has no write, provided each value was recorded as sent. Every recorded write times the iteration it names and is never moved. "
    "An iteration without one is timed at its logged time plus its trial's usual delay, plus how late the write is after this session's stalls of the same length if ViRMEn stalled after it, moved only as far as needed to stay strictly between its measured neighbours."
)


def _gap_rows(match, counter=False):
    if match is None:
        return []
    if not match.missing.any():
        return [
            ("gaps.estimated", "0", "Every iteration has a pulse, or a write of the counter, of its own."),
            ("gaps.uncertain", str(int(match.uncertain.sum())), "Iterations for which another reading of the recording fits nearly as well (uncertain in ephys_iteration_edges)."),
            ("gaps.possible_error_ms", f"largest {match.possible_error.max() * 1e3:.1f}", "Possible error of those iterations' times (possible_error in ephys_iteration_edges)."),
        ]
    if counter:
        error = match.possible_error[match.missing]
        return [
            ("gaps.method", "the counter's own values", COUNTER_GAP_METHOD),
            ("gaps.estimated", str(int(match.missing.sum())), "Iterations with no recorded write, whose time is an ESTIMATE (time_source in ephys_iteration_edges)."),
            ("gaps.possible_error_ms", f"median {np.median(error) * 1e3:.1f}, largest {error.max() * 1e3:.1f}", "Possible error of the estimated times (possible_error in ephys_iteration_edges)."),
        ]
    missing, error = match.missing, match.possible_error
    return [
        ("gaps.method", "least-cost match to ViRMEn's logged times", GAP_METHOD),
        ("gaps.estimated", str(int(missing.sum())), "Iterations with no recorded pulse, whose time is an ESTIMATE (time_source in ephys_iteration_edges)."),
        ("gaps.estimated_from_trial_pulse", str(int(match.from_trial_pulse.sum())), "Of those, a trial's first iteration, estimated at the trial's own pulse. In complete trials the two are 3.5 ms apart in the median and 7.6 ms in 99.9 %, in either order."),
        ("gaps.uncertain", str(int(match.uncertain.sum())), "Iterations, estimated or measured, for which another placement of the gap is at least 1/1000 as likely, or can't be told apart by time (uncertain in ephys_iteration_edges)."),
        ("gaps.possible_error_ms", f"median {np.median(error[missing]) * 1e3:.1f}, largest {error[missing].max() * 1e3:.1f}", "Possible error of the estimated times (possible_error in ephys_iteration_edges). It is largest where ViRMEn stalled after the logging: then it is the range of the pulse's place after stalls of the same length."),
    ]


LINE_MEANING = {
    "source": "Where the trial and iteration pulses were read: digital (bits of the digital word) or analog (OneBox XA inputs over a threshold).",
    "trial": "The channel carrying a pulse at each trial's start.",
    "iteration": "The channel carrying ViRMEn's iteration signal.",
    "threshold_volts": "Analog only: a sample above this many volts is high.",
    "chosen": "Why these channels: as U19's load_trial_iteration_signals chooses from the meta file, or asked for.",
}


def _line_rows(lines):
    return [(f"lines.{key}", str(lines[key]), meaning) for key, meaning in LINE_MEANING.items() if lines.get(key) is not None]


def sorting_rows(probe, how):
    """(key, value, meaning) rows saying what sorted one probe, from which input, and which files were read or left out."""
    s = probe.sorted
    rows = [
        ("folder", str(s.folder), "The sorter output folder."),
        ("sorter", s.sorter, "The sorter, as its files say."),
        ("sorter_version", s.sorter_version, "Its version, or unknown when no file records it."),
        ("sorter_evidence", s.sorter_evidence, "Which files said so."),
        ("sorted_input", s.sorted_input, "The binary the sorter read, as its files name it."),
        ("sample_origin", s.sample_origin, "What sample 0 of spike_times.npy is."),
        ("sample_origin_check", how, "Why that sample 0 is taken as the raw AP file's."),
        ("params_sample_rate", repr(s.sample_rate_params), "params.py sample_rate, the nominal rate the sorter was told; the DB's CuratedClustering divides by it. Used for spike times only under probe_clock params_rate."),
        ("spike_time_rate", probe.departure["sample_rate_used"], "The rate this file divided spike samples by, before any sync map."),
        ("n_units", str(s.unit_ids.size), "Clusters written to the units table."),
        ("n_spikes", str(int(probe.counts.sum())), "Spikes written."),
        ("channel_position_offset_um", json.dumps([float(v) for v in probe.position_check[1]]), "Constant offset of channel_positions.npy from the meta file's geometry, x and y; the shapes agree within channel_position_max_difference_um."),
        ("channel_position_max_difference_um", repr(probe.position_check[0]), "Largest difference after that offset."),
        ("channel_source", probe.position_check[2], "How each sorter channel was matched to a saved AP channel."),
    ]
    rows += [(f"file.{name}", text, "A per-cluster table that was read, and its rows.") for name, text in s.files.items()]
    rows += [(f"note.{i}", note, "Something about the tables a reader should know.") for i, note in enumerate(s.notes, start=1)]
    rows += [(f"ignored.{i}", name, "A file in the sorter folder this converter didn't read.") for i, name in enumerate(s.ignored, start=1)]
    return rows


def _order_rows(match):
    error = match.possible_error
    return [
        ("order.method", "nth change, nth iteration", "The counter's six bits show each logged iteration's value exactly once per trial, some out of order. The nth change of the lines is given to the nth iteration, so every time is measured and none is moved. ViRMEn writes each value from a thread of its own, and threads that were held up together wrote in another order."),
        ("order.trials", ", ".join(str(t + 1) for t in match.trials), "Trials (1-based) with values out of order."),
        ("order.uncertain", str(int(match.uncertain.sum())), "Iterations in the stretches out of order (uncertain in ephys_iteration_edges)."),
        ("order.possible_error_ms", f"median {np.median(error[match.uncertain]) * 1e3:.1f}, largest {error.max() * 1e3:.1f}", "How far those iterations can be from their time: back to when they would have been written had no write waited, or to where their own value was written, whichever is further (possible_error in ephys_iteration_edges)."),
    ]


def _gap_columns(match):
    if match is None:
        return []
    source = np.full(match.seconds.size, "measured pulse", dtype=object)
    source[match.missing] = "ESTIMATED from the log"
    source[match.from_trial_pulse] = "ESTIMATED at the trial pulse"
    return [
        ("time_source", "Where time comes from: this iteration's own measured pulse, or an ESTIMATE because the recording has no pulse for it (gaps.method in ephys_sync_alignment).", source),
        ("uncertain", "True if this iteration may belong to another pulse, or to none: another match is nearly as good, or the counter's values are out of order there.", match.uncertain),
        ("possible_error", "Seconds time could be off by, for an estimated or uncertain iteration; 0 for the others, whose pulse was measured.", match.possible_error),
    ]


def _add_ecephys_tables(nwbfile, sync, prepared):
    module = nwbfile.create_processing_module("ecephys", "How behavior and spikes were put on the recording's clock, and what sorted the spikes.")
    module.add(_rows_table("ephys_sync_alignment", "How the behavior and the ephys streams were put on one clock, and how far to trust it.", alignment_rows(sync, prepared)))
    trial, iteration, edge, index = [], [], [], []
    for t, (edges, indices) in enumerate(zip(sync.edges, sync.iteration_idx_vector), start=1):
        edges, indices = np.asarray(edges), np.asarray(indices).ravel()
        trial.append(np.full(edges.size, t))
        iteration.append(np.arange(1, edges.size + 1))
        edge.append(edges)
        index.append(indices)
    trial, iteration, edge, index = (np.concatenate(v).astype(np.int64) for v in (trial, iteration, edge, index))
    edge_time = np.where(edge >= 0, (edge - 0.5) / sync.clock.sync_rate + sync.clock.shift, np.nan)
    module.add(_table("ephys_iteration_edges", "Each logged iteration, the pipeline's sample for it, the line's edge, and the time this file gives it.", [
        ("trial", "1-based trial in session order (the trials table's row + 1).", trial),
        ("iteration", "1-based iteration within the trial.", iteration),
        ("pipeline_index", "The sample index the pipeline stores for this iteration (BehaviorSync.sync_data iteration_idx_vector).", index),
        ("edge_sample", "Sample of the sync stream where the line changed for this iteration, or -1 if there is no such edge: the iteration's pulse wasn't recorded or, where ephys_sync_alignment's vectors say so, its index is borrowed from ViRMEn's times. Its time is then not a measurement.", edge),
        ("edge_time", "The edge's time in this file (half a sample before its first high sample), NaN if there's no edge.", edge_time),
        ("time", "The iteration's time in this file, by ephys_sync_alignment's iteration_time: the behavior frames' timestamps.", np.concatenate(sync.iteration_seconds)),
        *_gap_columns(sync.match),
        *[(f"time_on_{name}", f"The same time on {name}'s own clock: seconds since the first sample of its AP file by sample / imSampRate, through the inverse of its sync map (ephys_sync_maps). Compare spike_times.npy / imSampRate with it.", np.concatenate(sync.iteration_seconds_on_probe(name))) for name in sync.probe_streams],
    ]))
    knot_probe, knot_seconds, knot_values = [], [], []
    for name, fit in sync.clock.probes.items():
        if name == sync.clock.sync_kind:
            continue
        knot_probe += [name] * fit.knots.size
        knot_seconds.append(fit.knots)
        knot_values.append(fit.values)
    if knot_probe:
        module.add(_table("ephys_sync_maps", "Knots of each probe's piecewise-linear map from its seconds (sample / imSampRate) to sync-stream seconds; linear between knots, and along the end segments outside them.", [
            ("probe", "Probe.", np.array(knot_probe, dtype=object)),
            ("probe_seconds", "Knot on the probe's clock.", np.concatenate(knot_seconds)),
            ("sync_seconds", "Its value on the sync stream's clock.", np.concatenate(knot_values)),
        ]))
    for probe, how in prepared:
        module.add(_rows_table(f"sorting_{probe.name}", f"What sorted {probe.name}, from which input, and which files were read.", sorting_rows(probe, how)))


def build_ephys_nwbfile(sync, sorter_folders, metadata=None, raw=None, raw_notes=None, *, bombcell_folders=None, companions=None, companion_notes=None, raw_voltage_check=True):
    """The NWB file for behavior with sorted units, ready to write.

    `companions` (a companions.Companions) adds the laser gate, GLM-HMM states and legacy timing it names; what they
    found goes into the `companion_notes` dict, if given.

    `raw` adds raw SpikeGLX data on the same clock and electrode rows: a dict of `raw.add_raw_ephys` options (`bands`,
    `raw_folder`, `sync_edges`, `max_seconds`); None adds nothing. What it added goes into the `raw_notes` dict, if given.
    """
    placeholder = {
        **PLACEHOLDER_METADATA,
        "keywords": [*KEYWORDS, "extracellular electrophysiology", "Neuropixels", "spike sorting"],
        "experiment_description": "PLACEHOLDER: ViRMEn behavior with Neuropixels recordings sorted by Kilosort, on the recording clock. Experimenter, institution, lab and brain locations are not real yet.",
        "session_description": f"ViRMEn behavior of {sync.session.lab_meta.get('experiment_name', 'an unnamed experiment')} with spike-sorted Neuropixels units, both on the ephys recording's clock.",
    }
    nwbfile = build_nwbfile(sync.session, {**placeholder, **(metadata or {})})
    evidence = []
    prepared = prepare_units(nwbfile, sync, sorter_folders, bombcell_folders, raw_voltage_check, evidence)
    add_units(nwbfile, prepared, with_observed=bool(sync.probe_cuts))
    record_corrections(nwbfile, [*cut_corrections(sync, prepared), *origin_corrections(evidence)])
    _add_ecephys_tables(nwbfile, sync, prepared)
    for found in evidence:
        for table in _evidence_tables(found):
            nwbfile.processing["ecephys"].add(table)
    if companions:
        from .companions import add_companions

        notes = add_companions(nwbfile, sync, companions)
        if companion_notes is not None:
            companion_notes.update(notes)
    if raw is not None:
        from .raw import add_raw_ephys

        rows = {probe.name: probe.electrodes.rows for probe, _ in prepared}
        notes = add_raw_ephys(nwbfile, sync, rows, **raw)
        if raw_notes is not None:
            raw_notes.update(notes)
    return nwbfile, prepared


def write_ephys_nwbfile(sync, sorter_folders, nwbfile_path, metadata=None, raw=None, raw_notes=None, *, bombcell_folders=None, companions=None, companion_notes=None, raw_voltage_check=True):
    nwbfile, prepared = build_ephys_nwbfile(sync, sorter_folders, metadata, raw=raw, raw_notes=raw_notes, bombcell_folders=bombcell_folders, companions=companions, companion_notes=companion_notes, raw_voltage_check=raw_voltage_check)
    with NWBHDF5IO(str(nwbfile_path), "w") as io:
        io.write(nwbfile)
    return prepared


def conversion_report(sync, prepared):
    return dict(
        alignment={key: value for key, value, _ in alignment_rows(sync, prepared)},
        probes={probe.name: dict(sorter=probe.sorted.sorter, version=probe.sorted.sorter_version, units=int(probe.sorted.unit_ids.size), spikes=int(probe.counts.sum()), folder=str(probe.sorted.folder), sample_origin_check=how, notes=probe.sorted.notes) for probe, how in prepared},
        coverage=sync.session.coverage.as_dict(),
    )


def write_report(path, report):
    Path(path).write_text(json.dumps(report, indent=1, default=str))
