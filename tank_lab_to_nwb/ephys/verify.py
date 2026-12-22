"""Check an ephys NWB file against its sources, reading the raw HDF5 and rereading the sorter files by a separate path.

The writer splits spike trains with an argsort and maps them per unit. This rereads `spike_times.npy` and
`spike_clusters.npy`, selects each cluster with a mask, maps the samples through the clock again, and compares the
stored times exactly. Electrode rows, unit labels and the behavior session are checked too.
"""

import re
from pathlib import Path

import h5py
import numpy as np

from ..corrections import ESTIMATED, PROVISIONAL, read_corrections
from ..virmen.verify import RoundTripError, verify_round_trip
from . import spikeglx as sg
from .counter_order import COUNTS
from .pulse_gaps import FRAME


def _strings(values):
    return np.array([v.decode() if isinstance(v, bytes) else str(v) for v in values])


def _check_iterations(f, sync):
    """Every behavior frame's timestamp must be its iteration's time, recomputed here from the vectors and the rate."""
    expected = np.concatenate([np.asarray(v, dtype=np.int64).ravel() / sync.sync_stream.rate for v in sync.iteration_idx_vector]) + sync.clock.shift
    if sync.iteration_time == "edge":
        expected = np.concatenate(sync.iteration_seconds)
    stored = f["processing/ecephys/ephys_iteration_edges/time"][:]
    if not np.array_equal(stored, expected):
        raise RoundTripError("ephys_iteration_edges time differs from the pipeline vectors over the rate")
    frames = None
    for item in f["processing/behavior"].values():
        if isinstance(item, h5py.Group) and "timestamps" in item and item["timestamps"].shape == expected.shape:
            frames = item["timestamps"][:]
            break
    if frames is None or not np.array_equal(frames, expected):
        raise RoundTripError("the behavior frames' timestamps aren't the iteration times")


def _raw_counter(stream, lines, samples):
    """The counter's value just after `samples`, and whether a line it or the trial pulse uses changed at each, from the file's bytes."""
    trial, bit = (int(lines[name].rsplit(" ", 1)[1]) for name in ("trial", "iteration"))
    word = np.asarray(sg.read_channel(stream, sg.digital_channel(stream, 0))).view(np.uint16)
    # Writes that were held up come out in bursts, so the next one can follow sooner than the lines are given to settle.
    until = np.append(samples[1:], word.size) - 1
    settled = (word[np.minimum(samples + int(0.0006 * stream.rate), until)] >> bit) & (COUNTS - 1)
    changed = (word[samples] ^ word[samples - 1]) & ((COUNTS - 1) << bit | 1 << trial) != 0
    return settled, changed


def _check_order(f, sync):
    """Every iteration sits on a change of the lines, and reads its own number except where it is flagged as uncertain."""
    table = f["processing/ecephys/ephys_iteration_edges"]
    edge, time, error, uncertain, number, trial = (table[name][:] for name in ("edge_sample", "time", "possible_error", "uncertain", "iteration", "trial"))
    uncertain = uncertain.astype(bool)
    read, changed = _raw_counter(sync.sync_stream, sync.lines, edge)
    if not changed.all() or not np.all(np.diff(edge) > 0):
        raise RoundTripError("an iteration isn't at a change of the counter's lines of its own")
    if not np.array_equal(time, (edge - 0.5) / sync.sync_stream.rate + sync.clock.shift):
        raise RoundTripError("an iteration's time isn't its edge's")
    if np.any((read != number % COUNTS) & ~uncertain):
        raise RoundTripError("an iteration whose counter reads another number isn't flagged as uncertain")
    for t in np.unique(trial[uncertain]):
        here = uncertain & (trial == t)
        if not np.array_equal(np.sort(read[here]), np.sort(number[here] % COUNTS)):
            raise RoundTripError(f"trial {t}: the uncertain iterations' counter values aren't theirs in another order")
    if not np.array_equal(error > 0, uncertain):
        raise RoundTripError("possible_error isn't given for exactly the uncertain iterations")
    if f"{int(uncertain.sum())} iterations" not in [row["count"] for row in read_corrections(f) if row["status"] == PROVISIONAL]:
        raise RoundTripError("the file's corrections don't record its uncertain iterations")


def _check_terminal_zero(sync, edge, uncertain):
    """The recording's last write, if it is a 0 that times an iteration, must come when that iteration was due or be flagged.

    ViRMEn clears the counter when it ends, which reads like the write of iteration 64, 128, ..."""
    if sync.pipeline.mode != "counter_bit0" or not sync.lines["iteration"].startswith("XD") or not np.any(edge >= 0):
        return
    at = int(np.flatnonzero(edge >= 0)[-1])
    first = edge.size - sync.trials[-1][1].size
    read, _ = _raw_counter(sync.sync_stream, sync.lines, edge[[at]])
    if at <= first or read[0] != 0:
        return
    here = np.flatnonzero(edge[first + 1 : at] >= 0) + 1
    logged = sync.trials[-1][1]
    if here.size:
        late = edge[at] / sync.sync_stream.rate - logged[at - first] - np.median(edge[first + here] / sync.sync_stream.rate - logged[here])
        if late > FRAME + 0.001 and not uncertain[at]:
            raise RoundTripError(f"the last iteration with a write takes a 0 that came {late:.3f} s late, which can be ViRMEn clearing the counter, and isn't flagged")


def _check_counter(sync, edge):
    """Every measured iteration of a regular session reads its own number, in all six bits."""
    if sync.vectors != "regular" or sync.pipeline.mode != "counter_bit0":
        return
    number = np.concatenate([np.arange(1, times.size + 1) for _, times in sync.trials])
    word = _raw_counter(sync.sync_stream, sync.lines, edge)[0]
    if np.any(word > 1) and np.any(word != number % COUNTS):
        raise RoundTripError("an iteration's counter reads another number, and nothing flags it")


def _raw_iteration_edges(stream, lines, chunk=10_000_000):
    """The iteration line's rising edges from the file's bytes, not through SpikeInterface as session.py reads it."""
    kind, number, *bit = re.fullmatch(r"X([AD])(\d+)(?: bit (\d+))?", lines["iteration"]).groups()
    channel = sg.analog_channel(stream, int(number)) if kind == "A" else sg.digital_channel(stream, int(number))
    edges, before = [], None
    for start in range(0, stream.n_samples, chunk):
        piece = np.asarray(sg.read_channel(stream, channel, start, start + chunk))
        high = piece > lines["threshold_counts"] if kind == "A" else (piece >> int(bit[0])) & 1 == 1
        rises = np.flatnonzero(high & ~np.concatenate([high[:1] if before is None else before, high[:-1]]))
        edges.append(rises + start)
        before = high[-1:]
    return np.concatenate(edges)


def _check_estimates(f, sync):
    """Iterations flagged as measured are exactly the recording's pulses, and every other one is flagged and bounded."""
    table = f["processing/ecephys/ephys_iteration_edges"]
    if sync.match is None:
        if "time_source" in table:
            raise RoundTripError("ephys_iteration_edges flags estimates, but none were made")
        if sync.vectors == "regular":
            _check_counter(sync, table["edge_sample"][:])
            _check_terminal_zero(sync, table["edge_sample"][:], np.zeros(table["edge_sample"].shape, dtype=bool))
        return 0
    edge, time, error, uncertain = (table[name][:] for name in ("edge_sample", "time", "possible_error", "uncertain"))
    _check_terminal_zero(sync, edge, uncertain.astype(bool))
    if sync.vectors == "restored_order":
        _check_order(f, sync)
        return 0
    measured = _strings(table["time_source"][:]) == "measured pulse"
    counter = sync.pipeline.mode == "counter_bit0"
    if counter:
        read, changed = _raw_counter(sync.sync_stream, sync.lines, edge[measured])
        if not changed.all() or not np.array_equal(read, table["iteration"][:][measured] % COUNTS) or np.any(edge[~measured] != -1):
            raise RoundTripError("an iteration flagged as measured isn't at a write of its own number")
    elif not np.array_equal(edge[measured], (raw := _raw_iteration_edges(sync.sync_stream, sync.lines))[raw >= edge[measured][0]][: -sync.match.unlogged or None]) or np.any(edge[~measured] != -1):
        raise RoundTripError("the iterations flagged as measured aren't the recording's iteration pulses, one for one")
    if not np.array_equal(time[measured], (edge[measured] - 0.5) / sync.sync_stream.rate + sync.clock.shift):
        raise RoundTripError("a measured iteration's time isn't its pulse's")
    if not np.all(np.diff(time) > 0):
        raise RoundTripError("an estimated time isn't strictly between its neighbours")
    if np.any(error[~measured] <= 0) or np.any((error > 0) != (~measured | uncertain.astype(bool))):
        raise RoundTripError("possible_error isn't given for exactly the estimated and uncertain iterations")
    n = int(np.count_nonzero(~measured))
    recorded = read_corrections(f)
    if sync.match.unlogged and f"{sync.match.unlogged} pulses" not in [row["count"] for row in recorded]:
        raise RoundTripError(f"the file's corrections don't record its {sync.match.unlogged} pulses past the end of the log")
    if not n:
        if f"{int(np.count_nonzero(uncertain))} iterations" not in [row["count"] for row in recorded if row["status"] == PROVISIONAL]:
            raise RoundTripError("the file's corrections don't record its uncertain iterations")
        return 0
    if [row["count"] for row in recorded if row["status"] == (PROVISIONAL if counter else ESTIMATED) and "are estimates, not measurements" in row["what"]] != [f"{n} iterations"]:
        raise RoundTripError(f"the file's corrections don't record its {n} estimated iterations")
    return n


def verify_ephys(sync, prepared, nwbfile_path):
    """Raise RoundTripError at the first stored value that differs from the sources. Returns counts checked."""
    verify_round_trip(sync.session, nwbfile_path)
    checked = dict(units=0, spikes=0)
    with h5py.File(nwbfile_path, "r") as f:
        _check_iterations(f, sync)
        checked["iterations"] = int(sum(np.size(t) for t in sync.iteration_seconds))
        if estimated := _check_estimates(f, sync):
            checked["estimated_iterations"] = estimated
        units = f["units"]
        index = units["spike_times_index"][:]
        times = units["spike_times"]  # read a probe's slice at a time
        probes = _strings(units["probe"][:])
        clusters = units["cluster_id"][:]
        electrodes = units["electrodes"][:]
        starts = np.concatenate(([0], index[:-1]))
        row = 0
        for probe, _ in prepared:
            folder = Path(probe.sorted.folder)
            spike_times = np.load(folder / "spike_times.npy").ravel().astype(np.int64)
            name = "spike_clusters.npy" if (folder / "spike_clusters.npy").is_file() else "spike_templates.npy"
            spike_clusters = np.load(folder / name).ravel().astype(np.int64)
            ids = np.unique(spike_clusters)
            if probe.name in sync.probe_cuts:
                before = spike_times < sync.probe_cuts[probe.name].sample
                spike_times, spike_clusters = spike_times[before], spike_clusters[before]
            first, last = (starts[row], index[row + ids.size - 1]) if ids.size else (0, 0)
            stored_probe = times[first:last]
            if not np.array_equal(clusters[row : row + ids.size], ids) or set(probes[row : row + ids.size]) != {probe.name}:
                raise RoundTripError(f"units of {probe.name}: rows {row}..{row + ids.size} don't hold its clusters {ids[:5]}...")
            rate = probe.sorted.sample_rate_params if sync.clock.probe_clock == "params_rate" else None
            for i, cluster in enumerate(ids):
                expected = sync.clock.probe_samples_to_session(probe.name, spike_times[spike_clusters == cluster], rate=rate)
                stored = stored_probe[starts[row + i] - first : index[row + i] - first]
                if stored.shape != expected.shape or not np.array_equal(stored, expected):
                    raise RoundTripError(f"{probe.name} cluster {cluster}: stored spike times differ from the sorter's samples on the clock")
                channel = int(probe.peak_channel[i])
                if int(electrodes[row + i]) != int(probe.electrodes.rows[channel]):
                    raise RoundTripError(f"{probe.name} cluster {cluster}: electrode row {electrodes[row + i]}, expected {probe.electrodes.rows[channel]}")
                checked["spikes"] += int(stored.size)
            for column in probe.sorted.columns:
                stored = units[column.name][row : row + ids.size]
                expected = np.asarray(column.data)
                if expected.dtype.kind in "fiu":
                    same = np.array_equal(stored.astype("float64"), expected.astype("float64"), equal_nan=True)
                else:
                    same = np.array_equal(_strings(stored), expected.astype(str))
                if not same:
                    raise RoundTripError(f"{probe.name}: units column {column.name} differs from the sorter's files")
            row += ids.size
            checked["units"] += int(ids.size)
        if row != index.size:
            raise RoundTripError(f"the units table has {index.size} rows, the sorter folders {row} clusters")
        n_electrodes = sum(probe.electrodes.rows.size for probe, _ in prepared)
        if f["general/extracellular_ephys/electrodes/id"].shape[0] < n_electrodes:
            raise RoundTripError("fewer electrode rows than saved AP channels")
    return checked
