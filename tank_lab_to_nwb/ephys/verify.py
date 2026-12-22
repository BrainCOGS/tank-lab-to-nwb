"""Check an ephys NWB file against its sources, reading the raw HDF5 and rereading the sorter files by a separate path.

The writer splits spike trains with an argsort and maps them per unit. This rereads `spike_times.npy` and
`spike_clusters.npy`, selects each cluster with a mask, maps the samples through the clock again, and compares the
stored times exactly. Electrode rows, unit labels and the behavior session are checked too.
"""

import re
from pathlib import Path

import h5py
import numpy as np

from ..corrections import ESTIMATED, read_corrections
from ..virmen.verify import RoundTripError, verify_round_trip
from . import spikeglx as sg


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
        return 0
    edge, time, error, uncertain = (table[name][:] for name in ("edge_sample", "time", "possible_error", "uncertain"))
    measured = _strings(table["time_source"][:]) == "measured pulse"
    raw = _raw_iteration_edges(sync.sync_stream, sync.lines)
    if not np.array_equal(edge[measured], raw[raw >= edge[measured][0]]) or np.any(edge[~measured] != -1):
        raise RoundTripError("the iterations flagged as measured aren't the recording's iteration pulses, one for one")
    if not np.array_equal(time[measured], (edge[measured] - 0.5) / sync.sync_stream.rate + sync.clock.shift):
        raise RoundTripError("a measured iteration's time isn't its pulse's")
    if not np.all(np.diff(time) > 0):
        raise RoundTripError("an estimated time isn't strictly between its neighbours")
    if np.any(error[~measured] <= 0) or np.any((error > 0) != (~measured | uncertain.astype(bool))):
        raise RoundTripError("possible_error isn't given for exactly the estimated and uncertain iterations")
    n = int(np.count_nonzero(~measured))
    if [row["count"] for row in read_corrections(f) if row["status"] == ESTIMATED] != [f"{n} iterations"]:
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
