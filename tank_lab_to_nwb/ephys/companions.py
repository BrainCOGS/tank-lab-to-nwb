"""What a session carries beside behavior and units, from Ryan Cho's rigs: the laser gate, GLM-HMM states, legacy timing.

- Laser: the command gate recorded on an analog input of the sync file (XA3 on Ryan's OneBox and NIDQ rigs). It is a
  plain level gate, one pulse per laser trial and 30 baseline pulses after the last trial; each pulse goes into the
  `laser_pulses` intervals on the file's clock and each probe's, and `laserTTLs.mat` (Ryan's baseline rises) is checked
  against it.
- GLM-HMM: Ryan's per-session `glmhmm.mat` (written by `writeGLMHMMtoSessions` from the `lg_*` fit) becomes trial
  columns. Its trial k is the log's saved trial k; the trial counts must agree, and with the fit's input file (the
  `lg_*_forGLMHMM_v7.mat`) the fitted trials' choices are checked too.
- Legacy timing: Ryan's own iteration times (`SpikeBehavTSs.mat` `itertime_sess`: the trial pulse's sync-stream seconds
  plus ViRMEn's time, used as probe seconds) and the first sample of each iteration in `sync_data.mat`, kept as named
  columns of `ephys_iteration_edges` beside this file's pulse-based times, which stay the canonical ones.

Nothing here changes a time the rest of the file gives.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import spikeglx as sg

LASER_MIN_SWING_VOLTS = 0.5
SHORT_PULSE_SECONDS = 0.05
CHOICE_CODES = {"L": 0.0, "R": 1.0}  # lg_*_forGLMHMM choice: 0 left, 1 right (checked on Ryan's sessions)


class CompanionError(ValueError):
    """A companion source doesn't fit the session it was given with."""


@dataclass(frozen=True)
class Companions:
    laser_channel: int | None = None
    laser_threshold_volts: float | None = None
    laser_ttls: Path | None = None
    glmhmm: Path | None = None
    glmhmm_fit_input: Path | None = None
    legacy_spikebehav: Path | None = None
    legacy_sync_data: Path | None = None

    def __bool__(self):
        return any(value is not None for value in vars(self).values())


def companions_of(**fields):
    """A Companions from keyword fields; paths as Path."""
    paths = {"laser_ttls", "glmhmm", "glmhmm_fit_input", "legacy_spikebehav", "legacy_sync_data"}
    return Companions(**{key: (Path(value) if key in paths and value is not None else value) for key, value in fields.items()})


def add_companions(nwbfile, sync, companions):
    """Add what `companions` names; returns what the report records."""
    done = {}
    if companions is None:
        return done
    if companions.laser_channel is not None:
        done["laser"] = add_laser_pulses(nwbfile, sync, companions.laser_channel, companions.laser_threshold_volts, companions.laser_ttls)
    if companions.glmhmm is not None:
        done["glmhmm"] = add_glmhmm(nwbfile, companions.glmhmm, companions.glmhmm_fit_input)
    if companions.legacy_spikebehav is not None or companions.legacy_sync_data is not None:
        done["legacy_timing"] = add_legacy_timing(nwbfile, sync, companions.legacy_spikebehav, companions.legacy_sync_data)
    return done


def _rows(name, description, rows):
    from .convert import _rows_table

    return _rows_table(name, description, rows)


def _stats_ms(values):
    values = np.asarray(values, dtype="float64") * 1e3
    if values.size == 0:
        return "none"
    p = np.percentile(values, [0, 1, 50, 99, 100])
    return "min {:.3f}, p1 {:.3f}, median {:.3f}, p99 {:.3f}, max {:.3f}".format(*p)


# ---- laser ----


def _pulses(high):
    """(rises, falls) of a boolean trace; a pulse still high at the end falls at its length."""
    high = np.asarray(high, dtype=bool)
    rises = np.flatnonzero(high[1:] & ~high[:-1]) + 1
    falls = np.flatnonzero(~high[1:] & high[:-1]) + 1
    if high[0]:
        rises = np.r_[0, rises]
    if falls.size < rises.size:
        falls = np.r_[falls, high.size]
    return rises.astype(np.int64), falls.astype(np.int64)


def add_laser_pulses(nwbfile, sync, channel, threshold_volts=None, laser_ttls=None):
    """The laser gate on XA<channel> of the sync file as the `laser_pulses` intervals, and its source in `laser_source`."""
    from pynwb.epoch import TimeIntervals

    from .session import read_analog_channels

    stream = sync.sync_stream
    range_max, max_int, key = sg.analog_range(stream)
    column = read_analog_channels(stream, (channel,))[0]
    low, high = float(np.percentile(column[:: max(1, column.size // 1_000_000)], 1)), float(column.max())
    if (high - low) * range_max / max_int < LASER_MIN_SWING_VOLTS:
        raise CompanionError(f"{stream.bin_path}: XA{channel} swings {(high - low) * range_max / max_int:.3f} V, so it carries no pulse; is the laser on another input?")
    threshold = (low + high) / 2 if threshold_volts is None else float(threshold_volts) * max_int / range_max
    rises, falls = _pulses(column > threshold)
    if rises.size == 0:
        raise CompanionError(f"{stream.bin_path}: XA{channel} has no pulse over {threshold * range_max / max_int:.3f} V")
    inside = [int(np.count_nonzero(np.diff((column[a:b] > threshold).astype(np.int8)) != 0)) for a, b in zip(rises, falls)]
    levels = np.array([np.median(column[a:b]) for a, b in zip(rises, falls)]) * range_max / max_int
    del column
    rate, shift = sync.clock.sync_rate, sync.clock.shift
    start, stop = (rises - 0.5) / rate + shift, (falls - 0.5) / rate + shift
    trial_bounds = np.array([[float(t[0]), float(t[-1])] for t in sync.iteration_seconds])
    trial = np.zeros(rises.size, dtype=np.int64)
    for k, t in enumerate(start):
        found = np.flatnonzero((trial_bounds[:, 0] <= t) & (t <= trial_bounds[:, 1]))
        trial[k] = found[0] + 1 if found.size else 0
    width = stop - start
    kind = np.where(width < SHORT_PULSE_SECONDS, "short", np.where(trial > 0, "trial", "outside_trials"))
    table = TimeIntervals(name="laser_pulses", description=f"Each pulse of the laser command gate on XA{channel} of {stream.bin_path.name}, over {threshold * range_max / max_int:.3f} V: when it rose and fell on this file's clock and on each probe's. See processing/ecephys/laser_source.")
    table.add_column("start_sample", f"First sample over the threshold, in {stream.bin_path.name}.")
    table.add_column("stop_sample", "First sample back under it (the file's length if the pulse is still high at its end).")
    table.add_column("level_volts", "Median level inside the pulse, in volts.")
    table.add_column("trial", "1-based trial whose first-to-last iteration span holds the rise; 0 outside every trial.")
    table.add_column("kind", f"'trial' (in a trial), 'outside_trials' (such as the baseline pulses after the last trial), or 'short' (under {SHORT_PULSE_SECONDS * 1e3:.0f} ms).")
    probes = [name for name in sync.probe_streams]
    for name in probes:
        table.add_column(f"start_time_on_{name}", f"start_time on {name}'s own clock (sample / imSampRate), through the inverse of its sync map.")
        table.add_column(f"stop_time_on_{name}", f"stop_time on {name}'s own clock.")
    on_probe = {name: (sync.on_probe(name, start - shift), sync.on_probe(name, stop - shift)) for name in probes}
    for k in range(rises.size):
        table.add_row(start_time=float(start[k]), stop_time=float(stop[k]), start_sample=int(rises[k]), stop_sample=int(falls[k]), level_volts=float(levels[k]), trial=int(trial[k]), kind=str(kind[k]),
                      **{f"{p}_time_on_{name}": float(on_probe[name][i][k]) for name in probes for i, p in ((0, "start"), (1, "stop"))})
    nwbfile.add_time_intervals(table)
    encoding = "level gate: one pulse per command, flat inside" if max(inside) == 0 else f"not a plain gate: up to {max(inside)} threshold crossings inside a pulse"
    rows = [
        ("channel", f"XA{channel}", f"The analog input of {stream.bin_path.name} the laser gate was read from."),
        ("threshold_volts", f"{threshold * range_max / max_int:.4f}", "Threshold: halfway between the input's 1st percentile and its maximum, unless named." if threshold_volts is None else "Threshold named for the conversion."),
        ("range", f"{low * range_max / max_int:.3f} to {high * range_max / max_int:.3f} V", f"The input's 1st percentile and maximum, by {key}."),
        ("encoding", encoding, "Threshold crossings found inside the pulses: none means each pulse is one flat level, with no code in it."),
        ("pulses", str(rises.size), "Pulses found."),
        ("pulses_by_kind", ", ".join(f"{k} {int(np.sum(kind == k))}" for k in ("trial", "outside_trials", "short")), "Pulses in trials, outside them, and short ones."),
        ("width_ms", _stats_ms(width), "Pulse widths, in ms."),
        ("level_volts", f"{np.median(levels):.3f}", "Median pulse level, in volts."),
    ]
    report = {key: value for key, value, _ in rows}
    if laser_ttls is not None:
        row = _check_laser_ttls(laser_ttls, rises[kind == "outside_trials"], rate)
        rows.append(row)
        report[row[0]] = row[1]
    if "ecephys" in nwbfile.processing:
        nwbfile.processing["ecephys"].add(_rows("laser_source", "Where the laser_pulses came from and how they were found.", rows))
    return report


def _check_laser_ttls(path, rises, rate):
    """laserTTLs.mat's blLaserTTL against the pulses outside trials: rise sample / rate on the sync stream's own clock."""
    import scipy.io

    try:
        values = np.ravel(scipy.io.loadmat(path)["blLaserTTL"]).astype("float64")
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as f:
            values = np.ravel(f["blLaserTTL"][()]).astype("float64")
    if values.size != rises.size:
        raise CompanionError(f"{path}: laserTTLs has {values.size} baseline times, but the gate has {rises.size} pulses outside trials")
    # In samples, not seconds: (a + 1) / rate - a / rate, times rate, can come out a hair over 1.
    worst = float(np.max(np.abs(values * rate - rises)))
    if worst > 1.0 + 1e-6:
        raise CompanionError(f"{path}: laserTTLs' times differ from the baseline pulses' rises by up to {worst:.1f} samples")
    return ("laserTTLs.match", f"{values.size} of {values.size} baseline rises within 1 sample (max {worst:.2f} samples)", f"{path}: blLaserTTL is each baseline pulse's rise sample / rate on the sync stream's own clock (not this file's clock, not a probe's).")


# ---- GLM-HMM ----


def _load_mat(path):
    import scipy.io

    return scipy.io.loadmat(path, simplify_cells=True)


def _column_name(state):
    return "glmhmm_p_" + "".join(c if c.isalnum() else "_" for c in str(state).lower())


def add_glmhmm(nwbfile, path, fit_input=None):
    """glmhmm.mat's per-trial state and posteriors as trial columns, with the fit's provenance in behavior/glmhmm_fit."""
    data = _load_mat(path)
    info = data.get("info", {})
    state = np.ravel(np.asarray(data["stateID"], dtype="float64"))
    prob = np.asarray(data["stateProb"], dtype="float64").reshape(-1, state.size)
    names = [str(n) for n in np.ravel(info.get("stateNames", [f"state{i + 1}" for i in range(prob.shape[0])]))]
    n_trials = len(nwbfile.trials)
    if state.size != n_trials or int(info.get("nTrials", state.size)) != state.size:
        raise CompanionError(f"{path}: the session has {n_trials} trials, but glmhmm.mat has {state.size} (info.nTrials {info.get('nTrials')})")
    if len(names) != prob.shape[0]:
        raise CompanionError(f"{path}: {prob.shape[0]} posterior rows for {len(names)} state names")
    fitted = ~np.isnan(state)
    nwbfile.add_trial_column("glmhmm_state", f"GLM-HMM most likely state (1-based, the order of glmhmm_fit's state_names); NaN for a trial outside the fit. From {Path(path).name}.", data=state)
    label = np.array([names[int(s) - 1] if np.isfinite(s) else "" for s in state], dtype=object)
    nwbfile.add_trial_column("glmhmm_state_name", "Name of glmhmm_state; empty outside the fit.", data=label)
    for i, name in enumerate(names):
        nwbfile.add_trial_column(_column_name(name), f"GLM-HMM posterior probability of the '{name}' state; NaN outside the fit.", data=prob[i])
    rows = [
        ("source", str(path), "The per-session file the states were read from."),
        ("join", f"trial k of glmhmm.mat is trial k of this file ({n_trials} trials, {int(fitted.sum())} fitted)", "How a glmhmm.mat row is matched to a trial."),
        ("state_names", ", ".join(names), "glmhmm_state 1, 2, ... in order."),
        *[(f"info.{key}", str(value), "glmhmm.mat info field.") for key, value in info.items() if key != "stateNames"],
    ]
    if fit_input is not None:
        rows[1] = ("join", _check_fit_input(fit_input, info, nwbfile, state, prob, fitted), rows[1][2] + " Checked against the fit's input file.")
    module = nwbfile.processing.get("behavior") or nwbfile.create_processing_module("behavior", "Behavior.")
    module.add(_rows("glmhmm_fit", "Where the GLM-HMM trial columns came from, and how they were joined to the trials.", rows))
    return {key: value for key, value, _ in rows}


def _check_fit_input(path, info, nwbfile, state, prob, fitted):
    """The fit input's rows of this session (by sessionIdx) must be the fitted trials, with their choices and states."""
    lg = _load_mat(path)["lg"]
    rows = np.flatnonzero(np.ravel(lg["sessionIdx"]) == int(info["sessionIdx"]))
    if rows.size != int(fitted.sum()):
        raise CompanionError(f"{path}: {rows.size} fitted rows with sessionIdx {info['sessionIdx']}, but glmhmm.mat has {int(fitted.sum())} fitted trials")
    names = set(np.ravel(lg["mouseName"])[rows].astype(str)) if rows.size else set()
    if rows.size and names != {str(info["mouseName"])}:
        raise CompanionError(f"{path}: sessionIdx {info['sessionIdx']} is {names}, not {info['mouseName']}")
    choice = np.asarray(nwbfile.trials["choice"].data[:], dtype=object)[fitted]
    ours = np.array([CHOICE_CODES.get(str(c), np.nan) for c in choice])
    theirs = np.ravel(lg["choice"])[rows].astype("float64")
    wrong = int(np.sum(ours != theirs))
    if wrong:
        raise CompanionError(f"{path}: {wrong} of {rows.size} fitted trials have another choice than this session's (L=0, R=1)")
    same_state = int(np.sum(np.ravel(lg["stateID"])[rows].astype("float64") == state[fitted]))
    text = f"{rows.size} fitted trials (sessionIdx {info['sessionIdx']}) match the fit input's rows in order; choices all equal (L=0, R=1); stateID equal in {same_state} of {rows.size}"
    if "stateProb" in lg and rows.size:
        # The fit input keeps the HMM's own state order; glmhmm.mat puts them in the order of its stateNames.
        import itertools

        theirs, ours = np.asarray(lg["stateProb"], dtype="float64")[:, rows], prob[:, fitted]
        if theirs.shape == ours.shape:
            best = min(itertools.permutations(range(theirs.shape[0])), key=lambda order: float(np.max(np.abs(theirs[list(order)] - ours))))
            worst = float(np.max(np.abs(theirs[list(best)] - ours)))
            text += f"; posteriors equal the fit input's rows {list(best)} (max difference {worst:.2g})" if worst < 1e-6 else f"; posteriors differ from the fit input's by up to {worst:.3g} in any state order"
    return text


# ---- legacy timing ----


def add_legacy_timing(nwbfile, sync, spikebehav=None, sync_data=None):
    """Ryan's own iteration times and sync_data.mat's iteration starts, as legacy columns of ephys_iteration_edges."""
    import h5py

    table = nwbfile.processing["ecephys"]["ephys_iteration_edges"]
    n = len(table)
    rows, edge = [], np.asarray(table["edge_sample"].data[:])
    if spikebehav is not None:
        with h5py.File(spikebehav, "r") as f:
            legacy = np.ravel(f["itertime_sess"][()]).astype("float64")
        if legacy.size != n:
            raise CompanionError(f"{spikebehav}: {legacy.size} iteration times for {n} iterations")
        table.add_column("legacy_itertime", f"LEGACY, not this file's clock: Ryan Cho's iteration time from {Path(spikebehav).name} (itertime_sess): the trial pulse's sync-stream sample / rate plus ViRMEn's own time, used as probe seconds. Kept to reproduce his analyses; 'time' and 'time_on_<probe>' are the measured ones.", data=legacy)
        rows.append(("itertime.source", str(spikebehav), "SpikeBehavTSs.mat itertime_sess: one value per iteration, in session order."))
        for name in sync.probe_streams:
            ours = np.concatenate(sync.iteration_seconds_on_probe(name))
            known = np.isfinite(ours[:-1])  # not past a probe's cut
            diff = legacy - ours
            rows += [
                (f"itertime_minus_time_on_{name}_ms", _stats_ms(diff[:-1][known]), f"legacy_itertime - time_on_{name}, all but the final iteration, in ms. Ms-level from clock drift (no sync correction) and iteration 1's convention; hundreds of ms at ViRMEn stalls."),
                (f"itertime_over_20ms_{name}", str(int(np.sum(np.abs(diff[:-1]) > 0.02))), "Iterations (all but the final one) more than 20 ms off: ViRMEn stalls, where its logged time precedes the pulse."),
            ]
            if name == next(iter(sync.probe_streams)):
                rows.append(("final_iteration_minus_ours_s", f"{diff[-1]:.3f}", f"legacy_itertime - time_on_{name} at the final iteration, in s; often about -21.2 s (a known artifact of the final iteration in the legacy times)."))
    if sync_data is not None:
        starts = _sync_data_starts(sync_data, n)
        table.add_column("legacy_sync_data_sample", f"LEGACY: the first sync-stream sample of this iteration in {Path(sync_data).name} (Ryan's per-sample trial_index_nidq/iteration_index_nidq vectors, not stored densely here).", data=starts)
        delta = starts - edge
        valid = edge >= 0
        values, counts = np.unique(delta[valid], return_counts=True)
        top = values[np.argmax(counts)]
        rows += [
            ("sync_data.source", str(sync_data), "sync_data.mat: one trial and iteration index per sync-stream sample, NaN outside trials; its iteration starts are kept, not the dense vectors."),
            ("sync_data_minus_edge_samples", f"{int(top)} (all)" if counts.max() == valid.sum() else f"{int(top)} in {int(counts.max())} of {int(valid.sum())}; others {_stats_ms(delta[valid] / 1000.0).replace('min', 'samples: min')}", "legacy_sync_data_sample - edge_sample, in samples: most iterations start a constant 181 samples (~6 ms) after the pulse on Ryan's OneBox."),
        ]
    nwbfile.processing["ecephys"].add(_rows("legacy_timing", "Where the legacy_* columns of ephys_iteration_edges came from, and how they differ from this file's times.", rows))
    return {key: value for key, value, _ in rows}


def _sync_data_starts(path, n, chunk=20_000_000):
    """First sample of each (trial, iteration) in sync_data.mat, read a chunk at a time; n of them are expected."""
    import h5py

    starts, previous = [], (np.nan, np.nan)
    with h5py.File(path, "r") as f:
        group = f["sync_data"]
        trials, iterations = group["trial_index_nidq"], group["iteration_index_nidq"]
        length = trials.size
        for a in range(0, length, chunk):
            t = np.ravel(trials[..., a : a + chunk] if trials.shape[0] == 1 else trials[a : a + chunk])
            i = np.ravel(iterations[..., a : a + chunk] if iterations.shape[0] == 1 else iterations[a : a + chunk])
            t_prev = np.r_[previous[0], t[:-1]]
            i_prev = np.r_[previous[1], i[:-1]]
            change = np.isfinite(t) & np.isfinite(i) & ~((t == t_prev) & (i == i_prev))
            starts.append(np.flatnonzero(change) + a)
            previous = (t[-1], i[-1])
    starts = np.concatenate(starts).astype(np.int64)
    if starts.size != n:
        raise CompanionError(f"{path}: {starts.size} iterations start in sync_data, but the session has {n}")
    return starts
