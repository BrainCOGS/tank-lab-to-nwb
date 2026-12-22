"""OneBox recordings that lost iteration pulses: which iteration has none, its estimated time, and the flags in the file."""

import json

import h5py
import numpy as np
import pytest

from tank_lab_to_nwb.corrections import ESTIMATED, read_corrections
from tank_lab_to_nwb.ephys import convert_session, verify
from tank_lab_to_nwb.ephys import spikeglx as sg
from tank_lab_to_nwb.ephys.convert_session import session_parser
from tank_lab_to_nwb.ephys.pulse_gaps import PulseGapError, match_pulses
from tank_lab_to_nwb.ephys.session import SessionSyncError, build_session_sync
from tank_lab_to_nwb.virmen.verify import RoundTripError
from tests.synthetic_ephys import write_spikeglx
from tests.test_ephys_convert import _log
from tests.test_ephys_nidq_analog import rig1  # noqa: F401
from tests.test_ephys_onebox import HIGH, LOW, OBX_RATE, onebox, onebox_meta  # noqa: F401

FRAME, DELAY, WIDTH, END = 1 / 60, 2.5, 0.0021, 100.0


def recording(n_trials=8, n=100, stall=None, seed=0):
    """Logged times, the pulses of every iteration, their ends and the trial pulses, as (list per trial) x 3 and an array.

    Each trial's first pulse comes 12 ms late, 3.5 ms after its trial pulse. `stall` = (trial, iteration): that
    iteration's next one is logged 350 ms later, and its pulse waits for all but 60 ms of that.
    """
    rng, logged, pulses, trial_pulses, start = np.random.default_rng(seed), [], [], [], 1.0
    for t in range(n_trials):
        times = start + np.arange(n) * FRAME
        pulse = times + DELAY + rng.normal(0, 1.5e-4, n)
        if stall and stall[0] == t:
            times[stall[1] + 1 :] += 0.35 - FRAME
            pulse[stall[1] + 1 :] += 0.35 - FRAME
            pulse[stall[1]] += 0.29
        pulse[0] += 0.012
        logged.append(times)
        pulses.append(pulse)
        trial_pulses.append(pulse[0] - 0.0035)
        start = times[-1] + 1.5
    return logged, pulses, [p + WIDTH for p in pulses], np.array(trial_pulses)


def lose(made, lost):
    """match_pulses on a recording without the pulses in `lost` ({trial: iterations}); trial numbers from 0."""
    logged, pulses, falls, trial_pulses = made
    kept = [np.delete(np.arange(p.size), lost.get(t, [])) for t, p in enumerate(pulses)]
    match = match_pulses(logged, np.concatenate([p[k] for p, k in zip(pulses, kept)]), np.concatenate([f[k] for f, k in zip(falls, kept)]), trial_pulses, [k.size for k in kept], END)
    missing = {t: np.flatnonzero(flags).tolist() for t, flags in enumerate(np.split(match.missing, len(logged))) if flags.any()}
    return match, missing, np.concatenate(pulses)


@pytest.mark.parametrize("lost", [{3: [40]}, {3: [40, 41]}, {3: [40, 41, 42, 43, 44]}, {2: [10, 60], 3: [40], 6: [98]}, {3: [0]}, {3: [0, 50]}, {3: [1]}, {3: [99]}, {0: [0]}, {7: [30]}])
def test_the_lost_iterations_are_found_and_the_rest_keep_their_pulses(lost):
    match, missing, true = lose(recording(), lost)
    assert missing == lost
    measured = ~match.missing
    np.testing.assert_array_equal(match.seconds[measured], true[measured])
    assert np.all(np.diff(match.seconds) > 0)
    first = np.arange(true.size) % 100 == 0
    assert np.abs(match.seconds - true)[match.missing & ~first].max(initial=0) < 0.001
    # A trial's first iteration is estimated at the trial's own pulse, which is 3.5 ms before it here.
    assert np.array_equal(match.from_trial_pulse, match.missing & first)
    np.testing.assert_allclose((true - match.seconds)[match.from_trial_pulse], 0.0035)
    assert np.all((match.earliest <= true + 1e-12) & (true <= match.latest + 1e-12))
    assert np.array_equal(match.possible_error > 0, match.missing | match.uncertain)


def test_a_recording_without_gaps_is_left_alone():
    match, missing, true = lose(recording(), {})
    assert missing == {} and match.trials == [] and not match.uncertain.any() and not match.possible_error.any()
    np.testing.assert_array_equal(match.seconds, true)


def test_a_pulse_lost_at_a_stall_is_bounded_by_the_stall():
    """The log can't say when in the stall the lost pulse came, so the possible error has to cover it."""
    match, missing, true = lose(recording(stall=(3, 40)), {3: [40]})
    at = 340
    assert missing == {3: [40]}
    assert 0.28 < match.possible_error[at] < 0.36 and match.earliest[at] <= true[at] <= match.latest[at]
    for beside in (39, 41):
        match, missing, true = lose(recording(stall=(3, 40)), {3: [beside]})
        assert match.uncertain[300 + beside] or missing == {3: [beside]}
        assert match.earliest[300 + beside] <= true[300 + beside] <= match.latest[300 + beside]


def test_a_long_pulse_says_which_iteration_ran_into_it():
    """The pulse before the gap is 15 ms late, so times alone would give it to the lost iteration."""
    made = recording()
    made[1][3][40] += 0.013
    made[2][3][40] = made[1][3][41] + WIDTH
    match, missing, _ = lose(made, {3: [41]})
    assert missing == {3: [41]}
    made[2][3][40] = made[1][3][40] + WIDTH
    match, missing, _ = lose(made, {3: [41]})
    assert match.uncertain[[340, 341]].all()  # without the long pulse it could be either, and that is said


def test_a_gap_hidden_by_the_next_trials_first_pulse_is_found():
    """Trial 4's first pulse was counted in trial 3, which then has the right count although it lost a pulse."""
    logged, pulses, falls, trial_pulses = recording()
    kept = np.delete(np.concatenate(pulses), 340), np.delete(np.concatenate(falls), 340)
    match = match_pulses(logged, *kept, trial_pulses, [100, 100, 100, 100, 99, 100, 100, 100], END)
    assert np.flatnonzero(match.missing).tolist() == [340] and match.trials == [3, 4]


def test_matches_that_cannot_be_trusted_are_refused():
    made = recording()
    with pytest.raises(PulseGapError, match="trial 4: 30 of 100 logged iterations have no pulse, more than 25%"):
        lose(made, {3: list(range(20, 50))})
    logged, pulses, falls, trial_pulses = made
    extra = np.sort(np.append(np.concatenate(pulses), pulses[3][50] + 0.005))
    with pytest.raises(PulseGapError, match="trial 4: 1 more pulses than the 100 logged"):
        match_pulses(logged, extra, extra + WIDTH, trial_pulses, [100, 100, 100, 101, 100, 100, 100, 100], END)
    with pytest.raises(PulseGapError, match="7 trial pulses for 8 logged trials"):
        match_pulses(logged, np.concatenate(pulses), np.concatenate(falls), trial_pulses[:-1], [100] * 8, END)
    with pytest.raises(PulseGapError, match="trials 1 to 8: no trial on the same ViRMEn clock has every pulse"):
        lose(made, {t: [50] for t in range(8)})
    moved = [p.copy() for p in pulses]
    moved[3][1:] += np.random.default_rng(1).uniform(0, 0.012, 99)  # pulses that don't follow this log
    with pytest.raises(PulseGapError, match="trial 4|trials 4"):
        lose((logged, [np.sort(p) for p in moved], falls, trial_pulses), {3: [40]})
    at_end = pulses[7][95] + 0.005  # the recording stopped before the log did
    with pytest.raises(PulseGapError, match="trial 8: the recording ends before"):
        match_pulses(logged, np.concatenate(pulses)[:796], np.concatenate(falls)[:796], trial_pulses, [100] * 7 + [96], at_end)


def blank(onebox, lost):  # noqa: F811
    """Write the fixture's recording again without the pulses in `lost` ({trial: iterations})."""
    iteration = onebox["iteration"].copy()
    for trial, iterations in lost.items():
        for i in iterations:
            rise = onebox["iteration_rises"][trial][i]
            iteration[rise : rise + int(0.0026 * OBX_RATE)] = LOW
    old = np.fromfile(onebox["obx"], dtype="<i2").reshape(-1, 4)
    write_spikeglx(onebox["raw"], "run_g0_t0.obx0.obx", [old[:, 0], onebox["trial"], iteration, old[:, 3]], onebox_meta())


LOST = {1: [0, 30], 2: [40, 41]}


def converted(onebox, monkeypatch):  # noqa: F811
    """(file, report) of the fixture's session."""
    monkeypatch.setattr(convert_session, "build_session_sync", lambda raw, log, **options: build_session_sync(raw, onebox["log"], file="log.mat", **options))
    path = convert_session.convert(onebox["tmp"] / "log.mat", onebox["raw"], onebox["tmp"] / "out", {"imec0": onebox["sorter"]}, raw_bands=(), sync_edges=False)
    return path, json.loads(path.with_suffix(".report.json").read_text())


def test_a_onebox_session_with_gaps_converts_with_its_estimates_flagged(onebox, monkeypatch):  # noqa: F811
    blank(onebox, LOST)
    path, report = converted(onebox, monkeypatch)
    sizes = [r.size for r in onebox["iteration_rises"]]
    rises, offsets = np.concatenate(onebox["iteration_rises"]), np.concatenate([[0], np.cumsum(sizes)])
    lost = np.concatenate([offsets[t] + np.array(i) for t, i in LOST.items()])
    with h5py.File(path, "r") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        source, edge, time = table["time_source"].asstr()[:], table["edge_sample"][:], table["time"][:]
        assert np.flatnonzero(edge < 0).tolist() == lost.tolist() == np.flatnonzero(source != "measured pulse").tolist()
        assert source[offsets[1]] == "ESTIMATED at the trial pulse" and source[offsets[2] + 40] == "ESTIMATED from the log"
        kept = np.setdiff1d(np.arange(rises.size), lost)
        np.testing.assert_array_equal(edge[kept], rises[kept])
        np.testing.assert_array_equal(time[kept], (rises[kept] - 0.5) / OBX_RATE)
        assert np.abs(time - (rises - 0.5) / OBX_RATE).max() < 0.005 and np.all(np.diff(time) > 0)
        assert np.all(table["possible_error"][:][lost] > 0) and np.isnan(table["edge_time"][:][lost]).all()
        assert "pulse wasn't recorded" in table["edge_sample"].attrs["description"]
        (row,) = read_corrections(f)
        assert row["status"] == ESTIMATED and row["count"] == "4 iterations"
        assert "Estimated: trial 2: 1, 31; trial 3: 41-42" in row["what"]
        assert "estimates, not measurements" in f["general/notes"].asstr()[()]
    alignment = report["alignment"]
    assert (alignment["vectors"], alignment["gaps.estimated"], alignment["gaps.estimated_from_trial_pulse"]) == ("estimated_gaps", "4", "1")


def test_a_session_without_gaps_has_nothing_new_in_it(onebox, monkeypatch):  # noqa: F811
    sync = build_session_sync(onebox["raw"], onebox["log"])
    plain = build_session_sync(onebox["raw"], onebox["log"], estimate_missing_pulses=False)
    assert sync.match is None and sync.vectors == "regular" and sync.session.corrections == []
    np.testing.assert_array_equal(np.concatenate(sync.iteration_seconds), np.concatenate(plain.iteration_seconds))
    path, report = converted(onebox, monkeypatch)
    assert not any(key.startswith("gaps.") for key in report["alignment"])
    with h5py.File(path, "r") as f:
        assert "time_source" not in f["processing/ecephys/ephys_iteration_edges"]


def test_gaps_can_be_refused_instead(onebox):  # noqa: F811
    blank(onebox, LOST)
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(onebox["raw"], onebox["log"], estimate_missing_pulses=False)
    with pytest.raises(SessionSyncError, match="only with iteration_time 'edge'"):
        build_session_sync(onebox["raw"], onebox["log"], iteration_time="pipeline_index")
    arguments = ["log.mat", "raw", "out", "imec0=ks"]
    assert session_parser().parse_args(arguments).estimate_missing_pulses is True
    assert session_parser().parse_args([*arguments, "--no-estimate-missing-pulses"]).estimate_missing_pulses is False


def test_an_untrustworthy_match_says_why(onebox):  # noqa: F811
    blank(onebox, {t: [30] for t in range(4)})
    with pytest.raises(SessionSyncError, match="can't be matched to the log: trials 1 to 4: no trial on the same"):
        build_session_sync(onebox["raw"], onebox["log"])


def test_a_log_of_another_length_is_still_refused(onebox):  # noqa: F811
    blank(onebox, LOST)
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(onebox["raw"], _log(onebox["schedule"][:-1]))


@pytest.mark.parametrize("column, change, message", [
    ("time_source", lambda c, i: c.__setitem__(i, "measured pulse"), "one for one"),
    ("edge_sample", lambda c, i: c.__setitem__(i, c[i - 1] + 400), "one for one"),
    ("possible_error", lambda c, i: c.__setitem__(i, 0.0), "possible_error"),
])
def test_the_check_catches_an_estimate_passed_off_as_measured(onebox, monkeypatch, column, change, message):  # noqa: F811
    blank(onebox, LOST)
    path, _ = converted(onebox, monkeypatch)
    sync = build_session_sync(onebox["raw"], onebox["log"], file="log.mat")
    lost = int(np.flatnonzero(sync.match.missing)[1])
    with h5py.File(path, "r+") as f:
        assert verify._check_estimates(f, sync) == 4
        change(f[f"processing/ecephys/ephys_iteration_edges/{column}"], lost)
        with pytest.raises(RoundTripError, match=message):
            verify._check_estimates(f, sync)


def test_a_nidq_is_never_estimated(rig1):  # noqa: F811
    """A NIDQ with one pulse per iteration is checked for a shift, but one with pulses missing is refused as before."""
    path = next(rig1["raw"].glob("*.nidq.bin"))
    data = np.memmap(path, dtype="<i2", mode="r+").reshape(-1, sg.open_stream(path).n_channels)
    rise = rig1["iteration_rises"][1][30]
    data[rise : rise + int(0.0026 * sg.open_stream(path).rate), 2] = LOW
    data.flush()
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(rig1["raw"], _log(rig1["schedule"]), file="log.mat", behavior_lines=dict(source="analog"))


def tail(onebox, lost, extra):  # noqa: F811
    """`blank`, plus `extra` pulses a frame apart after the log's last iteration. Returns their rises."""
    last = onebox["iteration_rises"][-1][-1]
    rises = last + np.round(OBX_RATE * np.arange(1, extra + 1) * 0.016).astype(int)
    for rise in rises:
        onebox["iteration"][rise : rise + int(0.0026 * OBX_RATE)] = HIGH
    blank(onebox, lost)
    return rises


@pytest.mark.parametrize("lost, extra", [({3: [0]}, 1), ({3: [0]}, 2), ({3: [30]}, 1), ({1: [30]}, 1), ({1: [30], 3: [20, 21]}, 3)], ids=str)
def test_gaps_and_pulses_after_the_log_are_solved_together(onebox, monkeypatch, lost, extra):  # noqa: F811
    """A lost pulse and an unlogged one leave the count right, or nearly: a count alone would shift every iteration between them."""
    tail(onebox, lost, extra)
    path, _ = converted(onebox, monkeypatch)
    rises, sizes = np.concatenate(onebox["iteration_rises"]), [r.size for r in onebox["iteration_rises"]]
    at = np.concatenate([sum(sizes[:t]) + np.array(i) for t, i in lost.items()])
    with h5py.File(path, "r") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        edge = table["edge_sample"][:]
        assert np.flatnonzero(edge < 0).tolist() == at.tolist()
        kept = np.setdiff1d(np.arange(rises.size), at)
        np.testing.assert_array_equal(edge[kept], rises[kept])
        rows = read_corrections(f)
        assert len(rows) == 2 and any(row["status"] == ESTIMATED and row["count"] == f"{at.size} iterations" for row in rows)
        assert any(row["status"] != ESTIMATED and str(extra) in row["count"] for row in rows)


@pytest.mark.parametrize("late", [0.006, 0.0125, 0.3, 1.5, 30.0])
def test_the_recordings_last_pulse_is_late_and_that_is_no_doubt(late):
    logged, pulses, falls, trial_pulses = recording()
    pulses[-1][-1] += late
    falls[-1][-1] += late
    true = np.concatenate(pulses)
    match = match_pulses(logged, true, np.concatenate(falls), trial_pulses, [100] * 8, END, may_end_early=True)
    assert not match.missing.any() and not match.uncertain.any() and match.unlogged == 0


def test_a_rig_that_runs_slowly_is_not_a_shift():
    """In trial 4 every frame takes 90 ms and every pulse is 25 to 80 ms late, but none waits until the next one is due."""
    logged, pulses, falls, trial_pulses = recording()
    rng = np.random.default_rng(4)
    begin, late = logged[3][0], rng.uniform(0.025, 0.08, 100)
    for t in range(4, 8):
        for part in (logged, pulses, falls):
            part[t] = part[t] + 100 * 0.09
        trial_pulses[t] += 100 * 0.09
    logged[3] = begin + np.arange(100) * 0.09
    pulses[3] = logged[3] + DELAY + late
    falls[3] = pulses[3] + 0.01
    trial_pulses[3] = pulses[3][0] - 0.0162
    match, missing, true = lose((logged, pulses, falls, trial_pulses), {})
    assert missing == {} and not match.uncertain.any()
    np.testing.assert_array_equal(match.seconds, true)


@pytest.mark.parametrize("start, stop", [(20, 80), (20, 50), (40, 46)])
def test_a_right_count_is_still_checked_for_a_shift(start, stop):
    """An extra pulse and a lost one in a middle trial: 100 pulses for 100 iterations, and those between would be one off."""
    logged, pulses, falls, trial_pulses = recording()
    shifted = pulses[3].copy()
    shifted[start:stop] = pulses[3][start + 1 : stop + 1]
    shifted[stop] = pulses[3][stop] + 0.004
    pulses[3] = np.sort(shifted)
    falls = [p + WIDTH for p in pulses]
    with pytest.raises(PulseGapError, match="trial 4"):
        match_pulses(logged, np.concatenate(pulses), np.concatenate(falls), trial_pulses, [100] * 8, END)


def test_a_boundary_pulse_is_judged_by_the_trial_pulse_across_a_restart():
    """Trial 3 lost its last pulse and trial 4's first came 8 ms before its trial pulse, so the split gave it to trial 3."""
    logged, pulses, falls, trial_pulses = recording(n_trials=6)
    origin = logged[3][0] - 0.1
    for t in range(3, 6):
        logged[t] = logged[t] - origin
    pulses[3][0] = trial_pulses[3] - 0.008
    falls[3][0] = pulses[3][0] + WIDTH
    true = np.concatenate(pulses)
    match = match_pulses(logged, np.delete(true, 299), np.delete(np.concatenate(falls), 299), trial_pulses, [100, 100, 100, 99, 100, 100], 30.0)
    assert match.missing[299] or match.uncertain[[299, 300]].all()
    assert match.seconds[300] == true[300] or match.uncertain[300]
    assert match.earliest[299] <= true[299] <= match.latest[299]


@pytest.mark.parametrize("late", np.arange(4, 26) / 1000)
def test_a_late_pulse_before_a_gap_is_never_silently_given_to_the_lost_iteration(late):
    made = recording()
    made[1][3][40] += late
    made[2][3][40] += late
    made[1][3][41] = max(made[1][3][41], made[2][3][40] + 0.0005)  # it can't have come before the one it follows
    match, missing, true = lose(made, {3: [41]})
    assert missing == {3: [41]} or match.uncertain[341] and match.possible_error[340] > 0
    both = [340, 341]
    assert np.all(match.earliest[both] <= true[both] + 1e-9) and np.all(true[both] <= match.latest[both] + 1e-9)
