"""NIDQ recordings whose iteration counter was written once per iteration, but not in order."""

import h5py
import numpy as np
import pytest

from tank_lab_to_nwb.corrections import PROVISIONAL, read_corrections
from tank_lab_to_nwb.ephys import convert_session, verify
from tank_lab_to_nwb.ephys import spikeglx as sg
from tank_lab_to_nwb.ephys.convert_session import session_parser
from tank_lab_to_nwb.ephys.counter_order import CounterOrderError, counter_writes, fill_gaps, restore_order
from tank_lab_to_nwb.ephys.session import SessionSyncError, build_session_sync
from tank_lab_to_nwb.virmen.verify import RoundTripError
from tests.synthetic_ephys import sync_word
from tests.test_ephys_convert import INTERCEPT, SLOPE, _log, session  # noqa: F401

RATE, FRAME = 5000.0, 0.012
# The orders seen on the rigs, as the iteration whose value each write in a row carries.
ORDERS = {"neighbours": [1, 0], "ends swapped": [5, 1, 2, 3, 4, 0], "one early": [3, 0, 1, 2], "one late": [1, 2, 3, 0], "mixed": [5, 0, 6, 1, 2, 3, 4]}


def recording(n_trials=4, n=150):
    """(values, samples) of every write after iteration 1, the trial pulses' samples, and the logged times."""
    values, samples, trial_samples, logged = [], [], [], []
    for t in range(n_trials):
        times = 1.0 + t * 4 + np.arange(n) * FRAME
        at = np.round((times + 0.5) * RATE).astype(int)
        logged.append(times)
        trial_samples.append(at[0])
        values.append(np.arange(1, n + 1) % 64)
        samples.append(at)
    return np.concatenate(values), np.concatenate(samples), np.array(trial_samples), logged


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
@pytest.mark.parametrize("start", [20, 60])  # 60: across the counter's return to 0
def test_every_write_keeps_its_time_and_the_stretch_is_flagged(order, start):
    values, samples, trial_samples, logged = recording()
    at = 150 + start - 1  # trial 2, iteration `start`
    swapped = values.copy()
    swapped[at : at + len(order)] = values[at + np.array(order)]
    match, edge = restore_order(swapped, samples, trial_samples, logged, RATE)
    np.testing.assert_array_equal(edge, samples)
    np.testing.assert_array_equal(match.seconds, (samples - 0.5) / RATE)
    assert np.flatnonzero(match.uncertain).tolist() == list(range(at, at + len(order))) and match.trials == [1]
    assert np.array_equal(match.possible_error > 0, match.uncertain)
    for place, iteration in enumerate(order):  # each one's own value lies within its bounds
        assert match.earliest[at + iteration] <= match.seconds[at + place] <= match.latest[at + iteration]


def test_the_possible_error_covers_the_wait_in_the_queue():
    """Ten writes that waited 60 ms: a swap among them is uncertain by the wait, not only by a frame."""
    values, samples, trial_samples, logged = recording()
    samples[180:190] += int(0.06 * RATE)
    samples[190:] += int(0.06 * RATE)
    trial_samples[2:] += int(0.06 * RATE)
    values[[184, 185]] = values[[185, 184]]
    match, _ = restore_order(values, samples, trial_samples, logged, RATE)
    assert np.flatnonzero(match.uncertain).tolist() == [184, 185] and match.possible_error.max() == pytest.approx(0.06, abs=0.001)


def test_a_missing_doubled_or_wrong_value_is_refused():
    values, samples, trial_samples, logged = recording()
    with pytest.raises(CounterOrderError, match="trial 2: 149 counter writes for 150 logged iterations"):
        restore_order(np.delete(values, 200), np.delete(samples, 200), trial_samples, logged, RATE)
    twice = values.copy()
    twice[200] = twice[199]
    with pytest.raises(CounterOrderError, match=r"trial 2: the counter's values aren't each iteration once \(first at iteration 51\)"):
        restore_order(twice, samples, trial_samples, logged, RATE)
    with pytest.raises(CounterOrderError, match="4 trial pulses for 3 logged trials"):
        restore_order(values, samples, trial_samples, logged[:3], RATE)


def test_the_lines_cleared_when_virmen_ends_are_not_an_iteration():
    values, samples, trial_samples, logged = recording()
    match, edge = restore_order(np.append(values, 0), np.append(samples, samples[-1] + 40), trial_samples, logged, RATE)
    assert edge.size == samples.size and not match.uncertain.any()


def test_lines_that_change_a_sample_apart_are_one_write():
    counter = np.repeat([1, 0, 2, 3, 7, 4], [50, 1, 50, 50, 1, 50])  # 1 -> 2 and 3 -> 4, each over two samples
    values, samples = counter_writes(counter, RATE)
    assert values.tolist() == [2, 3, 4] and samples.tolist() == [50, 101, 152]  # where bit 0 changed


def swap(session, trial, iterations):  # noqa: F811
    """Swap two iterations' counter values in the fixture's own (synthetic) recording. Returns the edges as they were."""
    before = build_session_sync(session["raw"], session["log"], file="log.mat")
    path = next(session["raw"].glob("*.nidq.bin"))
    data = np.memmap(path, dtype="<i2", mode="r+").reshape(-1, sg.open_stream(path).n_channels)
    edges = before.edges[trial]
    a, b = (slice(edges[i], edges[i + 1]) for i in iterations)
    low, high = (int(data[part.start + 5, 0] >> 2 & 63) for part in (a, b))
    for part, value in ((a, high), (b, low)):
        data[part, 0] = data[part, 0] & ~(63 << 2) | value << 2
    data.flush()
    return before


def converted(session, monkeypatch, **options):  # noqa: F811
    monkeypatch.setattr(convert_session, "build_session_sync", lambda raw, log, **more: build_session_sync(raw, session["log"], file="log.mat", **more))
    return convert_session.convert(session["tmp"] / "log.mat", session["raw"], session["tmp"] / "out", {"imec0": session["sorter"]}, raw_bands=(), sync_edges=False, **options)


def test_a_session_out_of_order_converts_only_when_asked(session, monkeypatch):  # noqa: F811
    before = swap(session, 2, (40, 43))
    with pytest.raises(SessionSyncError, match="--restore-counter-order"):
        build_session_sync(session["raw"], session["log"], file="log.mat")
    path = converted(session, monkeypatch, restore_counter_order=True)
    offset = sum(e.size for e in before.edges[:2])
    with h5py.File(path, "r") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        np.testing.assert_array_equal(table["edge_sample"][:], np.concatenate(before.edges))
        np.testing.assert_array_equal(table["pipeline_index"][:], np.concatenate(before.iteration_idx_vector))
        np.testing.assert_array_equal(table["time"][:], np.concatenate(before.iteration_seconds))
        assert np.flatnonzero(table["uncertain"][:]).tolist() == list(range(offset + 40, offset + 44))
        assert set(table["time_source"].asstr()[:]) == {"measured pulse"}
        (row,) = read_corrections(f)
        assert row["status"] == PROVISIONAL and row["count"] == "4 iterations" and "Uncertain: trial 3: 41-44" in row["what"]
        assert "PROVISIONAL CORRECTION" in f["general/notes"].asstr()[()]


def test_a_session_in_order_is_the_same_with_the_option(session):  # noqa: F811
    plain = build_session_sync(session["raw"], session["log"], file="log.mat")
    asked = build_session_sync(session["raw"], session["log"], file="log.mat", restore_counter_order=True)
    assert asked.match is None and asked.vectors == plain.vectors == "regular" and asked.session.corrections == []
    np.testing.assert_array_equal(np.concatenate(asked.edges), np.concatenate(plain.edges))
    arguments = ["log.mat", "raw", "out", "imec0=ks"]
    assert session_parser().parse_args(arguments).restore_counter_order is False
    assert session_parser().parse_args([*arguments, "--restore-counter-order"]).restore_counter_order is True


@pytest.mark.parametrize("column, message", [("uncertain", "isn't flagged as uncertain"), ("edge_sample", "of its own"), ("possible_error", "possible_error")])
def test_the_check_catches_a_hidden_swap(session, monkeypatch, column, message):  # noqa: F811
    swap(session, 2, (40, 43))
    path = converted(session, monkeypatch, restore_counter_order=True)
    sync = build_session_sync(session["raw"], session["log"], file="log.mat", restore_counter_order=True)
    first = int(np.flatnonzero(sync.match.uncertain)[0])
    with h5py.File(path, "r+") as f:
        verify._check_order(f, sync)
        data = f[f"processing/ecephys/ephys_iteration_edges/{column}"]
        data[first] = data[first] + 3 if column == "edge_sample" else 0
        with pytest.raises(RoundTripError, match=message):
            verify._check_order(f, sync)


def test_writes_that_come_out_in_a_burst_are_read_before_the_next_one(session, monkeypatch):  # noqa: F811
    """Held-up writes can follow each other within 0.6 ms (seen on a rig): each still reads its own value."""
    before = swap(session, 2, (40, 43))
    path = next(session["raw"].glob("*.nidq.bin"))
    data = np.memmap(path, dtype="<i2", mode="r+").reshape(-1, sg.open_stream(path).n_channels)
    edge, following = before.edges[1][60], before.edges[1][61]
    data[edge : following - 3, 0] = data[edge - 1, 0]  # iteration 61's write waits until 3 samples before the next
    data.flush()
    with h5py.File(converted(session, monkeypatch, restore_counter_order=True), "r") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        at = before.edges[0].size + 60
        assert table["edge_sample"][at] == following - 3 and not table["uncertain"][at]


def _hide(session, iterations):  # noqa: F811
    """Hold the counter at the value before for (trial, iteration) pairs, counted from 0, in the fixture's own recording."""
    before = build_session_sync(session["raw"], session["log"], file="log.mat")
    path = next(session["raw"].glob("*.nidq.bin"))
    data = np.memmap(path, dtype="<i2", mode="r+").reshape(-1, sg.open_stream(path).n_channels)
    for trial, i in sorted(iterations):
        edges = before.edges[trial]
        part = slice(edges[i], edges[i + 1] if i + 1 < edges.size else None)
        data[part, 0] = data[part, 0] & ~(63 << 2) | data[edges[i] - 1, 0] & 63 << 2
    data.flush()
    return before


@pytest.mark.parametrize("hidden", [[40], [40, 41, 42], [1], [149], [10, 80, 149], [62, 63, 64]], ids=str)
def test_a_skipped_value_says_which_iteration_is_missing(hidden):
    values, samples, trial_samples, logged = recording()
    at = 150 + np.array(hidden)
    keep = np.setdiff1d(np.arange(values.size), at)
    match, edge = fill_gaps(values[keep], samples[keep], trial_samples, logged, RATE, 60.0)
    assert np.flatnonzero(match.missing).tolist() == at.tolist() and match.trials == [1]
    np.testing.assert_array_equal(edge[keep], samples[keep])
    np.testing.assert_array_equal(match.seconds[keep], (samples[keep] - 0.5) / RATE)
    np.testing.assert_allclose(match.seconds[at], (samples[at] - 0.5) / RATE, atol=0.0003)
    assert np.array_equal(match.possible_error > 0, match.missing) and not match.uncertain.any()


def test_the_last_write_of_a_session_can_be_late_until_the_recording_ends():
    values, samples, trial_samples, logged = recording()
    for cleared in (False, True):  # ViRMEn may still clear the lines when it ends
        v, at = (np.append(values[:-1], 0), np.append(samples[:-1], samples[-1] + 100)) if cleared else (values[:-1], samples[:-1])
        match, _ = fill_gaps(v, at, trial_samples, logged, RATE, 60.0)
        assert np.flatnonzero(match.missing).tolist() == [values.size - 1]
        assert match.latest[-1] == pytest.approx(60.0, abs=0.01)


def test_gaps_the_values_dont_explain_are_refused():
    values, samples, trial_samples, logged = recording()
    keep = lambda *drop: np.setdiff1d(np.arange(values.size), drop)  # noqa: E731
    with pytest.raises(CounterOrderError, match="too many to tell"):
        fill_gaps(values[(k := keep(*range(170, 240)))], samples[k], trial_samples, logged, RATE, 60.0)
    swapped = values.copy()
    swapped[[190, 191]] = values[[191, 190]]
    with pytest.raises(CounterOrderError, match="out of order"):
        fill_gaps(swapped[(k := keep(200))], samples[k], trial_samples, logged, RATE, 60.0)
    with pytest.raises(CounterOrderError, match="counter writes for"):
        fill_gaps(np.insert(values, 200, 7), np.insert(samples, 200, samples[200] - 10), trial_samples, logged, RATE, 60.0)
    late = samples.copy()
    late[210:300] += int(0.05 * RATE)
    with pytest.raises(CounterOrderError, match="don't follow the log"):
        fill_gaps(values[(k := keep(200))], late[k], trial_samples, logged, RATE, 60.0)


def test_a_session_whose_counter_skips_iterations_converts_with_them_flagged(session, monkeypatch):  # noqa: F811
    before = _hide(session, [(1, 60), (4, session["schedule"][4][1].size - 1)])
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(session["raw"], session["log"], file="log.mat", estimate_missing_pulses=False)
    with h5py.File(converted(session, monkeypatch), "r") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        true, missing = np.concatenate(before.edges), [before.edges[0].size + 60, sum(e.size for e in before.edges) - 1]
        source = table["time_source"].asstr()[:]
        assert np.flatnonzero(source != "measured pulse").tolist() == missing and np.flatnonzero(table["edge_sample"][:] == -1).tolist() == missing
        rest = np.delete(np.arange(true.size), missing)
        np.testing.assert_array_equal(table["edge_sample"][:][rest], true[rest])
        np.testing.assert_array_equal(table["time"][:][rest], np.concatenate(before.iteration_seconds)[rest])
        assert abs(table["time"][:][missing[0]] - np.concatenate(before.iteration_seconds)[missing[0]]) < 0.003
        (row,) = read_corrections(f)
        assert row["status"] == PROVISIONAL and row["count"] == "2 iterations" and "Estimated: trial 2: 61" in row["what"]


def test_the_check_catches_a_measured_flag_on_another_iterations_write(session, monkeypatch):  # noqa: F811
    _hide(session, [(1, 60)])
    path = converted(session, monkeypatch)
    sync = build_session_sync(session["raw"], session["log"], file="log.mat")
    with h5py.File(path, "r+") as f:
        assert verify._check_estimates(f, sync) == 1
        table = f["processing/ecephys/ephys_iteration_edges"]
        at = int(np.flatnonzero(table["edge_sample"][:] == -1)[0])
        for name in ("edge_sample", "time_source"):  # move the gap by one
            table[name][at], table[name][at + 1] = table[name][at + 1], table[name][at]
        with pytest.raises(RoundTripError, match="own number"):
            verify._check_estimates(f, sync)


def _last_trial(n, lost, cleared=None, late=0):
    """One trial of n iterations without the writes in `lost` (1-based); `cleared`: seconds after the last write that the lines are cleared."""
    logged = np.arange(n) * 0.016
    true = 1000 + np.arange(n) * 80
    true[-1] += late
    keep = ~np.isin(np.arange(1, n + 1), lost)
    values, samples = np.arange(1, n + 1)[keep] % 64, true[keep]
    if cleared is not None:
        values, samples = np.append(values, 0), np.append(samples, true[-1] + round(cleared * RATE))
    return logged, true, values, samples


def test_lines_cleared_at_shutdown_are_not_the_64th_iteration():
    logged, true, values, samples = _last_trial(65, [64, 65], cleared=0.5)
    match, edge = fill_gaps(values, samples, true[:1], [logged], RATE, 5.0)
    assert np.flatnonzero(match.missing).tolist() == [63, 64] or match.uncertain[63]
    assert match.earliest[63] <= (true[63] - 0.5) / RATE <= match.latest[63]
    if not match.uncertain[63]:
        assert edge[63] == -1


def test_a_real_return_to_0_is_kept_after_a_lost_63():
    logged, true, values, samples = _last_trial(64, [63])
    match, edge = fill_gaps(values, samples, true[:1], [logged], RATE, 5.0)
    assert np.flatnonzero(match.missing).tolist() == [62] and edge[63] == true[63]


def test_a_last_0_that_could_be_either_keeps_its_edge_and_is_flagged():
    logged, true, values, samples = _last_trial(64, [63], late=round(0.6 * RATE))  # as late as last writes often are
    match, edge = fill_gaps(values, samples, true[:1], [logged], RATE, 5.0)
    assert edge[63] == true[63] and match.uncertain[63] and match.possible_error[63] >= 0.5
    logged, true, values, samples = _last_trial(64, [], late=round(0.6 * RATE))
    match, edge = restore_order(values, samples, true[:1], [logged], RATE)
    assert edge[63] == true[63] and match.uncertain[63]


def test_a_swap_that_bit_0_doesnt_show_is_refused_or_restored(session, monkeypatch):  # noqa: F811
    """Iterations 20 and 22 swapped: both even, so bit 0 looks regular."""
    before = swap(session, 1, (19, 21))
    with pytest.raises(SessionSyncError, match="--restore-counter-order"):
        build_session_sync(session["raw"], session["log"], file="log.mat")
    offset = before.edges[0].size
    with h5py.File(converted(session, monkeypatch, restore_counter_order=True), "r+") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        np.testing.assert_array_equal(table["edge_sample"][:], np.concatenate(before.edges))
        assert np.flatnonzero(table["uncertain"][:]).tolist() == list(range(offset + 19, offset + 22))
        (row,) = read_corrections(f)
        assert row["status"] == PROVISIONAL


def test_the_check_reads_all_six_bits_of_a_regular_session(session, monkeypatch):  # noqa: F811
    path = converted(session, monkeypatch)
    sync = build_session_sync(session["raw"], session["log"], file="log.mat")
    with h5py.File(path, "r") as f:
        assert verify._check_estimates(f, sync) == 0
        swap(session, 1, (19, 21))  # the recording now says what the file hides
        with pytest.raises(RoundTripError, match="reads another number"):
            verify._check_estimates(f, sync)


def test_the_check_catches_a_late_last_0_passed_off_as_an_iteration(session, monkeypatch):  # noqa: F811
    """The last trial ends at iteration 64 here, and its 0 comes 0.6 s late: the counter's return to 0, or ViRMEn's end."""
    start, times = session["schedule"][-1]
    schedule = [*session["schedule"][:-1], (start, times[:64])]
    word, edges = sync_word(schedule, n_samples=session["n_nidq"], slope=SLOPE, intercept=INTERCEPT, late={(4, 63): 0.6})
    word.view(np.int16).tofile(next(session["raw"].glob("*.nidq.bin")))
    session["log"] = _log(schedule)
    path = converted(session, monkeypatch, restore_counter_order=True)
    sync = build_session_sync(session["raw"], session["log"], file="log.mat", restore_counter_order=True)
    with h5py.File(path, "r+") as f:
        table = f["processing/ecephys/ephys_iteration_edges"]
        assert verify._check_estimates(f, sync) == 0
        assert table["edge_sample"][-1] == edges[-1][-1] and table["uncertain"][-1] and table["possible_error"][-1] > 0.5
        (row,) = read_corrections(f)
        assert row["status"] == PROVISIONAL and row["count"] == "1 iterations"
        table["uncertain"][-1] = False
        with pytest.raises(RoundTripError, match="ViRMEn clearing the counter"):
            verify._check_estimates(f, sync)
