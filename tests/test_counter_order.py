"""NIDQ recordings whose iteration counter was written once per iteration, but not in order."""

import h5py
import numpy as np
import pytest

from tank_lab_to_nwb.corrections import PROVISIONAL, read_corrections
from tank_lab_to_nwb.ephys import convert_session, verify
from tank_lab_to_nwb.ephys import spikeglx as sg
from tank_lab_to_nwb.ephys.convert_session import session_parser
from tank_lab_to_nwb.ephys.counter_order import CounterOrderError, counter_writes, restore_order
from tank_lab_to_nwb.ephys.session import SessionSyncError, build_session_sync
from tank_lab_to_nwb.virmen.verify import RoundTripError
from tests.test_ephys_convert import session  # noqa: F401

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
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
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
