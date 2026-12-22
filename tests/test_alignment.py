"""The NWB side of the imaging alignment: the time-zero shift and the trial in progress.

The clock fit, packet matching and frame labels are u19_alignment's and are tested there
(U19-pipeline-python packages/u19-alignment/tests); test_imaging_nwb checks the converter uses them unchanged.
"""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tank_lab_to_nwb.imaging.alignment import (
    AlignmentError,
    in_progress_series,
    iteration_clock,
    session_start_shift,
    shifted_session,
)
from tank_lab_to_nwb.virmen.session import normalize_log
from tests.synthetic_log import make_block, make_log, make_trial, scalar


def _two_trials_log(**extra):
    first = make_trial(start=10.0, n_frames=3, n_iti=2)
    second = make_trial(start=20.0, n_frames=2, n_iti=1)
    return make_log([make_block([first, second])], **extra)


def _in_progress(start=30.0, n=2, allocated=6):
    time = np.zeros((allocated, 1))
    time[:n, 0] = np.arange(n) * 0.25
    position = np.zeros((allocated, 3))
    position[:n] = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]][:n]
    return dict(
        currentIt=scalar(n),
        currentTrial=dict(
            start=scalar(start), time=time, position=position, velocity=position * 2, collision=np.zeros((allocated, 1), dtype=bool),
            sensorDots=np.zeros((allocated, 5), dtype="int16"), viStart=np.array([[9]], dtype="uint32"), choice=np.zeros((0, 0)), comment="",
        ),
    )


def test_shift_is_zero_when_imaging_starts_after_the_session():
    assert session_start_shift(np.array([0.0, 1.0])) == 0
    assert session_start_shift(np.array([2.5, 3.0])) == 0


def test_shift_rounds_up_to_whole_microseconds_so_no_time_is_negative():
    shift = session_start_shift(np.array([-10.2500001, 1.0]))
    assert shift == 10250001
    assert -10.2500001 + shift / 1e6 >= 0


def test_shift_of_no_frames_is_zero():
    assert session_start_shift(np.zeros(0)) == 0


def _session():
    block = make_block([make_trial(start=0.5, n_frames=3, n_iti=2), make_trial(start=9.0, n_frames=2, n_iti=1)])
    return normalize_log(make_log([block]), file="session.mat")


def _column(columns, name):
    return next(c for c in columns if c.name == name).data


def test_shifted_session_moves_every_time_and_keeps_intervals():
    session = _session()
    moved = shifted_session(session, 2_500_000)
    assert moved.session_start_time == session.session_start_time - timedelta(seconds=2.5)
    for name in ("start_time", "stop_time"):
        np.testing.assert_array_equal(_column(moved.trials, name), _column(session.trials, name) + 2.5)
        np.testing.assert_array_equal(_column(moved.epochs, name), _column(session.epochs, name) + 2.5)
    np.testing.assert_array_equal(_column(moved.epochs, "wall_clock_start"), _column(session.epochs, "wall_clock_start") + 2.5)
    for before, after in zip(session.series, moved.series):
        np.testing.assert_array_equal(after.timestamps, before.timestamps + 2.5)
        assert after.data is before.data


def test_shifted_session_keeps_the_raw_clock_recoverable():
    session = _session()
    moved = shifted_session(session, 2_500_000)
    settings = {key: value for key, value, _ in moved.settings}
    before = {key: value for key, value, _ in session.settings}
    assert settings["derived.clock_offset"] != before["derived.clock_offset"]
    assert settings["derived.session_start_shift_seconds"] == "2.5"
    assert settings["derived.virmen_session_start"] == session.session_start_time.isoformat()


def test_a_zero_shift_changes_nothing_but_says_so():
    session = _session()
    moved = shifted_session(session, 0)
    assert moved.session_start_time == session.session_start_time
    np.testing.assert_array_equal(_column(moved.trials, "start_time"), _column(session.trials, "start_time"))
    assert {key: value for key, value, _ in moved.settings}["derived.session_start_shift_seconds"] == "0.0"


def test_shift_does_not_change_the_original_session():
    session = _session()
    before = _column(session.trials, "start_time").copy()
    n_settings = len(session.settings)
    shifted_session(session, 1_000_000)
    np.testing.assert_array_equal(_column(session.trials, "start_time"), before)
    assert len(session.settings) == n_settings


def test_in_progress_series_cuts_preallocated_rows_at_full_precision():
    log = _two_trials_log(**_in_progress())
    series, record = in_progress_series(log, offset=1.0)
    by_name = {item.name: item for item in series}
    assert set(by_name) == {"in_progress_collision", "in_progress_position", "in_progress_sensorDots", "in_progress_time", "in_progress_velocity"}
    np.testing.assert_array_equal(by_name["in_progress_position"].data, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    assert by_name["in_progress_position"].data.dtype == np.float64
    assert by_name["in_progress_sensorDots"].data.dtype == np.int16
    np.testing.assert_array_equal(by_name["in_progress_position"].timestamps, [31.0, 31.25])
    assert record["block"] == 1 and record["trial"] == 3 and record["saved_iterations"] == 2
    assert record["viStart"] == 9


def test_no_in_progress_series_when_nothing_was_saved():
    log = _two_trials_log(currentIt=scalar(0), currentTrial=dict(start=scalar(1.0), time=np.zeros((4, 1))))
    assert in_progress_series(log, offset=1.0) == ([], None)


def test_no_in_progress_series_when_the_log_has_no_such_fields():
    log = _two_trials_log()
    del log["currentIt"], log["currentTrial"]
    assert in_progress_series(log, offset=1.0) == ([], None)
    assert (1, 3) not in iteration_clock(log)


def test_in_progress_keeps_its_own_iterations_field():
    log = _two_trials_log(**_in_progress())
    log["currentTrial"]["iterations"] = np.array([[0]], dtype="uint32")
    _, record = in_progress_series(log, offset=1.0)
    assert record["iterations"] == 0 and record["saved_iterations"] == 2


def test_in_progress_data_past_the_saved_count_is_an_error():
    log = _two_trials_log(**_in_progress())
    log["currentTrial"]["position"][4, 0] = 1.0
    with pytest.raises(AlignmentError, match="position"):
        in_progress_series(log, offset=1.0)


def test_session_time_is_utc_safe():
    start = datetime(2026, 7, 15, 12, tzinfo=timezone.utc)
    assert (start - timedelta(microseconds=session_start_shift(np.array([-1.0])))).second == 59
