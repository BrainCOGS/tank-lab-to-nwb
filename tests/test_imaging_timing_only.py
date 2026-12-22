"""Behavior and frame times without pixels or Suite2p results, for an acquisition that has no Suite2p run."""

import json

import h5py
import numpy as np
import pytest
from pynwb import validate

from tank_lab_to_nwb.imaging import convert_timing as timing
from tank_lab_to_nwb.imaging.convert import NoBehaviorPacketsError, prepare_session
from tank_lab_to_nwb.imaging.verify import RoundTripError
from tests.synthetic_tiff import write_acquisition
from tests.test_imaging_nwb import _frame_packets, log, tiffs  # noqa: F401 (fixtures)


@pytest.fixture
def written(tmp_path, log, tiffs):  # noqa: F811
    path = tmp_path / "timing.nwb"
    return timing.convert_timing(log, tiffs, path, file="session.mat", notes="Suite2p was not run."), path, tiffs


def test_holds_behavior_and_every_frame_time_but_no_pixels(written, log):  # noqa: F811
    prepared, path, tiffs = written  # noqa: F811
    expected = prepare_session(log, tiffs, file="session.mat")
    with h5py.File(path) as file:
        assert list(file["acquisition"]) == []
        frames = file["processing/ophys/scanimage_frames"]
        np.testing.assert_array_equal(frames["session_time"][()], expected.frame_times)
        np.testing.assert_array_equal(frames["plane"][()], np.arange(801) % 2)
        np.testing.assert_array_equal(frames["behavior_trial"][()], expected.labels["trial"])
        assert len(file["intervals/trials/id"]) == 1
        assert "position" in file["processing/behavior"] or "Position" in file["processing/behavior"]


def test_the_file_says_what_it_leaves_out(written):
    _, path, _ = written
    with h5py.File(path) as file:
        notes = file["general/notes"].asstr()[()]
    assert "no imaging data" in notes
    assert notes.endswith("Suite2p was not run.")


def test_is_valid_and_has_a_report(written):
    _, path, _ = written
    errors = validate(path=str(path))
    assert list(errors[0] if isinstance(errors, tuple) else errors) == []
    report = json.loads(path.with_suffix(".report.json").read_text())
    assert report["alignment"]["frames"] == 801
    assert report["coverage"]["unregistered"] == []


@pytest.mark.parametrize("dataset", ["scanimage_frames/session_time", "scanimage_frames/behavior_trial", "scanimage_i2c_packets/timestamp"])
def test_verify_catches_a_changed_value(written, dataset):
    prepared, path, tiffs = written  # noqa: F811
    with h5py.File(path, "r+") as file:
        file[f"processing/ophys/{dataset}"][5] += 1
    with pytest.raises(RoundTripError):
        timing.verify_timing(prepared, path, tiffs)


def test_an_acquisition_without_packets_is_refused(tmp_path, log):  # noqa: F811
    folder = tmp_path / "dark"
    folder.mkdir()
    with pytest.raises(NoBehaviorPacketsError):
        timing.convert_timing(log, write_acquisition(folder, 40), tmp_path / "x.nwb", file="session.mat")
