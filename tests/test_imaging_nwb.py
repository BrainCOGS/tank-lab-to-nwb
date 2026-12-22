"""The raw imaging NWB file: what's on disk equals the TIFFs and the log, read back independently."""

import json
import sys
import warnings
from dataclasses import replace

import h5py
import numpy as np
import pytest
from pynwb import NWBHDF5IO, validate

from tank_lab_to_nwb.imaging import alignment
from tank_lab_to_nwb.imaging import convert_session as cli
from tank_lab_to_nwb.imaging.convert import _int32, build_imaging_nwbfile, convert_session, prepare_session
from tank_lab_to_nwb.imaging.scanimage import read_acquisition
from tank_lab_to_nwb.imaging.verify import RoundTripError, verify_imaging
from tank_lab_to_nwb.virmen.coerce import LossyConversionError
from tests.synthetic_log import make_block, make_log, make_trial, scalar
from tests.synthetic_tiff import FRAME_PERIOD, frame_pixels, software, write_acquisition

N_ITERATIONS = 500  # 2 s, which ends inside the 801 frames' 16 s of imaging
STEP = 0.004  # seconds between iterations
INTERCEPT = 13.0  # the elapsed clock read zero 13 s after imaging started, 3 s before the session's first time


def _one_trial_log(n_iterations):
    trial = make_trial(start=1.0, n_frames=n_iterations, n_iti=0, duration=None)
    trial["time"] = (np.arange(n_iterations, dtype="float32") * STEP).reshape(-1, 1)
    trial["duration"] = np.array([[n_iterations * STEP]], dtype="float32")
    return make_log([make_block([trial], start=(2026, 7, 15, 12, 0, 1.0))], currentIt=scalar(0))


@pytest.fixture
def log():
    """One long trial, starting at elapsed 1 s and ending while imaging still runs."""
    return _one_trial_log(N_ITERATIONS)


def _frame_packets(log, n_frames):
    """Packets every other iteration on the frame they fall in, after an exact line through the log's time."""
    trial = log["block"][0]["trial"][0]
    packets = {}
    for iteration in range(1, trial["time"].size + 1, 2):
        elapsed = float(trial["start"].item()) + float(trial["time"][iteration - 1, 0])
        time = elapsed * (1 - 5e-6) + INTERCEPT
        frame = int(time // FRAME_PERIOD) + 1
        if frame <= n_frames:
            packets.setdefault(frame, []).append((time, (1, 1, iteration)))
    return packets


@pytest.fixture
def tiffs(tmp_path, log):
    folder = tmp_path / "tiffs"
    folder.mkdir()
    return write_acquisition(folder, 801, frames_per_file=300, packets=_frame_packets(log, 801))


@pytest.fixture
def written(tmp_path, log, tiffs):
    path = tmp_path / "out.nwb"
    prepared = convert_session(log, tiffs, path, file="session.mat")
    return prepared, path, tiffs, log


def test_prepared_frame_times_put_imaging_before_the_session(log, tiffs):
    prepared = prepare_session(log, tiffs, file="session.mat")
    # Frame 0 falls before the session starts, so time zero moves to the first frame.
    assert prepared.frame_times[0] == pytest.approx(0.0, abs=2e-6)
    assert prepared.shift_microseconds > 0
    assert np.all(np.diff(prepared.frame_times) > 0)


def test_passes_pynwb_validate(written):
    errors = validate(path=str(written[1]))
    errors = errors[0] if isinstance(errors, tuple) else errors
    assert list(errors) == []


def test_no_silent_cast_warnings_on_write(tmp_path, log, tiffs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        convert_session(log, tiffs, tmp_path / "w.nwb", file="session.mat")


def test_each_plane_is_its_own_series_with_a_partial_last_volume(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        assert sorted(k for k in file["acquisition"]) == ["TwoPhotonSeriesPlane0", "TwoPhotonSeriesPlane1"]
        assert file["acquisition/TwoPhotonSeriesPlane0/data"].shape == (401, 4, 3)
        assert file["acquisition/TwoPhotonSeriesPlane1/data"].shape == (400, 4, 3)


def test_pixels_are_int16_and_transposed_to_time_x_y(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        data = file["acquisition/TwoPhotonSeriesPlane1/data"]
        assert data.dtype == np.int16
        # Frame numbers 2, 4, 6... are plane 1.
        np.testing.assert_array_equal(data[0], frame_pixels(2).T)
        np.testing.assert_array_equal(data[399], frame_pixels(800).T)


def test_compression_and_chunks_are_on_disk(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        data = file["acquisition/TwoPhotonSeriesPlane0/data"]
        assert data.compression == "gzip" and data.compression_opts == 4 and data.shuffle
        assert data.chunks[1:] == data.shape[1:]


def test_timestamps_follow_the_fit_and_each_plane_differs(written):
    prepared, path, *_ = written
    with h5py.File(path, "r") as file:
        zero = file["acquisition/TwoPhotonSeriesPlane0/timestamps"][()]
        one = file["acquisition/TwoPhotonSeriesPlane1/timestamps"][()]
    np.testing.assert_array_equal(zero, prepared.frame_times[prepared.acquisition.plane_frames(0)])
    np.testing.assert_array_equal(one, prepared.frame_times[prepared.acquisition.plane_frames(1)])
    assert zero[0] >= 0
    assert one[0] - zero[0] == pytest.approx(FRAME_PERIOD, abs=1e-6)


def test_frames_land_where_the_packets_say(written):
    """Independent of the fit's code: packet i, on the session clock, matches the behavior time of its iteration."""
    prepared, path, *_ = written
    with h5py.File(path, "r") as file:
        table = file["processing/ophys/scanimage_i2c_packets"]
        mapped, iteration = table["session_time"][()], table["iteration"][()]
        trial_start = file["intervals/trials/start_time"][0]
    expected = trial_start + (iteration - 1) * STEP
    np.testing.assert_allclose(mapped, expected, atol=2e-5)


def test_all_header_fields_and_packets_are_in_the_file(written):
    prepared, path, tiffs, _ = written
    with h5py.File(path, "r") as file:
        scanimage = file["processing/ophys"]
        frames = scanimage["scanimage_frames"]
        assert frames["frame_number"].shape == (801,)
        np.testing.assert_array_equal(frames["timestamp"][()], prepared.acquisition.frames["timestamp"])
        np.testing.assert_array_equal(frames["plane"][()], np.arange(801) % 2)
        assert frames["end_of_acquisition"].dtype.kind in "iub"
        assert scanimage["scanimage_i2c_packets/block"].shape == prepared.acquisition.packets["block"].shape
        names = scanimage["scanimage_files/file_name"].asstr()[()]
        assert list(names) == [tiff.name for tiff in tiffs]
        assert all("hStackManager" in text for text in scanimage["scanimage_files/software"].asstr()[()])
        assert all("RoiGroups" in text for text in scanimage["scanimage_files/artist"].asstr()[()])


def test_the_accuracy_is_recorded_in_the_file(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        table = file["processing/ophys/scanimage_alignment"]
        values = dict(zip(table["key"].asstr()[()], table["value"].asstr()[()]))
        meanings = dict(zip(table["key"].asstr()[()], table["meaning"].asstr()[()]))
    assert float(values["fit.slope"]) == pytest.approx(1 - 5e-6, abs=1e-9)
    assert float(values["fit.intercept"]) == pytest.approx(INTERCEPT, abs=1e-5)
    for key in ("fit.residual_p1_ms", "fit.residual_p99_ms", "fit.n_packets", "fit.n_rejected", "fit.method", "scanimage.epoch"):
        assert key in values
    assert "not corrected" in meanings["fit.send_latency"]


def test_session_start_moved_to_the_first_frame_and_the_original_is_kept(written):
    prepared, path, *_ = written
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwbfile = io.read()
        assert nwbfile.session_start_time == prepared.session.session_start_time
        settings = nwbfile.lab_meta_data["LabMetaData"].settings
        rows = dict(zip(settings["key"].data[:], settings["value"].data[:]))
    assert "derived.virmen_session_start" in rows


def test_placeholders_are_labelled(written):
    _, path, *_ = written
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        plane = io.read().imaging_planes["ImagingPlane0"]
        assert plane.indicator.startswith("PLACEHOLDER")
        assert plane.location == "root"
        assert "PLACEHOLDER" in plane.description
        assert np.isnan(plane.excitation_lambda)
        assert plane.imaging_rate == 25.0
        assert list(plane.grid_spacing) == [30.0, 40.0]
        assert plane.grid_spacing_unit == "micrometers"
        assert "10" in plane.description


def test_verify_passes_on_a_good_file(written):
    prepared, path, tiffs, log = written
    report = verify_imaging(prepared, path, tiffs)
    assert report["frames_checked"] == 801


@pytest.mark.parametrize(
    ("dataset", "change"),
    [
        ("acquisition/TwoPhotonSeriesPlane0/data", lambda d: d.__setitem__((5, 1, 1), d[5, 1, 1] + 1)),
        ("acquisition/TwoPhotonSeriesPlane1/timestamps", lambda d: d.__setitem__(3, d[3] + 1e-9)),
        ("processing/ophys/scanimage_frames/timestamp", lambda d: d.__setitem__(7, d[7] + 1e-9)),
        ("processing/ophys/scanimage_i2c_packets/iteration", lambda d: d.__setitem__(2, d[2] + 1)),
        ("processing/ophys/scanimage_frames/file_index", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/page_index", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/acquisition_number", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/frame_number_acquisition", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/acq_trigger_timestamp", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/next_file_marker_timestamp", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/end_of_acquisition", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/end_of_acquisition_mode", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_frames/dc_over_voltage", lambda d: d.__setitem__(4, d[4] + 1)),
        ("processing/ophys/scanimage_i2c_packets/used_in_fit", lambda d: d.__setitem__(2, not d[2])),
        ("processing/ophys/scanimage_files/n_frames", lambda d: d.__setitem__(0, d[0] + 1)),
    ],
)
def test_verify_catches_a_changed_value(written, dataset, change):
    prepared, path, tiffs, _ = written
    with h5py.File(path, "r+") as file:
        change(file[dataset])
    with pytest.raises(RoundTripError):
        verify_imaging(prepared, path, tiffs)


def test_verify_catches_swapped_frames(written):
    prepared, path, tiffs, _ = written
    with h5py.File(path, "r+") as file:
        data = file["acquisition/TwoPhotonSeriesPlane0/data"]
        first, second = data[0].copy(), data[1].copy()
        data[0], data[1] = second, first
    with pytest.raises(RoundTripError, match="frame"):
        verify_imaging(prepared, path, tiffs)


def test_stub_cuts_only_the_pixels_and_their_timestamps(tmp_path, log, tiffs):
    path = tmp_path / "stub.nwb"
    prepared = convert_session(log, tiffs, path, file="session.mat", max_frames_per_plane=3)
    with h5py.File(path, "r") as file:
        assert file["acquisition/TwoPhotonSeriesPlane0/data"].shape == (3, 4, 3)
        assert file["acquisition/TwoPhotonSeriesPlane0/timestamps"].shape == (3,)
        assert file["processing/ophys/scanimage_frames/frame_number"].shape == (801,)
    assert verify_imaging(prepared, path, tiffs, max_frames_per_plane=3)["frames_checked"] == 6


def test_stub_of_zero_frames_is_refused(tmp_path, log, tiffs):
    with pytest.raises(ValueError, match="max_frames_per_plane"):
        convert_session(log, tiffs, tmp_path / "z.nwb", file="session.mat", max_frames_per_plane=0)


def test_a_log_with_no_matching_packets_is_refused(tmp_path, log):
    folder = tmp_path / "unsynced"
    folder.mkdir()
    tiffs = write_acquisition(folder, 10)
    with pytest.raises(ValueError, match="packets"):
        convert_session(log, tiffs, tmp_path / "x.nwb", file="session.mat")


def test_single_plane_session_writes(tmp_path, log):
    folder = tmp_path / "single"
    folder.mkdir()
    text = software(**{"SI.hStackManager.zs": "30", "SI.hStackManager.actualNumSlices": "1", "SI.hStackManager.numFramesPerVolumeWithFlyback": "1"})
    tiffs = write_acquisition(folder, 801, frames_per_file=300, packets=_frame_packets(log, 801), software_text=text)
    path = tmp_path / "single.nwb"
    prepared = convert_session(log, tiffs, path, file="session.mat")
    with h5py.File(path, "r") as file:
        assert list(file["acquisition"]) == ["TwoPhotonSeriesPlane0"]
        assert file["acquisition/TwoPhotonSeriesPlane0/data"].shape == (801, 4, 3)
    verify_imaging(prepared, path, tiffs)


def test_a_non_square_frame_keeps_its_orientation(tmp_path, log):
    folder = tmp_path / "wide"
    folder.mkdir()
    text = software(**{"SI.hRoiManager.linesPerFrame": "2", "SI.hRoiManager.pixelsPerLine": "6"})
    tiffs = write_acquisition(folder, 801, frames_per_file=300, packets=_frame_packets(log, 801), software_text=text, rows=2, cols=6)
    path = tmp_path / "wide.nwb"
    convert_session(log, tiffs, path, file="session.mat")
    with h5py.File(path, "r") as file:
        data = file["acquisition/TwoPhotonSeriesPlane0/data"]
        assert data.shape[1:] == (6, 2)
        np.testing.assert_array_equal(data[0], frame_pixels(1, 2, 6).T)


def test_the_trial_in_progress_is_kept_and_verified(tmp_path, log, tiffs):
    allocated = 6
    time = np.zeros((allocated, 1))
    time[:2, 0] = [0.0, 0.25]
    position = np.zeros((allocated, 3))
    position[:2] = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    log["currentIt"] = scalar(2)
    log["currentTrial"] = dict(start=scalar(30.0), time=time, position=position, viStart=np.array([[9]], dtype="uint32"))
    path = tmp_path / "progress.nwb"
    prepared = convert_session(log, tiffs, path, file="session.mat")
    with h5py.File(path, "r") as file:
        group = file["processing/behavior/in_progress_position"]
        np.testing.assert_array_equal(group["data"][()], position[:2])
        assert group["data"].dtype == np.float64
        assert group["timestamps"][0] == 30.0 + prepared.clock_offset + 0.0
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        settings = io.read().lab_meta_data["LabMetaData"].settings
        rows = dict(zip(settings["key"].data[:], settings["value"].data[:]))
    assert rows["derived.in_progress_trial.trial"] == "2"
    assert rows["derived.in_progress_trial.viStart"] == "9"
    assert rows["derived.in_progress_trial.saved_iterations"] == "2"
    with h5py.File(path, "r+") as file:
        data = file["processing/behavior/in_progress_position/data"]
        data[0, 0] = data[0, 0] + 1
    with pytest.raises(RoundTripError):
        verify_imaging(prepared, path, tiffs)


def test_frames_table_holds_the_pipeline_labels(written):
    prepared, path, *_ = written
    with h5py.File(path, "r") as file:
        frames = file["processing/ophys/scanimage_frames"]
        block, trial, iteration = frames["behavior_block"][()], frames["behavior_trial"][()], frames["behavior_iteration"][()]
    numbered = np.flatnonzero(block)
    assert numbered[0] > 0  # imaging started before the first trial
    assert set(block[numbered].tolist()) == {1} and set(trial[numbered].tolist()) == {1}
    assert np.all(np.diff(iteration[numbered]) >= 0)
    assert iteration[numbered[0]] == 1


def test_a_trial_imaging_stopped_during_has_no_labels_and_is_listed(tmp_path):
    log = _one_trial_log(900)  # 3.6 s, but imaging stops 1.6 s before it ends
    folder = tmp_path / "tiffs"
    folder.mkdir()
    tiffs = write_acquisition(folder, 801, frames_per_file=300, packets=_frame_packets(log, 801))
    path = tmp_path / "partial.nwb"
    convert_session(log, tiffs, path, file="session.mat")
    with h5py.File(path, "r") as file:
        frames = file["processing/ophys/scanimage_frames"]
        assert not frames["behavior_block"][()].any() and not frames["behavior_trial"][()].any() and not frames["behavior_iteration"][()].any()
        table = file["processing/ophys/scanimage_alignment"]
        values = dict(zip(table["key"].asstr()[()], table["value"].asstr()[()]))
        assert len(file["intervals/trials/id"]) == 1  # the trial's behavior stays
    assert values["labels.partly_imaged_trials"] == '["1/1"]'


def test_the_file_describes_its_method_well_enough_to_reproduce(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        table = file["processing/ophys/scanimage_alignment"]
        values = dict(zip(table["key"].asstr()[()], table["value"].asstr()[()]))
        meanings = dict(zip(table["key"].asstr()[()], table["meaning"].asstr()[()]))
    for detail in ("least squares", "median", "1.4826", "refit"):
        assert detail in values["fit.method"]
    assert "not frame-time error" in meanings["fit.kept_std_ms"]


def test_the_send_latency_claims_no_bound_the_source_does_not_give(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        table = file["processing/ophys/scanimage_alignment"]
        meaning = dict(zip(table["key"].asstr()[()], table["meaning"].asstr()[()]))["fit.send_latency"]
    assert "no upper bound" in meaning
    assert "12 ms" not in meaning


def test_the_label_columns_explain_their_limits(written):
    _, path, *_ = written
    with h5py.File(path, "r") as file:
        frames = file["processing/ophys/scanimage_frames"]
        block = frames["behavior_block"].attrs["description"]
        trial = frames["behavior_trial"].attrs["description"]
    assert "just before the trial began" in block and "late" in block
    assert "running when the log was saved" in trial


@pytest.mark.parametrize(
    "dataset",
    [
        "processing/ophys/scanimage_files/file_name",
        "processing/ophys/scanimage_files/software",
        "processing/ophys/scanimage_files/artist",
        "processing/ophys/scanimage_alignment/key",
        "processing/ophys/scanimage_alignment/value",
        "processing/ophys/scanimage_alignment/meaning",
    ],
)
def test_verify_catches_changed_text(written, dataset):
    prepared, path, tiffs, _ = written
    with h5py.File(path, "r+") as file:
        file[dataset][0] = "changed"
    with pytest.raises(RoundTripError):
        verify_imaging(prepared, path, tiffs)


def _alignment(path):
    with h5py.File(path, "r") as file:
        table = file["processing/ophys/scanimage_alignment"]
        return dict(zip(table["key"].asstr()[()], table["value"].asstr()[()]))


@pytest.mark.parametrize("value", [2**31, -(2**31) - 1, 1.5, float("nan")])
def test_a_header_value_that_does_not_fit_is_refused_not_wrapped(value):
    with pytest.raises(LossyConversionError, match="frame_number"):
        _int32([1, value], "frame_number")


def test_integer_columns_at_the_edge_of_the_range_are_exact():
    values = _int32([2**31 - 1, -(2**31), 0], "frame_number")
    assert values.dtype == np.int32
    assert values.tolist() == [2**31 - 1, -(2**31), 0]


def test_an_empty_integer_column_stays_empty():
    assert _int32([], "frame_number").size == 0


def test_conversion_writes_a_report_beside_the_file(written):
    report = json.loads(written[1].with_suffix(".report.json").read_text())
    assert report["alignment"]["frames"] == 801
    assert "dropped" in report["coverage"]


def test_the_report_lists_the_in_progress_trial_when_nothing_of_it_was_kept(written):
    dropped = json.loads(written[1].with_suffix(".report.json").read_text())["coverage"]["dropped"]
    assert not written[0].in_progress
    assert {"log.currentTrial", "log.currentIt"} <= set(dropped)


def _with_in_progress(log, **extra):
    block = log["block"][0]
    count = 2
    log["currentTrial"] = {
        "start": np.array([[30.0]]),
        "time": np.array([[0.0], [0.004], [0.0]]),
        "position": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [0.0, 0.0, 0.0]]),
        "viStart": np.array([[9.0]]),
        **extra,
    }
    log["currentIt"] = np.array([[float(count)]])
    return block


def test_the_report_omits_the_in_progress_trial_when_it_was_kept(tmp_path, log, tiffs):
    _with_in_progress(log)
    path = tmp_path / "kept.nwb"
    prepared = convert_session(log, tiffs, path, file="session.mat")
    assert prepared.in_progress
    dropped = json.loads(path.with_suffix(".report.json").read_text())["coverage"]["dropped"]
    assert "log.currentTrial" not in dropped and "log.currentIt" not in dropped


def test_empty_in_progress_fields_are_named_in_the_file(tmp_path, log, tiffs):
    _with_in_progress(log, cueCombo=np.empty((0, 0)), emptyText="")
    path = tmp_path / "kept.nwb"
    convert_session(log, tiffs, path, file="session.mat")
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        settings = io.read().lab_meta_data["LabMetaData"].settings
        rows = dict(zip(settings["key"].data[:], settings["value"].data[:]))
    assert set(json.loads(rows["derived.in_progress_trial.empty_fields"])) == {"cueCombo", "emptyText"}


def test_long_stretches_without_packets_are_recorded_like_the_pipelines_warning(tmp_path, log, monkeypatch):
    # This fixture's packets span only 2 s of frames, so lower the threshold rather than the realism of the fit.
    monkeypatch.setattr(alignment, "PACKET_GAP_SECONDS", 0.5)
    packets = _frame_packets(log, 801)
    folder = tmp_path / "gappy"
    folder.mkdir()
    numbers = sorted(packets)
    missing = set(numbers[20:70])  # 1 s of frames at 50 Hz
    tiffs = write_acquisition(folder, 801, frames_per_file=300, packets={number: value for number, value in packets.items() if number not in missing})
    path = tmp_path / "gappy.nwb"
    convert_session(log, tiffs, path, file="session.mat")
    values = _alignment(path)
    assert values["labels.gaps_over_2s"] == "1"
    assert float(values["labels.longest_gap_seconds"]) == pytest.approx(49 * FRAME_PERIOD + FRAME_PERIOD, abs=1e-9)


def test_a_gap_is_measured_from_its_first_frame_without_a_packet_to_the_next_packet(tmp_path):
    packet = [(0.0, (1, 1, 1))]
    paths = write_acquisition(tmp_path, 300, frames_per_file=400, packets={2: packet, 3: packet, 200: packet, 201: packet})
    # Frames 4 to 199 have no packet: from frame 4 at 0.06 s to frame 200 at 3.98 s.
    assert alignment.packet_gaps(read_acquisition(paths)).tolist() == [3.98 - 0.06]


@pytest.mark.parametrize("packets", [{}, {5: [(0.0, (1, 1, 1))]}, {5: [(0.0, (1, 1, 1))], 6: [(0.0, (1, 1, 2))]}])
def test_no_interior_gap_when_nothing_lies_between_packets(tmp_path, packets):
    paths = write_acquisition(tmp_path, 10, frames_per_file=400, packets=packets)
    assert alignment.packet_gaps(read_acquisition(paths)).size == 0


def _with_zero_packet(tmp_path, log, frame):
    packets = _frame_packets(log, 801)
    packets[frame] = [((frame - 1) * FRAME_PERIOD, (0, 0, 0))]
    return read_acquisition(write_acquisition(tmp_path, 801, frames_per_file=300, packets=packets))


def test_a_zero_packet_before_the_first_trial_changes_nothing_but_its_own_row(tmp_path, log, tiffs):
    (tmp_path / "zero").mkdir()
    plain = alignment.align(read_acquisition(tiffs), log)
    found = alignment.align(_with_zero_packet(tmp_path / "zero", log, 1), log)
    np.testing.assert_array_equal(found.frame_times.times, plain.frame_times.times)
    np.testing.assert_array_equal(found.packet_elapsed, plain.packet_elapsed)


def test_a_session_with_a_zero_packet_before_the_first_trial_converts_and_verifies(tmp_path, log):
    packets = _frame_packets(log, 801) | {1: [(0.001, (0, 0, 0))]}
    tiffs = write_acquisition(tmp_path, 801, frames_per_file=300, packets=packets)
    path = tmp_path / "zero.nwb"
    prepared = convert_session(log, tiffs, path)  # verifies against the TIFFs
    assert _alignment(path)["acquisition.idle_packets"] == "[0.001]"
    with h5py.File(path) as file:
        assert file["processing/ophys/scanimage_i2c_packets/block"][()].min() == 1
    with h5py.File(path, "a") as file:
        table = file["processing/ophys/scanimage_alignment"]
        table["value"][list(table["key"].asstr()[()]).index("acquisition.idle_packets")] = "[0.002]"
    with pytest.raises(RoundTripError, match="idle I2C packets"):
        verify_imaging(prepared, path, tiffs)


def test_a_zero_packet_during_the_session_is_still_refused(tmp_path, log):
    with pytest.raises(alignment.AlignmentError, match="no logged iteration for I2C packet"):
        alignment.align(_with_zero_packet(tmp_path, log, 750), log)


def test_short_stretches_without_packets_are_not_counted(written):
    values = _alignment(written[1])
    assert values["labels.gaps_over_2s"] == "0"
    assert float(values["labels.longest_gap_seconds"]) < 2.0


def test_files_of_one_acquisition_are_matched_by_recorded_values_not_a_derived_id(written):
    # A reader matches a raw and a processed file by what ScanImage recorded, all of which is in the file.
    prepared, path, _, _ = written
    values = _alignment(path)
    assert not any(key.startswith("acquisition.id") for key in values)
    assert values["scanimage.epoch"] == prepared.acquisition.epoch
    with h5py.File(path, "r") as file:
        ophys = file["processing/ophys"]
        assert [name.decode() for name in ophys["scanimage_files/file_name"][()]] == [f.name for f in prepared.acquisition.files]
        assert np.array_equal(ophys["scanimage_frames/timestamp"][()], prepared.acquisition.frames["timestamp"])


class TestCommandLine:
    def test_converts_and_reports(self, tmp_path, log, tiffs, monkeypatch):
        monkeypatch.setattr(cli, "convert_session", convert_session_with_log(log))
        path = cli.convert("session.mat", tmp_path / "out", tiffs)
        assert path == tmp_path / "out" / "session.nwb"
        assert path.exists() and path.with_suffix(".report.json").exists()

    def test_stub_is_named_as_one(self, tmp_path, log, tiffs, monkeypatch):
        monkeypatch.setattr(cli, "convert_session", convert_session_with_log(log))
        path = cli.convert("session.mat", tmp_path / "out", tiffs, stub=5)
        assert path.name == "session_stub.nwb"

    def test_refuses_to_start_without_room_for_the_frames(self, tmp_path, tiffs, monkeypatch):
        usage = type("Usage", (), {"free": 0})
        monkeypatch.setattr(cli.shutil, "disk_usage", lambda _: usage)
        with pytest.raises(OSError, match="free"):
            cli.convert("session.mat", tmp_path / "out", tiffs)

    def test_a_stub_does_not_need_room_for_every_frame(self, tmp_path, log, tiffs, monkeypatch):
        usage = type("Usage", (), {"free": 0})
        monkeypatch.setattr(cli.shutil, "disk_usage", lambda _: usage)
        monkeypatch.setattr(cli, "convert_session", convert_session_with_log(log))
        assert cli.convert("session.mat", tmp_path / "out", tiffs, stub=1).exists()

    def test_the_usage_says_where_the_file_goes(self):
        assert "<output>/staging" not in cli.__doc__
        assert "<output>" in cli.__doc__


def convert_session_with_log(log):
    """The command line takes a path; these tests hand it the synthetic log already decoded."""

    def run(_path, tiffs, output, **options):
        return convert_session(log, tiffs, output, file="session.mat", **options)

    return run


def test_keywords_say_what_the_file_holds(written):
    with h5py.File(written[1], "r") as file:
        keywords = list(file["general/keywords"].asstr()[()])
    assert "two-photon calcium imaging" in keywords
    assert "ViRMEn" in keywords


def test_processing_modules_use_the_schema_names(written):
    with h5py.File(written[1], "r") as file:
        assert set(file["processing"]) == {"behavior", "ophys"}


def test_the_report_lists_the_sentinels_the_file_uses(written):
    sentinels = json.loads(written[1].with_suffix(".report.json").read_text())["sentinels"]
    assert set(sentinels) == {"behavior_block", "behavior_trial", "behavior_iteration", "excitation_lambda", "emission_lambda"}
    assert sentinels["behavior_trial"]["value"] == 0
    assert sentinels["excitation_lambda"]["value"] == "NaN"


def test_readback_checks_frame_table_times_against_the_stored_fit(tmp_path, log, tiffs):
    prepared = prepare_session(log, tiffs, file="session.mat")
    prepared = replace(prepared, frame_times=prepared.frame_times + 0.001)
    path = tmp_path / "inconsistent_times.nwb"
    with NWBHDF5IO(str(path), "w") as io:
        io.write(build_imaging_nwbfile(prepared, max_frames_per_plane=2))
    with pytest.raises(RoundTripError, match="frame session times from the stored fit"):
        verify_imaging(prepared, path, tiffs, max_frames_per_plane=2)


def test_report_describes_the_actual_fit_quality_gate(written):
    prepared, path, *_ = written
    rows = _alignment(path)
    assert "at least 100 matched packets are eligible" in rows["fit.quality_check"]
    assert "including packets rejected from the line" in rows["fit.quality_check"]
    assert "each contiguous run of a block" in dict(
        (key, meaning) for key, _, meaning in alignment.alignment_rows(prepared)
    )["labels.aborted_trials"]


def test_more_alignment_rows_can_be_added_and_are_verified(tmp_path, log, tiffs):
    path = tmp_path / "out.nwb"
    prepared = prepare_session(log, tiffs, file="session.mat")
    extra = [("companion.note", "value", "meaning")]
    nwbfile = build_imaging_nwbfile(prepared, extra_alignment_rows=extra, max_frames_per_plane=2)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwbfile)
    verify_imaging(prepared, path, tiffs, max_frames_per_plane=2, extra_alignment_rows=extra)
    with pytest.raises(RoundTripError):
        verify_imaging(prepared, path, tiffs, max_frames_per_plane=2)


@pytest.mark.parametrize("channel_save", ["[1 2]", "[1;\t2]"])
def test_interleaved_channels_keep_one_frame_clock(tmp_path, log, channel_save):
    def gating(number, rows, cols):
        return -frame_pixels(number, rows, cols)

    # An odd file boundary and partial final volume test that depth continues across TIFFs.
    paths = write_acquisition(
        tmp_path,
        801,
        frames_per_file=301,
        packets=_frame_packets(log, 801),
        software_text=software(**{"SI.hChannels.channelSave": channel_save}),
        gating_pixels=gating,
    )
    output = tmp_path / "interleaved.nwb"
    prepared = convert_session(log, paths, output, file="session.mat")
    assert not validate(path=output)
    with h5py.File(output) as f:
        assert set(f["acquisition"]) == {"TwoPhotonSeriesPlane0", "TwoPhotonSeriesPlane1", "PhotostimGating"}
        ophys = f["processing/ophys"]
        np.testing.assert_array_equal(ophys["scanimage_files/n_frames"][()], [301, 301, 199])
        np.testing.assert_array_equal(ophys["scanimage_frames/page_index"][300:303], [600, 0, 2])
        np.testing.assert_array_equal(ophys["scanimage_frames/plane"][300:303], [0, 1, 0])
        np.testing.assert_array_equal(f["acquisition/TwoPhotonSeriesPlane1/data"][150], frame_pixels(302).T)
        np.testing.assert_array_equal(
            f["acquisition/PhotostimGating/data"][()], [-frame_pixels(n).mean() for n in range(1, 802)]
        )
        np.testing.assert_array_equal(f["acquisition/PhotostimGating/timestamps"][()], prepared.frame_times)
        assert len(ophys["scanimage_i2c_packets/id"]) == sum(map(len, _frame_packets(log, 801).values()))


def test_no_task_recording_has_actionable_exclusion(tmp_path, log, monkeypatch, capsys):
    paths = write_acquisition(tmp_path, 4, gating_pixels=frame_pixels)
    with pytest.raises(alignment.AlignmentError, match="no I2C packets.*Exclude dark/no-task"):
        prepare_session(log, paths)
    from tank_lab_to_nwb.imaging import convert as imaging_convert

    monkeypatch.setattr(imaging_convert, "load_log", lambda _: log)
    monkeypatch.setattr(sys, "argv", ["convert_session", "session.mat", str(tmp_path / "output"), str(paths[0])])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "Exclude dark/no-task" in capsys.readouterr().err
    assert not list((tmp_path / "output").glob("*.nwb"))


def test_frame_times_and_labels_are_u19_alignments(log, tiffs):
    """The converter adds only the session offset: frame times and labels are u19_alignment's, computed here on their own."""
    from u19_alignment.behavior import IterationClock
    from u19_alignment.imaging.clock import fit_frame_times
    from u19_alignment.imaging.labels import frame_labels

    prepared = prepare_session(log, tiffs, file="session.mat")
    acquisition = read_acquisition(tiffs)
    clock = IterationClock.from_log(log)
    found = fit_frame_times(acquisition.frames["timestamp"], acquisition.frames["acquisition_number"], acquisition.packets, clock)
    labels = frame_labels(acquisition, clock.trials_per_block, clock)
    np.testing.assert_array_equal(prepared.frame_times, found.times + prepared.clock_offset)
    for key in ("block", "trial", "iteration"):
        np.testing.assert_array_equal(prepared.labels[key], labels[key])
    assert prepared.labels["partly_imaged"] == labels["partly_imaged"]
    assert prepared.labels["aborted"] == labels["aborted"]
    ((_, fit),) = found.fits.items()
    assert prepared.fit.slope == fit.slope and prepared.fit.intercept == fit.intercept


def test_a_precomputed_alignment_is_used_as_given(log, tiffs):
    computed = alignment.align(read_acquisition(tiffs), log)
    prepared = prepare_session(log, tiffs, file="session.mat", alignment=computed)
    assert prepared.alignment is computed
    np.testing.assert_array_equal(prepared.frame_times, prepare_session(log, tiffs, file="session.mat").frame_times)


def test_a_precomputed_alignment_for_other_tiffs_is_refused(tmp_path, log, tiffs):
    folder = tmp_path / "other"
    folder.mkdir()
    other = write_acquisition(folder, 790, frames_per_file=395, packets=_frame_packets(log, 790))
    with pytest.raises(alignment.AlignmentError, match="covers 790 frames"):
        prepare_session(log, tiffs, file="session.mat", alignment=alignment.align(read_acquisition(other), log))


def test_a_precomputed_alignment_rejects_changed_packet_times(log, tiffs, monkeypatch):
    computed = alignment.align(read_acquisition(tiffs), log)
    other = read_acquisition(tiffs)
    other.packets["timestamp"] += 0.0005
    from tank_lab_to_nwb.imaging import convert as imaging_convert

    monkeypatch.setattr(imaging_convert, "read_acquisition", lambda *args, **kwargs: other)
    with pytest.raises(alignment.AlignmentError, match="different TIFF timing or log"):
        prepare_session(log, tiffs, file="session.mat", alignment=computed)


def test_a_precomputed_alignment_rejects_changed_log_times(log, tiffs):
    computed = alignment.align(read_acquisition(tiffs), log)
    log["block"][0]["trial"][0]["time"] += np.float32(0.0005)
    with pytest.raises(alignment.AlignmentError, match="different TIFF timing or log"):
        prepare_session(log, tiffs, file="session.mat", alignment=computed)


def _restarted_log():
    """Two blocks, ViRMEn restarted between them: block 2's elapsed clock starts again near zero, 4.5 s later on the session clock."""
    blocks = []
    for start, stamp in ((1.0, (2026, 7, 15, 12, 0, 1.0)), (0.5, (2026, 7, 15, 12, 0, 5.0))):
        trial = make_trial(start=start, n_frames=250, n_iti=0, duration=None)
        trial["time"] = (np.arange(250, dtype="float32") * STEP).reshape(-1, 1)
        trial["duration"] = np.array([[250 * STEP]], dtype="float32")
        blocks.append(make_block([trial], start=stamp))
    return make_log(blocks, currentIt=scalar(0))


def test_a_virmen_clock_restart_gets_one_fit_per_run(tmp_path):
    log = _restarted_log()
    intercepts = {1: INTERCEPT, 2: INTERCEPT + 4.5}  # the restarted run's zero is 4.5 s later on the ScanImage clock
    packets = {}
    for block, intercept in intercepts.items():
        trial = log["block"][block - 1]["trial"][0]
        for iteration in range(1, 251, 2):
            elapsed = float(trial["start"].item()) + float(trial["time"][iteration - 1, 0])
            time = elapsed * (1 - 5e-6) + intercept
            packets.setdefault(int(time // FRAME_PERIOD) + 1, []).append((time, (block, 1, iteration)))
    folder = tmp_path / "tiffs"
    folder.mkdir()
    tiffs = write_acquisition(folder, 1000, frames_per_file=500, packets=packets)
    path = tmp_path / "out.nwb"
    prepared = convert_session(log, tiffs, path, file="session.mat")  # verifies the file
    assert sorted(prepared.fits) == [1, 2]
    for run, fit in prepared.fits.items():
        assert fit.intercept == pytest.approx(intercepts[run], abs=1e-6)
    assert prepared.clock_offsets[2] - prepared.clock_offsets[1] == pytest.approx(4.5, abs=1e-9)
    assert set(prepared.frame_run.tolist()) == {1, 2}
    assert np.all(np.diff(prepared.frame_times) > 0)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["processing/ophys/scanimage_frames/clock_run"][()], prepared.frame_run)
        table = f["processing/ophys/scanimage_alignment"]
        keys = set(table["key"].asstr()[()])
    assert {"fit.runs", "fit.run1.slope", "fit.run2.slope", "fit.run2.clock_offset"} <= keys and "fit.slope" not in keys
    with pytest.raises(alignment.AlignmentError, match="2 clock fits"):
        prepared.fit
