"""Photostimulation in the Suite2p NWB file: targets, delivered stimulation, the imaging-day selection and a no-task
acquisition, written and read back on small made-up data."""

from datetime import date

import h5py
import numpy as np
import pytest
from pynwb import validate

from tank_lab_to_nwb.imaging.laser_power import OTHER_DAY, SCRIPT_ONLY, LaserPower, LaserPowerError, PowerChange, Reading
from tank_lab_to_nwb.imaging.photostim import (
    CLASS_LABELS,
    NoTask,
    PhotostimError,
    PhotostimSession,
    Reference,
    Selection,
    TargetSelection,
    Targets,
    epoch_datetime,
)
from tank_lab_to_nwb.imaging.scanimage import read_acquisition
from tank_lab_to_nwb.imaging.suite2p import convert_suite2p, verify_suite2p
from tank_lab_to_nwb.imaging.verify import RoundTripError
from tests.synthetic_tiff import EPOCH, artist, frame_pixels, software, write_acquisition
from tests.test_imaging_nwb import _frame_packets, log  # noqa: F401
from tests.test_imaging_suite2p import run  # noqa: F401
from tests.test_photostim import photostim_artist

OBJECTIVE = 15.0  # synthetic_tiff's SI.objectiveResolution
# Two targets on the fixture's two planes (z 10 and 50), in scan angles; group 3 is the park group.
POINTS = [(1.0, -0.5, 10, 12.5), (0.25, 2.0, 50, 15.0)]
PLAN = [3, 3, 1, 1, 3, 2, 2, 3, 1, 1, 2, 2, 3, 3]
GATED = {11, 12, 40, 41, 300, 301, 302}  # 1-based frame numbers, across the files and planes
# A sequence restarted during the acquisition: gated frames 0-3 take entries 0, 1, 5, 6; after the restart, gated frames
# 4-6 take entries 0, 1, 5 again. Without the restart, gated frame 5 would need entries 1 -> 5 in one frame.
PLAN_R = [1, 2, 3, 3, 3, 2, 1, 2, 3, 1, 2, 1]
GATED_R = {11, 12, 16, 17, 300, 301, 305}
DARK_EPOCH = "[2026  7 15 12  0 30.500]"  # 40.5 s after the task acquisition's EPOCH
DARK_PLAN = [3] * 4 + [2, 1, 3, 2, 2] + [3] * 4
DARK_GATED = {5, 6, 8, 30}


def _gating(gated):
    def pixels(number, rows, cols):
        return np.full((rows, cols), -400 if number in gated else 5, dtype="int16")

    return pixels


def _software(plan, **extra):
    return software(**extra, **{
        "SI.hChannels.channelSave": "[1 2]",
        "SI.hPhotostim.sequenceSelectedStimuli": "[" + " ".join(map(str, plan)) + "]",
        "SI.hPhotostim.stimulusMode": "'sequence'",
        "SI.hSlmScan.wavelength": "1.06e-06",
        "SI.hBeams.hBeams": "{'Imaging PC' 'Stim PC'}",
    })


def _artist():
    import json

    imaging = json.loads(artist(pixels=(4, 3)))["RoiGroups"]["imagingRoiGroup"]
    return photostim_artist(POINTS, imaging=imaging)


@pytest.fixture
def tiffs(tmp_path, log):
    folder = tmp_path / "tiffs"
    folder.mkdir()
    return write_acquisition(folder, 801, frames_per_file=300, packets=_frame_packets(log, 801), gating_pixels=_gating(GATED), software_text=_software(PLAN), artist_text=_artist())


@pytest.fixture
def restarted(tmp_path, log):
    folder = tmp_path / "restarted"
    folder.mkdir()
    return write_acquisition(folder, 801, frames_per_file=300, packets=_frame_packets(log, 801), gating_pixels=_gating(GATED_R), software_text=_software(PLAN_R), artist_text=_artist())


@pytest.fixture
def dark(tmp_path):
    folder = tmp_path / "dark"
    folder.mkdir()
    paths = write_acquisition(folder, 40, frames_per_file=20, stem="mouse_dark_00001", gating_pixels=_gating(DARK_GATED), software_text=_software(DARK_PLAN), artist_text=_artist(), epoch=DARK_EPOCH)
    return read_acquisition(paths)


def targets(**changes):
    values = dict(
        x_um=np.array([15.0, 3.75]),
        y_um=np.array([-7.5, 30.0]),
        z_um=np.array([10.0, 50.0]),
        selection_index=np.array([2, 1]),
        selection_plane=np.array([1, 0]),
        selection_roi=np.array([4, 7]),
        selection_roi_global=np.array([20, 8]),
        class_code=np.array([6, 1]),
        pixel_x=np.array([3.0, 1.0]),
        pixel_y=np.array([2.0, 2.0]),
        pixel_plane=np.array([0, 1]),
        candidates=[np.array([[0.9, 0, 0]]), np.empty((0, 3))],
        imaging_day=dict(session="m0_20260714", identifier="abc-123", file="m0_20260714.nwb"),
        sources=[dict(role="rig order", file="m0_20260715_neworder.mat", sha256="00", rule="new_random_order and pat")],
    )
    values.update(changes)
    return Targets(**values)


SCRIPT = dict(target_mw=2.5, out_mw=20.0, source="prep_singlecell_stimtargets_m0.m lines 3-4")
NOMINAL = LaserPower(**SCRIPT)
MEASURED_POWER = LaserPower(**SCRIPT, path="made-up filter", readings=(
    Reading(20.4, 20.8, "made-up words", "notes.txt:3", date(2026, 7, 15), "made-up filter", before=True),
    Reading(19.0, 19.0, "more made-up words", "notes.txt:9", date(2026, 7, 15), "made-up filter", before=False, time="end of day"),
))


def _frame_reference(n, gated, targets_by_frame):
    gate = np.zeros(n, dtype=bool)
    gate[[g - 1 for g in gated]] = True
    target = np.zeros(n, dtype="int64")
    for frame, value in targets_by_frame.items():
        target[frame - 1] = value
    return Reference(gated=gate, target=target, source="made-up reference")


def _convert(tmp_path, log, tiffs, run, extras):
    path = tmp_path / "out.nwb"
    prepared = convert_suite2p(log, tiffs, run, path, file="session.mat", extras=extras)
    return prepared, path


def test_stimulation_day_tables_link_targets_presentations_and_rois(tmp_path, log, tiffs, run):
    reference = _frame_reference(801, GATED, {11: 1, 12: 1, 40: 2, 41: 2, 300: 1, 301: 1, 302: 2})
    session = PhotostimSession(targets=targets(), reference=reference, power=NOMINAL)
    prepared, path = _convert(tmp_path, log, tiffs, run, [session])
    assert not validate(path=str(path))
    with h5py.File(path) as f:
        module = f["processing/photostim"]
        table = module["targets"]
        np.testing.assert_array_equal(table["stimulus"][()], [1, 2])
        np.testing.assert_array_equal(table["class_code"][()], [6, 1])
        assert list(table["class_label"].asstr()[()]) == [CLASS_LABELS[6], CLASS_LABELS[1]]
        assert list(table["imaging_day_nwb_identifier"].asstr()[()]) == ["abc-123"] * 2
        np.testing.assert_allclose(table["header_x_um"][()], [15.0, 3.75])
        np.testing.assert_allclose(table["power_percent"][()], [12.5, 15.0])
        np.testing.assert_allclose(table["nominal_power_mw"][()], [2.5, 3.0])
        rois = module["target_rois_plane0"]
        assert f[rois["roi"].attrs["table"]].name == "/processing/ophys/ImageSegmentation/PlaneSegmentation0"
        assert f[rois["target"].attrs["table"]].name == "/processing/photostim/targets"
        np.testing.assert_array_equal(rois["target"][()], [0])
        np.testing.assert_array_equal(rois["roi"][()], [0])
        assert len(module["target_rois_plane1"]["id"]) == 0
        groups = module["stimulus_groups"]
        assert list(groups["function"].asstr()[()]) == ["point", "point", "park", "point"]
        sequence = module["sequence"]
        np.testing.assert_array_equal(sequence["stimulus"][()], PLAN)
        # One pass through the sequence: entries 2, 3, 5, 6, 8, 9, 10 delivered once each, the rest never.
        np.testing.assert_array_equal(sequence["delivered_frames"][()], [10, 11, 39, 40, 299, 300, 301])
        np.testing.assert_array_equal(sequence["delivered_frames_index"][()], [0, 0, 1, 2, 2, 3, 4, 4, 5, 6, 7, 7, 7, 7])
        np.testing.assert_array_equal(f["intervals/photostim_presentations/sequence_pass"][()], np.zeros(7))
        shown = f["intervals/photostim_presentations"]
        frames = np.array(sorted(GATED)) - 1
        np.testing.assert_array_equal(shown["frame"][()], frames)
        np.testing.assert_array_equal(shown["start_time"][()], prepared.frame_times[frames])
        np.testing.assert_array_equal(shown["stop_time"][()], prepared.frame_times[frames + 1])
        np.testing.assert_array_equal(shown["stimulus"][()], [1, 1, 2, 2, 1, 1, 2])
        np.testing.assert_array_equal(shown["target"][()], [0, 0, 1, 1, 0, 0, 1])
        assert f[shown["target"].attrs["table"]].name == "/processing/photostim/targets"
        np.testing.assert_array_equal(shown["plane"][()], frames % 2)
        assert shown["reference_gated"][()].all()
        np.testing.assert_array_equal(shown["reference_target"][()], [1, 1, 2, 2, 1, 1, 2])
        site = f["general/optogenetics/PhotostimSite"]
        assert site["excitation_lambda"][()] == pytest.approx(1060.0)
        provenance = dict(zip(module["provenance"]["key"].asstr()[()], module["provenance"]["value"].asstr()[()]))
        assert provenance["task.reference.gated_frames_only_here"] == "0"
        assert provenance["task.reference.target_disagreements"] == "0"
        assert provenance["task.power.evidence"] == SCRIPT_ONLY
        assert "measured power" in provenance["not_recorded"]
        assert "power_mw" not in table and "power_mw" not in groups
        assert list(table["power_evidence"].asstr()[()]) == [SCRIPT_ONLY] * 2
        assert "power_percent_in_use" not in shown


def test_measured_power_is_written_with_its_words_and_range(tmp_path, log, tiffs, run, dark):
    session = PhotostimSession(targets=targets(), power=MEASURED_POWER, notask=_notask(dark, power=NOMINAL))
    prepared, path = _convert(tmp_path, log, tiffs, run, [session])
    assert not validate(path=str(path))
    with h5py.File(path) as f:
        module = f["processing/photostim"]
        for table, rows in ((module["targets"], slice(None)), (module["stimulus_groups"], slice(0, 2))):
            assert "nominal_power_mw" not in table
            np.testing.assert_allclose(table["power_mw"][rows], [0.125 * 20.6, 0.15 * 20.6])
            np.testing.assert_allclose(table["power_mw_low"][rows], [0.125 * 19, 0.15 * 19])
            np.testing.assert_allclose(table["power_mw_high"][rows], [0.125 * 20.8, 0.15 * 20.8])
        # The no-task acquisition has its own record, here without a reading.
        assert "power_mw" not in module["stimulus_groups_notask"]
        np.testing.assert_allclose(module["stimulus_groups_notask/nominal_power_mw"][:2], [2.5, 3.0])
        provenance = dict(zip(module["provenance"]["key"].asstr()[()], module["provenance"]["value"].asstr()[()]))
        assert provenance["task.power.reading0"] == '20.4 to 20.8 mW. "made-up words" (notes.txt:3)'
        assert provenance["notask.power.evidence"] == SCRIPT_ONLY
        assert "measured power" not in provenance["not_recorded"]
    with h5py.File(path, "r+") as f:
        f["processing/photostim/targets/power_mw"][0] = 9
    with pytest.raises(RoundTripError, match="power_mw"):
        verify_suite2p(prepared, path, run, tiffs, extras=[session])


def test_a_reading_of_the_day_before_the_header_date_stays_nominal(tmp_path, log, tiffs, run):
    """The date comes from the TIFF header, so a record can't make its own reading count."""
    record = LaserPower(**SCRIPT, path="made-up filter", readings=(Reading(31.0, 31.0, "made-up words", "notes.txt:3", date(2026, 7, 14), "made-up filter", before=True),))
    _, path = _convert(tmp_path, log, tiffs, run, [PhotostimSession(targets=targets(), power=record)])
    with h5py.File(path) as f:
        table = f["processing/photostim/targets"]
        assert "power_mw" not in table
        np.testing.assert_allclose(table["nominal_power_mw"][()], [2.5, 3.0])
        assert set(table["power_evidence"].asstr()[()]) == {OTHER_DAY}


def test_the_power_record_must_give_the_header_percentages(tmp_path, log, tiffs, run):
    record = LaserPower(target_mw=3.0, out_mw=20.0, source="prep_m0.m")
    with pytest.raises(LaserPowerError, match="12.5%"):
        _convert(tmp_path, log, tiffs, run, [PhotostimSession(targets=targets(), power=record)])


def test_a_power_change_at_a_restart_shows_on_the_presentations(tmp_path, log, restarted, run):
    record = LaserPower(**SCRIPT, change=PowerChange(4, 3.0, "made-up record"))
    _, path = _convert(tmp_path, log, restarted, run, [PhotostimSession(targets=targets(), power=record, restarts=[4], restart_source="made-up record")])
    assert not validate(path=str(path))
    with h5py.File(path) as f:
        shown = f["intervals/photostim_presentations"]
        np.testing.assert_allclose(shown["power_percent_in_use"][()], [12.5, 15.0, 15.0, 12.5, 15.0, 18.0, 18.0])
        np.testing.assert_array_equal(shown["power_differs_from_header"][()], [False] * 4 + [True] * 3)
        np.testing.assert_allclose(f["processing/photostim/targets/power_percent"][()], [12.5, 15.0])


def test_reference_disagreements_are_refused_unless_accepted(tmp_path, log, tiffs, run):
    reference = _frame_reference(801, GATED - {300} | {500}, {11: 1, 12: 2})
    with pytest.raises(PhotostimError, match="reference"):
        _convert(tmp_path, log, tiffs, run, [PhotostimSession(targets=targets(), reference=reference)])
    session = PhotostimSession(targets=targets(), reference=reference, accept_reference_disagreement=True)
    _, path = _convert(tmp_path, log, tiffs, run, [session])
    with h5py.File(path) as f:
        module = f["processing/photostim"]
        provenance = dict(zip(module["provenance"]["key"].asstr()[()], module["provenance"]["value"].asstr()[()]))
        assert provenance["task.reference.gated_frames_only_here"] == "1"
        assert provenance["task.reference.gated_frames_only_in_reference"] == "1"
        assert int(provenance["task.reference.target_disagreements"]) == 5  # frames 12, 40, 41, 301 and 302 of the gated ones
        assert provenance["task.reference.disagreement"].startswith("ACCEPTED")


def test_a_restarted_sequence_needs_its_restart(tmp_path, log, restarted, run):
    with pytest.raises(PhotostimError, match="restart"):
        _convert(tmp_path, log, restarted, run, [PhotostimSession(targets=targets())])


def test_restarts_need_their_record_and_must_be_needed(tmp_path, log, tiffs, restarted, run):
    with pytest.raises(PhotostimError, match="restart_source"):
        _convert(tmp_path, log, restarted, run, [PhotostimSession(restarts=[4])])
    with pytest.raises(PhotostimError, match="isn't needed"):
        _convert(tmp_path, log, tiffs, run, [PhotostimSession(restarts=[6], restart_source="made-up record")])


def test_restart_moves_presentations_targets_and_delivered_frames(tmp_path, log, restarted, run):
    reference = _frame_reference(801, GATED_R, {11: 1, 12: 2, 16: 2, 17: 1, 300: 1, 301: 2, 305: 2})
    session = PhotostimSession(targets=targets(), reference=reference, restarts=[4], restart_source="made-up record")
    prepared, path = _convert(tmp_path, log, restarted, run, [session])
    assert not validate(path=str(path))
    with h5py.File(path) as f:
        shown = f["intervals/photostim_presentations"]
        np.testing.assert_array_equal(shown["frame"][()], [10, 11, 15, 16, 299, 300, 304])
        np.testing.assert_array_equal(shown["sequence_index"][()], [0, 1, 5, 6, 0, 1, 5])
        np.testing.assert_array_equal(shown["sequence_pass"][()], [0, 0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(shown["stimulus"][()], [1, 2, 2, 1, 1, 2, 2])
        np.testing.assert_array_equal(shown["target"][()], [0, 1, 1, 0, 0, 1, 1])
        sequence = f["processing/photostim/sequence"]
        np.testing.assert_array_equal(sequence["delivered_frames"][()], [10, 299, 11, 300, 15, 304, 16])
        np.testing.assert_array_equal(sequence["delivered_frames_index"][()], [2, 4, 4, 4, 4, 6, 7, 7, 7, 7, 7, 7])
        provenance = dict(zip(f["processing/photostim/provenance/key"].asstr()[()], f["processing/photostim/provenance/value"].asstr()[()]))
        assert provenance["task.restarts"] == "4"
        assert provenance["task.restart_source"] == "made-up record"
        assert provenance["task.conflicts_without_restarts"] == "1"
        assert provenance["task.reference.target_disagreements"] == "0"
    verify_suite2p(prepared, path, run, restarted, extras=[session])
    with h5py.File(path, "r+") as f:
        f["processing/photostim/sequence/delivered_frames"][1] = 298
    with pytest.raises(RoundTripError, match="delivered_frames"):
        verify_suite2p(prepared, path, run, restarted, extras=[session])


def test_targets_must_match_the_header_geometry(tmp_path, log, tiffs, run):
    with pytest.raises(PhotostimError, match="programmed"):
        _convert(tmp_path, log, tiffs, run, [PhotostimSession(targets=targets(x_um=np.array([15.0, 4.0])))])


def test_verify_catches_a_changed_presentation(tmp_path, log, tiffs, run):
    session = PhotostimSession(targets=targets())
    prepared, path = _convert(tmp_path, log, tiffs, run, [session])
    with h5py.File(path, "r+") as f:
        f["intervals/photostim_presentations/stimulus"][0] = 2
    with pytest.raises(RoundTripError, match="stimulus"):
        verify_suite2p(prepared, path, run, tiffs, extras=[session])


def test_without_targets_the_presentations_still_name_the_stimulus(tmp_path, log, tiffs, run):
    _, path = _convert(tmp_path, log, tiffs, run, [PhotostimSession()])
    with h5py.File(path) as f:
        assert "targets" not in f["processing/photostim"]
        np.testing.assert_array_equal(f["intervals/photostim_presentations/stimulus"][()], [1, 1, 2, 2, 1, 1, 2])
        assert "target" not in f["intervals/photostim_presentations"]


def test_imaging_day_marks_selected_rois_and_their_class(tmp_path, log, tiffs, run):
    # The plane 1 ROI is selected twice, as targets 1 and 3 (a choice cell also picked as early+memory): both are kept.
    selection = Selection(
        x_um=np.array([3.75, 15.0, 3.75]), y_um=np.array([30.0, -7.5, 30.0]), z_um=np.array([50.0, 10.0, 50.0]),
        plane=np.array([1, 0, 1]), roi=np.array([0, 0, 0]), roi_global=np.array([2, 1, 2]), class_code=np.array([1, 6, 5]),
        stimulation_sessions=["m0_20260715"], sources=[dict(role="selection", file="sel.mat", sha256="11", rule="rois_tostim_selection1")],
    )
    session = TargetSelection(selection)
    prepared, path = _convert(tmp_path, log, tiffs, run, [session])
    assert not validate(path=str(path))
    with h5py.File(path) as f:
        seg = f["processing/ophys/ImageSegmentation"]
        for plane, targets_, classes in ((0, [2], [6]), (1, [1, 3], [1, 5])):
            ps = seg[f"PlaneSegmentation{plane}"]
            np.testing.assert_array_equal(ps["photostim_targets"][()], targets_)
            np.testing.assert_array_equal(ps["photostim_targets_index"][()], [len(targets_)])
            np.testing.assert_array_equal(ps["photostim_target_classes"][()], classes)
            np.testing.assert_array_equal(ps["photostim_target_classes_index"][()], [len(classes)])
        table = f["processing/photostim/target_selection"]
        np.testing.assert_array_equal(table["roi_global"][()], [2, 1, 2])
        assert list(table["class_label"].asstr()[()]) == [CLASS_LABELS[1], CLASS_LABELS[6], CLASS_LABELS[5]]
        session.verify(f, prepared)
    with h5py.File(path, "r+") as f:
        f["processing/ophys/ImageSegmentation/PlaneSegmentation1/photostim_target_classes"][1] = 2
    with h5py.File(path) as f, pytest.raises(RoundTripError, match="photostim_target_classes"):
        session.verify(f, prepared)


def test_imaging_day_unselected_rois_have_no_targets(tmp_path, log, tiffs, run):
    selection = Selection(
        x_um=np.array([15.0]), y_um=np.array([-7.5]), z_um=np.array([10.0]), plane=np.array([0]), roi=np.array([0]),
        roi_global=np.array([1]), class_code=np.array([3]), stimulation_sessions=[], sources=[],
    )
    _, path = _convert(tmp_path, log, tiffs, run, [TargetSelection(selection)])
    with h5py.File(path) as f:
        ps = f["processing/ophys/ImageSegmentation/PlaneSegmentation1"]
        assert ps["photostim_targets"].size == 0
        np.testing.assert_array_equal(ps["photostim_targets_index"][()], [0])


def test_imaging_day_selection_must_agree_with_the_roi_counts(tmp_path, log, tiffs, run):
    selection = Selection(
        x_um=np.array([3.75]), y_um=np.array([30.0]), z_um=np.array([50.0]), plane=np.array([1]), roi=np.array([0]),
        roi_global=np.array([5]), class_code=np.array([1]), stimulation_sessions=[], sources=[],
    )
    with pytest.raises(PhotostimError, match="global"):
        _convert(tmp_path, log, tiffs, run, [TargetSelection(selection)])


def _notask(dark, reference=None, power=None):
    traces = {plane: {"F": np.arange(20, dtype="float32")[None, :] + plane, "Fneu": np.ones((1, 20), dtype="float32")} for plane in (0, 1)}
    return NoTask(acquisition=dark, traces=traces, reference=reference, source="made-up slice", power=power)


def test_no_task_acquisition_shares_rois_and_is_timed_by_epoch(tmp_path, log, tiffs, run, dark):
    reference = _frame_reference(40, DARK_GATED, {5: 2, 6: 1, 8: 2, 30: 1})
    session = PhotostimSession(targets=targets(), notask=_notask(dark, reference), accept_reference_disagreement=True)
    prepared, path = _convert(tmp_path, log, tiffs, run, [session])
    assert not validate(path=str(path))
    shift = (epoch_datetime(DARK_EPOCH) - epoch_datetime(EPOCH)).total_seconds()
    slope, intercept, offset = (value[-1] for value in prepared.frame_lines(np.array([prepared.frame_times.size - 1])))
    expected = (dark.frames["timestamp"] + shift - intercept) / slope + offset
    with h5py.File(path) as f:
        ophys = f["processing/ophys"]
        series = ophys["Fluorescence/NoTaskPlane1"]
        np.testing.assert_array_equal(series["data"][()], (np.arange(20, dtype="float32") + 1)[:, None])
        np.testing.assert_array_equal(series["timestamps"][()], expected[1::2])
        assert f[series["rois"].attrs["table"]].name == "/processing/ophys/ImageSegmentation/PlaneSegmentation1"
        np.testing.assert_array_equal(ophys["scanimage_frames_notask/session_time"][()], expected)
        np.testing.assert_array_equal(f["acquisition/PhotostimGatingNoTask/timestamps"][()], expected)
        shown = f["intervals/photostim_presentations_notask"]
        np.testing.assert_array_equal(shown["frame"][()], [4, 5, 7, 29])
        np.testing.assert_array_equal(shown["stimulus"][()], [2, 1, 2, 2])
        np.testing.assert_array_equal(shown["start_time"][()], expected[[4, 5, 7, 29]])
        acquisitions = f["intervals/imaging_acquisitions"]
        assert list(acquisitions["context"].asstr()[()]) == ["task", "no-task"]
        np.testing.assert_array_equal(acquisitions["start_time"][()], [prepared.frame_times[0], expected[0]])
        assert expected[0] > prepared.frame_times[-1]
        provenance = dict(zip(f["processing/photostim/provenance/key"].asstr()[()], f["processing/photostim/provenance/value"].asstr()[()]))
        assert provenance["notask.reference.target_disagreements"] == "1"  # frame 30 gets target 2 here, 1 in the reference
        assert provenance["notask.reference.disagreement"].startswith("ACCEPTED")
        assert provenance["notask.restarts"] == "none"


def test_no_task_completeness_is_recorded(tmp_path, log, tiffs, run):
    folder = tmp_path / "stopped"
    folder.mkdir()
    # Two full 20-frame files of a 50000-volume request: stopped on a file boundary, or later files missing.
    text = _software(DARK_PLAN, **{"SI.hScan2D.logFramesPerFile": "20"})
    paths = write_acquisition(folder, 40, frames_per_file=20, stem="mouse_dark_00001", gating_pixels=_gating(DARK_GATED), software_text=text, artist_text=_artist(), epoch=DARK_EPOCH)
    dark = read_acquisition(paths, allow_incomplete=True)
    assert dark.completeness.startswith("not confirmed")
    prepared, path = _convert(tmp_path, log, tiffs, run, [PhotostimSession(notask=_notask(dark))])
    assert not validate(path=str(path))
    with h5py.File(path) as f:
        completeness = list(f["intervals/imaging_acquisitions/completeness"].asstr()[()])
        assert completeness == [prepared.acquisition.completeness, dark.completeness]
        provenance = dict(zip(f["processing/photostim/provenance/key"].asstr()[()], f["processing/photostim/provenance/value"].asstr()[()]))
        assert provenance["notask.completeness"] == dark.completeness


def test_no_task_traces_must_cover_its_frames(tmp_path, log, tiffs, run, dark):
    notask = _notask(dark)
    notask.traces[0]["F"] = notask.traces[0]["F"][:, :19]
    with pytest.raises(PhotostimError, match="NoTaskPlane0"):
        _convert(tmp_path, log, tiffs, run, [PhotostimSession(notask=notask)])


def test_no_task_must_start_after_the_task(tmp_path, log, tiffs, run):
    folder = tmp_path / "early"
    folder.mkdir()
    paths = write_acquisition(folder, 40, frames_per_file=20, stem="mouse_dark_00001", gating_pixels=_gating(DARK_GATED), software_text=_software(DARK_PLAN), artist_text=_artist(), epoch="[2026  7 15 11 59 40.000]")
    with pytest.raises(PhotostimError, match="before"):
        _convert(tmp_path, log, tiffs, run, [PhotostimSession(notask=_notask(read_acquisition(paths)))])


def test_verify_catches_changed_no_task_traces(tmp_path, log, tiffs, run, dark):
    session = PhotostimSession(notask=_notask(dark))
    prepared, path = _convert(tmp_path, log, tiffs, run, [session])
    with h5py.File(path, "r+") as f:
        f["processing/ophys/Neuropil/NoTaskPlane0/data"][3, 0] = 7
    with pytest.raises(RoundTripError, match="NoTaskPlane0"):
        verify_suite2p(prepared, path, run, tiffs, extras=[session])


def test_frame_pixels_are_untouched_by_the_gating_channel(tiffs):
    acquisition = read_acquisition(tiffs)
    assert acquisition.gating_offsets is not None
    assert frame_pixels(1).dtype == np.int16
