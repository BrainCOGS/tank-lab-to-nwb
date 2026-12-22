"""Photostimulation: ScanImage photostim settings, the delivered-stimulation rule and no-task timing, on small made-up data."""

import json

import numpy as np
import pytest

from tank_lab_to_nwb.imaging.photostim import (
    GATING_THRESHOLD,
    PhotostimError,
    deliver,
    epoch_datetime,
    park_numbers,
    photostim_settings,
    planned_sequence,
    stimulus_groups,
)


def photostim_artist(points, park_power=10, imaging=None):
    """An Artist tag with one ScanImage photostim group per (x_deg, y_deg, z, power) point, then a park group."""

    def field(function, duration, power, pattern=None):
        return {"scanfields": {"stimulusFunction": f"scanimage.mroi.stimulusfunctions.{function}", "duration": duration, "repetitions": 1, "powers": power, "slmPattern": pattern}}

    groups = [
        {"name": f"Roi {number}", "rois": [field("pause", 0.002, 10), field("point", 0.025, power, [x, y, z]), field("park", 0.002, 10)]}
        for number, (x, y, z, power) in enumerate(points, start=1)
    ]
    groups.append({"name": "Park Group", "rois": field("park", 0.002, park_power)})
    groups.append({"name": "Visualization group", "rois": [field("pause", 0.002, 10), field("point", 0.025, 0, [list(p[:3]) for p in points])]})
    return json.dumps({"RoiGroups": {"imagingRoiGroup": imaging or {"rois": {"name": "x"}}, "photostimRoiGroups": groups}})


SOFTWARE = "\n".join([
    "SI.objectiveResolution = 50",
    "SI.hBeams.hBeams = {'Imaging PC' 'Stim PC'}",
    "SI.hBeams.powers = [8 0]",
    "SI.hPhotostim.stimulusMode = 'sequence'",
    "SI.hPhotostim.sequencePosition = 1",
    "SI.hPhotostim.sequenceSelectedStimuli = [3 3 1 1 3 2 2 3]",
    "SI.hPhotostim.laserActiveSignalAdvance = 0.001",
    "SI.hSlmScan.wavelength = 1.06e-06",
    "SI.hRoiManager.scanFrameRate = 30",
])


def test_planned_sequence_is_read_from_the_header():
    np.testing.assert_array_equal(planned_sequence(SOFTWARE), [3, 3, 1, 1, 3, 2, 2, 3])
    assert planned_sequence("SI.hPhotostim.stimulusMode = 'sequence'") is None
    assert planned_sequence("SI.hPhotostim.sequenceSelectedStimuli = 4") .tolist() == [4]


def test_settings_keep_photostim_beam_and_slm_values_as_text():
    settings = photostim_settings(SOFTWARE)
    assert settings["SI.hSlmScan.wavelength"] == "1.06e-06"
    assert settings["SI.hBeams.hBeams"] == "{'Imaging PC' 'Stim PC'}"
    assert settings["SI.hPhotostim.laserActiveSignalAdvance"] == "0.001"
    assert "SI.hPhotostim.sequenceSelectedStimuli" not in settings  # stored typed, not as one long string
    assert "SI.hRoiManager.scanFrameRate" not in settings


def test_stimulus_groups_convert_scan_angles_to_micrometers():
    groups = stimulus_groups(photostim_artist([(1.0, -0.5, 70, 12.5), (0.25, 2.0, 95, 10.0)]), objective_resolution=50)
    assert [g.number for g in groups] == [1, 2, 3, 4]
    first, second, park, view = groups
    assert (first.function, first.x_um, first.y_um, first.z_um) == ("point", 50.0, -25.0, 70.0)
    assert (first.power_percent, first.duration_s, first.repetitions, first.n_points) == (12.5, 0.025, 1, 1)
    assert (first.pause_s, first.park_s) == (0.002, 0.002)
    assert second.y_um == 100.0 and second.z_um == 95.0
    assert park.function == "park" and np.isnan(park.x_um) and park.n_points == 0
    assert view.n_points == 2 and np.isnan(view.x_um) and view.power_percent == 0
    assert park_numbers(groups) == {3}


def test_delivery_gives_each_gated_frame_the_next_unparked_entry():
    planned = np.array([3, 3, 1, 1, 3, 2, 2, 3])
    means = np.array([5.0, -150, -101, 0, 0, -400, GATING_THRESHOLD, -120, 3])
    delivery = deliver(means, planned, park={3})
    np.testing.assert_array_equal(delivery.frames, [1, 2, 5, 7])
    np.testing.assert_array_equal(delivery.sequence_index, [2, 3, 5, 6])
    np.testing.assert_array_equal(delivery.stimulus, [1, 1, 2, 2])
    # A mean exactly at the threshold isn't gated, as in Mark's `< -100`.
    assert 6 not in delivery.frames


def test_delivery_refuses_more_gated_frames_than_planned_stimuli():
    with pytest.raises(PhotostimError, match="3 gated frames.*2 unparked"):
        deliver(np.array([-200.0, -200, -200]), np.array([1, 2, 9]), park={9})


def test_delivery_with_no_gated_frames_is_empty():
    delivery = deliver(np.zeros(4), np.array([1, 2]), park=set())
    assert delivery.frames.size == delivery.stimulus.size == 0


def test_epoch_is_scanimage_wall_clock_with_fractional_seconds():
    start = epoch_datetime("[2024  5  3 11  7 30.451]")
    later = epoch_datetime("[2024  5  3 12 14 4.982]")
    assert (later - start).total_seconds() == pytest.approx(3994.531, abs=1e-9)
