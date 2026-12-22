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
    restart_candidates,
    stimulus_groups,
    trigger_violations,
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


PARK = 55


def _plan(seed=0, n_runs=120):
    """A sequence like the lab's: runs of 8 entries per target (1-6), separated by park runs of 6, 14, 22 or 30."""
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(n_runs):
        plan += [int(rng.integers(1, 7))] * 8 + [PARK] * int(rng.choice([6, 14, 22, 30]))
    return np.array(plan)


def _triggered(plan, bursts, n_frames):
    """Gating means from one trigger per frame during each (first frame, triggers, restart) burst: each trigger takes the
    next entry (from the first one again after a restart) and an unparked entry gates its frame. Also returns the entry
    and pass of each gated frame."""
    means = np.zeros(n_frames)
    entries, passes = [], []
    position, current = 0, 0
    for start, n, restart in bursts:
        if restart:
            position, current = 0, current + 1
        for frame in range(start, start + n):
            if plan[position] != PARK:
                means[frame] = -400
                entries.append(position)
                passes.append(current)
            position += 1
    return means, np.array(entries), np.array(passes)


# Triggers come in bursts, one per frame, with pauses between; the fourth burst follows a restart of the sequence.
BURSTS = [(100, 150, False), (400, 220, False), (900, 130, False), (1300, 200, True), (1700, 160, False)] + [(2000 + 400 * i, 180, False) for i in range(4)]
N_FRAMES = 4000


def test_one_trigger_per_frame_fits_the_header_rule_without_restarts():
    plan = _plan()
    means, entries, _ = _triggered(plan, [b[:2] + (False,) for b in BURSTS], N_FRAMES)
    delivery = deliver(means, plan, park={PARK})
    np.testing.assert_array_equal(delivery.sequence_index, entries)
    np.testing.assert_array_equal(delivery.sequence_pass, np.zeros(entries.size))
    assert trigger_violations(delivery).size == 0


def test_a_restarted_sequence_is_refused_and_its_restart_found():
    plan = _plan()
    means, entries, passes = _triggered(plan, BURSTS, N_FRAMES)
    restart = int(np.flatnonzero(np.diff(passes))[0] + 1)  # first gated frame after the restart
    with pytest.raises(PhotostimError, match=rf"restart.*\[{restart}\]"):
        deliver(means, plan, park={PARK})
    assert restart_candidates(means, plan, park={PARK}) == [restart]
    delivery = deliver(means, plan, park={PARK}, restarts=[restart])
    np.testing.assert_array_equal(delivery.sequence_index, entries)
    np.testing.assert_array_equal(delivery.sequence_pass, passes)
    np.testing.assert_array_equal(delivery.stimulus, plan[entries])


def test_a_restart_that_leaves_conflicts_is_refused():
    plan = _plan()
    means, _, passes = _triggered(plan, BURSTS, N_FRAMES)
    restart = int(np.flatnonzero(np.diff(passes))[0] + 1)
    with pytest.raises(PhotostimError, match="restart"):
        deliver(means, plan, park={PARK}, restarts=[restart - 7])
    with pytest.raises(PhotostimError, match="gated frame"):
        deliver(means, plan, park={PARK}, restarts=[0])


def test_with_little_data_after_a_restart_several_restarts_fit():
    # One burst after the restart: later restarts fit the gating as well, so none can be picked from it alone.
    plan = _plan()
    means, _, passes = _triggered(plan, BURSTS[:5], N_FRAMES)
    restart = int(np.flatnonzero(np.diff(passes))[0] + 1)
    found = restart_candidates(means, plan, park={PARK})
    assert restart in found and len(found) > 1


def test_delivery_with_no_gated_frames_is_empty():
    delivery = deliver(np.zeros(4), np.array([1, 2]), park=set())
    assert delivery.frames.size == delivery.stimulus.size == 0


def test_epoch_is_scanimage_wall_clock_with_fractional_seconds():
    start = epoch_datetime("[2024  5  3 11  7 30.451]")
    later = epoch_datetime("[2024  5  3 12 14 4.982]")
    assert (later - start).total_seconds() == pytest.approx(3994.531, abs=1e-9)
