"""Mark Ioffe's photostim MAT files, made up with scipy's savemat: targets, the imaging-day selection, the reference
per frame and the no-task cut of his Suite2p export."""

import numpy as np
import pytest
from scipy.io import savemat

from tank_lab_to_nwb.imaging.photostim import PhotostimError
from tank_lab_to_nwb.imaging.photostim_mat import load_mark_selection, load_mark_targets, mark_reference, mark_trace_slice

ZS = (70.0, 95.0, 120.0)


def _selection():
    # Imaging-day targets in selection order: x, y, z (um), plane-local ROI and global ROI (1-based); and ROI + class.
    allinfo = np.array([[10.0, -5.0, 95.0, 3, 13], [-2.0, 4.0, 70.0, 1, 1], [7.5, 0.5, 120.0, 2, 32]])
    selection = np.array([[13, 1], [1, 6], [32, 3]], dtype="uint16")
    return dict(patterns_inorder=allinfo[:, :3].copy(), rois_tostim_selection1=selection, rois_tostim_selection1_allinfo=allinfo, meanImg=np.zeros((2, 2, 3)))


@pytest.fixture
def files(tmp_path):
    sel = _selection()
    order = np.array([[3, 1, 2]], dtype="uint8")
    pat = sel["patterns_inorder"][order.ravel() - 1]
    savemat(tmp_path / "neworder.mat", dict(new_random_order=order, pat=pat, ttroi=sel))
    ov = np.empty((3, 1), dtype=object)
    ov[0, 0] = np.array([[0.8, 5, 3], [0.3, 2, 3]])
    ov[1, 0] = np.zeros((0, 3), dtype="uint8")
    ov[2, 0] = np.array([[0.5, 4, 2]])
    pix = np.array([[100, 200, 3], [50, 60, 2], [300, 310, 1]], dtype="uint16")
    savemat(tmp_path / "processed.mat", dict(pat=pat, pattern_pix=pix, ov=ov, ovT=np.vstack([ov[0, 0], ov[2, 0]])))
    savemat(tmp_path / "selection.mat", sel)
    return tmp_path


def test_targets_come_in_rig_order_with_their_imaging_day_rois(files):
    targets = load_mark_targets(files / "neworder.mat", files / "processed.mat", ZS, imaging_day=dict(session="m0_1", identifier="id", file="f.nwb"))
    np.testing.assert_array_equal(targets.selection_index, [3, 1, 2])
    np.testing.assert_array_equal(targets.x_um, [7.5, 10.0, -2.0])
    np.testing.assert_array_equal(targets.selection_plane, [2, 1, 0])
    np.testing.assert_array_equal(targets.selection_roi, [1, 2, 0])
    np.testing.assert_array_equal(targets.selection_roi_global, [32, 13, 1])
    np.testing.assert_array_equal(targets.class_code, [3, 1, 6])
    np.testing.assert_array_equal(targets.pixel_x, [100, 50, 300])
    np.testing.assert_array_equal(targets.pixel_plane, [2, 1, 0])
    np.testing.assert_array_equal(targets.candidates[0], [[0.8, 2, 4], [0.3, 2, 1]])
    assert targets.candidates[1].shape == (0, 3)
    np.testing.assert_array_equal(targets.candidates[2], [[0.5, 1, 3]])
    assert [s["role"] for s in targets.sources] == ["rig order and imaging-day selection", "stimulation-day target positions and ROI candidates"]
    assert all(len(s["sha256"]) == 64 for s in targets.sources)


def test_a_rig_order_that_does_not_reproduce_the_pattern_is_refused(files):
    sel = _selection()
    savemat(files / "neworder.mat", dict(new_random_order=np.array([[1, 2, 3]]), pat=sel["patterns_inorder"][[2, 0, 1]], ttroi=sel))
    with pytest.raises(PhotostimError, match="new_random_order"):
        load_mark_targets(files / "neworder.mat", files / "processed.mat", ZS, imaging_day={})


def test_a_depth_off_the_imaging_planes_is_refused(files):
    with pytest.raises(PhotostimError, match="plane"):
        load_mark_targets(files / "neworder.mat", files / "processed.mat", (70.0, 95.0), imaging_day={})


def test_imaging_day_selection_keeps_its_own_order(files):
    selection = load_mark_selection(files / "selection.mat", ZS, stimulation_sessions=["m0_2"])
    np.testing.assert_array_equal(selection.plane, [1, 0, 2])
    np.testing.assert_array_equal(selection.roi, [2, 0, 1])
    np.testing.assert_array_equal(selection.class_code, [1, 6, 3])
    assert selection.stimulation_sessions == ["m0_2"]


def test_reference_maps_master_frames_to_this_acquisition():
    # Master order: 4 frames of another acquisition, then this one's 6. fas_all is 1-based in master order;
    # the analysis' per-frame targets cover a subset of master frames.
    fas_all = np.array([2, 6, 7, 10])
    subset = np.array([5, 6, 7, 8, 9, 10])
    per_frame = np.array([0, 4, 9, 0, 0, 1])
    reference = mark_reference(fas_all, per_frame, n_frames=6, master_offset=4, subset_frames=subset, source="x")
    np.testing.assert_array_equal(reference.gated, [False, True, True, False, False, True])
    np.testing.assert_array_equal(reference.target, [0, 4, 9, 0, 0, 1])
    without = mark_reference(np.array([1, 3]), np.array([7, 0, 8, 0]), n_frames=4, master_offset=0, source="y")
    np.testing.assert_array_equal(without.target, [7, 0, 8, 0])


def test_reference_refuses_frames_past_its_records():
    with pytest.raises(PhotostimError, match="cover"):
        mark_reference(np.array([1]), np.zeros(3), n_frames=4, master_offset=0, source="z")


def _export(path, files, frames_per_plane):
    """A suite2pout.mat-like export: per plane, F and Fneu over every file Suite2p read, and ops with its file list."""
    nplanes = 2
    F, Fneu, ops = (np.empty((1, nplanes), dtype=object) for _ in range(3))
    total = sum(frames_per_plane)
    for plane in range(nplanes):
        F[0, plane] = np.arange(2 * total, dtype="float64").reshape(2, total) + 1000 * plane
        Fneu[0, plane] = -F[0, plane]
        ops[0, plane] = dict(filelist=np.array([f"D:\\data\\{f}" for f in files], dtype=object), frames_per_file=np.array(frames_per_plane, dtype="float64"))
    savemat(path, dict(F=F, Fneu=Fneu, ops=ops))


def test_trace_slice_keeps_only_the_named_files_frames(tmp_path):
    _export(tmp_path / "s2p.mat", ["a_00001.tif", "dark_00001.tif", "dark_00002.tif", "b_00001.tif"], [3, 2, 2, 1])
    traces = mark_trace_slice(tmp_path / "s2p.mat", ["dark_00001.tif", "dark_00002.tif"])
    np.testing.assert_array_equal(traces[1]["F"], np.arange(16).reshape(2, 8)[:, 3:7] + 1000)
    np.testing.assert_array_equal(traces[0]["Fneu"], -np.arange(16).reshape(2, 8)[:, 3:7])
    assert traces[0]["F"].dtype == np.float32


def test_trace_slice_refuses_files_it_does_not_have(tmp_path):
    _export(tmp_path / "s2p.mat", ["a_00001.tif"], [3])
    with pytest.raises(PhotostimError, match="dark_00001.tif"):
        mark_trace_slice(tmp_path / "s2p.mat", ["dark_00001.tif"])


def test_an_older_selection_names_its_arrays_by_date(files):
    sel = _selection()
    old = dict(patterns_inorder=sel["patterns_inorder"], rois_tostim_060823=sel["rois_tostim_selection1"], rois_tostim_060823_allinfo=sel["rois_tostim_selection1_allinfo"])
    savemat(files / "old.mat", old)
    selection = load_mark_selection(files / "old.mat", ZS, stimulation_sessions=[])
    np.testing.assert_array_equal(selection.roi_global, [13, 1, 32])
    assert "rois_tostim_060823" in selection.sources[0]["rule"]


def test_a_selection_with_two_candidate_arrays_is_refused(files):
    sel = _selection()
    two = dict(sel, rois_tostim_other=sel["rois_tostim_selection1"], rois_tostim_other_allinfo=sel["rois_tostim_selection1_allinfo"])
    savemat(files / "two.mat", two)
    with pytest.raises(PhotostimError, match="rois_tostim"):
        load_mark_selection(files / "two.mat", ZS, stimulation_sessions=[])
