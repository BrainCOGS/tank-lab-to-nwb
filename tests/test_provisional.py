"""Corrections: a probe cut before its damaged end, pulses after the log's last iteration left out, float64 values rounded
to float32, and mask pixels outside the frame trimmed. Each leaves a note in the file. All but the pulses are refused by default. Synthetic data only."""

import json

import h5py
import numpy as np
import pytest
from pynwb import NWBHDF5IO, validate

from tank_lab_to_nwb.corrections import AFTER_BEHAVIOR, read_corrections
from tank_lab_to_nwb.ephys.companions import companions_of
from tank_lab_to_nwb.ephys.convert import build_ephys_nwbfile
from tank_lab_to_nwb.ephys.convert_session import convert, probe_cuts_of, session_parser
from tank_lab_to_nwb.ephys.session import SessionSyncError, build_session_sync
from tank_lab_to_nwb.imaging import convert_suite2p as cli
from tank_lab_to_nwb.imaging.convert import prepare_session
from tank_lab_to_nwb.imaging.convert import convert_session
from tank_lab_to_nwb.imaging.convert_timing import convert_timing
from tank_lab_to_nwb.imaging.suite2p import convert_suite2p
from tank_lab_to_nwb.imaging.suite2p_mat import load_mark_export
from tank_lab_to_nwb.virmen.coerce import LossyConversionError
from tank_lab_to_nwb.virmen.convert import write_and_verify
from tank_lab_to_nwb.virmen.session import normalize_log
from tests.synthetic_log import lr_cell, make_block, make_log, make_trial, scalar, single
from tests.test_ephys_companions import session as laser_session  # noqa: F401
from tests.test_ephys_convert import IMEC_RATE, _log, named_log, session  # noqa: F401
from tests.test_ephys_nidq_analog import rig1  # noqa: F401
from tests.test_imaging_nwb import log, tiffs  # noqa: F401
from tests.test_imaging_suite2p import run  # noqa: F401
from tests.test_session import _never_run
from u19_alignment.ephys.clock import SyncError


def _notes(path):
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwbfile = io.read()
        table = nwbfile.scratch["provisional_corrections"].to_dataframe()
        return nwbfile.notes, table


# ---- a probe cut before its damage ----


def _damage(session, seconds_before_end, lost=20):
    """Drop `lost` samples from the AP file near its end, as a probe that loses samples does. Returns the first bad sample."""
    ap = next(session["raw"].glob("*_imec0/*.ap.bin"))
    data = np.fromfile(ap, dtype="<i2").reshape(-1, 385)
    at = data.shape[0] - int(seconds_before_end * IMEC_RATE)
    np.concatenate([data[:at], data[at + lost :], data[-lost:]]).tofile(ap)
    return at


def test_a_damaged_probe_end_is_refused_by_default(session):
    _damage(session, 2.5)
    with pytest.raises(SyncError, match="off the fitted map|differ in rate"):
        build_session_sync(session["raw"], session["log"], file="log.mat")


def test_a_cut_probe_uses_no_edge_and_gives_no_time_past_the_cut(session):
    whole = build_session_sync(session["raw"], session["log"], file="log.mat")
    # Six seconds before the end is inside the last trial, so some iterations come after the cut.
    cut = _damage(session, 6.0)
    sync = build_session_sync(
        session["raw"], session["log"], file="log.mat", probe_cuts={"imec0": (cut, "samples lost")}
    )
    assert sync.probe_edges["imec0"].max() < cut
    before, after = (
        np.concatenate(whole.iteration_seconds_on_probe("imec0")),
        np.concatenate(sync.iteration_seconds_on_probe("imec0")),
    )
    past = np.isnan(after)
    assert past.any() and np.array_equal(past, np.arange(past.size) >= np.argmax(past))
    assert after[~past].max() < cut / IMEC_RATE <= before[past].min() + 5e-4
    np.testing.assert_allclose(after[~past], before[~past], atol=5e-4)
    # The behavior stays complete.
    assert np.array_equal(np.concatenate(sync.iteration_seconds), np.concatenate(whole.iteration_seconds))


@pytest.mark.parametrize(
    "cuts", [{"imec1": (100, "x")}, {"imec0": (0, "x")}, {"imec0": (10**9, "x")}, {"imec0": (100, " ")}]
)
def test_a_cut_that_does_not_fit_is_refused(session, cuts):
    with pytest.raises(SessionSyncError, match="cut"):
        build_session_sync(session["raw"], session["log"], file="log.mat", probe_cuts=cuts)


def test_a_cut_probe_drops_and_counts_later_spikes(session, named_log):
    cut = _damage(session, 6.0)
    path = convert(
        named_log,
        session["raw"],
        session["tmp"] / "out",
        {"imec0": session["sorter"]},
        raw_bands=(),
        sync_edges=False,
        probe_cuts={"imec0": (cut, "samples lost")},
    )
    kept = {c: int(np.sum(train.astype(np.int64) < cut)) for c, train in session["trains"].items()}
    dropped = sum(train.size for train in session["trains"].values()) - sum(kept.values())
    assert dropped > 0
    report = json.loads(path.with_suffix(".report.json").read_text())
    assert report["verified"]["spikes"] == sum(kept.values())
    assert report["corrections"][0]["count"] == f"{dropped} spikes"
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwbfile = io.read()
        units = nwbfile.units.to_dataframe()
        assert [len(t) for t in units["spike_times"]] == list(kept.values())
        rows = nwbfile.processing["ecephys"]["ephys_sync_alignment"].to_dataframe().set_index("key")["value"]
        assert rows["imec0.cut_sample"] == str(cut)
        stops = {float(o[-1][1]) for o in units["obs_intervals"]}
        assert len(stops) == 1 and max(t.max() for t in units["spike_times"] if len(t)) < stops.pop()
        assert all(o.shape == (1, 2) and o[0][0] >= 0 for o in units["obs_intervals"])
    notes, table = _notes(path)
    assert "PROVISIONAL" in notes and str(cut) in notes and "samples lost" in notes
    assert table["count"].tolist() == [f"{dropped} spikes"] and table["status"].tolist() == ["provisional"]
    errors = validate(path=str(path))
    assert not (errors[0] if isinstance(errors, tuple) else errors)


def test_a_cut_after_the_end_of_behavior_needs_no_confirmation(session, named_log):
    sync = build_session_sync(session["raw"], session["log"], file="log.mat")
    cut = int((sync.iteration_seconds_on_probe("imec0")[-1][-1] + 0.05) * IMEC_RATE)
    assert cut < sync.probe_streams["imec0"].n_samples
    path = convert(
        named_log,
        session["raw"],
        session["tmp"] / "out",
        {"imec0": session["sorter"]},
        raw_bands=(),
        sync_edges=False,
        probe_cuts={"imec0": (cut, "samples lost")},
    )
    notes, table = _notes(path)
    assert "PROVISIONAL" not in notes and "samples lost" in notes
    assert table["status"].tolist() == [AFTER_BEHAVIOR]


def test_laser_pulses_past_a_cut_have_no_probe_time(laser_session):
    from tank_lab_to_nwb.ephys.session import ProbeCut
    from dataclasses import replace

    sync = laser_session["sync"]
    rises = np.array([a for a, _ in laser_session["pulses"]])
    fit = sync.clock.probes["imec0"]
    starts = fit.to_probe((rises - 0.5) / sync.clock.sync_rate)
    cut = int((starts[1] + starts[2]) / 2 * IMEC_RATE)
    sync = replace(sync, probe_cuts={"imec0": ProbeCut(cut, "samples lost")})
    nwbfile, _ = build_ephys_nwbfile(
        sync, {"imec0": laser_session["sorter"]}, companions=companions_of(laser_channel=3)
    )
    table = nwbfile.intervals["laser_pulses"].to_dataframe()
    assert np.isfinite(table["start_time"]).all()
    assert np.isnan(table["start_time_on_imec0"]).tolist() == [False, False, True, True]
    assert np.isnan(table["stop_time_on_imec0"]).tolist() == [False, False, True, True]


def test_a_cut_file_has_no_raw_bands(session, named_log):
    with pytest.raises(ValueError, match="raw"):
        convert(
            named_log,
            session["raw"],
            session["tmp"] / "out",
            {"imec0": session["sorter"]},
            raw_bands=("ap",),
            probe_cuts={"imec0": (1000, "x")},
        )


def test_probe_cuts_from_the_command_line():
    arguments = session_parser().parse_args(
        ["log.mat", "raw", "out", "imec0=ks", "--cut-probe", "imec0", "1234", "samples lost"]
    )
    assert probe_cuts_of(arguments) == {"imec0": (1234, "samples lost")}
    assert probe_cuts_of(session_parser().parse_args(["log.mat", "raw", "out", "imec0=ks"])) is None


# ---- a log that stops before the recording's last pulses ----


ANALOG = dict(file="log.mat", behavior_lines=dict(source="analog"))


def _short(schedule, trial, keep):
    """`schedule` as a log that lost every iteration of `trial` from `keep` on."""
    return [(start, times[:keep] if t == trial else times) for t, (start, times) in enumerate(schedule)]


def test_pulses_after_the_log_ends_can_be_refused(rig1):
    log = _log(_short(rig1["schedule"], len(rig1["schedule"]) - 1, 40))
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(rig1["raw"], log, drop_unlogged_pulses=False, **ANALOG)


def test_pulses_after_the_log_ends_are_left_out(rig1):
    schedule, last = rig1["schedule"], len(rig1["schedule"]) - 1
    whole = build_session_sync(rig1["raw"], _log(schedule), **ANALOG)
    sync = build_session_sync(rig1["raw"], _log(_short(schedule, last, 40)), **ANALOG)
    assert sync.vectors == "regular"
    expected = [t[:40] if i == last else t for i, t in enumerate(whole.iteration_seconds)]
    assert all(np.array_equal(a, b) for a, b in zip(sync.iteration_seconds, expected, strict=True))
    (correction,) = sync.session.corrections
    assert correction.count == f"{schedule[last][1].size - 40} pulses"
    assert correction.status == AFTER_BEHAVIOR and "PROVISIONAL" not in str(correction)
    assert f"trial {last + 1}" in correction.what and "40 iterations" in correction.what


def test_only_the_last_trials_extra_pulses_are_left_out(rig1):
    # An earlier trial that lost iterations isn't a log that stopped early.
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(rig1["raw"], _log(_short(rig1["schedule"], 1, 40)), **ANALOG)


def test_extra_pulses_inside_the_last_trial_are_still_refused(rig1):
    # The log lost iterations 20 to 29 of the last trial, not its end.
    schedule = list(rig1["schedule"])
    start, times = schedule[-1]
    schedule[-1] = (start, np.delete(times, slice(20, 30)))
    with pytest.raises(SessionSyncError, match="pulse matching fails"):
        build_session_sync(rig1["raw"], _log(schedule), **ANALOG)


def test_no_pulse_is_left_out_of_a_complete_log(rig1):
    sync = build_session_sync(rig1["raw"], _log(rig1["schedule"]), **ANALOG)
    assert sync.session.corrections == []


def test_unlogged_pulses_from_the_command_line():
    arguments = ["log.mat", "raw", "out", "imec0=ks"]
    assert session_parser().parse_args(arguments).drop_unlogged_pulses is True
    assert session_parser().parse_args([*arguments, "--no-drop-unlogged-pulses"]).drop_unlogged_pulses is False


# ---- float64 rounded to float32 ----


def _float64_log(value=20.1):
    trials = [
        make_trial(cuePos=lr_cell([10.1], [value, 30.5], "float64")),
        make_trial(start=9.0, cuePos=lr_cell([], [40.25], "float64")),
    ]
    return make_log([make_block(trials)])


def test_float64_positions_are_written_exactly_when_float32_would_round(tmp_path):
    from pynwb import validate

    path = tmp_path / "session.nwb"
    session = write_and_verify(normalize_log(_float64_log(), file="session.mat"), path)
    assert session.coverage.as_dict()["widened"] == {"log.block.trial.cuePos": "float64"}
    with h5py.File(path) as file:
        for name, expected in (("cuePos_left", [10.1]), ("cuePos_right", [20.1, 30.5, 40.25])):
            data = file[f"intervals/trials/{name}"][()]
            assert data.dtype == np.float64
            assert data.tolist() == expected
    assert validate(path=path) == []


def test_fractional_start_cycle_still_refuses():
    log = make_log([make_block(make_trial(StartCycle=scalar(1.1)))])
    with pytest.raises(LossyConversionError, match="StartCycle"):
        normalize_log(log, file="session.mat")


def test_float64_positions_are_rounded_when_asked_and_counted(tmp_path):
    path = tmp_path / "session.nwb"
    result = write_and_verify(normalize_log(_float64_log(), file="session.mat", round_float32=1e-4), path)
    column = next(c for c in result.trials if c.name == "cuePos_left")
    assert column.data.dtype == np.float32 and column.data.tolist() == [np.float32(10.1)]
    worst = max(abs(float(np.float32(v)) - v) for v in (10.1, 20.1))
    notes, table = _notes(path)
    assert "log.block.trial.cuePos" in notes and "PROVISIONAL" in notes
    assert table["count"].tolist() == ["2 of 4 values"]
    assert repr(worst) in table["what"][0]


def test_per_frame_float64_values_are_rounded_too():
    # A log saved wholly in float64 holds its times and positions that way as well.
    trial = make_trial()
    trial["time"] = np.arange(5, dtype="float64").reshape(-1, 1) * 0.1
    trial["position"] = np.arange(9, dtype="float64").reshape(-1, 3) * 0.1
    session = normalize_log(make_log([make_block([trial])]), file="session.mat", round_float32=1e-4)
    assert {c.what.split(" was ")[0] for c in session.corrections} == {
        "log.block.trial.time",
        "log.block.trial.position",
    }


def test_a_rounding_over_the_limit_is_refused():
    with pytest.raises(LossyConversionError, match="cuePos.*limit"):
        normalize_log(_float64_log(1e6 + 0.01), file="session.mat", round_float32=1e-4)


def test_rounding_leaves_other_lossy_values_refused():
    log = make_log([make_block(make_trial(cuePos=lr_cell([10.1], [], "float64"), iterations=single(2.5)))])
    with pytest.raises(LossyConversionError, match="iterations"):
        normalize_log(log, file="session.mat", round_float32=1e-4)


def test_no_note_when_nothing_was_rounded(tmp_path):
    exact = make_log([make_block(make_trial(rewardScale=scalar(0.5)))])
    path = tmp_path / "session.nwb"
    write_and_verify(normalize_log(exact, file="session.mat", round_float32=1e-4), path)
    with h5py.File(path) as f:
        assert "general/notes" not in f and "provisional_corrections" not in f.get("scratch", {})


def test_dropped_trial_slots_are_noted_in_the_file(tmp_path):
    trial = make_trial()
    path = tmp_path / "session.nwb"
    write_and_verify(
        normalize_log(make_log([make_block([trial, _never_run(trial), _never_run(trial)])]), file="session.mat"), path
    )
    notes, table = _notes(path)
    assert "slots 2 to 3" in notes and table["count"].tolist() == ["2 trial slots"]


# ---- mask pixels outside the frame ----


@pytest.fixture
def export(tmp_path, run, tiffs):
    """A suite2pout.mat of the synthetic run whose second plane's ROI has two pixels one row past the 3 x 4 frame."""
    from scipy.io import savemat

    cells = {key: np.empty((2, 1), dtype=object) for key in ("F", "Fneu", "ops", "stat")}
    for index, count in enumerate((401, 400)):
        folder = run / f"plane{index}"
        for key in ("F", "Fneu"):
            cells[key][index, 0] = np.load(folder / f"{key}.npy")
        ops = np.load(folder / "db.npy", allow_pickle=True).item()
        ops["filelist"] = np.array(ops.pop("file_list"), dtype=object)
        ops["xoff"] = ops["yoff"] = np.zeros(count, dtype="int32")
        cells["ops"][index, 0] = ops
        roi = dict(np.load(folder / "stat.npy", allow_pickle=True)[0])
        if index:
            roi.update(
                xpix=np.array([1, 2, 2, 3]),
                ypix=np.array([2, 3, 2, 3]),
                lam=np.array([0.1, 0.2, 0.3, 0.4], dtype="float32"),
                soma_crop=np.array([1, 0, 1, 0], dtype="uint8"),
                npix=4,
            )
        stat = np.empty(1, dtype=object)
        stat[0] = roi
        cells["stat"][index, 0] = stat
    images = np.zeros((3, 4, 2))
    mat = tmp_path / "suite2pout.mat"
    savemat(mat, {**cells, "meanImg": images, "refImg": images})
    return mat


def _with_log(monkeypatch, log):
    monkeypatch.setattr(
        cli,
        "convert_suite2p",
        lambda _log, tiffs, source, output, **options: convert_suite2p(
            log, tiffs, source, output, file="session.mat", **options
        ),
    )


def test_mask_pixels_outside_the_frame_are_refused_by_default(tmp_path, log, tiffs, export, monkeypatch):
    _with_log(monkeypatch, log)
    with pytest.raises(ValueError, match="invalid ROI pixels"):
        cli.convert("session.mat", export, tmp_path / "out", tiffs)


def test_mask_pixels_outside_the_frame_are_trimmed_when_asked(tmp_path, log, tiffs, export, monkeypatch):
    _with_log(monkeypatch, log)
    output = cli.convert("session.mat", export, tmp_path / "out", tiffs, trim_masks=True)
    with h5py.File(output) as f:
        rois = f["processing/ophys/ImageSegmentation/PlaneSegmentation1"]
        mask = rois["pixel_mask"][()]
        assert mask["x"].tolist() == [1, 2] and mask["y"].tolist() == [2, 2]
        assert mask["weight"].tolist() == [np.float32(0.1), np.float32(0.3)]
        assert json.loads(rois["stat_soma_crop"].asstr()[0]) == [1, 1]
        assert json.loads(rois["stat_npix"].asstr()[0]) == 4  # Suite2p's own statistics stay
        assert f["processing/ophys/Fluorescence/Plane1/data"].shape == (400, 1)
    notes, table = _notes(output)
    assert "PROVISIONAL" in notes and "Plane1 ROI 0: 2 of 4 pixels" in notes
    assert table["count"].tolist() == ["2 pixels in 1 ROI"]
    assert json.loads(output.with_suffix(".report.json").read_text())["corrections"][0]["count"] == "2 pixels in 1 ROI"


def test_a_mask_wholly_outside_the_frame_is_still_refused(log, tiffs, export):
    from scipy.io import loadmat, savemat

    contents = {key: value for key, value in loadmat(export).items() if not key.startswith("__")}
    contents["stat"][1, 0][0, 0]["ypix"][0, 0][:] = 3
    savemat(export, contents)
    prepared = prepare_session(log, tiffs, file="session.mat")
    with pytest.raises(ValueError, match="empty or inconsistent"):
        load_mark_export(export, prepared.acquisition, trim_masks=True)


def test_trimming_is_only_for_the_matlab_export(tmp_path, log, tiffs, run, monkeypatch):
    _with_log(monkeypatch, log)
    with pytest.raises(ValueError, match="trim_masks"):
        cli.convert("session.mat", run, tmp_path / "out", tiffs, trim_masks=True)


def _with_float64_weights(run, value=0.0046927162555993746):
    path = run / "plane0" / "stat.npy" if (run / "plane0").is_dir() else next(run.rglob("plane*/stat.npy"))
    stat = np.load(path, allow_pickle=True)
    for roi in stat:
        roi["lam"] = np.asarray(roi["lam"], dtype=np.float64) + value
    np.save(path, stat)
    return stat


def test_float64_mask_weights_are_refused_by_default(tmp_path, log, tiffs, run, monkeypatch):
    _with_log(monkeypatch, log)
    _with_float64_weights(run)
    with pytest.raises(ValueError, match="lam"):
        cli.convert("session.mat", run, tmp_path / "out", tiffs)


def test_float64_mask_weights_are_rounded_when_asked(tmp_path, log, tiffs, run, monkeypatch):
    _with_log(monkeypatch, log)
    weights = np.concatenate([roi["lam"] for roi in _with_float64_weights(run)])
    output = cli.convert("session.mat", run, tmp_path / "out", tiffs, round_masks=True)
    with h5py.File(output) as f:
        groups = f["processing/ophys/ImageSegmentation"].values()
        held = [g for g in groups if np.array_equal(g["pixel_mask"]["weight"][()], weights.astype("float32"))]
        assert held
        exact = np.concatenate([json.loads(text) for text in held[0]["stat_lam"].asstr()[()]])
        assert np.array_equal(exact, weights)  # the file still holds the weights unrounded
    notes, table = _notes(output)
    assert "mask weights" in notes and "e-08 of the weight itself" in notes
    assert table["status"].tolist() == ["provisional"]


@pytest.mark.parametrize("kind", ["suite2p", "timing", "raw"])
def test_a_correction_of_the_log_and_one_of_the_images_share_the_notes(tmp_path, log, tiffs, run, monkeypatch, kind):
    del log["numTrials"], log["numTrialsTry"]
    (block,) = log["block"]
    block["duration"] = block["trial"][-1]["duration"].astype(float)
    if kind == "suite2p":
        _with_log(monkeypatch, log)
        _with_float64_weights(run)
        output = cli.convert("session.mat", run, tmp_path / "out", tiffs, round_masks=True)
    else:
        output = tmp_path / "times.nwb"
        (convert_timing if kind == "timing" else convert_session)(log, tiffs, output, file="session.mat")
    notes, table = _notes(output)
    assert "numTrials" in notes and {"suite2p": "Companion to the raw TIFF", "timing": "no imaging data", "raw": ""}[kind] in notes
    assert ("mask weights" in notes) == (kind == "suite2p")
    assert table["status"].tolist() == ["provisional"] * (2 if kind == "suite2p" else 1)
    with h5py.File(output) as file:
        assert json.loads(output.with_suffix(".report.json").read_text())["corrections"] == read_corrections(file)


@pytest.mark.parametrize("convert", [convert_timing, convert_session])
def test_the_report_has_no_corrections_when_there_were_none(tmp_path, log, tiffs, convert):
    convert(log, tiffs, tmp_path / "times.nwb", file="session.mat")
    assert "corrections" not in json.loads((tmp_path / "times.report.json").read_text())


def test_rounding_past_float32s_precision_is_refused(tmp_path, log, tiffs, run, monkeypatch):
    _with_log(monkeypatch, log)
    _with_float64_weights(run, value=1e300)
    with pytest.raises(ValueError, match="own precision"):
        cli.convert("session.mat", run, tmp_path / "out", tiffs, round_masks=True)


def test_rounding_masks_is_not_for_the_matlab_export(tmp_path, log, tiffs, export, monkeypatch):
    _with_log(monkeypatch, log)
    with pytest.raises(ValueError, match="round_masks"):
        cli.convert("session.mat", export, tmp_path / "out", tiffs, round_masks=True)
