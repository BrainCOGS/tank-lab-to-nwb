"""Aligning on a stated range of packets, for an acquisition that also holds packets the log can't account for."""

import json

import h5py
import numpy as np
import pytest
from pynwb import validate

from tank_lab_to_nwb.imaging import convert_session as raw_cli
from tank_lab_to_nwb.imaging import convert_suite2p as cli
from tank_lab_to_nwb.imaging.alignment import AlignmentError
from tank_lab_to_nwb.imaging.convert import prepare_session
from tank_lab_to_nwb.imaging.convert_timing import convert_timing
from tests.synthetic_tiff import FRAME_PERIOD, write_acquisition
from tests.test_imaging_nwb import _frame_packets, log, tiffs  # noqa: F401 (fixtures)
from tests.test_imaging_suite2p import run  # noqa: F401 (fixture)


N_FRAMES = 840  # some run after the trial's last packet


def _with_strangers(folder, log, before=20, after=15):  # noqa: F811
    """The usual packets, with ones from a trial the log doesn't have on the frames before and after them."""
    packets = _frame_packets(log, N_FRAMES)
    first, last = min(packets), max(packets)
    assert first > before and last + after <= N_FRAMES
    own = sum(map(len, packets.values()))
    for number, frame in enumerate([*range(first - before, first), *range(last + 1, last + after + 1)], start=1):
        packets[frame] = [((frame - 0.5) * FRAME_PERIOD, (1, 9, number))]
    folder.mkdir()
    return write_acquisition(folder, N_FRAMES, frames_per_file=300, packets=packets), (before, before + own)


def test_packets_the_log_lacks_are_refused_by_default(tmp_path, log):  # noqa: F811
    paths, _ = _with_strangers(tmp_path / "strange", log)
    with pytest.raises(AlignmentError, match="no logged iteration"):
        prepare_session(log, paths, file="session.mat")


def test_the_range_gives_the_times_and_labels_of_the_clean_acquisition(tmp_path, log):  # noqa: F811
    (tmp_path / "clean").mkdir()
    clean = prepare_session(log, write_acquisition(tmp_path / "clean", N_FRAMES, frames_per_file=300, packets=_frame_packets(log, N_FRAMES)), file="session.mat")
    paths, (first, stop) = _with_strangers(tmp_path / "strange", log)
    prepared = prepare_session(log, paths, file="session.mat", packet_range=(first, stop))
    np.testing.assert_array_equal(prepared.frame_times, clean.frame_times)
    for name in ("block", "trial", "iteration"):
        np.testing.assert_array_equal(prepared.labels[name], clean.labels[name])
    np.testing.assert_array_equal(prepared.packet_elapsed[first:stop], clean.packet_elapsed)
    np.testing.assert_array_equal(prepared.packet_used[first:stop], clean.packet_used)
    outside = np.r_[0:first, stop : prepared.packet_used.size]
    assert outside.size == 35
    assert np.isnan(prepared.packet_elapsed[outside]).all() and not prepared.packet_used[outside].any()
    assert np.all(np.diff(prepared.packet_times) > 0)


def test_the_file_keeps_every_packet_and_records_the_range(tmp_path, log):  # noqa: F811
    paths, (first, stop) = _with_strangers(tmp_path / "strange", log)
    path = tmp_path / "timing.nwb"
    prepared = convert_timing(log, paths, path, file="session.mat", packet_range=(first, stop))
    errors = validate(path=str(path))
    assert list(errors[0] if isinstance(errors, tuple) else errors) == []
    with h5py.File(path) as file:
        table = file["processing/ophys/scanimage_i2c_packets"]
        assert table["trial"].shape == prepared.packet_used.shape
        assert set(table["trial"][: first].tolist()) == {9}
        rows = file["processing/ophys/scanimage_alignment"]
        values = dict(zip(rows["key"].asstr()[()], rows["value"].asstr()[()]))
    assert values["fit.packet_range"] == f"{first}:{stop} of {prepared.packet_used.size}"
    assert np.isfinite(float(values["fit.gate_residual_p95_ms"]))
    assert json.loads(path.with_suffix(".report.json").read_text())["alignment"]["fit.packet_range"].startswith(f"{first}:{stop}")


def test_packets_inside_the_range_are_still_checked(tmp_path, log):  # noqa: F811
    paths, (first, stop) = _with_strangers(tmp_path / "strange", log)
    for wider in ((first - 1, stop), (first, stop + 1)):
        with pytest.raises(AlignmentError, match="no logged iteration"):
            prepare_session(log, paths, file="session.mat", packet_range=wider)


@pytest.mark.parametrize("packet_range", [(-1, 50), (50, 50), (0, 100000)])
def test_a_range_must_lie_in_the_packets(log, tiffs, packet_range):  # noqa: F811
    with pytest.raises(AlignmentError, match="packet range"):
        prepare_session(log, tiffs, file="session.mat", packet_range=packet_range)


def test_without_a_range_the_file_says_nothing_about_one(tmp_path, log, tiffs):  # noqa: F811
    path = tmp_path / "timing.nwb"
    convert_timing(log, tiffs, path, file="session.mat")
    with h5py.File(path) as file:
        assert "fit.packet_range" not in set(file["processing/ophys/scanimage_alignment/key"].asstr()[()])


def test_suite2p_conversion_takes_a_range(tmp_path, log, tiffs, run):  # noqa: F811
    total = prepare_session(log, tiffs, file="session.mat").packet_used.size
    written = cli.convert(log, run, tmp_path / "out", tiffs, packet_range=(0, total - 5))
    with h5py.File(written) as file:
        used = file["processing/ophys/scanimage_i2c_packets/used_in_fit"][()]
        keys = file["processing/ophys/scanimage_alignment/key"].asstr()[()]
    assert used.size == total and not used[-5:].any()
    assert "fit.packet_range" in keys


def test_the_raw_command_takes_a_range_and_agrees_with_the_timing_only_file(tmp_path, log, monkeypatch):  # noqa: F811
    paths, (first, stop) = _with_strangers(tmp_path / "strange", log)
    monkeypatch.setattr("tank_lab_to_nwb.imaging.convert.load_log", lambda path: log)
    monkeypatch.setattr("sys.argv", ["convert_session", "session.mat", str(tmp_path / "out"), *map(str, paths), "--packets", f"{first}:{stop}"])
    raw_cli.main()
    timing = tmp_path / "timing.nwb"
    convert_timing(log, paths, timing, file="session.mat", packet_range=(first, stop))
    with h5py.File(tmp_path / "out/session.nwb") as raw, h5py.File(timing) as other:
        for table in ("scanimage_frames", "scanimage_i2c_packets", "scanimage_files"):
            ours, theirs = (file[f"processing/ophys/{table}"] for file in (raw, other))
            assert set(ours) == set(theirs)
            for column in ours:
                np.testing.assert_array_equal(ours[column][()], theirs[column][()], err_msg=f"{table}/{column}")
        rows = []
        for file in (raw, other):
            table = file["processing/ophys/scanimage_alignment"]
            rows.append({key: value for key, value in zip(table["key"].asstr()[()], table["value"].asstr()[()]) if key.startswith(("fit.", "derived."))})
    assert rows[0] == rows[1]
    assert rows[0]["fit.packet_range"].startswith(f"{first}:{stop} of")
