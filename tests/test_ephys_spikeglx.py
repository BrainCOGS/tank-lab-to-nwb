"""SpikeGLX files: the library read and the direct read give the same values, so neither is the source of a disagreement."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tank_lab_to_nwb.ephys import spikeglx as sg
from tank_lab_to_nwb.ephys.session import read_behavior_lines, read_sync_word
from tests.synthetic_ephys import NIDQ_RATE, iteration_schedule, nidq_meta, sync_word, write_spikeglx


@pytest.fixture
def nidq_file(tmp_path):
    trials = iteration_schedule(n_trials=6)
    word, truth = sync_word(trials, n_samples=int(NIDQ_RATE * 40))
    # A mixed folder like S3's: CatGT tcat files beside the raw t0 ones make neo fail on the folder itself.
    path = write_spikeglx(tmp_path / "run_g0", "run_g0_t0.nidq", [word.view(np.int16)], nidq_meta())
    (tmp_path / "run_g0" / "run_g0_tcat.nidq.meta").write_text(path.with_suffix(".meta").read_text())
    return path, word, trials, truth


def test_library_and_direct_reads_agree(nidq_file, tmp_path, monkeypatch):
    path, word, _, _ = nidq_file
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    stream = sg.open_stream(path)
    through_library = read_sync_word(stream)
    direct = sg.read_channel(stream, sg.digital_channel(stream))
    assert through_library.dtype == np.int16
    assert np.array_equal(through_library, direct)
    assert np.array_equal(direct.view(np.uint16), word)


def test_sync_edges_are_the_wave(nidq_file):
    path, _, _, _ = nidq_file
    stream = sg.open_stream(path)
    edges = sg.sync_edges(stream)
    expected = np.flatnonzero(np.diff(((np.arange(stream.n_samples) / NIDQ_RATE - 0.3) % 1.0 < 0.5).astype(np.int8)) == 1) + 1
    assert np.array_equal(edges, expected)
    windows = sg.sampling_windows(stream, every_seconds=10)
    assert set(sg.sync_edges(stream, windows)) <= set(edges)


def test_nidq_lines_are_bits_1_and_2_of_the_pipelines_sample_count(nidq_file, tmp_path, monkeypatch):
    path, word, _, _ = nidq_file
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    stream = sg.open_stream(path)
    trial, iteration, read_word, how = read_behavior_lines(stream)
    assert trial.size == int(stream.rate * float(stream.meta["fileTimeSecs"]))
    assert np.array_equal(trial, ((word[: trial.size] >> 1) & 1))
    assert np.array_equal(iteration, ((word[: trial.size] >> 2) & 1))
    assert np.array_equal(read_word.view(np.uint16), word)
    assert (how["source"], how["trial"], how["iteration"]) == ("digital", "XD0 bit 1", "XD0 bit 2")
    # Asked for analog, a NIDQ is read from its XA inputs (see test_ephys_nidq_analog.py); this one saves none.
    with pytest.raises(sg.SpikeGLXError, match="no XA2; the file saves 0 analog inputs"):
        read_behavior_lines(stream, dict(source="analog"))


def test_meta_and_file_size_must_agree(nidq_file):
    path, _, _, _ = nidq_file
    with open(path, "ab") as handle:
        handle.write(b"\0\0")
    with pytest.raises(sg.SpikeGLXError, match="incomplete"):
        sg.open_stream(path)


def test_analog_sync_on_a_file_without_analog_inputs_is_refused(nidq_file):
    path, _, _, _ = nidq_file
    meta = path.with_suffix(".meta")
    meta.write_text(meta.read_text().replace("syncNiChanType=0", "syncNiChanType=1"))
    with pytest.raises(sg.SpikeGLXError, match="no XA0; the file saves 0 analog inputs"):
        sg.sync_edges(sg.open_stream(path))


def test_no_sync_file_is_named(tmp_path):
    with pytest.raises(sg.SpikeGLXError, match="no \\*nidq.bin or \\*obx.bin"):
        sg.find_sync_stream(tmp_path)


def test_isolated_folder_holds_only_links(nidq_file, tmp_path):
    path, _, _, _ = nidq_file
    folder = sg.isolated_stream_folder(path, root=tmp_path / "links")
    assert sorted(p.name for p in folder.iterdir()) == ["run_g0_t0.nidq.bin", "run_g0_t0.nidq.meta"]
    assert all(p.is_symlink() and not p.readlink().is_absolute() for p in folder.iterdir())
    assert sg.isolated_stream_folder(path, root=tmp_path / "links") == folder


def test_isolated_stream_folder_when_two_conversions_link_the_same_recording(tmp_path):
    """Both see no link yet, and the other one makes it first: neither may fail."""
    path = tmp_path / "run_g0_t0.nidq.bin"
    path.write_bytes(b"")
    path.with_suffix(".meta").write_text("")
    with ThreadPoolExecutor(16) as pool:
        for round_ in range(30):
            root = tmp_path / f"links{round_}"
            folders = list(pool.map(lambda _: sg.isolated_stream_folder(path, root=root), range(16)))  # noqa: B023
            assert len(set(folders)) == 1
            assert sorted(p.name for p in folders[0].iterdir()) == [path.name, path.with_suffix(".meta").name]
            assert all(p.resolve().parent == tmp_path for p in folders[0].iterdir())
            assert list(folders[0].parent.iterdir()) == [folders[0]], "a temporary link was left behind"
