"""One Suite2p run over the TIFFs of two acquisitions: only the given acquisition's frames are written."""

import h5py
import numpy as np
import pytest

from tank_lab_to_nwb.imaging.suite2p import convert_suite2p, verify_suite2p
from tank_lab_to_nwb.imaging.verify import RoundTripError
from tests.test_imaging_nwb import log, tiffs  # noqa: F401 (fixtures)
from tests.test_imaging_suite2p import run  # noqa: F401 (fixture)

OTHER = ["/raw/other_00002_00001.tif", "/raw/other_00002_00002.tif"]
EXTRA = 7  # frames of the other acquisition per plane: 4 and 3


def _add(run, before, names=OTHER):  # noqa: F811
    """Make the run's output what Suite2p gives when it also read another acquisition's two files."""
    def joined(own, other):
        return np.concatenate([other, own] if before else [own, other], axis=-1 if own.ndim == 2 else 0)

    for plane in range(2):
        folder = run / f"plane{plane}"
        db = np.load(folder / "db.npy", allow_pickle=True).item()
        db["file_list"] = [*names, *db["file_list"]] if before else [*db["file_list"], *names]
        db["frames_per_file"] = [4, 3, *db["frames_per_file"]] if before else [*db["frames_per_file"], 4, 3]
        db["nframes"] += EXTRA
        np.save(folder / "db.npy", db)
        for key in ("F", "Fneu", "spks"):
            own = np.load(folder / f"{key}.npy")
            np.save(folder / f"{key}.npy", joined(own, np.full((1, EXTRA), -999, dtype="float32")))
        reg = np.load(folder / "reg_outputs.npy", allow_pickle=True).item()
        for key in ("xoff", "yoff", "badframes"):
            reg[key] = joined(reg[key], np.ones(EXTRA, dtype=reg[key].dtype))
        np.save(folder / "reg_outputs.npy", reg)
        own, other = (folder / "data.bin").read_bytes(), np.full((EXTRA, 3, 4), 77, dtype="int16").tobytes()
        (folder / "data.bin").write_bytes(other + own if before else own + other)


@pytest.mark.parametrize("before", [False, True])
def test_only_this_acquisitions_frames_are_written(tmp_path, log, tiffs, run, before):  # noqa: F811
    alone = {key: np.load(run / f"plane0/{key}.npy") for key in ("F", "Fneu", "spks")}
    _add(run, before)
    path = tmp_path / "out.nwb"
    prepared = convert_suite2p(log, tiffs, run, path, file="session.mat")
    with h5py.File(path) as file:
        ophys = file["processing/ophys"]
        for name, key in (("Fluorescence", "F"), ("Neuropil", "Fneu"), ("Deconvolved", "spks")):
            np.testing.assert_array_equal(ophys[f"{name}/Plane0/data"][()], alone[key].T)
        np.testing.assert_array_equal(ophys["Fluorescence/Plane0/timestamps"][()], prepared.frame_times[::2])
        assert ophys["Plane0_xoff/data"].shape == (401,) and not ophys["Plane0_xoff/data"][()].any()
        notes = file["general/notes"].asstr()[()]
    assert "also read 2 TIFFs of other acquisitions" in notes
    with h5py.File(path, "r+") as file:
        file["processing/ophys/Fluorescence/Plane0/data"][0, 0] += 1
    with pytest.raises(RoundTripError):
        verify_suite2p(prepared, path, run, tiffs)


def test_unlisted_files_of_the_same_acquisition_are_still_refused(tmp_path, log, tiffs, run):  # noqa: F811
    stem = tiffs[0].name.removesuffix("_00001.tif")
    _add(run, before=False, names=[f"/raw/{stem}_00004.tif", f"/raw/{stem}_00005.tif"])
    with pytest.raises(ValueError, match="file order differs"):
        convert_suite2p(log, tiffs, run, tmp_path / "out.nwb", file="session.mat")


def test_a_run_whose_frames_do_not_add_up_is_refused(tmp_path, log, tiffs, run):  # noqa: F811
    _add(run, before=True)
    db = np.load(run / "plane0/db.npy", allow_pickle=True).item()
    db["frames_per_file"][0] += 1
    np.save(run / "plane0/db.npy", db)
    with pytest.raises(ValueError, match="frames_per_file"):
        convert_suite2p(log, tiffs, run, tmp_path / "out.nwb", file="session.mat")
