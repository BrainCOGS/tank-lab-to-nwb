import datetime
import os
import pickle
from collections import OrderedDict
from pathlib import PureWindowsPath

import numpy as np
import pytest

from tank_lab_to_nwb.ephys.sorting import padded_end_samples
from tank_lab_to_nwb.imaging.suite2p import read_plane
from tank_lab_to_nwb.npy import UnsafeFileError, load_npy


class RunsCode:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (str(self.path),)


def save(path, value):
    np.save(path, np.array(value, dtype=object), allow_pickle=True)
    return path


def test_the_types_suite2p_and_kilosort_save(tmp_path):
    value = {
        "Ly": 512, "fs": np.float32(30.0), "ops": OrderedDict(tau=1.0), "yoff": np.arange(5, dtype="int32"), "names": np.array(["a", "bc"]),
        "date_proc": datetime.datetime(2026, 5, 22, tzinfo=datetime.timezone(datetime.timedelta(hours=-4))),
        "nested": [{"lines": np.array([[1, 2], [3, 4]], order="F")}, None, (True, b"x")],
    }
    read = load_npy(save(tmp_path / "ops.npy", value)).item()
    assert read.keys() == value.keys() and read["date_proc"] == value["date_proc"] and read["fs"] == value["fs"]
    np.testing.assert_array_equal(read["yoff"], value["yoff"])
    np.testing.assert_array_equal(read["nested"][0]["lines"], value["nested"][0]["lines"])


def test_an_object_array_keeps_its_shape(tmp_path):
    stat = np.empty((2, 3), dtype=object)
    for index in np.ndindex(stat.shape):
        stat[index] = {"ypix": np.arange(sum(index))}
    np.save(tmp_path / "stat.npy", stat, allow_pickle=True)
    read = load_npy(tmp_path / "stat.npy")
    assert read.shape == (2, 3)
    np.testing.assert_array_equal(read[1, 2]["ypix"], [0, 1, 2])


def test_plain_numbers(tmp_path):
    np.save(tmp_path / "F.npy", np.arange(6.0).reshape(2, 3))
    np.testing.assert_array_equal(load_npy(tmp_path / "F.npy"), np.arange(6.0).reshape(2, 3))


def test_a_windows_path_reads_on_any_system(tmp_path):
    # Kilosort run on Windows saves its folders as WindowsPath, which Linux can't make.
    path = save(tmp_path / "ops.npy", {})
    header = path.read_bytes().partition(b"\n")[0] + b"\n"
    # Protocol 3 names a class in plain text, so the name can be swapped.
    pickled = pickle.dumps(np.array({"data_dir": PureWindowsPath("C:/data")}, dtype=object), protocol=3)
    path.write_bytes(header + pickled.replace(b"PureWindowsPath\n", b"WindowsPath\n"))
    assert load_npy(path).item()["data_dir"] == PureWindowsPath("C:/data")


@pytest.mark.parametrize("reader", [load_npy, lambda path: padded_end_samples(path.parent, "Kilosort 4"), lambda path: read_plane(path.parent)])
def test_a_file_that_runs_code_is_refused(tmp_path, reader):
    ran = tmp_path / "ran"
    path = save(tmp_path / "ops.npy", {"nt0min": 20, "x": RunsCode(ran)})
    with pytest.raises(UnsafeFileError, match="ops.npy: refused, because it holds a posix.mkdir"):
        reader(path)
    assert not ran.exists()
    np.load(path, allow_pickle=True)
    assert ran.exists()  # The same file does run code through NumPy.
