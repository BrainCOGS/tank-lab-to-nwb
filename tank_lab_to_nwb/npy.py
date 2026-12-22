"""Read .npy files that hold Python objects without running code from them.

Suite2p and Kilosort save their settings as pickled dicts, and unpickling can call any function the file names. The
U19 website converts folders that users choose, so only the types these programs save are built. Anything else is refused.
"""

import pickle
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np

_reconstruct, _scalar = (np.empty(0).__reduce__()[0], np.float64(0).__reduce__()[0])

_TYPES = {
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("collections", "OrderedDict"): OrderedDict,
    ("datetime", "datetime"): datetime,
    ("datetime", "timedelta"): timedelta,
    ("datetime", "timezone"): timezone,
    # A path is only text here, and WindowsPath can't be made on Linux.
    **{(module, "PosixPath"): PurePosixPath for module in ("pathlib", "pathlib._local")},
    **{(module, "WindowsPath"): PureWindowsPath for module in ("pathlib", "pathlib._local")},
    # NumPy 2 renamed numpy.core to numpy._core.
    **{(f"numpy.{core}.multiarray", "_reconstruct"): _reconstruct for core in ("core", "_core")},
    **{(f"numpy.{core}.multiarray", "scalar"): _scalar for core in ("core", "_core")},
}


class UnsafeFileError(ValueError):
    """The file holds something other than plain data."""


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return _TYPES[module, name]
        except KeyError:
            raise UnsafeFileError(f"it holds a {module}.{name}, which isn't plain Suite2p or Kilosort data") from None


def load_npy(path):
    """np.load(path, allow_pickle=True) for plain data only; UnsafeFileError for anything else."""
    path = Path(path)
    with path.open("rb") as file:
        version = np.lib.format.read_magic(file)
        if version not in ((1, 0), (2, 0)):
            return np.load(path)  # Without pickle: only structured arrays with Unicode names use version 3.
        read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, dtype = read_header(file)
        if not dtype.hasobject:
            return np.load(path)
        try:
            value = _Unpickler(file).load()
        except UnsafeFileError as error:
            raise UnsafeFileError(f"{path}: refused, because {error}") from None
    if not isinstance(value, np.ndarray):
        raise UnsafeFileError(f"{path}: refused, because it doesn't hold an array")
    return value.reshape(shape)
