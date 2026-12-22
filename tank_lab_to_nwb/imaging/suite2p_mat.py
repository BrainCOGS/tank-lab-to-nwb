"""Read Mark Ioffe's MATLAB v5 suite2pout export from load_suite2p_output.m."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ..virmen.coerce import coerce
from .suite2p import (
    REGISTRATION_SERIES,
    Suite2pPlane,
    _field_for,
    _legacy_metadata,
    _read_files,
    _validate_roi_masks,
)


def _mat_value(value):
    """Unwrap MATLAB scalars and cells, while retaining the shape of numeric images."""
    if hasattr(value, "_fieldnames"):
        return {key: _mat_value(getattr(value, key)) for key in value._fieldnames}
    if isinstance(value, np.ndarray):
        if not value.size:
            # MATLAB represents unused options as 0x0 matrices. The archive keeps that shape.
            return []
        if value.size == 1:
            return _mat_value(value.item())
        if value.dtype == object:
            return [_mat_value(item) for item in value.flat]
        return value.squeeze()
    return value


# stat entries with one value per mask pixel; the rest describe the whole ROI and stay as exported.
PIXEL_KEYS = ("xpix", "ypix", "lam", "overlap", "soma_crop")


def _trim_mask(roi, db):
    """Drop an ROI's pixels outside the frame, in place, from every per-pixel stat entry. Returns how many."""
    inside = (roi["xpix"] >= 0) & (roi["xpix"] < db["Lx"]) & (roi["ypix"] >= 0) & (roi["ypix"] < db["Ly"])
    if inside.all():
        return 0
    for key in PIXEL_KEYS:
        if key in roi and np.shape(roi[key]) == inside.shape:
            roi[key] = roi[key][inside]
    return int(np.count_nonzero(~inside))


def load_mark_export(path, acquisition, trim_masks=False):
    """Match MATLAB planes to TIFFs in file order, preserving the export's shifted masks and images.

    Mask pixels outside the frame are refused, unless `trim_masks`: then only those pixels are dropped, and each plane's
    `trimmed` lists (ROI index, pixels dropped, pixels exported).
    """
    path = Path(path)
    keys = ("F", "Fneu", "ops", "stat", "meanImg", "refImg")
    mat = loadmat(path, variable_names=keys, struct_as_record=False)
    missing = set(keys) - mat.keys()
    if missing:
        raise ValueError(f"{path}: missing Suite2p export variables {sorted(missing)}")
    nplanes = acquisition.layout.n_planes
    for key in ("F", "Fneu", "ops", "stat"):
        if mat[key].dtype != object or mat[key].size != nplanes:
            raise ValueError(f"{path}: expected one {key} cell per plane ({nplanes})")
    for key in ("meanImg", "refImg"):
        if nplanes == 1 and mat[key].shape == acquisition.layout.frame_shape:
            mat[key] = mat[key][:, :, None]
        if mat[key].shape != (*acquisition.layout.frame_shape, nplanes):
            raise ValueError(f"{path}: {key} shape differs from TIFF geometry and plane count")
    planes = []
    for number in range(nplanes):
        where = f"{path} plane {number}"
        ops = _mat_value(mat["ops"].flat[number])
        # MATLAB char matrices pad shorter names with spaces. Some exports use numeric first_tiffs flags.
        for key in ("filelist", "tiff_list", "first_tiffs"):
            if key in ops:
                values = np.atleast_1d(ops[key])
                if values.dtype.kind == "U":
                    ops[key] = np.char.rstrip(values, " ")
        if "frames_per_file" in ops:
            ops["frames_per_file"] = np.atleast_1d(ops["frames_per_file"])
        # Some Fall.mat exporters omit iplane. The MATLAB loader reads its cells in plane folder order.
        meta = _legacy_metadata(ops, where, "mark-mat", default_plane=number)
        db = meta["db"]
        field, split_copy = _field_for(where, number, db, acquisition)
        if split_copy:
            raise ValueError(f"{where}: Mark's export requires original stack TIFFs")
        source = Suite2pPlane(folder=path, field=field, db=db, meta=meta)
        num_frames = field.frame_indices.size
        counts = [int(np.count_nonzero(field.file_index == i)) for i in _read_files(acquisition, source)]
        if not num_frames or db["nframes"] != num_frames or not np.array_equal(db["frames_per_file"], counts):
            raise ValueError(f"{where}: per-file frame counts differ from the TIFFs")
        if (db["Ly"], db["Lx"]) != field.shape:
            raise ValueError(f"{where}: geometry differs from TIFF headers")
        reg = {**meta["reg_outputs"], **{key: mat[key][:, :, number] for key in ("meanImg", "refImg")}}
        # The MATLAB loader shifts ROIs, meanImg, refImg and xoff/yoff together. Other summary images in ops
        # are still in the original coordinates, so keep them in the archive only.
        for key in ("meanImgE", "meanImg_crop"):
            reg.pop(key, None)
        for key in REGISTRATION_SERIES:
            if key in reg:
                reg[key] = np.atleast_1d(reg[key])
                if reg[key].shape != (num_frames,):
                    raise ValueError(f"{where}: {key} frame count differs")
        stat = [_mat_value(roi) for roi in mat["stat"].flat[number].flat]
        for roi in stat:
            for key in ("xpix", "ypix", "lam"):
                roi[key] = np.atleast_1d(roi[key])
        trimmed = []
        if trim_masks:
            sizes = [len(roi["xpix"]) for roi in stat]
            trimmed = [(i, n, sizes[i]) for i, roi in enumerate(stat) if (n := _trim_mask(roi, db))]
        _validate_roi_masks(stat, db, path, where)
        data = dict(stat=stat, source=source, db=db, settings=meta["settings"], reg_outputs=reg, detect_outputs={}, trimmed=trimmed)
        for key in ("F", "Fneu"):
            trace = mat[key].flat[number]
            if trace.shape != (len(stat), num_frames):
                raise ValueError(f"{where}: {key} ROI/frame dimensions differ")
            data[key] = coerce(trace, "float32", file=path, field=key)
        planes.append(data)
    return planes
