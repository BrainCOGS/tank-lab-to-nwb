"""Read Mark Ioffe's single-cell photostim MAT files into photostim.Targets, Selection and Reference.

Files (see his list_paper_datasets_for_nwb.m): `<name>_neworder.mat` (the rig's random target order, the targets in
that order and `ttroi`, the imaging-day selection loaded at the rig), `<name>_singlecellstimpatterns_processed.mat`
(targets in stimulation-day pixels and the nearby stimulation-day ROIs), the imaging-day
`<name>_stimpatterns_singlecellstim.mat` (the selection), `_stimtimes.mat` (fas_all), `_i2cdata*.mat` and
`_datasubset_tif_indices.mat` (the analysis' per-frame records), and `_suite2pout.mat` (his Suite2p export).
"""

import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from ..virmen.coerce import coerce
from .photostim import PhotostimError, Reference, Selection, Targets


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _field(struct, name, where):
    if isinstance(struct, dict):
        value = struct.get(name)
    else:
        value = getattr(struct, name, None)
    if value is None:
        raise PhotostimError(f"{where}: no {name}")
    return np.asarray(value)


def _planes(z, zs, where):
    zs = np.asarray(zs, dtype="float64")
    plane = np.array([np.flatnonzero(np.isclose(zs, value))[0] if np.isclose(zs, value).any() else -1 for value in np.ravel(z)])
    if np.any(plane < 0):
        raise PhotostimError(f"{where}: target depths {sorted(set(np.ravel(z)[plane < 0].tolist()))} aren't imaging plane depths {zs.tolist()}")
    return plane


def _names(struct):
    return list(struct) if isinstance(struct, dict) else list(getattr(struct, "_fieldnames", []))


def selection_name(struct, where):
    """The selection's array: rois_tostim_selection1, or in older files rois_tostim_<date> (with its _allinfo twin)."""
    names = _names(struct)
    found = [n for n in names if n.startswith("rois_tostim_") and not n.endswith("_allinfo") and f"{n}_allinfo" in names]
    if len(found) != 1:
        raise PhotostimError(f"{where}: expected one rois_tostim_* array with its _allinfo twin, found {found}")
    return found[0]


def _selection_arrays(struct, zs, where):
    """Selection order: x, y, z (um), 0-based plane and plane-local ROI, 1-based global ROI, class code."""
    patterns = np.atleast_2d(_field(struct, "patterns_inorder", where)).astype("float64")
    name = selection_name(struct, where)
    chosen = np.atleast_2d(_field(struct, name, where)).astype("int64")
    info = np.atleast_2d(_field(struct, f"{name}_allinfo", where)).astype("float64")
    if not (patterns.shape[0] == chosen.shape[0] == info.shape[0]) or info.shape[1] < 5 or chosen.shape[1] < 2:
        raise PhotostimError(f"{where}: the selection's arrays don't have one row per target")
    if not np.array_equal(info[:, 4], chosen[:, 0]):
        raise PhotostimError(f"{where}: {name}_allinfo column 5 isn't the selected ROI of {name}")
    if not np.allclose(info[:, :3], patterns):
        raise PhotostimError(f"{where}: {name}_allinfo columns 1-3 aren't patterns_inorder")
    return dict(name=name, 
        x=patterns[:, 0], y=patterns[:, 1], z=patterns[:, 2], plane=_planes(patterns[:, 2], zs, where),
        roi=info[:, 3].astype("int64") - 1, roi_global=chosen[:, 0], class_code=chosen[:, 1],
    )


def load_mark_targets(neworder, processed, zs, imaging_day):
    """Targets in rig order from `_neworder.mat` and `_singlecellstimpatterns_processed.mat`. `zs` are the imaging
    planes' depths (um), in plane order; `imaging_day` names the imaging-day NWB file (session, identifier, file)."""
    neworder, processed = Path(neworder), Path(processed)
    mat = loadmat(neworder, squeeze_me=True, struct_as_record=False)
    order = np.ravel(mat["new_random_order"]).astype("int64")
    pat = np.atleast_2d(mat["pat"]).astype("float64")
    selection = _selection_arrays(mat["ttroi"], zs, f"{neworder.name} ttroi")
    n = selection["x"].size
    if sorted(order.tolist()) != list(range(1, n + 1)):
        raise PhotostimError(f"{neworder.name}: new_random_order isn't a permutation of the {n} targets")
    rows = order - 1
    if not np.array_equal(pat, np.column_stack([selection[k] for k in ("x", "y", "z")])[rows]):
        raise PhotostimError(f"{neworder.name}: pat isn't ttroi.patterns_inorder in new_random_order")
    done = loadmat(processed, squeeze_me=True, struct_as_record=False)
    if not np.array_equal(np.atleast_2d(done["pat"]), pat):
        raise PhotostimError(f"{processed.name}: pat differs from {neworder.name}'s")
    pixels = np.atleast_2d(done["pattern_pix"]).astype("float64")
    cells = np.atleast_1d(done["ov"])
    if pixels.shape[0] != n or cells.size != n:
        raise PhotostimError(f"{processed.name}: pattern_pix and ov don't have one entry per target")
    candidates = []
    for cell in cells:
        cell = np.asarray(cell, dtype="float64")
        cell = cell.reshape(-1, 3) if cell.size else np.empty((0, 3))
        # Columns: overlap score, plane-local ROI (1-based), plane (1-based) -> score, 0-based plane, 0-based ROI.
        candidates.append(np.column_stack([cell[:, 0], cell[:, 2] - 1, cell[:, 1] - 1]))
    return Targets(
        x_um=pat[:, 0], y_um=pat[:, 1], z_um=pat[:, 2], selection_index=order,
        selection_plane=selection["plane"][rows], selection_roi=selection["roi"][rows], selection_roi_global=selection["roi_global"][rows],
        class_code=selection["class_code"][rows], pixel_x=pixels[:, 0], pixel_y=pixels[:, 1], pixel_plane=pixels[:, 2].astype("int64") - 1,
        candidates=candidates, imaging_day=dict(imaging_day),
        sources=[
            dict(role="rig order and imaging-day selection", file=neworder.name, sha256=_sha256(neworder), rule=f"new_random_order (row k: imaging-day target), pat (programmed um), ttroi.{selection['name']} (global ROI, class) and _allinfo (column 4: plane-local ROI, 1-based); plane from z"),
            dict(role="stimulation-day target positions and ROI candidates", file=processed.name, sha256=_sha256(processed), rule="pattern_pix (x, y pixels and plane, 1-based); ov{k} rows: overlap, plane-local ROI, plane (1-based)"),
        ],
    )


def load_mark_selection(path, zs, stimulation_sessions):
    """The imaging-day selection, `<name>_stimpatterns_singlecellstim.mat`, in its own order."""
    path = Path(path)
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    s = _selection_arrays(mat, zs, path.name)
    return Selection(
        x_um=s["x"], y_um=s["y"], z_um=s["z"], plane=s["plane"], roi=s["roi"], roi_global=s["roi_global"], class_code=s["class_code"],
        stimulation_sessions=list(stimulation_sessions),
        sources=[dict(role="imaging-day selection", file=path.name, sha256=_sha256(path), rule=f"patterns_inorder (um), {s['name']} (global ROI, class), {s['name']}_allinfo column 4 (plane-local ROI, 1-based); plane from z")],
    )


def mark_reference(fas_all, per_frame_target, n_frames, master_offset, source, subset_frames=None):
    """The analysis' record of one acquisition's stimulation, per acquisition frame.

    `fas_all` are 1-based frames of the master order (all TIFFs of the Suite2p run, in its order) whose channel 2 mean
    was below -100. `per_frame_target` is i2cdata(.stimsequence) or its no-task twin: one value per frame of the
    analysis' subset, `subset_frames` (1-based master frames, from _datasubset_tif_indices), or per master frame when
    there is no subset. This acquisition's frames are master frames master_offset + 1 ... master_offset + n_frames.
    """
    master = np.arange(master_offset + 1, master_offset + n_frames + 1)
    per_frame_target = np.ravel(per_frame_target).astype("int64")
    gated = np.isin(master, np.ravel(fas_all))
    if subset_frames is None:
        if master[-1] > per_frame_target.size:
            raise PhotostimError(f"the per-frame record has {per_frame_target.size} frames; it doesn't cover master frame {master[-1]}")
        target = per_frame_target[master - 1]
    else:
        subset = np.ravel(subset_frames).astype("int64")
        if subset.size != per_frame_target.size:
            raise PhotostimError(f"the subset lists {subset.size} frames, the per-frame record covers {per_frame_target.size}")
        position = {int(frame): k for k, frame in enumerate(subset)}
        target = np.array([per_frame_target[position[f]] if f in position else 0 for f in master.tolist()], dtype="int64")
        source = f"{source} This acquisition's frames outside the subset: {int(sum(f not in position for f in master.tolist()))}."
    return Reference(gated=gated, target=target, source=source)


def _base(name):
    """A file name from a MATLAB char-matrix row (space-padded) or cell entry."""
    while isinstance(name, np.ndarray):
        name = name.item() if name.size == 1 else "".join(name.ravel())
    return str(name).strip().replace("\\", "/").split("/")[-1]


def mark_trace_slice(path, file_names):
    """F and Fneu of `file_names` (in Suite2p's file order) from Mark's suite2pout.mat, per 0-based plane."""
    mat = loadmat(path, variable_names=["F", "Fneu", "ops"], struct_as_record=False)
    traces = {}
    for plane in range(mat["ops"].size):
        ops = mat["ops"].flat[plane]
        while isinstance(ops, np.ndarray):
            ops = ops.item() if ops.size == 1 else ops.flat[0]
        names = [_base(x) for x in np.ravel(ops.filelist)]
        counts = np.ravel(ops.frames_per_file).astype("int64")
        missing = [name for name in file_names if name not in names]
        if missing or len(names) != counts.size:
            raise PhotostimError(f"{Path(path).name} plane {plane}: Suite2p's file list doesn't have {missing}")
        index = sorted(names.index(name) for name in file_names)
        starts = np.concatenate([[0], np.cumsum(counts)])
        columns = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in index])
        traces[plane] = {}
        for key in ("F", "Fneu"):
            data = mat[key].flat[plane]
            if data.shape[1] != starts[-1]:
                raise PhotostimError(f"{Path(path).name} plane {plane}: {key} has {data.shape[1]} frames, the file list {starts[-1]}")
            traces[plane][key] = coerce(data[:, columns], "float32", file=path, field=key)
    return traces
