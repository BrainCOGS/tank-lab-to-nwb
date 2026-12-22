"""Two-photon photostimulation recorded by ScanImage: its settings, the delivered stimulation and a no-task acquisition.

The rules here are the lab's (Mark Ioffe's single-cell stimulation experiments):

- ScanImage's photostim module runs `SI.hPhotostim.sequenceSelectedStimuli`, one entry per trigger (one per imaging
  frame), from the start of each acquisition. Entries naming a park group move the beam away without stimulating.
- The red PMT is off and its channel (2) records the photostim gating ("blanking") signal: a frame whose channel 2
  mean is below -100 was stimulated (`load_tiffs.m`).
- The k-th gated frame of an acquisition delivered the k-th unparked entry of its sequence
  (`preprocess_singlecellstim_*_step2.m`).
"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .scanimage import _header_values

GATING_THRESHOLD = -100.0
SEQUENCE_KEY = "SI.hPhotostim.sequenceSelectedStimuli"
# Header values worth keeping beside the typed tables: photostim, beam (Pockels cell) and SLM settings.
SETTING_PREFIXES = ("SI.hPhotostim.", "SI.hBeams.", "SI.hSlmScan.wavelength", "SI.hSlmScan.wavefrontCorrectionNominalWavelength", "SI.hSlmScan.zeroOrderBlockRadius", "SI.objectiveResolution")


class PhotostimError(ValueError):
    """The photostimulation records don't fit together."""


def planned_sequence(software):
    """The stimulus sequence ScanImage was given, as 1-based photostim group numbers, or None when there is none."""
    text = _header_values(software).get(SEQUENCE_KEY)
    if text is None:
        return None
    values = text.strip("[]").replace(";", " ").split()
    return np.array([int(float(value)) for value in values], dtype="int64")


def photostim_settings(software):
    """Photostim, beam and SLM settings from the Software tag, as text, except the long sequence (kept typed)."""
    return {key: value for key, value in _header_values(software).items() if key.startswith(SETTING_PREFIXES) and key != SEQUENCE_KEY}


@dataclass(frozen=True)
class StimulusGroup:
    """One ScanImage photostim ROI group: the stimulus that sequence entry `number` triggers."""

    number: int  # 1-based, as in the sequence
    name: str
    function: str  # "point" if the group stimulates, else its last stimulus function (such as "park")
    x_um: float  # SLM target, for a one-point group; NaN otherwise
    y_um: float
    z_um: float
    n_points: int
    power_percent: float  # the point stimulus's beam power, percent of the stim beam's maximum; NaN without one
    duration_s: float
    repetitions: int
    pause_s: float  # time spent in pause stimuli before it, seconds
    park_s: float  # time spent in park stimuli, seconds


def _as_list(value):
    return value if isinstance(value, list) else [value]


def stimulus_groups(artist, objective_resolution):
    """The photostim ROI groups of an Artist tag, in sequence-number order. XY scan angles become micrometres."""
    try:
        groups = _as_list(json.loads(artist)["RoiGroups"]["photostimRoiGroups"] or [])
    except (ValueError, KeyError, TypeError) as error:
        raise PhotostimError("can't read photostimRoiGroups from the Artist tag") from error
    found = []
    for number, group in enumerate(groups, start=1):
        fields = []
        for roi in _as_list(group.get("rois") or []):
            fields.extend(_as_list(roi.get("scanfields") or []))
        functions = [str(field.get("stimulusFunction", "")).rsplit(".", 1)[-1] for field in fields]
        points = [field for field, function in zip(fields, functions) if function == "point"]
        pause = sum(float(field.get("duration") or 0) for field, function in zip(fields, functions) if function == "pause")
        park = sum(float(field.get("duration") or 0) for field, function in zip(fields, functions) if function == "park")
        x = y = z = power = duration = float("nan")
        n_points, repetitions = 0, 0
        if len(points) > 1:
            raise PhotostimError(f"photostim group {number} ({group.get('name')}) has {len(points)} point stimuli; one is handled")
        if points:
            point = points[0]
            pattern = np.atleast_2d(np.asarray(point.get("slmPattern") or [], dtype="float64"))
            n_points = pattern.shape[0] if pattern.size else 0
            if n_points == 1:
                x, y = pattern[0, :2] * objective_resolution
                z = pattern[0, 2]
            power = float(np.ravel(point.get("powers"))[0]) if point.get("powers") is not None else float("nan")
            duration, repetitions = float(point.get("duration")), int(point.get("repetitions", 1))
        found.append(StimulusGroup(
            number=number,
            name=str(group.get("name", "")).strip(),
            function="point" if points else (functions[-1] if functions else ""),
            x_um=float(x), y_um=float(y), z_um=float(z), n_points=n_points,
            power_percent=power, duration_s=duration, repetitions=repetitions, pause_s=pause, park_s=park,
        ))
    return found


def park_numbers(groups):
    """Groups that stimulate nothing: no point stimulus."""
    return {group.number for group in groups if group.function != "point"}


@dataclass(frozen=True)
class Delivery:
    """The gated frames of an acquisition and the sequence entry each delivered."""

    frames: np.ndarray  # 0-based acquisition frames whose channel 2 mean is below the threshold
    sequence_index: np.ndarray  # 0-based entry of the planned sequence
    stimulus: np.ndarray  # photostim group number of that entry
    sequence_pass: np.ndarray = None  # 0 until the first restart, then 1, ...
    restarts: tuple = ()  # 0-based gated-frame indices where the sequence started again from its first entry


def _overflow(n, unparked, restarts):
    """The first gated frame left without an unparked entry, or None."""
    bounds = [0, *restarts, n]
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if stop - start > unparked.size:
            return start + unparked.size
    return None


def _assign(n, unparked, restarts):
    index = np.empty(n, dtype="int64")
    passes = np.empty(n, dtype="int32")
    bounds = [0, *restarts, n]
    for number, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:])):
        index[start:stop] = unparked[: stop - start]
        passes[start:stop] = number
    return index, passes


def trigger_violations(delivery):
    """Gated frames (indices into delivery.frames) reached from the previous gated frame in fewer frames than the sequence
    entries between them. ScanImage takes one entry per photostim trigger and the trigger comes at most once per frame, so
    these can't happen if the entries are right. Pairs across a restart aren't checked."""
    frames, index = np.asarray(delivery.frames), np.asarray(delivery.sequence_index)
    passes = np.zeros(frames.size, dtype="int32") if delivery.sequence_pass is None else np.asarray(delivery.sequence_pass)
    same = np.diff(passes) == 0
    return np.flatnonzero(same & (np.diff(frames) < np.diff(index))) + 1


def _checked_restarts(restarts, n):
    restarts = sorted({int(k) for k in restarts})
    if any(not 0 < k < n for k in restarts):
        raise PhotostimError(f"restarts {restarts} must each name a gated frame after the first (1 to {n - 1})")
    return restarts


def _delivery(frames, planned, unparked, restarts):
    index, passes = _assign(frames.size, unparked, restarts)
    return Delivery(frames=frames, sequence_index=index, stimulus=planned[index], sequence_pass=passes, restarts=tuple(restarts))


def _conflicts(frames, planned, unparked, restarts):
    """(number of conflicts, first conflicting gated frame or None): trigger_violations, plus gated frames left without
    an entry."""
    over = _overflow(frames.size, unparked, restarts)
    if over is not None:
        return frames.size - over, over
    bad = trigger_violations(_delivery(frames, planned, unparked, restarts))
    return int(bad.size), (int(bad[0]) if bad.size else None)


def restart_candidates(gating_means, planned, park, restarts=()):
    """Gated frames where one more restart (after those given) removes every conflict: trigger_violations, and gated
    frames left without an entry. Empty if there is no conflict, or no single restart resolves it."""
    frames = np.flatnonzero(np.asarray(gating_means) < GATING_THRESHOLD)
    planned = np.asarray(planned, dtype="int64")
    unparked = np.flatnonzero(~np.isin(planned, sorted(park)))
    restarts = _checked_restarts(restarts, frames.size)
    _, first = _conflicts(frames, planned, unparked, restarts)
    if first is None:
        return []
    return [k for k in range((restarts[-1] if restarts else 0) + 1, first + 1) if _conflicts(frames, planned, unparked, [*restarts, k])[0] == 0]


def deliver(gating_means, planned, park, restarts=()):
    """Each gated frame, in order, takes the next unparked entry of the planned sequence. At each restart (0-based index
    of a gated frame) the sequence starts again from its first entry, as when the photostim sequence is stopped and
    started again during the acquisition. Refused when the result needs more than one trigger per frame
    (trigger_violations): the message names the restarts that would remove the conflict."""
    frames = np.flatnonzero(np.asarray(gating_means) < GATING_THRESHOLD)
    planned = np.asarray(planned, dtype="int64")
    unparked = np.flatnonzero(~np.isin(planned, sorted(park)))
    restarts = _checked_restarts(restarts, frames.size)
    n_bad, k = _conflicts(frames, planned, unparked, restarts)
    if n_bad:
        candidates = restart_candidates(gating_means, planned, park, restarts)
        if _overflow(frames.size, unparked, restarts) is not None:
            what = f"{frames.size} gated frames but only {unparked.size} unparked entries in the planned sequence, so gated frame {k} has none"
        else:
            delivery = _delivery(frames, planned, unparked, restarts)
            what = (f"{n_bad} gated frames come fewer frames after the previous one than the sequence entries between them, which one "
                    f"trigger per frame can't do; the first is gated frame {k} (acquisition frame {int(frames[k])}), "
                    f"{int(frames[k] - frames[k - 1])} frames after the previous for {int(delivery.sequence_index[k] - delivery.sequence_index[k - 1])} entries")
        raise PhotostimError(
            f"{what}. With the restarts given ({restarts}), the sequence was probably restarted again. Restarts that remove "
            f"every conflict: {candidates[:10]}{' ...' if len(candidates) > 10 else ''}; pass one as restarts once a record confirms it.")
    delivery = _delivery(frames, planned, unparked, restarts)
    return delivery


def epoch_datetime(text):
    """ScanImage's `epoch` header value, `[Y M D h m s.sss]`, as a naive datetime on the acquisition PC's clock."""
    parts = text.strip().strip("[]").split()
    if len(parts) != 6:
        raise PhotostimError(f"epoch {text!r} isn't [Y M D h m s]")
    year, month, day, hour, minute = (int(float(part)) for part in parts[:5])
    return datetime(year, month, day, hour, minute) + timedelta(seconds=float(parts[5]))




# ---------------------------------------------------------------------------------------------------------------------
# What the lab's analysis files add: targets, the imaging-day selection, a reference to compare with, a no-task part.

# Target classes of Mark Ioffe's single-cell selection, as coded in his imaging-day selection scripts (the inline
# version of 2023-06-28; the later preprocess_imagingday_rsctowers_step5 isn't available to check).
CLASS_LABELS = {
    1: "right-choice selective",
    2: "left-choice selective",
    3: "active in the memory period only",
    4: "active early in the trial only",
    5: "active early and in the memory period",
    6: "control",
}


@dataclass(frozen=True)
class Targets:
    """Photostim targets in rig order: row k is ScanImage photostim group k + 1 and sequence value k + 1."""

    x_um: np.ndarray  # programmed SLM target, micrometres, as the rig script computed it
    y_um: np.ndarray
    z_um: np.ndarray
    selection_index: np.ndarray  # 1-based row of the imaging-day selection this target is
    selection_plane: np.ndarray  # 0-based plane of the imaging-day ROI
    selection_roi: np.ndarray  # 0-based row of the imaging-day PlaneSegmentation of that plane
    selection_roi_global: np.ndarray  # 1-based ROI number across planes, as the lab's files number them
    class_code: np.ndarray
    pixel_x: np.ndarray  # stimulation-day target position in pixels, 1-based as the lab's files have it
    pixel_y: np.ndarray
    pixel_plane: np.ndarray  # 0-based
    candidates: list  # per target, (n, 3): overlap score, 0-based plane, 0-based row of its PlaneSegmentation
    imaging_day: dict  # session, identifier and file of the imaging-day NWB file
    sources: list  # dicts with role, file, sha256 and rule

    def __len__(self):
        return len(self.x_um)


@dataclass(frozen=True)
class Selection:
    """The imaging-day targets, in the selection's own order (1-based row = imaging-day target number)."""

    x_um: np.ndarray
    y_um: np.ndarray
    z_um: np.ndarray
    plane: np.ndarray  # 0-based
    roi: np.ndarray  # 0-based row of PlaneSegmentation<plane>
    roi_global: np.ndarray  # 1-based ROI number across planes
    class_code: np.ndarray
    stimulation_sessions: list
    sources: list


@dataclass(frozen=True)
class Reference:
    """Another record of the same acquisition's stimulation, per acquisition frame, to compare with."""

    gated: np.ndarray  # bool
    target: np.ndarray  # stimulus number, 0 for none
    source: str


@dataclass
class NoTask:
    """An acquisition without behavior, run through Suite2p with the task one: same ROIs, its own frames."""

    acquisition: object  # scanimage.Acquisition
    traces: dict  # plane -> {"F": (rois, frames), "Fneu": (rois, frames)}
    reference: Reference | None = None
    source: str = ""
    restarts: tuple = ()  # 0-based gated frames where its sequence started again (see deliver)
    restart_source: str = ""  # the record that confirms them


_TRACES = (("Fluorescence", "F"), ("Neuropil", "Fneu"))


def _rows(rows):
    """A provenance table from (key, value, meaning) rows."""
    from .convert import _table

    return _table("provenance", "How the photostimulation tables were made: sources, rules, settings and checks.", [
        ("key", "Name of the value.", np.array([str(row[0]) for row in rows], dtype=object)),
        ("value", "The value, as text.", np.array([str(row[1]) for row in rows], dtype=object)),
        ("meaning", "What the value means.", np.array([str(row[2]) for row in rows], dtype=object)),
    ])


@dataclass(frozen=True)
class _Ragged:
    """A column with a list per row: the lists joined (data) and where each row's list ends (ends)."""

    data: np.ndarray
    ends: np.ndarray

    def __len__(self):
        return len(self.ends)


def _ragged(values_by_row, n_rows, dtype="int64"):
    """_Ragged from (row, value) pairs, values in the order given within each row."""
    rows, values = (np.asarray(x) for x in values_by_row)
    order = np.argsort(rows, kind="stable")
    return _Ragged(data=values[order].astype(dtype), ends=np.searchsorted(rows[order], np.arange(n_rows), side="right").astype("int64"))


def _columns_table(name, description, columns, cls=None):
    """A table from (name, description, data) and (name, description, data, linked table) columns; data may be _Ragged."""
    from hdmf.common import DynamicTable, DynamicTableRegion, VectorData, VectorIndex

    from .convert import _compressed

    built = []
    for column in columns:
        if len(column) == 4:
            built.append(DynamicTableRegion(name=column[0], description=column[1], data=np.asarray(column[2], dtype="int64"), table=column[3]))
        elif isinstance(column[2], _Ragged):
            data = VectorData(name=column[0], description=column[1], data=column[2].data)
            built += [data, VectorIndex(name=f"{column[0]}_index", data=column[2].ends, target=data)]
        else:
            built.append(VectorData(name=column[0], description=column[1], data=_compressed(column[2])))
    n = len(columns[0][2])
    return (cls or DynamicTable)(name=name, description=description, columns=built, id=np.arange(n))


def _frame_stops(times):
    """Each frame's interval ends at the next frame's time; the last at its own time plus the median frame interval."""
    times = np.asarray(times, dtype="float64")
    step = float(np.median(np.diff(times))) if times.size > 1 else 0.0
    return np.append(times[1:], times[-1] + step) if times.size else times


def _header(acquisition):
    first = acquisition.files[0]
    values = _header_values(first.software)
    objective = float(values.get("SI.objectiveResolution", "nan"))
    groups = stimulus_groups(first.artist, objective)
    plan = planned_sequence(first.software)
    if plan is None:
        raise PhotostimError(f"{first.name}: no {SEQUENCE_KEY} in the Software tag")
    for other in acquisition.files[1:]:
        if planned_sequence(other.software) is not None and not np.array_equal(planned_sequence(other.software), plan):
            raise PhotostimError(f"{other.name}: its planned sequence differs from {first.name}'s")
    unknown = sorted(set(plan.tolist()) - {group.number for group in groups})
    if unknown:
        raise PhotostimError(f"{first.name}: the sequence names photostim groups {unknown} that the Artist tag doesn't have")
    return values, groups, plan


def _wavelength_nm(values):
    text = values.get("SI.hSlmScan.wavelength")
    try:
        return float(text) * 1e9
    except (TypeError, ValueError):
        return float("nan")


def _compare(reference, delivery, n_frames, prefix):
    """Counts of where another record of the stimulation agrees with this one."""
    gated = np.zeros(n_frames, dtype=bool)
    gated[delivery.frames] = True
    target = np.zeros(n_frames, dtype="int64")
    target[delivery.frames] = delivery.stimulus
    if reference.gated.shape != (n_frames,) or reference.target.shape != (n_frames,):
        raise PhotostimError(f"{prefix}: the reference covers {reference.gated.size} frames, the acquisition {n_frames}")
    both = gated & reference.gated
    return [
        (f"{prefix}.source", reference.source, "The other record compared with, and how its frames were matched to these."),
        (f"{prefix}.gated_frames", int(reference.gated.sum()), "Frames the reference marks as stimulated."),
        (f"{prefix}.gated_frames_only_here", int((gated & ~reference.gated).sum()), "Frames gated here but not in the reference."),
        (f"{prefix}.gated_frames_only_in_reference", int((~gated & reference.gated).sum()), "Frames gated in the reference but not here."),
        (f"{prefix}.target_disagreements", int((both & (target != reference.target)).sum()), "Frames gated in both whose stimulus differs."),
    ]


class _Part:
    """The photostimulation of one acquisition: what is written, kept to verify against."""

    def __init__(self, acquisition, frame_times, gating_means, suffix, targets, restarts=(), restart_source=""):
        self.acquisition, self.frame_times, self.suffix = acquisition, np.asarray(frame_times, dtype="float64"), suffix
        self.values, self.groups, self.plan = _header(acquisition)
        self.park = park_numbers(self.groups)
        self.gating_means = np.asarray(gating_means, dtype="float64")
        self.restarts, self.restart_source = tuple(int(k) for k in restarts), restart_source
        if self.restarts and not restart_source:
            raise PhotostimError("restarts need restart_source: the record that confirms them")
        try:
            self.delivery = deliver(self.gating_means, self.plan, self.park, restarts=self.restarts)
        except PhotostimError as error:
            raise PhotostimError(f"{acquisition.files[0].name}: {error}") from None
        frames = self.delivery.frames
        unparked = np.flatnonzero(~np.isin(self.plan, sorted(self.park)))
        self.conflicts_without_restarts = _conflicts(frames, self.plan.astype("int64"), unparked, [])[0] if self.restarts else 0
        if self.restarts:
            for k in self.restarts:  # each restart must be needed: without it, what follows conflicts
                fewer = [r for r in self.restarts if r != k]
                if _conflicts(frames, self.plan.astype("int64"), unparked, fewer)[0] == 0:
                    raise PhotostimError(f"{acquisition.files[0].name}: the restart at gated frame {k} isn't needed: the sequence fits without it")
        by_number = {group.number: group for group in self.groups}
        bad = sorted({int(s) for s in self.delivery.stimulus if by_number[int(s)].n_points != 1})
        if bad:
            raise PhotostimError(f"{acquisition.files[0].name}: gated frames deliver photostim groups {bad}, which aren't one-point targets")
        if targets is not None:
            for k in range(len(targets)):
                group = by_number.get(k + 1)
                header = None if group is None else (group.x_um, group.y_um, group.z_um)
                if header is None or not np.allclose(header, (targets.x_um[k], targets.y_um[k], targets.z_um[k]), rtol=0, atol=1e-3):
                    raise PhotostimError(f"{acquisition.files[0].name}: target {k + 1} is programmed at {header} um in the header, not at {(targets.x_um[k], targets.y_um[k], targets.z_um[k])}")
        self.targets = targets

    def columns(self, reference=None):
        """Every table of this part, as {table name: {column: array}}, in the order written."""
        g = self.groups
        frames = self.delivery.frames
        delivered = _ragged((self.delivery.sequence_index, frames), self.plan.size)  # frames in time order within each entry
        planes = (self.acquisition.frames["frame_number"] - 1) % self.acquisition.layout.n_planes
        groups = {
            "number": np.array([x.number for x in g], dtype="int32"),
            "group_name": np.array([x.name for x in g], dtype=object),
            "function": np.array([x.function for x in g], dtype=object),
            "x_um": np.array([x.x_um for x in g]),
            "y_um": np.array([x.y_um for x in g]),
            "z_um": np.array([x.z_um for x in g]),
            "n_points": np.array([x.n_points for x in g], dtype="int32"),
            "power_percent": np.array([x.power_percent for x in g]),
            "duration_s": np.array([x.duration_s for x in g]),
            "repetitions": np.array([x.repetitions for x in g], dtype="int32"),
            "pause_s": np.array([x.pause_s for x in g]),
            "park_s": np.array([x.park_s for x in g]),
        }
        sequence = {"stimulus": self.plan.astype("int32"), "park": np.isin(self.plan, sorted(self.park)), "delivered_frames": delivered}
        shown = {
            "start_time": self.frame_times[frames],
            "stop_time": _frame_stops(self.frame_times)[frames],
            "frame": frames.astype("int64"),
            "plane": planes[frames].astype("int32"),
            "sequence_index": self.delivery.sequence_index.astype("int64"),
            "sequence_pass": self.delivery.sequence_pass.astype("int32"),
            "stimulus": self.delivery.stimulus.astype("int32"),
            "gating_mean": self.gating_means[frames],
        }
        if self.targets is not None:
            shown["target"] = self.delivery.stimulus.astype("int64") - 1
        if reference is not None:
            shown["reference_gated"] = np.asarray(reference.gated, dtype=bool)[frames]
            shown["reference_target"] = np.asarray(reference.target, dtype="int32")[frames]
        return {f"stimulus_groups{self.suffix}": groups, f"sequence{self.suffix}": sequence, f"photostim_presentations{self.suffix}": shown}

    def _unused(self):
        unparked = np.flatnonzero(~np.isin(self.plan, sorted(self.park)))
        last_pass = self.delivery.sequence_pass == (self.delivery.sequence_pass.max() if self.delivery.frames.size else 0)
        return int(unparked.size - last_pass.sum())

    def provenance(self, prefix, reference, accept_reference_disagreement=False):
        rows = [
            (f"{prefix}.first_file", self.acquisition.files[0].name, "The TIFF whose Software and Artist tags give the sequence and the photostim groups."),
            (f"{prefix}.sequence_entries", self.plan.size, f"Entries of {SEQUENCE_KEY}, one per photostim trigger (one per frame)."),
            (f"{prefix}.unparked_entries", int((~np.isin(self.plan, sorted(self.park))).sum()), "Entries naming a group that stimulates."),
            (f"{prefix}.gated_frames", self.delivery.frames.size, f"Frames whose channel 2 mean is below {GATING_THRESHOLD:g}, each one delivered stimulus."),
            (f"{prefix}.unused_entries", self._unused(), "Unparked entries after the last delivered one of the last pass: planned before the recording, never run."),
            (f"{prefix}.restarts", " ".join(map(str, self.restarts)) or "none", "0-based gated frames (rows of photostim_presentations) where the sequence started again from its first entry, as when the photostim sequence is stopped and started during the acquisition."),
        ]
        if self.restarts:
            rows += [
                (f"{prefix}.restart_source", self.restart_source, "The record that confirms the restarts."),
                (f"{prefix}.conflicts_without_restarts", self.conflicts_without_restarts, "Gated frames that, without the restarts, would come fewer frames after the previous one than the sequence entries between them (impossible with one trigger per frame), or would have no entry left."),
            ]
        rows += [(f"{prefix}.setting.{key}", value, "Software tag value, as text.") for key, value in sorted(photostim_settings(self.acquisition.files[0].software).items())]
        if reference is not None:
            compared = _compare(reference, self.delivery, self.gating_means.size, f"{prefix}.reference")
            counts = {key.rsplit(".", 1)[1]: value for key, value, _ in compared}
            differ = {k: counts[k] for k in ("gated_frames_only_here", "gated_frames_only_in_reference", "target_disagreements") if counts[k]}
            if differ and not accept_reference_disagreement:
                raise PhotostimError(f"{self.acquisition.files[0].name}: the delivered stimulation differs from the reference ({reference.source}): {differ}. Find out which is right; pass accept_reference_disagreement to write it anyway.")
            rows += compared
            if differ:
                rows.append((f"{prefix}.reference.disagreement", f"ACCEPTED: {differ}", "The stimulation written here differs from the reference record; the converter was told to write it anyway. Check which is right before using it."))
        return rows


class PhotostimSession:
    """The photostimulation of a stimulation-day acquisition, with optional targets, a reference and a no-task part.

    Pass it to convert_suite2p in `extras`. The acquisition must save channel 2, the gating signal.
    """

    def __init__(self, targets=None, reference=None, calibration=None, notask=None, restarts=(), restart_source="", accept_reference_disagreement=False):
        self.targets, self.reference, self.calibration, self.notask = targets, reference, calibration, notask
        self.restarts, self.restart_source = tuple(restarts), restart_source
        self.accept_reference_disagreement = accept_reference_disagreement
        self._written = {}
        self._parts = []

    # -- writing ---------------------------------------------------------------------------------------------------
    def add(self, nwb, prepared, gating_means=None):
        from pynwb.epoch import TimeIntervals

        if gating_means is None:
            raise PhotostimError("this acquisition has no channel 2 (gating) to time the stimulation with")
        task = _Part(prepared.acquisition, prepared.frame_times, gating_means, "", self.targets, self.restarts, self.restart_source)
        self._parts = [task]
        module = nwb.create_processing_module("photostim", "Two-photon photostimulation: the ScanImage photostim groups and sequence, which target was stimulated on which frame, and the targets' ROIs.")
        device = nwb.create_device(name="PhotostimLaser", description=f"Photostimulation path: SLM point targets, power set by the Pockels cell ScanImage names 'Stim PC' (SI.hBeams.hBeams = {task.values.get('SI.hBeams.hBeams', 'not recorded')}).")
        wavelength = _wavelength_nm(task.values)
        nwb.create_ogen_site(
            name="PhotostimSite", device=device, excitation_lambda=wavelength,
            description=f"Single-cell two-photon photostimulation through the imaging objective; one target per stimulus (processing/photostim/targets). excitation_lambda is SI.hSlmScan.wavelength from the ScanImage header, the wavelength the SLM was set for ({task.values.get('SI.hSlmScan.wavelength', 'not recorded')} m), not a measurement of the laser.",
            location="PLACEHOLDER: the brain area isn't recorded in these sources.",
        )
        rows = [
            ("rule.gating", f"channel 2 page mean < {GATING_THRESHOLD:g}", "A frame is stimulated (gated) when the mean of its channel 2 page is below this (the red PMT is off; channel 2 records the photostim gating signal), as in the lab's load_tiffs.m."),
            ("rule.delivery", "k-th gated frame of an acquisition = k-th unparked sequence entry of that acquisition, counted again from the first entry after each restart", "Each trigger (at most one per frame) advances the sequence from its first entry; park entries stimulate nothing and leave no gating. The lab's preprocess_singlecellstim_*_step2.m use the same rule. A restart (the sequence stopped and started) begins a new pass; restarts are given with the record that confirms them (task.restarts, notask.restarts)."),
            ("rule.trigger_check", "frames between consecutive gated frames >= sequence entries between them", "With at most one trigger per frame, the entries assigned must fit the frames; an assignment that doesn't is refused, which is how a restart shows."),
            ("timing", "frame resolution", "A stimulus falls within its frame's interval [frame time, next frame time). Its time within the frame isn't recorded."),
            ("not_recorded", "laser model, pulse rate and shape, measured power, spot size", "Nothing in the ScanImage headers or the lab's files records these. power_percent is ScanImage's beam setting."),
        ]
        rows += task.provenance("task", self.reference, self.accept_reference_disagreement)
        power = np.array([group.power_percent for group in task.groups])
        if self.calibration is not None:
            c = self.calibration
            point = [group.power_percent for group in task.groups if group.n_points == 1]
            expected = 100 * c["pow_target_mw"] / c["pow_out_objective_mw"]
            rows += [
                ("calibration.pow_target_mw", c["pow_target_mw"], "Intended power per target at the reference depth, mW, from the lab's rig script."),
                ("calibration.pow_out_objective_mw", c["pow_out_objective_mw"], "Power out of the objective at full stim beam power, mW, as written in the rig script (marked there to be remeasured each day)."),
                ("calibration.source", c["source"], "Where these two values are."),
                ("calibration.pow_target_consistent", bool(point) and bool(np.isclose(min(point), expected, rtol=1e-6)), "Whether the lowest target power_percent in the header equals 100 * pow_target_mw / pow_out_objective_mw, the rig script's formula."),
            ]
        tables = task.columns(self.reference)
        groups = tables["stimulus_groups"]
        groups["nominal_power_mw"] = power * (self.calibration["pow_out_objective_mw"] / 100 if self.calibration else np.nan)
        target_table = None
        if self.targets is not None:
            target_table = self._add_targets(nwb, module, task)
        descriptions = _DESCRIPTIONS
        module.add(_columns_table("stimulus_groups", descriptions["stimulus_groups"], [(k, descriptions[k], v) for k, v in groups.items()]))
        module.add(_columns_table("sequence", descriptions["sequence"], [(k, descriptions[k], v) for k, v in tables["sequence"].items()]))
        nwb.add_time_intervals(_columns_table("photostim_presentations", descriptions["photostim_presentations"], self._interval_columns(tables["photostim_presentations"], target_table), cls=TimeIntervals))
        self._written.update({"processing/photostim/stimulus_groups": groups, "processing/photostim/sequence": tables["sequence"], "intervals/photostim_presentations": tables["photostim_presentations"]})
        if self.notask is not None:
            rows += self._add_notask(nwb, module, prepared, target_table)
        if self.targets is not None:
            for k, source in enumerate(self.targets.sources):
                rows.append((f"targets.source{k}", f"{source['file']} (sha256 {source['sha256']})", f"{source['role']}: {source['rule']}"))
        rows.append(("intervals", "processing/photostim/sequence.delivered_frames, intervals/photostim_presentations*", "Planned entries list the frames that delivered them (one per pass; empty: none); presentations link to scanimage_frames rows and targets rows."))
        module.add(_rows(rows))
        self._written["processing/photostim/provenance"] = {"key": np.array([str(r[0]) for r in rows], dtype=object), "value": np.array([str(r[1]) for r in rows], dtype=object)}

    def _interval_columns(self, shown, target_table):
        columns = []
        for key, value in shown.items():
            if key == "target":
                columns.append((key, _DESCRIPTIONS[key], value, target_table))
            else:
                columns.append((key, _DESCRIPTIONS[key], value))
        return columns

    def _add_targets(self, nwb, module, task):
        t = self.targets
        n = len(t)
        by_number = {group.number: group for group in task.groups}
        segmentation = nwb.processing["ophys"]["ImageSegmentation"]
        target = {
            "stimulus": np.arange(1, n + 1, dtype="int32"),
            "x_um": np.asarray(t.x_um, dtype="float64"), "y_um": np.asarray(t.y_um, dtype="float64"), "z_um": np.asarray(t.z_um, dtype="float64"),
            "header_x_um": np.array([by_number[k + 1].x_um for k in range(n)]),
            "header_y_um": np.array([by_number[k + 1].y_um for k in range(n)]),
            "header_z_um": np.array([by_number[k + 1].z_um for k in range(n)]),
            "power_percent": np.array([by_number[k + 1].power_percent for k in range(n)]),
            "duration_s": np.array([by_number[k + 1].duration_s for k in range(n)]),
            "nominal_power_mw": np.array([by_number[k + 1].power_percent for k in range(n)]) * (self.calibration["pow_out_objective_mw"] / 100 if self.calibration else np.nan),
            "imaging_day_target": np.asarray(t.selection_index, dtype="int32"),
            "imaging_day_plane": np.asarray(t.selection_plane, dtype="int32"),
            "imaging_day_roi": np.asarray(t.selection_roi, dtype="int32"),
            "imaging_day_roi_global": np.asarray(t.selection_roi_global, dtype="int32"),
            "class_code": np.asarray(t.class_code, dtype="int32"),
            "class_label": np.array([CLASS_LABELS.get(int(c), "unknown") for c in t.class_code], dtype=object),
            "imaging_day_session": np.array([t.imaging_day.get("session", "")] * n, dtype=object),
            "imaging_day_nwb_identifier": np.array([t.imaging_day.get("identifier", "")] * n, dtype=object),
            "imaging_day_file": np.array([t.imaging_day.get("file", "")] * n, dtype=object),
            "stim_day_pixel_x": np.asarray(t.pixel_x, dtype="float64"),
            "stim_day_pixel_y": np.asarray(t.pixel_y, dtype="float64"),
            "stim_day_plane": np.asarray(t.pixel_plane, dtype="int32"),
            "n_candidate_rois": np.array([np.atleast_2d(c).shape[0] if np.size(c) else 0 for c in t.candidates], dtype="int32"),
        }
        table = _columns_table("targets", _DESCRIPTIONS["targets"], [(k, _DESCRIPTIONS[k], v) for k, v in target.items()])
        module.add(table)
        self._written["processing/photostim/targets"] = target
        n_planes = task.acquisition.layout.n_planes
        for plane in range(n_planes):
            name = f"PlaneSegmentation{plane}"
            if name not in segmentation.plane_segmentations:
                continue
            rois = segmentation[name]
            rows = [(k, rank, float(row[0]), int(row[2])) for k, c in enumerate(t.candidates) for rank, row in enumerate(np.atleast_2d(c)) if np.size(c) and int(row[1]) == plane]
            roi = np.array([r[3] for r in rows], dtype="int64")
            if roi.size and roi.max() >= len(rois):
                raise PhotostimError(f"a candidate ROI of plane {plane} is row {roi.max()}, but {name} has {len(rois)} ROIs")
            columns = {
                "target": np.array([r[0] for r in rows], dtype="int64"),
                "rank": np.array([r[1] for r in rows], dtype="int32"),
                "overlap": np.array([r[2] for r in rows], dtype="float64"),
                "roi": roi,
            }
            module.add(_columns_table(f"target_rois_plane{plane}", _DESCRIPTIONS["target_rois"].format(plane=plane), [
                ("target", _DESCRIPTIONS["target_rois.target"], columns["target"], table),
                ("rank", _DESCRIPTIONS["target_rois.rank"], columns["rank"]),
                ("overlap", _DESCRIPTIONS["target_rois.overlap"], columns["overlap"]),
                ("roi", _DESCRIPTIONS["target_rois.roi"].format(plane=plane), columns["roi"], rois),
            ]))
            self._written[f"processing/photostim/target_rois_plane{plane}"] = columns
        return table

    def _add_notask(self, nwb, module, prepared, target_table):
        from hdmf.backends.hdf5.h5_utils import H5DataIO
        from pynwb import TimeSeries
        from pynwb.epoch import TimeIntervals
        from pynwb.ophys import RoiResponseSeries

        from .convert import COMPRESSION, _compressed, _int32, _table
        from .scanimage import read_gating_means

        notask = self.notask
        dark = notask.acquisition
        times, shift = notask_frame_times(prepared, dark)
        if dark.gating_offsets is None:
            raise PhotostimError("the no-task acquisition has no channel 2 (gating)")
        means = read_gating_means(dark, np.arange(dark.frames["timestamp"].size))
        part = _Part(dark, times, means, "_notask", self.targets, notask.restarts, notask.restart_source)
        self._parts.append(part)
        ophys = nwb.processing["ophys"]
        frames = dark.frames
        planes = (frames["frame_number"] - 1) % dark.layout.n_planes
        frame_columns = {
            "file_index": _int32(frames["file_index"], "file_index"), "page_index": _int32(frames["page_index"], "page_index"),
            "frame_number": _int32(frames["frame_number"], "frame_number"), "plane": _int32(planes, "plane"),
            "timestamp": frames["timestamp"], "session_time": times,
        }
        ophys.add(_table("scanimage_frames_notask", "One row per frame of the no-task acquisition, in acquisition order. It has no behavior, so no I2C packets.", [
            ("file_index", "Row of scanimage_files_notask for this frame's source.", frame_columns["file_index"]),
            ("page_index", "0-based channel 1 page within its file.", frame_columns["page_index"]),
            ("frame_number", "frameNumbers.", frame_columns["frame_number"]),
            ("plane", "0-based plane.", frame_columns["plane"]),
            ("timestamp", "frameTimestamps_sec, seconds on this acquisition's ScanImage clock.", frame_columns["timestamp"]),
            ("session_time", f"Seconds since session_start_time: timestamp plus the epoch difference to the task acquisition ({shift:.3f} s), mapped by the task acquisition's clock fit. See intervals/imaging_acquisitions.", frame_columns["session_time"]),
        ]))
        ophys.add(_table("scanimage_files_notask", "The no-task acquisition's TIFFs and their full ScanImage metadata.", [
            ("file_name", "File name.", np.array([f.name for f in dark.files], dtype=object)),
            ("n_frames", "Acquisition frames in this file.", _int32([f.n_frames for f in dark.files], "n_frames")),
            ("software", "The first page's Software tag.", np.array([f.software for f in dark.files], dtype=object)),
            ("artist", "The first page's Artist tag.", np.array([f.artist for f in dark.files], dtype=object)),
        ]))
        self._written["processing/ophys/scanimage_frames_notask"] = frame_columns
        segmentation = ophys["ImageSegmentation"]
        for plane in range(dark.layout.n_planes):
            name = f"NoTaskPlane{plane}"
            rois = segmentation[f"PlaneSegmentation{plane}"]
            at = np.flatnonzero(planes == plane)
            for container, key in _TRACES:
                data = np.asarray(notask.traces[plane][key], dtype="float32")
                if data.shape != (len(rois), at.size):
                    raise PhotostimError(f"{name}: {key} is {data.shape}, but PlaneSegmentation{plane} has {len(rois)} ROIs and the no-task acquisition {at.size} frames on that plane")
                ophys[container].add_roi_response_series(RoiResponseSeries(
                    name=name, rois=rois.create_roi_table_region(region=list(range(len(rois))), description="All ROIs, the same as the task traces'."),
                    data=H5DataIO(data.T, **COMPRESSION), timestamps=H5DataIO(times[at], **COMPRESSION), unit="a.u.",
                    description=f"Suite2p {key} of the no-task acquisition, plane {plane}: the same Suite2p run and ROIs as the task traces, cut to the no-task frames. {notask.source}",
                ))
                self._written[f"processing/ophys/{container}/{name}"] = {"data": data.T, "timestamps": times[at]}
        nwb.add_acquisition(TimeSeries(name="PhotostimGatingNoTask", data=_compressed(means), timestamps=_compressed(times), unit="a.u.",
                                       description=f"Per-frame mean of ScanImage channel 2 of the no-task acquisition, over the full page. Stimulated frames have mean < {GATING_THRESHOLD:g}."))
        self._written["acquisition/PhotostimGatingNoTask"] = {"data": means, "timestamps": times}
        tables = part.columns(notask.reference)
        module.add(_columns_table("stimulus_groups_notask", _DESCRIPTIONS["stimulus_groups"], [(k, _DESCRIPTIONS[k], v) for k, v in tables["stimulus_groups_notask"].items()]))
        module.add(_columns_table("sequence_notask", _DESCRIPTIONS["sequence"], [(k, _DESCRIPTIONS[k], v) for k, v in tables["sequence_notask"].items()]))
        nwb.add_time_intervals(_columns_table("photostim_presentations_notask", _DESCRIPTIONS["photostim_presentations"] + " No-task acquisition; frame is a row of processing/ophys/scanimage_frames_notask.", self._interval_columns(tables["photostim_presentations_notask"], target_table), cls=TimeIntervals))
        self._written.update({"processing/photostim/stimulus_groups_notask": tables["stimulus_groups_notask"], "processing/photostim/sequence_notask": tables["sequence_notask"], "intervals/photostim_presentations_notask": tables["photostim_presentations_notask"]})
        acquisitions = {
            "start_time": np.array([prepared.frame_times[0], times[0]]),
            "stop_time": np.array([_frame_stops(prepared.frame_times)[-1], _frame_stops(times)[-1]]),
            "context": np.array(["task", "no-task"], dtype=object),
            "first_file": np.array([prepared.acquisition.files[0].name, dark.files[0].name], dtype=object),
            "n_frames": np.array([prepared.frame_times.size, times.size], dtype="int64"),
            "epoch": np.array([prepared.acquisition.epoch, dark.epoch], dtype=object),
            "completeness": np.array([prepared.acquisition.completeness, dark.completeness], dtype=object),
            "timing": np.array(["fitted to the behavior's I2C packets (processing/ophys/scanimage_alignment)", f"epoch difference to the task acquisition ({shift:.3f} s) plus its frame timestamps, mapped by the task's clock fit; the epochs are read to 1 ms on the acquisition PC's clock"], dtype=object),
        }
        nwb.add_time_intervals(_columns_table("imaging_acquisitions", "The ScanImage acquisitions in this file: the task one, with behavior, and the no-task one recorded after it with the same field of view and Suite2p ROIs.", [
            ("start_time", "First frame's time.", acquisitions["start_time"]),
            ("stop_time", "End of the last frame.", acquisitions["stop_time"]),
            ("context", "task: the behavior session; no-task: no behavior, photostimulation only.", acquisitions["context"]),
            ("first_file", "The acquisition's first TIFF.", acquisitions["first_file"]),
            ("n_frames", "Frames, all planes.", acquisitions["n_frames"]),
            ("epoch", "ScanImage's epoch header value: the acquisition PC's wall clock at the acquisition's start.", acquisitions["epoch"]),
            ("completeness", "Whether the TIFFs given are the whole acquisition, as far as they can show.", acquisitions["completeness"]),
            ("timing", "How the frames were put on this file's clock.", acquisitions["timing"]),
        ], cls=TimeIntervals))
        self._written["intervals/imaging_acquisitions"] = acquisitions
        return [
            ("notask.epoch_shift_s", f"{shift:.6f}", "No-task epoch minus task epoch, seconds, added to the no-task frame timestamps before the task's clock fit."),
            ("notask.completeness", dark.completeness, "Whether the no-task TIFFs are the whole acquisition, as far as they can show."),
            *part.provenance("notask", notask.reference, self.accept_reference_disagreement),
        ]

    # -- checking --------------------------------------------------------------------------------------------------
    def verify(self, file, prepared):
        """Everything written equals what was computed, and the delivery follows from the stored gating traces."""
        from .verify import RoundTripError

        for path, columns in self._written.items():
            if path not in file:
                raise RoundTripError(f"{path} is missing")
            for key, expected in columns.items():
                pairs = [(key, expected.data), (f"{key}_index", expected.ends)] if isinstance(expected, _Ragged) else [(key, expected)]
                for name, value in pairs:
                    stored = file[f"{path}/{name}"]
                    stored = stored.asstr()[()] if stored.dtype.kind == "O" else stored[()]
                    value = np.asarray(value)
                    if stored.shape != value.shape or not np.array_equal(stored, value, equal_nan=value.dtype.kind == "f"):
                        raise RoundTripError(f"{path}: {name} differs from what was computed")
        for part, gating in zip(self._parts, ("acquisition/PhotostimGating", "acquisition/PhotostimGatingNoTask")):
            again = deliver(file[f"{gating}/data"][()], part.plan, part.park, restarts=part.restarts)
            shown = file[f"intervals/photostim_presentations{part.suffix}"]
            follows = all(np.array_equal(shown[key][()], value) for key, value in (("frame", again.frames), ("stimulus", again.stimulus), ("sequence_index", again.sequence_index), ("sequence_pass", again.sequence_pass)))
            if not follows:
                raise RoundTripError(f"photostim_presentations{part.suffix}: frame, stimulus, sequence_index or sequence_pass doesn't follow from {gating}")
        if self.notask is not None:
            _check_notask_gating(file, self.notask.acquisition)

    def report(self):
        return {f"photostim{p.suffix or '_task'}": dict(gated_frames=int(p.delivery.frames.size), sequence_entries=int(p.plan.size)) for p in self._parts}


def _check_notask_gating(file, acquisition):
    """The stored no-task gating means equal channel 2 page means read again with tifffile."""
    import tifffile

    from .verify import RoundTripError

    expected = []
    for source in acquisition.files:
        with tifffile.TiffFile(source.path) as tif:
            for index in range(source.n_frames):
                expected.append(tif.pages[2 * index + 1].asarray().mean(dtype="float64"))
    if not np.array_equal(file["acquisition/PhotostimGatingNoTask/data"][()], np.array(expected)):
        raise RoundTripError("PhotostimGatingNoTask differs from the TIFFs' channel 2")


def notask_frame_times(prepared, acquisition):
    """No-task frame times on the file's clock, and the epoch shift used: the no-task acquisition has no I2C packets,
    so its timestamps move by the epoch difference onto the task acquisition's ScanImage clock, then through the task's
    fit (of the clock run that timed its last frame)."""
    shift = (epoch_datetime(acquisition.epoch) - epoch_datetime(prepared.acquisition.epoch)).total_seconds()
    slope, intercept, offset = (value[-1] for value in prepared.frame_lines(np.array([prepared.frame_times.size - 1])))
    times = (np.asarray(acquisition.frames["timestamp"], dtype="float64") + shift - intercept) / slope + offset
    if times[0] <= prepared.frame_times[-1]:
        raise PhotostimError(f"the no-task acquisition starts ({acquisition.epoch}) before the task acquisition's last frame")
    return times, shift


class TargetSelection:
    """The imaging-day side: which ROIs were selected as photostim targets, and their class."""

    def __init__(self, selection):
        self.selection = selection
        self._written = {}

    def add(self, nwb, prepared, gating_means=None):
        s = self.selection
        segmentation = nwb.processing["ophys"]["ImageSegmentation"]
        n_planes = prepared.acquisition.layout.n_planes
        counts = [len(segmentation[f"PlaneSegmentation{p}"]) for p in range(n_planes)]
        first = np.concatenate([[0], np.cumsum(counts)])
        plane, roi = np.asarray(s.plane, dtype="int64"), np.asarray(s.roi, dtype="int64")
        if np.any(roi >= np.array(counts)[plane]):
            raise PhotostimError("a selected ROI is past the end of its PlaneSegmentation")
        if not np.array_equal(first[plane] + roi + 1, s.roi_global):
            raise PhotostimError(f"the selection's global ROI numbers {list(s.roi_global)} don't follow from its planes and ROIs and the ROI counts {counts}")
        for p in range(n_planes):
            # A ROI can be selected more than once (e.g. as a choice cell and again as early+memory): each is its own target.
            here = np.flatnonzero(plane == p)
            here = here[np.lexsort((here, roi[here]))]  # by ROI, then target number
            number = (here + 1).astype("int32")
            code = np.asarray(s.class_code)[here].astype("int32")
            ends = np.searchsorted(roi[here], np.arange(counts[p]), side="right").astype("int32")
            starts = np.r_[0, ends[:-1]]
            ps = segmentation[f"PlaneSegmentation{p}"]
            # Per-ROI arrays with index=True: hdmf refuses an explicit index over empty data (a plane with no target).
            ps.add_column("photostim_targets", "Imaging-day photostim target numbers of this ROI (rows of processing/photostim/target_selection, 1-based), ascending; empty: not selected. A ROI selected for two classes has two targets.", data=[number[a:b] for a, b in zip(starts, ends)], index=True)
            ps.add_column("photostim_target_classes", "Class codes of those targets, in the same order (processing/photostim/target_selection.class_label); empty: not selected.", data=[code[a:b] for a, b in zip(starts, ends)], index=True)
            self._written[f"processing/ophys/ImageSegmentation/PlaneSegmentation{p}"] = {
                "photostim_targets": number, "photostim_targets_index": ends, "photostim_target_classes": code, "photostim_target_classes_index": ends,
            }
        columns = {
            "target": np.arange(1, plane.size + 1, dtype="int32"), "plane": plane.astype("int32"), "roi": roi.astype("int32"),
            "roi_global": np.asarray(s.roi_global, dtype="int32"), "class_code": np.asarray(s.class_code, dtype="int32"),
            "class_label": np.array([CLASS_LABELS.get(int(c), "unknown") for c in s.class_code], dtype=object),
            "x_um": np.asarray(s.x_um, dtype="float64"), "y_um": np.asarray(s.y_um, dtype="float64"), "z_um": np.asarray(s.z_um, dtype="float64"),
        }
        module = nwb.create_processing_module("photostim", "The ROIs selected on this imaging day as photostimulation targets for a later stimulation session.")
        module.add(_columns_table("target_selection", "One row per selected target, in the selection's order (imaging-day target number). The stimulation-day file's processing/photostim/targets.imaging_day_target points at these rows.", [(k, _DESCRIPTIONS[f"selection.{k}"], v) for k, v in columns.items()]))
        rows = [("stimulation_sessions", ", ".join(s.stimulation_sessions), "Sessions that stimulated these targets."),
                ("classes", "; ".join(f"{k}: {v}" for k, v in CLASS_LABELS.items()), "Class codes, from the lab's selection scripts (the 2023-06-28 inline version; the later step5 function wasn't available to check).")]
        rows += [(f"source{k}", f"{x['file']} (sha256 {x['sha256']})", f"{x['role']}: {x['rule']}") for k, x in enumerate(s.sources)]
        module.add(_rows(rows))
        self._written["processing/photostim/target_selection"] = columns

    def verify(self, file, prepared):
        from .verify import RoundTripError

        for path, columns in self._written.items():
            for key, expected in columns.items():
                stored = file[f"{path}/{key}"]
                stored = stored.asstr()[()] if stored.dtype.kind == "O" else stored[()]
                expected = np.asarray(expected)
                if stored.shape != expected.shape or not np.array_equal(stored, expected):
                    raise RoundTripError(f"{path}: {key} differs from what was computed")

    def report(self):
        s = self.selection
        rois = {(int(p), int(r)) for p, r in zip(s.plane, s.roi)}
        return {"photostim_selection": dict(targets=int(len(s.plane)), rois=len(rois))}


_DESCRIPTIONS = {
    "stimulus_groups": "ScanImage's photostim ROI groups, from the Artist tag of the acquisition's first TIFF: row k is the stimulus that sequence value k + 1 triggers.",
    "number": "Photostim group number, as in the sequence.",
    "group_name": "Group name.",
    "function": "point: stimulates one or more SLM targets; otherwise the stimulus function (park moves the beam away and stimulates nothing).",
    "x_um": "Target x, micrometres from the field centre: the SLM pattern's scan angle times SI.objectiveResolution. NaN unless one point.",
    "y_um": "Target y, micrometres, as x_um.",
    "z_um": "Target z, micrometres, as in the SLM pattern (the imaging planes' z).",
    "n_points": "SLM points in the group.",
    "power_percent": "Beam power of the point stimulus, percent of the stim Pockels cell's range, as set in ScanImage.",
    "duration_s": "Duration of the point stimulus, seconds.",
    "repetitions": "Repetitions of the point stimulus per trigger.",
    "pause_s": "Pause stimuli before the point (galvo travel), seconds.",
    "park_s": "Park stimuli, seconds.",
    "nominal_power_mw": "power_percent times the rig script's power out of the objective at full power, divided by 100: a nominal mW, not a measurement. NaN when no such value was given.",
    "sequence": "SI.hPhotostim.sequenceSelectedStimuli from the Software tag, one entry per photostim trigger (one per frame), and the frame that delivered each.",
    "stimulus": "Photostim group number (row number + 1 of stimulus_groups).",
    "park": "Whether the entry names a group that stimulates nothing.",
    "delivered_frames": "0-based rows of the acquisition's scanimage_frames table that delivered this entry, in time order: one per pass through the sequence (a restart starts a new pass); empty: never delivered (parked, or not reached).",
    "sequence_pass": "0 until the sequence's first restart, then 1, and so on (provenance: task.restarts or notask.restarts).",
    "photostim_presentations": "One row per stimulated (gated) frame: which target was stimulated, when. The rule is in processing/photostim/provenance.",
    "start_time": "The gated frame's time, seconds.",
    "stop_time": "The next frame's time, seconds: the stimulus is somewhere in between.",
    "frame": "0-based row of processing/ophys/scanimage_frames.",
    "plane": "0-based plane being imaged during the frame.",
    "sequence_index": "0-based entry of the planned sequence it delivered.",
    "gating_mean": "Channel 2 page mean of the frame.",
    "target": "Row of processing/photostim/targets stimulated (stimulus - 1).",
    "reference_gated": "Whether the reference record (processing/photostim/provenance *.reference.source) also marks this frame as stimulated.",
    "reference_target": "The stimulus the reference record gives this frame; 0: none.",
    "targets": "One row per photostim target, in rig order (row k is stimulus k + 1): where it was aimed, which imaging-day ROI it was chosen as, and which stimulation-day ROIs are near it. Sources and rules: processing/photostim/provenance.",
    "header_x_um": "x_um of the same group in the ScanImage header (stimulus_groups); equals x_um to 1 nm.",
    "header_y_um": "y_um in the ScanImage header.",
    "header_z_um": "z_um in the ScanImage header.",
    "imaging_day_target": "1-based row of the imaging-day selection (the imaging-day file's processing/photostim/target_selection).",
    "imaging_day_plane": "0-based plane of the imaging-day ROI.",
    "imaging_day_roi": "0-based row of PlaneSegmentation<imaging_day_plane> in the imaging-day file.",
    "imaging_day_roi_global": "1-based ROI number across planes in the lab's imaging-day files.",
    "class_code": "Target class code from the imaging-day selection.",
    "class_label": "What class_code means.",
    "imaging_day_session": "The imaging-day session.",
    "imaging_day_nwb_identifier": "identifier of the imaging-day NWB file.",
    "imaging_day_file": "Name of the imaging-day NWB file.",
    "stim_day_pixel_x": "Target x on this day's images, pixels, 1-based as in the lab's files (pattern_pix).",
    "stim_day_pixel_y": "Target y, pixels, 1-based.",
    "stim_day_plane": "0-based plane of the target on this day.",
    "n_candidate_rois": "Stimulation-day ROIs matched to the target (target_rois_plane* rows).",
    "target_rois": "Stimulation-day ROIs of plane {plane} near a target, from the lab's matcher (findnearest_suite2p_rois_3.m): the ten same-plane ROIs nearest the target's pixel position, scored by mask overlap with a ~15 um disk, keeping positive scores at least 20% of the best. A geometric candidate, not a measured response.",
    "target_rois.target": "Row of processing/photostim/targets.",
    "target_rois.rank": "0-based rank of this ROI among the target's candidates, by overlap.",
    "target_rois.overlap": "Overlap score.",
    "target_rois.roi": "Row of processing/ophys/ImageSegmentation/PlaneSegmentation{plane}.",
    "selection.target": "Imaging-day target number (1-based row).",
    "selection.plane": "0-based plane.",
    "selection.roi": "0-based row of PlaneSegmentation<plane>.",
    "selection.roi_global": "1-based ROI number across planes in the lab's files.",
    "selection.class_code": "Target class code.",
    "selection.class_label": "What class_code means.",
    "selection.x_um": "Target x, micrometres from the field centre, as the selection computed it from the ROI's centre.",
    "selection.y_um": "Target y, micrometres.",
    "selection.z_um": "Target z, micrometres.",
}
