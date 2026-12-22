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


def deliver(gating_means, planned, park):
    """Each gated frame, in order, takes the next unparked entry of the planned sequence."""
    frames = np.flatnonzero(np.asarray(gating_means) < GATING_THRESHOLD)
    planned = np.asarray(planned, dtype="int64")
    unparked = np.flatnonzero(~np.isin(planned, sorted(park)))
    if frames.size > unparked.size:
        raise PhotostimError(f"{frames.size} gated frames but only {unparked.size} unparked entries in the planned sequence")
    index = unparked[: frames.size]
    return Delivery(frames=frames, sequence_index=index, stimulus=planned[index])


def epoch_datetime(text):
    """ScanImage's `epoch` header value, `[Y M D h m s.sss]`, as a naive datetime on the acquisition PC's clock."""
    parts = text.strip().strip("[]").split()
    if len(parts) != 6:
        raise PhotostimError(f"epoch {text!r} isn't [Y M D h m s]")
    year, month, day, hour, minute = (int(float(part)) for part in parts[:5])
    return datetime(year, month, day, hour, minute) + timedelta(seconds=float(parts[5]))


