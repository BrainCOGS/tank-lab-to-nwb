"""Photostimulation power in mW, with the evidence for it.

ScanImage stores a beam power in percent of the stim path's maximum. The mW per target follow from the power out of the
objective at 100% (with the same filters in the path), which isn't in the TIFF header: somebody reads it off a power
meter. This module keeps such readings with their exact words and place, and grades them against one acquisition's date and
stimulation path. Nobody supplies the grade: without a reading of the same date on the same path, the mW stay nominal.
Nothing here turns a rig script's number into a measurement.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np

MEASURED = "measured that day"
OTHER_DAY = "measured another day"
OTHER_PATH = "measured on another path"
SCRIPT_ONLY = "script only"
NO_VALUE = "none"
NOT_RECORDED = "not recorded"  # a path that starts with this is unknown, and matches no other


class LaserPowerError(ValueError):
    """The power records don't fit together or don't fit the header."""


@dataclass(frozen=True)
class Reading:
    """One power-meter reading out of the objective at 100% beam power."""

    low_mw: float  # the reading, or the lower end of the range written down
    high_mw: float
    quote: str  # the exact words
    source: str  # file and line
    date: date  # the day it was made
    path: str  # the stimulation path it was made on, named as in the LaserPower it belongs to
    before: bool  # made before the acquisition started
    time: str = ""  # time of day, or relative to the acquisition, as far as known
    superseded: bool = False  # a later reading, also before the acquisition, replaces it

    def __post_init__(self):
        if not (self.quote.strip() and self.source.strip() and self.path.strip()):
            raise LaserPowerError(f"a reading needs its exact words, its source and its path (or {NOT_RECORDED!r})")
        if type(self.date) is not date:
            raise LaserPowerError(f"a reading's date must be a datetime.date, not {self.date!r}")
        if not 0 < self.low_mw <= self.high_mw:
            raise LaserPowerError(f"reading {self.low_mw} to {self.high_mw} mW isn't a positive range")

    @property
    def middle_mw(self):
        return (self.low_mw + self.high_mw) / 2


@dataclass(frozen=True)
class PowerChange:
    """The targets' power changed when the sequence restarted, which the header (written at the start) doesn't show."""

    gated_frame: int  # 0-based, the restart where it changed
    target_mw: float  # intended power per target from then on
    evidence: str


@dataclass(frozen=True)
class LaserPower:
    """What is known about the power of one acquisition. `on` grades it for the acquisition's date."""

    target_mw: float  # intended power per target at the depth with the lowest percentage
    out_mw: float  # power out of the objective at 100% that the rig script divided by
    source: str  # where these two are
    path: str = NOT_RECORDED  # the stimulation path of the acquisition: what changes the power, such as filters
    readings: tuple = ()
    change: PowerChange | None = None
    notes: tuple = ()  # (name, value, meaning) rows to keep with it

    def __post_init__(self):
        if not (self.target_mw > 0 and self.out_mw > 0 and self.source and self.path.strip()):
            raise LaserPowerError(f"a power record needs a positive target_mw and out_mw, their source, and a path (or {NOT_RECORDED!r})")
        if self.readings and all(reading.superseded for reading in self.readings):
            raise LaserPowerError("every reading is superseded")
        if self.change is not None and not (self.change.target_mw > 0 and self.change.evidence.strip()):
            raise LaserPowerError("a power change needs a positive target_mw and its evidence")

    def on(self, day):
        """This record for an acquisition of `day`, the date in its TIFF header."""
        return AcquisitionPower(self, day)


@dataclass(frozen=True)
class AcquisitionPower:
    """A LaserPower and the date of the acquisition it is used for, which together give the grade and the columns."""

    record: LaserPower
    day: date

    def _why_not(self, reading):
        """Why a reading doesn't count for this acquisition, or None if it does."""
        if reading.date != self.day:
            return f"made on another day than the acquisition ({self.day}) and not used"
        if reading.path != self.record.path or reading.path.startswith(NOT_RECORDED):
            return f"made on another or an unknown path ({reading.path}) and not used"
        if reading.superseded:
            return "before the acquisition, replaced by a later reading and not used"
        return None

    @property
    def _used(self):
        return [reading for reading in self.record.readings if self._why_not(reading) is None]

    @property
    def grade(self):
        if not self.record.readings:
            return SCRIPT_ONLY
        if self._used:
            return MEASURED
        return OTHER_PATH if any(reading.date == self.day for reading in self.record.readings) else OTHER_DAY

    @property
    def measured(self):
        """Whether the mW values follow from a reading made that day on that path."""
        return self.grade == MEASURED

    @property
    def measured_out_mw(self):
        """The last reading before the acquisition, else the first after it (the middle of a range)."""
        before = [reading for reading in self._used if reading.before]
        return (before[-1] if before else self._used[0]).middle_mw

    @property
    def measured_range_mw(self):
        """Lowest and highest reading that applies to the acquisition."""
        return min(r.low_mw for r in self._used), max(r.high_mw for r in self._used)

    def check(self, percents, restarts, where):
        """Refuse a record that isn't this acquisition's: its lowest target percentage must be 100 * target_mw / out_mw."""
        percents, record = np.asarray(percents, dtype="float64"), self.record
        expected = 100 * record.target_mw / record.out_mw
        if percents.size == 0 or not np.isclose(percents.min(), expected, rtol=1e-6):
            found = f"{percents.min():g}% ({percents.min() * record.out_mw / 100:g} mW)" if percents.size else "none"
            raise LaserPowerError(f"{where}: the lowest target power in the header is {found}, not 100 * {record.target_mw:g} / {record.out_mw:g} = {expected:g}%. The power record is not this acquisition's.")
        if record.change is not None and record.change.gated_frame not in restarts:
            raise LaserPowerError(f"{where}: the power change at gated frame {record.change.gated_frame} isn't at a restart of the sequence ({list(restarts)})")

    def columns(self, percents):
        """mW columns for a table with a power_percent column."""
        percents = np.asarray(percents, dtype="float64")
        evidence = np.array([self.grade] * percents.size, dtype=object)
        if not self.measured:
            return {"nominal_power_mw": percents * (self.record.out_mw / 100), "power_evidence": evidence}
        low, high = self.measured_range_mw
        return {
            "power_mw": percents * (self.measured_out_mw / 100),
            "power_mw_low": percents * (low / 100),
            "power_mw_high": percents * (high / 100),
            "power_evidence": evidence,
        }

    def presentation_columns(self, percents):
        """Per presentation, only when the power changed during the acquisition: the percentage in use."""
        change = self.record.change
        if change is None:
            return {}
        percents = np.array(percents, dtype="float64")
        after = np.arange(percents.size) >= change.gated_frame
        percents[after] *= change.target_mw / self.record.target_mw
        return {"power_percent_in_use": percents, "power_differs_from_header": after}

    def rows(self, prefix):
        """Provenance rows: (key, value, meaning)."""
        name, record = f"{prefix}.power", self.record
        rows = [
            (f"{name}.evidence", self.grade, f"Grade of the power out of the objective: '{MEASURED}' (power_mw columns), '{OTHER_DAY}', '{OTHER_PATH}' or '{SCRIPT_ONLY}' (nominal_power_mw columns only). It follows from the acquisition's date in the TIFF header and the dates and paths of the readings."),
            (f"{name}.intended_target_mw", record.target_mw, "Intended power per target at the depth with the lowest percentage, mW, from the lab's rig script. The lab's scaling with depth is already in power_percent."),
            (f"{name}.script_out_of_objective_mw", record.out_mw, "Power out of the objective at 100% that the rig script used to turn mW into percent."),
            (f"{name}.script_source", record.source, "Where these two values are. The header's lowest target power_percent equals 100 * intended / out."),
            (f"{name}.filters", record.path, "What was in the stimulation path of this acquisition, such as neutral density filters. A reading counts only if it was made with the same."),
        ]
        if self.measured:
            low, high = self.measured_range_mw
            rows += [
                (f"{name}.measured_out_of_objective_mw", self.measured_out_mw, "Measured power out of the objective at 100%: the last reading before the acquisition (the middle, if a range was written down), else the first after it."),
                (f"{name}.measured_range_mw", f"{low:g} to {high:g}", "Lowest and highest reading that applies to this acquisition. It covers drift between readings, not the power meter's or the Pockels cell calibration's error; with a single reading the drift is unknown."),
            ]
        for k, reading in enumerate(record.readings):
            value = f"{reading.low_mw:g}" if reading.low_mw == reading.high_mw else f"{reading.low_mw:g} to {reading.high_mw:g}"
            when = f"{reading.date}, {reading.time}" if reading.time else f"{reading.date}"
            use = self._why_not(reading) or ("before the acquisition" if reading.before else "after the acquisition")
            rows.append((f"{name}.reading{k}", f'{value} mW. "{reading.quote}" ({reading.source})', f"Power-meter reading, {when}; {use}."))
        if (change := record.change) is not None:
            rows += [
                (f"{name}.change", f"from gated frame {change.gated_frame}: {change.target_mw:g} mW per target instead of {record.target_mw:g}", "INFERRED, not in the header: the targets' power changed when the sequence restarted. ScanImage writes the header at the start, so power_percent in stimulus_groups and targets is the power before it; see photostim_presentations.power_percent_in_use."),
                (f"{name}.change_evidence", change.evidence, "Why the power is taken to have changed there."),
            ]
        rows += [(f"{name}.{key}", value, meaning) for key, value, meaning in record.notes]
        return rows


def no_record(percents):
    """The columns when no power record was given."""
    percents = np.asarray(percents, dtype="float64")
    return {"nominal_power_mw": np.full(percents.size, np.nan), "power_evidence": np.array([NO_VALUE] * percents.size, dtype=object)}


# What the mW are: said once in the provenance, and in short in each column's description.
MEANING = (
    "Power under the objective aimed at one target while it is stimulated, not averaged over time. It is power_percent times the power "
    "out of the objective at 100%. ScanImage turns the percentage into a Pockels cell voltage through its calibration curve, after "
    "dividing by the modelled SLM diffraction efficiency of the target's position (up to 100% of the beam). So the mW rely on that "
    "curve and that efficiency map; the power at each target wasn't measured. Loss in the tissue isn't included; any scaling with "
    "depth the lab chose is already in power_percent."
)

DESCRIPTIONS = {
    "power_mw": "Power per target under the objective, mW: power_percent times the power out of the objective measured that day at 100%, divided by 100. See provenance: rule.power_mw and *.power.*.",
    "power_mw_low": "power_mw with the lowest reading that applies (drift between readings only).",
    "power_mw_high": "power_mw with the highest reading that applies.",
    "nominal_power_mw": "power_percent times the rig script's power out of the objective at 100%, divided by 100: a nominal mW, because no power-meter reading of that day and path was found. NaN when no such value was given.",
    "power_evidence": f"Evidence for the mW: '{MEASURED}', '{OTHER_DAY}', '{OTHER_PATH}', '{SCRIPT_ONLY}', or '{NO_VALUE}' when no value was given.",
    "power_percent_in_use": "Beam power of this presentation, percent: the header's power_percent, scaled from the restart where the power was changed (INFERRED; provenance *.power.change).",
    "power_differs_from_header": "Whether power_percent_in_use is the changed power, not the header's.",
}
