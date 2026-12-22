"""Power per photostim target and its evidence, on made-up values."""

import numpy as np
import pytest

from tank_lab_to_nwb.imaging.laser_power import MEASURED, OTHER_DAY, SCRIPT_ONLY, LaserPower, LaserPowerError, PowerChange, Reading, no_record

PERCENTS = [12.5, 15.0, np.nan]


def reading(low=20.0, high=None, **changes):
    values = dict(low_mw=low, high_mw=low if high is None else high, quote="made-up words", source="notes.txt:3", when="2026-07-15, morning", before=True)
    values.update(changes)
    return Reading(**values)


def power(**changes):
    values = dict(target_mw=2.5, out_mw=20.0, source="prep_m0.m lines 3-4", grade=MEASURED, readings=(reading(),))
    values.update(changes)
    return LaserPower(**values)


def test_measured_power_uses_the_last_reading_before_the_acquisition_and_the_range_around_it():
    record = power(readings=(reading(24.0, superseded=True), reading(20.0, 22.0), reading(18.0, before=False)))
    assert record.measured_out_mw == 21.0
    assert record.measured_range_mw == (18.0, 22.0)
    columns = record.columns(PERCENTS)
    assert set(columns) == {"power_mw", "power_mw_low", "power_mw_high", "power_evidence"}
    np.testing.assert_allclose(columns["power_mw"], [2.625, 3.15, np.nan])
    np.testing.assert_allclose(columns["power_mw_low"], [2.25, 2.7, np.nan])
    np.testing.assert_allclose(columns["power_mw_high"], [2.75, 3.3, np.nan])
    assert list(columns["power_evidence"]) == [MEASURED] * 3


def test_a_reading_made_only_after_the_acquisition_is_used():
    assert power(readings=(reading(18.0, before=False), reading(17.0, before=False))).measured_out_mw == 18.0


@pytest.mark.parametrize("grade, readings", [(SCRIPT_ONLY, ()), (OTHER_DAY, (reading(30.0),))])
def test_without_a_reading_from_that_day_the_mw_stay_nominal(grade, readings):
    columns = power(grade=grade, readings=readings).columns(PERCENTS)
    assert set(columns) == {"nominal_power_mw", "power_evidence"}
    np.testing.assert_allclose(columns["nominal_power_mw"], [2.5, 3.0, np.nan])  # the script's value, never the other day's
    assert list(columns["power_evidence"]) == [grade] * 3


def test_no_record_gives_no_mw():
    columns = no_record(PERCENTS)
    assert np.isnan(columns["nominal_power_mw"]).all()
    assert list(columns["power_evidence"]) == ["none"] * 3


@pytest.mark.parametrize("changes, message", [
    (dict(readings=()), "needs a reading"),
    (dict(grade=OTHER_DAY, readings=()), "needs a reading"),
    (dict(grade=SCRIPT_ONLY), "script only"),
    (dict(grade="measured"), "isn't one of"),
    (dict(readings=(reading(quote=" "),)), "exact words"),
    (dict(readings=(reading(source=""),)), "exact words"),
    (dict(readings=(reading(21.0, 20.0),)), "positive range"),
    (dict(readings=(reading(superseded=True),)), "superseded"),
    (dict(source=""), "source"),
    (dict(change=PowerChange(4, 3.0, "")), "evidence"),
])
def test_a_grade_needs_its_evidence(changes, message):
    with pytest.raises(LaserPowerError, match=message):
        power(**changes)


def test_a_record_of_another_acquisition_is_refused():
    power().check([15.0, 12.5], (), "a.tif")
    with pytest.raises(LaserPowerError, match="not this acquisition's"):
        power(target_mw=3.0).check([15.0, 12.5], (), "a.tif")
    with pytest.raises(LaserPowerError, match="none"):
        power().check([], (), "a.tif")


def test_a_power_change_scales_the_presentations_from_its_restart_only():
    record = power(change=PowerChange(2, 3.0, "made-up record"))
    record.check([12.5], (2,), "a.tif")
    with pytest.raises(LaserPowerError, match="restart"):
        record.check([12.5], (3,), "a.tif")
    columns = record.presentation_columns([12.5, 15.0, 12.5, 15.0])
    np.testing.assert_allclose(columns["power_percent_in_use"], [12.5, 15.0, 15.0, 18.0])
    np.testing.assert_array_equal(columns["power_differs_from_header"], [False, False, True, True])
    assert power().presentation_columns([12.5]) == {}


def test_rows_quote_every_reading_and_say_what_was_not_used():
    rows = {key: (value, meaning) for key, value, meaning in power(readings=(reading(24.0, quote="24 mW", superseded=True), reading(20.0, 22.0, quote="20-22")), notes=(("wavelength", "1040 nm", "made up"),)).rows("task")}
    assert rows["task.power.reading0"][0] == '24 mW. "24 mW" (notes.txt:3)'
    assert "not used" in rows["task.power.reading0"][1]
    assert rows["task.power.reading1"][0] == '20 to 22 mW. "20-22" (notes.txt:3)'
    assert rows["task.power.measured_range_mw"][0] == "20 to 22"
    assert rows["task.power.wavelength"] == ("1040 nm", "made up")
    assert not any("measured" in key for key, *_ in power(grade=SCRIPT_ONLY, readings=()).rows("task"))
