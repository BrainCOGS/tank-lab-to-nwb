"""The raw-voltage check on a sorting that doesn't name its input: right pairs pass, wrong ones don't."""

import json

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from tank_lab_to_nwb.ephys.convert import SampleOriginError
from tank_lab_to_nwb.ephys.convert_session import convert
from tank_lab_to_nwb.ephys.raw_evidence import AT_ZERO, judge, raw_evidence, window_starts
from tests.test_ephys_convert import named_log, session  # noqa: F401

RATE = 3000.0


def _sorting(n_samples, n_units=12, n_channels=16, per_second=4.0, seed=0, templates=61):
    """(spike samples, templates of each, templates.npy): one trough per unit at template sample 20."""
    rng = np.random.default_rng(seed)
    shapes = np.zeros((n_units, templates, n_channels), dtype=np.float32)
    t = np.arange(templates)
    for unit in range(n_units):
        shapes[unit, :, unit % n_channels] = -np.exp(-(((t - 20) / 2.0) ** 2)) + 0.4 * np.exp(-(((t - 27) / 4.0) ** 2))
    n = int(n_samples / RATE * per_second)
    samples = np.concatenate([np.sort(rng.choice(np.arange(100, n_samples - 100), n, replace=False)) for _ in range(n_units)])
    names = np.repeat(np.arange(n_units), n)
    order = np.argsort(samples, kind="stable")
    return samples[order], names[order], shapes


def _voltage(n_samples, samples, names, shapes, size=60.0, noise=20.0, seed=1):
    raw = np.random.default_rng(seed).normal(0, noise, (n_samples, shapes.shape[2] + 1)).astype(np.float32)
    for at, unit in zip(samples, names):
        raw[at - 20 : at + shapes.shape[1] - 20, :-1] += size * shapes[unit]
    return np.round(raw).astype(np.int16)


@pytest.fixture(scope="module")
def recording():
    n = 600_000
    samples, names, shapes = _sorting(n)
    return n, _voltage(n, samples, names, shapes), samples, names, shapes


def _judge(recording, samples=None, names=None, shift=0):
    n, raw, own, own_names, shapes = recording
    return judge(raw_evidence(raw, n, RATE, own if samples is None else samples, own_names if names is None else names, shapes, np.arange(16), 16, shift))


def test_the_right_recording_passes_in_every_window(recording):
    verdict = _judge(recording)
    assert verdict.holds and len(verdict.windows) == 5
    assert all(w.found == w.units == 12 and w.lag == 0 for w in verdict.windows)


@pytest.mark.parametrize("shift", [AT_ZERO + 1, 20, -20, 5000, -100_000])
def test_a_moved_sample_0_is_caught(recording, shift):
    verdict = _judge(recording, shift=shift)
    assert not verdict.holds and len(verdict.problems) == 5
    if abs(shift) <= 20:
        assert all(w.lag == -shift for w in verdict.windows)


def test_another_sessions_spikes_are_caught(recording):
    samples, names, _ = _sorting(recording[0], seed=9)
    assert len(_judge(recording, samples, names).problems) == 5


def test_samples_missing_from_the_middle_are_caught_after_them(recording):
    samples = recording[2]
    verdict = _judge(recording, np.where(samples > 330_000, samples - 40, samples))
    assert [w.found == w.units for w in verdict.windows] == [True, True, True, False, False]
    assert not verdict.holds


def test_too_few_spikes_is_not_a_pass(recording):
    n, _, samples, names, _ = recording
    keep = samples < 0.6 * n
    verdict = _judge(recording, samples[keep], names[keep])
    assert not verdict.holds and "too few to tell" in verdict.problems[-1]


@pytest.mark.parametrize("n", [1_000, 60_000, 130_000_000])
def test_windows_stay_inside_the_file(n):
    starts, length = window_starts(n, 30000.0)
    assert len(starts) == 5 and starts[0] >= 0 and starts[-1] + length <= n and np.all(np.diff(starts) >= length)


def _unnamed_sorting(session, shift=0):  # noqa: F811
    """Replace the session's sorting by one whose files don't name its input, and put its spikes on the raw voltage."""
    sorter, ap = session["sorter"], next(session["raw"].glob("*_imec0/*.ap.bin"))
    samples, names, shapes = _sorting(session["n_ap"], n_units=12, n_channels=8, per_second=12.0)
    raw = np.fromfile(ap, dtype="<i2").reshape(-1, 385)
    raw[:, :8] = _voltage(session["n_ap"], samples, names, shapes)[:, :8]
    raw.tofile(ap)
    for name in ("kilosort4.log", "ops.npy", "temp_wh.dat"):
        (sorter / name).unlink(missing_ok=True)
    for table in sorter.glob("cluster_*.tsv"):
        table.unlink()
    (sorter / "kilosort_overview.fig").write_bytes(b"")
    for name in ("pc_features.npy", "template_features.npy", "pc_feature_ind.npy"):
        (sorter / name).unlink(missing_ok=True)
    keep = (samples + shift >= 0) & (samples + shift < session["n_ap"])
    np.save(sorter / "spike_times.npy", (samples[keep] + shift).astype(np.uint64))
    np.save(sorter / "spike_templates.npy", names[keep].astype(np.uint32))
    np.save(sorter / "spike_clusters.npy", names[keep].astype(np.int32))
    np.save(sorter / "amplitudes.npy", np.ones(int(keep.sum()), dtype=np.float32))
    np.save(sorter / "templates.npy", shapes)


def test_a_session_whose_sorting_names_no_input_converts_on_the_evidence(session, named_log):  # noqa: F811
    _unnamed_sorting(session)
    path = convert(named_log, session["raw"], session["tmp"] / "out", {"imec0": session["sorter"].parent}, raw_bands=())
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwbfile = io.read()
        table = nwbfile.processing["ecephys"]["raw_voltage_check_imec0"].to_dataframe()
        assert len(table) == 5 and (table.units_at_spike_times == table.units_tested).all()
        assert "Yes" in nwbfile.processing["ecephys"]["raw_voltage_check_imec0"].description
        assert "fit the raw voltage" in nwbfile.notes
    assert "raw voltage" in json.loads(path.with_suffix(".report.json").read_text())["probes"]["imec0"]["sample_origin_check"]
    with pytest.raises(SampleOriginError, match="nothing says which binary"):
        convert(named_log, session["raw"], session["tmp"] / "off", {"imec0": session["sorter"].parent}, raw_bands=(), raw_voltage_check=False)


def test_a_session_whose_only_sorting_fails_is_refused(session, named_log):  # noqa: F811
    _unnamed_sorting(session, shift=700)
    with pytest.raises(SampleOriginError, match="doesn't show it either"):
        convert(named_log, session["raw"], session["tmp"] / "out", {"imec0": session["sorter"].parent}, raw_bands=())
