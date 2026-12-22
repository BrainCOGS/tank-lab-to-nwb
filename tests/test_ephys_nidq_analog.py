"""A NIDQ with everything on analog inputs, as on Ryan Cho's Rig1: the 1 Hz sync on XA0 (syncNiChanType=1), the trial
and iteration TTLs on XA1 and XA2, and a digital word that stays at 0.

The sync edges are found at the meta's syncNiThresh, the behavior lines are read when named analog, and the behavior goes
onto each probe's clock through the sync-wave fit. Synthetic files only.
"""

import numpy as np
import probeinterface
import pytest

from tank_lab_to_nwb.ephys import spikeglx as sg
from tank_lab_to_nwb.ephys.session import SessionSyncError, build_session_sync, read_behavior_lines
from tests.synthetic_ephys import DATA, imec_files, iteration_schedule, nidq_meta, phy_folder, write_spikeglx
from tests.test_ephys_convert import IMEC_RATE, _log

NI_RATE = 10593.2
SLOPE, INTERCEPT = 1 + 4e-6, 2.5  # NIDQ seconds = SLOPE * elapsed + INTERCEPT
PROBE_DRIFT = -5e-6
HIGH, LOW = int(4.85 / 5 * 32768), int(0.02 / 5 * 32768)
SYNC_PHASE = 0.3


def analog_nidq_meta(n_xa=8, first_sample=0):
    """The keys of Ryan's Rig1 NIDQ meta (2026): 8 analog inputs and one digital word, the sync wave on XA0."""
    meta = nidq_meta(rate=NI_RATE, first_sample=first_sample)
    names = "".join(f"(XA{i};{i}:{i})" for i in range(n_xa)) + f"(XD0;{n_xa}:{n_xa})"
    meta.update({
        "acqMnMaXaDw": f"0,0,{n_xa},1", "snsMnMaXaDw": f"0,0,{n_xa},1", "niXAChans1": f"0:{n_xa - 1}", "niMaxInt": "32768",
        "syncNiChan": "0", "syncNiChanType": "1", "syncNiThresh": "1.1", "fileCreateTime": "2026-01-26T09:23:50",
        "~snsChanMap": f"(0,0,32,{n_xa},1)" + names,
    })
    return meta


def sync_wave(n_samples, rate):
    """XA0: the 1 Hz sync wave, high (5 V) for the first half of each second after SYNC_PHASE, as int16 counts."""
    high = ((np.arange(n_samples) / rate - SYNC_PHASE) % 1.0) < 0.5
    return np.where(high, 32767, 0).astype(np.int16)


def analog_pulses(schedule, n_samples):
    """XA1 (trial) and XA2 (iteration): one pulse per trial and per iteration, and their true rises."""
    trial, iteration = np.full(n_samples, LOW, np.int16), np.full(n_samples, LOW, np.int16)
    trial_rises, iteration_rises = [], []
    for start, times in schedule:
        at = np.ceil((SLOPE * (start + times.astype("float64")) + INTERCEPT) * NI_RATE).astype(np.int64)
        trial_rises.append(at[0])
        trial[at[0] : at[0] + int(0.0057 * NI_RATE)] = HIGH
        for sample in at:
            iteration[sample : sample + int(0.0026 * NI_RATE)] = HIGH
        iteration_rises.append(at)
    return trial, iteration, np.array(trial_rises), iteration_rises


@pytest.fixture
def rig1(tmp_path, monkeypatch):
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    schedule = iteration_schedule(n_trials=4, iterations=(60, 90), period=0.016, gap=0.8)
    duration = schedule[-1][0] + float(schedule[-1][1][-1]) + 3.0
    n_ni = int((SLOPE * duration + INTERCEPT + 2) * NI_RATE)
    trial, iteration, trial_rises, iteration_rises = analog_pulses(schedule, n_ni)
    laser = np.full(n_ni, LOW, np.int16)
    columns = [sync_wave(n_ni, NI_RATE), trial, iteration] + [laser] * 5 + [np.zeros(n_ni, np.int16)]
    raw = tmp_path / "raw" / "run_g0"
    write_spikeglx(raw, "run_g0_t0.nidq", columns, analog_nidq_meta())
    n_ap = int(duration * IMEC_RATE)
    # probe seconds = (NIDQ seconds - 0.03) * (1 + drift): the probe file starts 30 ms after the NIDQ's.
    sync_seconds = 0.03 + (np.arange(n_ap) / IMEC_RATE) / (1 + PROBE_DRIFT)
    imec_files(raw, 0, n_samples=n_ap, sync=((((sync_seconds - SYNC_PHASE) % 1.0) < 0.5).astype(np.int16) << 6), first_sample=int(0.03 * IMEC_RATE), rate=IMEC_RATE)
    sorter, trains, _ = phy_folder(tmp_path / "processed" / "kilosort4_jf_rerun", n_samples=n_ap - 10, rate=30000.0)
    probe = probeinterface.read_spikeglx(DATA / "np1.ap.meta")
    np.save(sorter / "channel_map.npy", np.arange(8, dtype=np.int32))
    np.save(sorter / "channel_positions.npy", probe.contact_positions[:8] + [11.0, 0.0])
    return dict(schedule=schedule, log=_log(schedule), raw=raw, sorter=sorter, trains=trains, tmp=tmp_path, trial=trial, trial_rises=trial_rises, iteration_rises=iteration_rises, nidq=raw / "run_g0_t0.nidq.bin", n=n_ni)


def test_analog_sync_wave_is_read_at_the_meta_threshold(rig1):
    stream = sg.open_stream(rig1["nidq"])
    expected = np.flatnonzero(np.diff((((np.arange(rig1["n"]) / NI_RATE - SYNC_PHASE) % 1.0) < 0.5).astype(np.int8)) == 1) + 1
    assert np.array_equal(sg.sync_edges(stream), expected)
    windows = sg.sampling_windows(stream, every_seconds=3)
    assert set(sg.sync_edges(stream, windows)) <= set(expected)


@pytest.mark.parametrize(
    "change, error",
    [
        ({"syncNiChan": "8"}, "no XA8"),
        ({"syncNiThresh": "6"}, "between 0 and niAiRangeMax"),
        ({"snsSaveChanSubset": "0:2,8"}, "saved channel subset"),
    ],
)
def test_impossible_analog_sync_is_refused(rig1, change, error):
    meta = rig1["nidq"].with_suffix(".meta")
    text = meta.read_text()
    for key, value in change.items():
        text = "".join(f"{key}={value}\n" if line.startswith(f"{key}=") else line + "\n" for line in text.splitlines())
    meta.write_text(text)
    with pytest.raises(sg.SpikeGLXError, match=error):
        sg.sync_edges(sg.open_stream(rig1["nidq"]))


def test_nidq_analog_lines_are_read_when_named(rig1):
    stream = sg.open_stream(rig1["nidq"])
    trial, iteration, word, how = read_behavior_lines(stream, dict(source="analog"))
    assert word is None
    assert (how["source"], how["trial"], how["iteration"], how["threshold_volts"]) == ("analog", "XA1", "XA2", 2.5)
    assert np.array_equal(trial, (rig1["trial"] > 16384).astype(np.uint8))
    assert np.array_equal(sg.rising_edges(iteration), np.sort(np.concatenate(rig1["iteration_rises"])))


def test_nidq_lines_stay_digital_by_default_and_say_what_to_name(rig1):
    # U19's choice for a NIDQ is digital bits 1 and 2; here they are flat, and the error says how to read the analog ones.
    with pytest.raises(SessionSyncError, match=r"no pulse at all.*--line-source analog"):
        build_session_sync(rig1["raw"], rig1["log"], file="log.mat")


def test_rig1_iterations_take_their_pulses_and_map_to_the_probe(rig1):
    sync = build_session_sync(rig1["raw"], rig1["log"], file="log.mat", behavior_lines=dict(source="analog"))
    assert (sync.pipeline.regular_sync_status, sync.pipeline.mode, sync.vectors) == (1, "pulse_signal", "regular")
    for edges, truth in zip(sync.edges, rig1["iteration_rises"], strict=True):
        assert np.array_equal(edges, truth)
    ni_seconds = (np.concatenate(sync.edges) - 0.5) / NI_RATE
    np.testing.assert_allclose(np.concatenate(sync.iteration_seconds) - sync.clock.shift, ni_seconds, atol=1e-9)
    on_probe = np.concatenate(sync.iteration_seconds_on_probe("imec0"))
    np.testing.assert_allclose(on_probe, (ni_seconds - 0.03) * (1 + PROBE_DRIFT), atol=1 / IMEC_RATE)
    assert sync.clock.probes["imec0"].residual_us["max"] < 120
