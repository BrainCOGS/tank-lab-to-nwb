"""A OneBox with no digital word, as on Ryan Cho's rig: trial and iteration TTLs on analog XA1 and XA2.

The lines are found from the meta file (or named), decoded by u19_alignment, and the behavior goes onto each probe's
clock through the 1 Hz sync-wave fit. Synthetic files only.
"""

import numpy as np
import probeinterface
import pytest
from pynwb import NWBHDF5IO

from tank_lab_to_nwb.ephys import spikeglx as sg
from tank_lab_to_nwb.ephys.convert_session import behavior_lines_of, convert, session_parser
from tank_lab_to_nwb.ephys.session import BehaviorLines, SessionSyncError, build_session_sync, read_behavior_lines
from tests.synthetic_ephys import DATA, imec_files, iteration_schedule, phy_folder, write_spikeglx
from tests.test_ephys_convert import IMEC_RATE, _log

OBX_RATE = 30303.0303
SLOPE, INTERCEPT = 1 + 4e-6, 2.5  # OneBox seconds = SLOPE * elapsed + INTERCEPT
PROBE_DRIFT = -10e-6
HIGH, LOW = int(4.8 / 5 * 32768), int(0.04 / 5 * 32768)  # a 4.8 V TTL, 40 mV between pulses
LEAD = 141  # samples: Ryan's first iteration pulse can come 4.65 ms before its trial pulse (LOG.md I8)


def onebox_meta(n_xa=3, n_words=0, first_sample=0):
    names = [f"(XA{i};{i}:{i})" for i in range(n_xa)] + [f"(XD{i};{n_xa + i}:{n_xa + i})" for i in range(n_words)]
    names.append(f"(SY0;{n_xa + n_words}:{n_xa + n_words})")
    return {
        "acqXaDwSy": f"{n_xa},{n_words},1",
        "fileCreateTime": "2026-01-21T14:39:55",
        "fileName": "D:/run_g0/run_g0_t0.obx0.obx.bin",
        "firstSample": str(first_sample),
        "imDatObx_slot": "20",
        "obAiRangeMax": "5",
        "obAiRangeMin": "-5",
        "obMaxInt": "32768",
        "obSampRate": repr(OBX_RATE),
        "snsSaveChanSubset": "all",
        "snsXaDwSy": f"{n_xa},{n_words},1",
        "typeThis": "obx",
        "~snsChanMap": f"({n_xa},{n_words},1)" + "".join(names),
    }


def onebox_pulses(schedule, n_samples, lead_trial=1):
    """XA1 (trial) and XA2 (iteration) traces, one pulse per trial and per iteration, and their true rises.

    The first iteration pulse of `lead_trial` comes LEAD samples before its trial pulse.
    """
    trial, iteration = np.full(n_samples, LOW, np.int16), np.full(n_samples, LOW, np.int16)
    trial_rises, iteration_rises = [], []
    for t, (start, times) in enumerate(schedule):
        at = np.ceil((SLOPE * (start + times.astype("float64")) + INTERCEPT) * OBX_RATE).astype(np.int64)
        trial_rises.append(at[0])
        trial[at[0] : at[0] + int(0.0057 * OBX_RATE)] = HIGH
        if t == lead_trial:
            at = at.copy()
            at[0] -= LEAD
        for sample in at:
            iteration[sample : sample + int(0.0026 * OBX_RATE)] = HIGH
        iteration_rises.append(at)
    return trial, iteration, np.array(trial_rises), iteration_rises


@pytest.fixture
def onebox(tmp_path, monkeypatch):
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    schedule = iteration_schedule(n_trials=4, iterations=(60, 90), period=0.016, gap=0.8)
    duration = schedule[-1][0] + float(schedule[-1][1][-1]) + 3.0
    n_obx = int((SLOPE * duration + INTERCEPT + 2) * OBX_RATE)
    trial, iteration, trial_rises, iteration_rises = onebox_pulses(schedule, n_obx)
    obx_seconds = np.arange(n_obx) / OBX_RATE
    sy = (((obx_seconds - 0.3) % 1.0) < 0.5).astype(np.int16) << 6
    analog = (((np.arange(n_obx) * 7) % 2001) + 8000).astype(np.int16)  # XA0: an analog signal that isn't a TTL
    raw = tmp_path / "raw" / "run_g0"
    write_spikeglx(raw, "run_g0_t0.obx0.obx", [analog, trial, iteration, sy], onebox_meta())
    n_ap = int(duration * IMEC_RATE)
    # probe seconds = (OneBox seconds - 0.03) * (1 + drift): the probe file starts 30 ms after the OneBox's.
    sync_seconds = 0.03 + (np.arange(n_ap) / IMEC_RATE) / (1 + PROBE_DRIFT)
    imec_files(
        raw,
        0,
        n_samples=n_ap,
        sync=((((sync_seconds - 0.3) % 1.0) < 0.5).astype(np.int16) << 6),
        first_sample=int(0.03 * IMEC_RATE),
        rate=IMEC_RATE,
    )
    sorter, trains, _ = phy_folder(tmp_path / "processed" / "kilosort4_jf_rerun", n_samples=n_ap - 10, rate=30000.0)
    probe = probeinterface.read_spikeglx(DATA / "np1.ap.meta")
    np.save(sorter / "channel_map.npy", np.arange(8, dtype=np.int32))
    np.save(sorter / "channel_positions.npy", probe.contact_positions[:8] + [11.0, 0.0])
    return dict(
        schedule=schedule,
        log=_log(schedule),
        raw=raw,
        sorter=sorter,
        trains=trains,
        tmp=tmp_path,
        trial=trial,
        iteration=iteration,
        trial_rises=trial_rises,
        iteration_rises=iteration_rises,
        obx=raw / "run_g0_t0.obx0.obx.bin",
    )


def test_analog_lines_are_found_from_the_meta(onebox):
    stream = sg.open_stream(onebox["obx"])
    trial, iteration, word, how = read_behavior_lines(stream)
    assert word is None
    assert (how["source"], how["trial"], how["iteration"], how["threshold_volts"]) == ("analog", "XA1", "XA2", 2.5)
    assert "snsXaDwSy=3,0,1" in how["chosen"]
    assert np.array_equal(trial, (onebox["trial"] > 16384).astype(np.uint8))
    assert np.array_equal(sg.rising_edges(trial), onebox["trial_rises"])
    assert np.array_equal(sg.rising_edges(iteration), np.sort(np.concatenate(onebox["iteration_rises"])))


def test_analog_lines_can_be_named(onebox):
    stream = sg.open_stream(onebox["obx"])
    # Swapped on purpose: the named channels are read, whatever they hold.
    trial, iteration, _, how = read_behavior_lines(stream, dict(channels=(2, 1), threshold_volts=1.0))
    assert (how["trial"], how["iteration"], how["threshold_volts"]) == ("XA2", "XA1", 1.0)
    assert how["chosen"].endswith("; channels asked for; threshold asked for")
    assert np.array_equal(sg.rising_edges(iteration), onebox["trial_rises"])
    # XA0 sits at 1.2-1.5 V: above a 1 V threshold the whole time, so it has no rise.
    trial, _, _, _ = read_behavior_lines(stream, BehaviorLines("analog", (0, 2), 1.0))
    assert sg.rising_edges(trial).size == 0


@pytest.mark.parametrize(
    "lines, error",
    [
        (dict(source="digital"), "no digital word saved"),
        (dict(channels=(1, 3)), "no XA3"),
        (dict(threshold_volts=5.0), "between 0 and obAiRangeMax"),
        (dict(source="xd"), "must be one of"),
        (dict(channels=(1, 1)), "two distinct"),
        (dict(source="digital", threshold_volts=2.0), "only applies to analog"),
    ],
)
def test_impossible_lines_are_refused(onebox, lines, error):
    with pytest.raises(ValueError, match=error):
        read_behavior_lines(sg.open_stream(onebox["obx"]), lines)


def test_digital_onebox_still_takes_the_busier_bit_as_iteration(tmp_path, monkeypatch):
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    n = 3000
    trial = np.zeros(n, dtype=np.int16)
    trial[100:300] = 1
    iteration = (np.arange(n) // 30 % 2).astype(np.int16)
    path = write_spikeglx(
        tmp_path / "run_g0",
        "run_g0_t0.obx0.obx",
        [np.zeros(n, np.int16), (trial << 1) | iteration, np.zeros(n, np.int16)],
        onebox_meta(n_xa=1, n_words=1),
    )
    got_trial, got_iteration, word, how = read_behavior_lines(sg.open_stream(path))
    assert np.array_equal(got_trial, trial) and np.array_equal(got_iteration, iteration)
    assert (how["source"], how["trial"], how["iteration"]) == ("digital", "XD0 bit 1", "XD0 bit 0")
    assert word is not None


def test_the_line_names_hold_when_the_lines_end_a_sample_before_the_word(tmp_path, monkeypatch):
    # rate * fileTimeSecs can round to just under the sample count, which leaves the last sample out of the lines.
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    n = 3000
    trial = np.zeros(n, dtype=np.int16)
    trial[100:300] = 1
    iteration = (np.arange(n) // 30 % 2).astype(np.int16)
    path = write_spikeglx(
        tmp_path / "run_g0",
        "run_g0_t0.obx0.obx",
        [np.zeros(n, np.int16), (iteration << 1) | trial, np.zeros(n, np.int16)],
        onebox_meta(n_xa=1, n_words=1),
    )
    stream = sg.open_stream(path)
    stream.meta["fileTimeSecs"] = (n - 1e-6) / stream.rate
    got_trial, _, _, how = read_behavior_lines(stream)
    assert got_trial.size == n - 1
    assert (how["trial"], how["iteration"]) == ("XD0 bit 0", "XD0 bit 1")


def test_onebox_iterations_take_their_pulses_and_map_to_the_probe(onebox):
    sync = build_session_sync(onebox["raw"], onebox["log"], file="log.mat")
    assert (sync.pipeline.regular_sync_status, sync.pipeline.mode, sync.vectors) == (1, "pulse_signal", "regular")
    assert sync.lines["source"] == "analog"
    # Every logged iteration is timed, the early first pulse of trial 2 included (the 4 ms window lost it, I8).
    assert [np.size(v) for v in sync.iteration_idx_vector] == [t.size for _, t in onebox["schedule"]]
    for t, (edges, truth) in enumerate(zip(sync.edges, onebox["iteration_rises"], strict=True)):
        # Every iteration at its own pulse, iteration 1 too; the pipeline's index keeps the trial pulse for it.
        assert np.array_equal(edges, truth)
        assert sync.iteration_idx_vector[t][0] == onebox["trial_rises"][t] - 1
    flat_edges = np.concatenate(sync.edges)
    obx_seconds = (flat_edges - 0.5) / OBX_RATE
    np.testing.assert_allclose(np.concatenate(sync.iteration_seconds) - sync.clock.shift, obx_seconds, atol=1e-9)
    # On the probe's own clock, through the inverse of its sync map: within one sample of this low-rate probe, whose
    # sync edges all fall at nearly the same phase of its samples, so their quantization doesn't average out.
    on_probe = np.concatenate(sync.iteration_seconds_on_probe("imec0"))
    np.testing.assert_allclose(on_probe, (obx_seconds - 0.03) * (1 + PROBE_DRIFT), atol=1 / IMEC_RATE)
    assert sync.clock.probes["imec0"].residual_us["max"] < 60


def test_onebox_session_converts_with_its_lines_recorded(onebox, monkeypatch):
    import tank_lab_to_nwb.ephys.convert_session as cs

    real = cs.build_session_sync
    monkeypatch.setattr(cs, "build_session_sync", lambda raw, log, **kw: real(raw, onebox["log"], file="log.mat", **kw))
    path = convert(
        onebox["tmp"] / "log.mat",
        onebox["raw"],
        onebox["tmp"] / "out",
        {"imec0": onebox["sorter"]},
        raw_bands=(),
        sync_edges=False,
    )
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwbfile = io.read()
        alignment = nwbfile.processing["ecephys"]["ephys_sync_alignment"].to_dataframe().set_index("key")["value"]
        assert (
            alignment["lines.source"],
            alignment["lines.trial"],
            alignment["lines.iteration"],
            alignment["lines.threshold_volts"],
        ) == ("analog", "XA1", "XA2", "2.5")
        assert alignment["pipeline.mode"] == "pulse_signal"
        edges = nwbfile.processing["ecephys"]["ephys_iteration_edges"].to_dataframe()
        assert len(edges) == sum(t.size for _, t in onebox["schedule"])
        shift = float(alignment.get("shift_seconds", 0.0))
        np.testing.assert_allclose(
            edges["time_on_imec0"], (edges["time"] - shift - 0.03) * (1 + PROBE_DRIFT), atol=1 / IMEC_RATE
        )
        assert len(nwbfile.units) == len(onebox["trains"])


def test_the_command_line_names_the_lines():
    arguments = session_parser().parse_args(
        [
            "log.mat",
            "raw",
            "out",
            "imec0=ks",
            "--line-source",
            "analog",
            "--line-channels",
            "2",
            "1",
            "--ttl-threshold-volts",
            "1.5",
        ]
    )
    assert behavior_lines_of(arguments) == dict(source="analog", channels=(2, 1), threshold_volts=1.5)
    assert behavior_lines_of(session_parser().parse_args(["log.mat", "raw", "out", "imec0=ks"])) is None


def test_a_onebox_read_as_digital_is_refused(onebox):
    with pytest.raises(sg.SpikeGLXError, match="no digital word saved"):
        build_session_sync(onebox["raw"], onebox["log"], file="log.mat", behavior_lines=dict(source="digital"))
    # A trial line with no pulse (a flat input, as on 2026-01-15, when none of the XA inputs was connected) is named.
    with pytest.raises(SessionSyncError, match=r"trial line \(XA0\) has no pulse at all"):
        build_session_sync(onebox["raw"], onebox["log"], file="log.mat", behavior_lines=dict(channels=(0, 2)))
