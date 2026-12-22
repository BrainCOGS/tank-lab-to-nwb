"""What Ryan Cho's sessions carry beside the behavior and the units: the laser gate on an analog input, the GLM-HMM
states fitted per trial, and his own (legacy) iteration times. Synthetic files only.

On his rigs the laser command is a plain level gate on XA3 (no pulse code): one pulse per laser trial, from about 12 ms
after the iLaserOn iteration to about 12 ms after iLaserOff, then 30 baseline pulses of 3 s every 10 s after the last
trial, whose rises laserTTLs.mat lists as sample / rate on the sync stream's own clock.
"""

import h5py
import numpy as np
import probeinterface
import pytest
import scipy.io

from tank_lab_to_nwb.ephys.companions import CompanionError, companions_of
from tank_lab_to_nwb.ephys.convert import build_ephys_nwbfile
from tank_lab_to_nwb.ephys.convert_session import companions_of_arguments, session_parser
from tank_lab_to_nwb.ephys.session import build_session_sync
from tests.synthetic_ephys import DATA, imec_files, iteration_schedule, phy_folder, write_spikeglx
from tests.test_ephys_convert import IMEC_RATE, _log
from tests.test_ephys_nidq_analog import INTERCEPT, LOW, NI_RATE, PROBE_DRIFT, SLOPE, SYNC_PHASE, analog_nidq_meta, analog_pulses, sync_wave

LASER = int(4.7 / 5 * 32768)


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("TANK_EPHYS_LINK_ROOT", str(tmp_path / "links"))
    schedule = iteration_schedule(n_trials=4, iterations=(60, 90), period=0.016, gap=0.8)
    end = SLOPE * (schedule[-1][0] + float(schedule[-1][1][-1])) + INTERCEPT  # NIDQ seconds of the last iteration
    duration = schedule[-1][0] + float(schedule[-1][1][-1]) + 4.0
    n_ni = int((SLOPE * duration + INTERCEPT + 2) * NI_RATE)
    trial, iteration, _, iteration_rises = analog_pulses(schedule, n_ni)
    # The laser: one trial pulse in trial 2 (iterations 10 to 40, 12 ms late), two baseline pulses, one short glitch.
    laser = np.full(n_ni, LOW, np.int16)
    on, off = iteration_rises[1][9] + int(0.012 * NI_RATE), iteration_rises[1][39] + int(0.012 * NI_RATE)
    pulses = [(on, off), (int((end + 0.5) * NI_RATE), int((end + 0.8) * NI_RATE)), (int((end + 1.5) * NI_RATE), int((end + 1.8) * NI_RATE)), (int((end + 2.5) * NI_RATE), int((end + 2.5) * NI_RATE) + 10)]
    for a, b in pulses:
        laser[a:b] = LASER
    copy = np.roll(laser, 7)
    columns = [sync_wave(n_ni, NI_RATE), trial, iteration, laser, copy, laser, laser, np.full(n_ni, LOW, np.int16), np.zeros(n_ni, np.int16)]
    raw = tmp_path / "raw" / "run_g0"
    write_spikeglx(raw, "run_g0_t0.nidq", columns, analog_nidq_meta())
    n_ap = int(duration * IMEC_RATE)
    sync_seconds = 0.03 + (np.arange(n_ap) / IMEC_RATE) / (1 + PROBE_DRIFT)
    imec_files(raw, 0, n_samples=n_ap, sync=((((sync_seconds - SYNC_PHASE) % 1.0) < 0.5).astype(np.int16) << 6), first_sample=int(0.03 * IMEC_RATE), rate=IMEC_RATE)
    sorter, _, _ = phy_folder(tmp_path / "processed" / "kilosort4_jf_rerun", n_samples=n_ap - 10, rate=30000.0)
    probe = probeinterface.read_spikeglx(DATA / "np1.ap.meta")
    np.save(sorter / "channel_map.npy", np.arange(8, dtype=np.int32))
    np.save(sorter / "channel_positions.npy", probe.contact_positions[:8] + [11.0, 0.0])
    sync = build_session_sync(raw, _log(schedule), file="log.mat", behavior_lines=dict(source="analog"))
    return dict(sync=sync, sorter=sorter, tmp=tmp_path, pulses=pulses, schedule=schedule, n=sum(t.size for _, t in schedule))


def build(session, **companions):
    nwbfile, _ = build_ephys_nwbfile(session["sync"], {"imec0": session["sorter"]}, companions=companions_of(**companions))
    return nwbfile


def rows(nwbfile, name):
    return nwbfile.processing["ecephys"][name].to_dataframe().set_index("key")["value"]


def test_laser_pulses_are_read_and_put_on_each_clock(session):
    sync = session["sync"]
    nwbfile = build(session, laser_channel=3)
    table = nwbfile.intervals["laser_pulses"].to_dataframe()
    rises = np.array([a for a, _ in session["pulses"]])
    falls = np.array([b for _, b in session["pulses"]])
    assert list(table["start_sample"]) == list(rises) and list(table["stop_sample"]) == list(falls)
    np.testing.assert_allclose(table["start_time"], (rises - 0.5) / NI_RATE + sync.clock.shift)
    np.testing.assert_allclose(table["stop_time"], (falls - 0.5) / NI_RATE + sync.clock.shift)
    # The trial pulse lies in trial 2; the others follow the last trial.
    assert list(table["trial"]) == [2, 0, 0, 0]
    assert list(table["kind"]) == ["trial", "outside_trials", "outside_trials", "short"]
    np.testing.assert_allclose(table["level_volts"], 4.7, atol=0.01)
    on_probe = sync.clock.probes["imec0"].to_probe(table["start_time"].to_numpy() - sync.clock.shift)
    np.testing.assert_allclose(table["start_time_on_imec0"], on_probe)
    source = rows(nwbfile, "laser_source")
    assert source["channel"] == "XA3"
    assert source["encoding"].startswith("level gate")
    assert source["pulses"] == "4"


def test_laser_pulses_are_checked_against_laserTTLs(session):
    bl = np.array([a for a, _ in session["pulses"][1:3]]) / NI_RATE
    good = session["tmp"] / "laserTTLs.mat"
    scipy.io.savemat(good, {"blLaserTTL": bl.reshape(-1, 1)})
    assert rows(build(session, laser_channel=3, laser_ttls=good), "laser_source")["laserTTLs.match"].startswith("2 of 2 baseline rises within 1 sample")
    bad = session["tmp"] / "bad.mat"
    scipy.io.savemat(bad, {"blLaserTTL": (bl + 0.5).reshape(-1, 1)})
    with pytest.raises(CompanionError, match="laserTTLs"):
        build(session, laser_channel=3, laser_ttls=bad)


def test_a_flat_laser_channel_is_refused(session):
    with pytest.raises(CompanionError, match="XA7.*no pulse"):
        build(session, laser_channel=7)


def _glmhmm(path, n, n_fit_skip=1, names=("engaged", "right-biased", "left-biased")):
    state = np.r_[np.full(n_fit_skip, np.nan), (np.arange(n - n_fit_skip) % 3) + 1.0]
    prob = np.full((3, n), np.nan)
    prob[:, n_fit_skip:] = np.array([[0.7, 0.2, 0.1]]).T
    info = dict(mouseName="a2a_217_dual", date=np.int32(20260121), nTrials=np.uint16(n), sourceLog="lg_a2a", createdBy="writeGLMHMMtoSessions", createdOn="2026-08-11 09:04:33",
                sessionIdx=np.uint16(7), sessionID=np.uint8(7), mouseID=np.uint8(1), stateNames=np.array(names, dtype=object), nFitTrials=np.uint8(n - n_fit_skip))
    scipy.io.savemat(path, dict(stateID=state.reshape(1, -1), stateProb=prob, info=info))
    return state, prob


def test_glmhmm_states_become_trial_columns(session):
    path = session["tmp"] / "glmhmm.mat"
    state, prob = _glmhmm(path, len(session["schedule"]))
    trials = build(session, glmhmm=path).trials.to_dataframe()
    np.testing.assert_array_equal(trials["glmhmm_state"], state)
    assert list(trials["glmhmm_state_name"]) == ["", "engaged", "right-biased", "left-biased"]
    np.testing.assert_array_equal(trials["glmhmm_p_engaged"], prob[0])
    np.testing.assert_array_equal(trials["glmhmm_p_left_biased"], prob[2])


def test_glmhmm_join_is_checked(session):
    path = session["tmp"] / "glmhmm.mat"
    _glmhmm(path, len(session["schedule"]) + 1)
    with pytest.raises(CompanionError, match="4 trials.*glmhmm.mat has 5"):
        build(session, glmhmm=path)
    state, _ = _glmhmm(path, len(session["schedule"]))
    fit = session["tmp"] / "lg_a2a_forGLMHMM_v7.mat"
    # The synthetic log's trials all choose L; the fit file codes L as 0.
    lg = dict(sessionIdx=np.full(3, 7, np.uint16), mouseName=np.array(["a2a_217_dual"] * 3, dtype=object), date=np.full(3, 20260121, np.int32), choice=np.zeros(3, np.float32), stateID=state[1:].astype(np.uint8))
    scipy.io.savemat(fit, dict(lg=lg))
    nwbfile = build(session, glmhmm=path, glmhmm_fit_input=fit)
    assert nwbfile.processing["behavior"]["glmhmm_fit"].to_dataframe().set_index("key")["value"]["join"].startswith("3 fitted trials")
    lg["choice"] = np.ones(3, np.float32)
    scipy.io.savemat(fit, dict(lg=lg))
    with pytest.raises(CompanionError, match="choice"):
        build(session, glmhmm=path, glmhmm_fit_input=fit)


def test_legacy_iteration_times_are_kept_beside_ours(session):
    n = session["n"]
    sync = session["sync"]
    ours = np.concatenate(sync.iteration_seconds_on_probe("imec0"))
    legacy = ours + 0.004
    legacy[-1] -= 21.2  # the final-iteration artifact
    spikebehav = session["tmp"] / "SpikeBehavTSs.mat"
    with h5py.File(spikebehav, "w") as f:
        f["itertime_sess"] = legacy.reshape(1, -1)
    # sync_data.mat: per sync-stream sample, the trial and iteration it falls in (NaN outside trials), starting 181 samples after each pulse.
    n_samples = sync.sync_stream.n_samples
    trial_index, iteration_index = np.full(n_samples, np.nan), np.full(n_samples, np.nan)
    starts = []
    for t, edges in enumerate(sync.edges, start=1):
        for i, edge in enumerate(edges, start=1):
            start = int(edge) + 181
            stop = int(sync.edges[t - 1][i]) + 181 if i < len(edges) else start + 100
            trial_index[start:stop], iteration_index[start:stop] = t, i
            starts.append(start)
    sync_data = session["tmp"] / "sync_data.mat"
    with h5py.File(sync_data, "w") as f:
        g = f.create_group("sync_data")
        g["trial_index_nidq"], g["iteration_index_nidq"] = trial_index.reshape(1, -1), iteration_index.reshape(1, -1)
    nwbfile = build(session, legacy_spikebehav=spikebehav, legacy_sync_data=sync_data)
    edges = nwbfile.processing["ecephys"]["ephys_iteration_edges"].to_dataframe()
    np.testing.assert_array_equal(edges["legacy_itertime"], legacy)
    np.testing.assert_array_equal(edges["legacy_sync_data_sample"], starts)
    legacy_rows = rows(nwbfile, "legacy_timing")
    assert legacy_rows["final_iteration_minus_ours_s"] == "-21.196"
    assert legacy_rows["sync_data_minus_edge_samples"].startswith("181 (all")
    with h5py.File(spikebehav, "w") as f:
        f["itertime_sess"] = legacy[:-1].reshape(1, -1)
    with pytest.raises(CompanionError, match=f"{n - 1} iteration times for {n}"):
        build(session, legacy_spikebehav=spikebehav)


def test_the_command_line_names_the_companions():
    arguments = session_parser().parse_args(["log.mat", "raw", "out", "imec0=ks", "--laser-channel", "3", "--laser-ttls", "l.mat", "--glmhmm", "g.mat", "--glmhmm-fit-input", "lg.mat", "--legacy-spikebehav", "s.mat", "--legacy-sync-data", "d.mat"])
    got = companions_of_arguments(arguments)
    assert (got.laser_channel, str(got.laser_ttls), str(got.glmhmm), str(got.glmhmm_fit_input), str(got.legacy_spikebehav), str(got.legacy_sync_data)) == (3, "l.mat", "g.mat", "lg.mat", "s.mat", "d.mat")
    assert companions_of_arguments(session_parser().parse_args(["log.mat", "raw", "out", "imec0=ks"])) is None


def test_a_rise_one_sample_off_in_laserTTLs_still_matches(tmp_path):
    from tank_lab_to_nwb.ephys.companions import _check_laser_ttls

    # Ryan's rise can be the sample before or after ours (threshold). Compared as seconds and multiplied back,
    # an exact one-sample difference can come out a hair over 1 (a2a_192_dual_20260904 was refused so).
    rise = next(a for a in range(100_000, 200_000) if abs((a + 1) / NI_RATE - a / NI_RATE) * NI_RATE > 1)
    path = tmp_path / "laserTTLs.mat"
    scipy.io.savemat(path, {"blLaserTTL": np.array([[(rise + 1) / NI_RATE], [(rise + 50_001) / NI_RATE]])})
    key, value, _ = _check_laser_ttls(path, np.array([rise, rise + 50_000]), NI_RATE)
    assert key == "laserTTLs.match" and value == "2 of 2 baseline rises within 1 sample (max 1.00 samples)"
    scipy.io.savemat(path, {"blLaserTTL": np.array([[(rise + 2) / NI_RATE], [(rise + 50_000) / NI_RATE]])})
    with pytest.raises(CompanionError, match="up to 2.0 samples"):
        _check_laser_ttls(path, np.array([rise, rise + 50_000]), NI_RATE)
