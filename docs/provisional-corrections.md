# Corrections

The converter refuses data it can't write unchanged. Five corrections let a session through when someone decides the
change is acceptable. Each is off by default and has to be asked for.

| Correction | Python | Command line | What it does |
|---|---|---|---|
| Probe cut | `probe_cuts={"imec0": (sample, reason)}` in `ephys.convert_session` | `--cut-probe imec0 SAMPLE REASON` (with an empty `--raw-bands` and `--no-sync-edges`) | Uses a probe damaged near its end only before `sample`, the first sample left out |
| Rounding to float32 | `round_float32=LIMIT` in `ephys.convert_session`, or `virmen.session.normalize_log` | `--round-float32 LIMIT` | Rounds float64 log values whose field is declared float32. A change over `LIMIT` (in the field's own unit) is still refused |
| Mask trimming | `trim_masks=True` in `imaging.convert_suite2p` | `--trim-masks` | Drops the mask pixels of a `suite2pout.mat` that lie outside the image. The ROIs, traces and whole-ROI statistics stay as exported |
| Mask rounding | `round_masks=True` in `imaging.convert_suite2p` | `--round-masks` | Writes a Suite2p folder's float64 mask weights (`lam`) as float32, which is what NWB's pixel masks hold. Only masks are rounded; each plane's largest relative change is recorded (at most 6e-8, float32's own precision), and `stat_lam` and the archived `stat.npy` keep the unrounded weights |
| Counter order | `restore_counter_order=True` in `ephys.convert_session` | `--restore-counter-order` | Converts a NIDQ session whose iteration counter was recorded once per iteration but with values out of order. Every iteration keeps a measured time, and those out of order are flagged with their possible error |

One more choice is recorded elsewhere: `--packets FIRST:STOP` aligns an imaging recording on some of its packets, for example
when it spans two logs. See [imaging-timing.md](imaging-timing.md); the alignment row `fit.packet_range` records it.

## After the end of behavior

The end of behavior is the end of the session. What goes wrong later needs no confirmation, and its `status` is
`accepted: after the end of behavior`:

- If the log stops before the recording does, the last trial's iteration pulses after its last logged iteration are left
  out. This is on by default. Lost pulses and unlogged ones are told apart by the trial's own pulse and the logged times, in one
  solution, so a session can have both corrections. It is refused if that can't be settled. `--no-drop-unlogged-pulses` refuses it always.
- A probe cut that comes after the last logged iteration is accepted. A cut before it is provisional.

With a probe cut:

- Spikes and sync edges from the cut on are left out. The spikes are counted.
- Iterations and laser pulses after the cut have NaN as their time on that probe. Nothing is extrapolated.
- The behavior stays complete.
- The units table gets `obs_intervals`, which end at the cut.
- Raw bands and the sync-edge table are refused, because they would include the damaged end.

## Missing OneBox pulses

Iterations whose pulse a OneBox lost get an estimated time and are flagged, by default. The `status` is `accepted: missing
OneBox pulses are estimated and flagged, by the rule settled on 2026-12-22`. `--no-estimate-missing-pulses` refuses such a
session. See [ephys-timing.md](ephys-timing.md#missing-onebox-pulses).

Iterations whose write a NIDQ's iteration counter skips are treated the same way, also by default, but the `status` is
provisional. See [ephys-timing.md](ephys-timing.md#missing-counter-writes).

A session in which every iteration has its pulse, but some could be another's, has a provisional correction that lists them.

## `numTrials` of older logs

ViRMEn adds 1 to `numTrials` at each trial's end and has saved it since 2020-11-16, but some rigs ran older code after that.
The NWB extension requires the value. For a log without it the converter counts the trials that ended, and notes it with the
`status` `accepted: follows from the log itself, by a rule checked on logs that hold the value`.

The count is one too low if the session was stopped after a trial ended but before it was saved. The last block
then runs on for at least a trial's length after its last saved trial. So the count is used only if the block ends sooner than that;
otherwise the log is still refused. In a random sample of 587 logs that hold `numTrials`, the count was right in all 538 that pass this
test, and the 5 where it was one too low all fail it.

## A sorting that doesn't say what was sorted

The converter tests its spikes against the raw voltage, by default. The `status` is provisional, whether the sorting was taken or a
probe's units were left out: someone who knows which file was sorted should confirm it. The correction also names the stretches
of the recording where the voltage can't tell. See
[ephys-timing.md](ephys-timing.md#when-the-sorters-files-dont-say).

## What the file records

Each correction is one line in `NWBFile.notes`, starting with `PROVISIONAL CORRECTION` if it is still to be confirmed and
`CORRECTION` if not, and one row of the
`provisional_corrections` table in scratch, with `what`, `count`, `why` and `status`. The conversion report repeats the rows
under `corrections`. A cut probe also has `imec<N>.cut_sample` and `imec<N>.cut_reason` in `ephys_sync_alignment`. Trial
slots that never ran, which the converter always leaves out, are recorded the same way, as `accepted: it holds no data`.
