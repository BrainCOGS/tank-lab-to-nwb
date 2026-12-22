# How behavior and spikes share a clock

An ephys session has one SpikeGLX run: a stream per Neuropixels probe (imec) and one on the NIDQ card or OneBox that
also records ViRMEn's outputs. ViRMEn's log has its own clocks (see [virmen-timing.md](virmen-timing.md)). The
converter follows the lab's definition of how they line up, from U19's `BehaviorSync` and this repository's
`SYNC_DATA_PLAN.md`, and offers two departures from it, each switched separately and recorded in the file.

## The rule

1. **The file's clock is the recording's.** t = 0 is the first sample of the sync file (`*nidq.bin`, or `*obx.bin` on
   a OneBox). `session_start_time` is that file's `fileCreateTime` (the rig's clock, to the second). Spikes aren't moved
   onto ViRMEn's clock; behavior is moved onto the recording's.
2. **Each iteration takes the time of its own pulse.** ViRMEn changes a line every iteration (bit 0 of its
   iteration counter, or one pulse per iteration) and pulses another at each trial's start (see "Which lines" below).
   `u19_alignment.ephys.pulses.pipeline_sync` is U19's `BehaviorSync.make` from those lines on, the same code U19
   runs (U19-pipeline-python `packages/u19-alignment`, pinned in `pyproject.toml`), and gives each logged iteration a
   sample of the sync file: `iteration_idx_vector[trial][iteration]`. Its time is the edge of the pulse that index was
   found from (`iteration_time`, below). One for one: nothing is fitted, nothing is rejected, and no limit applies to how
   far a pulse sits from ViRMEn's logged time.
3. **Which vectors:** the regular ones when the pipeline's regular matching succeeds (`regular_sync_status` 1), as
   `BehaviorSync.sync_data` stores them. The fix path no longer succeeds (see "Sessions the old fix path synced").
4. **The behavior goes onto those times** through `VirmenDataInterface`'s alignment (`virmen.interface.aligned_session`):
   every logged frame (iteration, ITI included) is replaced by its iteration's time. A time that isn't an iteration's,
   such as a trial's stop or a block's start, is placed linearly between the iterations around it, or keeps its
   distance from the first or last iteration outside them. Each trial starts at its first iteration's pulse.
5. **A spike's time is its sample over the probe's rate.**

### What the rule doesn't give, and what the converter does then

| Case | The pipeline gives | The converter |
|---|---|---|
| A saved trial past the last trial pulse (recording stopped early) | no iteration indices | stops, naming the trial |
| A NIDQ trial whose synced iteration count differs from the log's | some iterations without indices; the pipeline's regular status can still be 1, because it accepts any number of small mismatches when the only big one is the last trial (S8b: 22 trials) | stops, naming the trial |
| More saved trials than trial pulses (rec 730: 274 against 264) | the pipeline's code fails | stops, giving the counts |
| The trial running when ViRMEn saved the log (`currentTrial`) | nothing: it isn't in the DB's trials | not written: it isn't in the behavior series either |
| Regular and fixed matching both fail (rec 80) | only `iteration_idx_vector_from_virmen`: each trial's start pulse plus ViRMEn's logged times, marked lower accuracy | stops, unless `allow_virmen_borrowed` (`--allow-virmen-borrowed`), which converts with those vectors and records `vectors: virmen_borrowed` |
| A OneBox trial with fewer pulses than logged iterations, every trial pulse there | nothing: the counts are off | estimates and flags the iterations without a pulse ("Missing OneBox pulses" below); `estimate_missing_pulses=False` (`--no-estimate-missing-pulses`) stops |
| Sessions before 2021-06-01 (digital-word counter) | nothing: U19 refuses them | stops (rec 33) |

### Which lines

`session.read_behavior_lines` chooses them as U19's `load_trial_iteration_signals` does, from the sync file's meta:

| Sync file | Trial line | Iteration line |
|---|---|---|
| NIDQ | digital word 0, bit 1 | bit 2 |
| OneBox that saves a digital word | bit 0 or 1 | the busier of the two |
| OneBox that saves none (`snsXaDwSy=12,0,1` on Ryan Cho's rig) | analog XA1 over half of `obAiRangeMax` (2.5 V) | XA2, likewise |
| NIDQ with `--line-source analog` (Ryan Cho's Rig1: `snsMnMaXaDw=0,0,8,1`, a silent digital word) | analog XA1 over half of `niAiRangeMax` (2.5 V) | XA2, likewise |

A NIDQ's 1 Hz sync wave is on a digital line (`syncNiChanType=0`, bit `syncNiChan`) or an analog input
(`syncNiChanType=1`, XA`syncNiChan` over `syncNiThresh` volts, as SpikeGLX thresholds it; Ryan Cho's Rig1 uses XA0 at
1.1 V). The analog one is read only from files that save every channel and no MN/MA input.

`behavior_lines` (`BehaviorLines(source, channels, threshold_volts)`, or `--line-source`, `--line-channels`,
`--ttl-threshold-volts`) overrides any of the three for a rig wired otherwise. What was read, and why, is in
`ephys_sync_alignment` (`lines.*`). On Ryan's rig the pulses are one per iteration (`pulse_signal`), and the first
iteration's pulse can come up to 4.65 ms before its trial pulse; the shared code assigns iteration pulses to trials from
6 ms before each trial pulse, so it isn't counted in the previous trial. A pulse up to 10 ms ahead (recording 888 has
6.20 and 7.42 ms) is moved into its trial when both trials' counts then match the log. The pipeline keeps the trial pulse
as the first iteration's index; the file times the first iteration by its own pulse.

## The two departures

Both are recorded in `processing/ecephys/ephys_sync_alignment` (`probe_clock`, `iteration_time`, with their measured
sizes) and chosen with `convert(..., probe_clock=..., iteration_time=...)` or `--probe-clock`, `--iteration-time`.
The defaults are `PROBE_CLOCK` and `ITERATION_TIME` at the top of `u19_alignment.ephys.clock`, one line each,
until the lab decides.

### `probe_clock`: drift between the probe and the sync file

| Value | Spike time | |
|---|---|---|
| `sync_edges` (default) | `map(sample / imSampRate)` | Departure. Every SpikeGLX stream records the same 1 Hz sync wave. Each probe's edges, read in 1.25 s windows every 30 s of its SY channel and paired with the sync file's, fit a least-squares continuous piecewise-linear map (knots about 300 s apart) from probe seconds to sync-file seconds. |
| `meta_rates` | `sample / imSampRate` | The rule as `SYNC_DATA_PLAN.md` states it: the calibrated rate of the AP meta file. |
| `params_rate` | `sample / params.py sample_rate` | What the DB's `CuratedClustering` stores: the nominal rate (30000) the sorter was given. |

Why `sync_edges` is the default: the calibrated rates in the meta files still disagree with each other. On S3 (rec 353,
66 minutes) the sync edges show:

| Probe | Rate difference left | Correction at the AP file's start, middle and end | Spikes in behavior put in another iteration than `meta_rates` puts them |
|---|---|---|---|
| imec0 (NP2010) | −10.38 ppm | −0.14, −21.09, −41.59 ms | 82.2 % |
| imec1 (NP1) | −0.13 ppm | −0.09, −0.21, −0.64 ms | 2.3 % |

On the 15 files converted, the rate difference left after the calibrated rates ranges from −27 to +8.4 ppm per probe
(`ephys_sync_alignment` of each file; `A/RESULTS.md`).

A single straight line misses by up to 316 µs (imec0) and 183 µs (imec1): the rate difference wanders slowly over the
hour. After the piecewise map the edges' residual std is 57–60 µs, which is the NIDQ's 5 kHz sampling step alone
(200 µs / √12 = 58 µs), max 108–123 µs. An edge's time is taken half a sample before its first high sample, because
the level changed somewhere in the preceding sample period; without this a 5 kHz edge would read 100 µs late and a
30 kHz edge 17 µs late, and the map would carry the difference. Edges are paired by `firstSample` (a pair further than
250 ms apart is dropped; under 90 % pairing, a rate difference over 200 ppm, or an edge over 0.5 ms off the map stops
the conversion).

`params_rate` is far from both: on S3 imec1, `sample / 30000` is 87 ms from `sample / imSampRate` at the end of the file.
The DB's `CuratedClustersIteration` digitizes those spike times.

### `iteration_time`: the line's edge or the pipeline's index

| Value | Iteration time | |
|---|---|---|
| `edge` (default) | `(edge - 0.5) / rate` | The edge of each iteration's own pulse, the first iteration's included. u19_alignment's one method, also used by U19's reference test. |
| `pipeline_index` | `iteration_idx_vector / rate` | The index BehaviorSync stores, what the DB's `CuratedClustersIteration` uses. |

Why `edge`: in pulse_signal mode the stored index puts every trial's first iteration at the trial pulse. On Ryan Cho's
2026-01-21 session that is -4.65 to +4.26 ms from its own pulse (median -1.96 ms; all 286 trials more than 1 ms off),
far more than the probe map's residual (below).

In counter_bit0 mode the pipeline stores each later iteration's index 6 samples (1.20 ms at 5 kHz, 31 samples or
1.02 ms at a OneBox's 30.3 kHz) before the line's edge, and the first iteration's 1 sample before: it adds the trial's
start to an index found within a window that opens 1 ms after the trial pulse. On S3 this holds for all 367,223 later
iterations. `ephys_iteration_edges` keeps the pipeline's index, the edge sample and the time used, whichever is chosen.
With `edge`, an index the fix path borrowed from ViRMEn's times (no edge at it) keeps the index plus its trial's lag.

## Evidence that the rule is the pipeline's

From the raw sync file and the log alone, against each session's DB `BehaviorSync` row (all values compared exactly):

| Session | Path | Iteration indices equal | ViRMEn-borrowed equal | Trial vectors equal |
|---|---|---|---|---|
| S3, rec 353 | regular | 367,559 of 367,559 | 367,559 of 367,559 | yes |
| S2, rec 241 | regular | 195,901 of 195,901 | 195,901 of 195,901 | yes |
| S8a, rec 905 (OneBox) | fixed (now refused, below) | 210,569 of 210,569 | 210,569 of 210,569 | yes |
| S5, rec 888 (OneBox, two NP2013) | fixed (now refused, below) | 200,738 of 200,738 | yes | yes |
| S1, rec 132 (four probes) | regular | 380,306 of 380,306 | yes | yes |

More are in `A/RESULTS.md`. Every behavior frame's timestamp in the written file is checked to equal its index over
the rate (`verify_ephys`).

**The rate.** The DB stores `nidq_sampling_rate` as a MySQL float, rounded to 5000.06; the meta file has 5000.062709,
which is what the pipeline divided by when it computed its vectors. The converter uses the meta file's rate. Over S3's
66 minutes the two differ by up to 2.1 ms at the last iteration.

**CuratedClustersIteration** (U19 `ephys_sync`) assigns spikes to iterations with
`np.digitize(spike_times, iteration_times)`, where the iteration times come from the per-sample expansion of the
vectors (`get_full_vector_samples`) and its transitions by `np.diff`: each is one sample before the index, and the
session's first iteration is dropped. Its spike times are `sample / params.py sample_rate`, and it divides by the DB's
rounded rate. `u19_alignment.ephys.pulses.curated_clusters_iteration_times` reproduces those times. On S3, with CCI's own rates, 98.1 % of
in-behavior spikes on both probes land in the same iteration as `np.digitize` on this file's iteration times; the rest
fall in CCI's one-sample-early window. With `sample / imSampRate` instead, only 16.8 % (imec0) and 14.3 % (imec1)
agree, because CCI's spike rate is the nominal 30000, up to 49 ms (imec0) and 87 ms (imec1) off by the file's end.

## Sessions the old fix path synced

U19's fix path filled iterations it found no pulse for with ViRMEn's logged times, and so did this converter
(`vectors: fixed`). u19_alignment no longer lets it succeed: with the counts off, the pipeline reports
`fixed_sync_status` -1 and this converter stops unless `allow_virmen_borrowed`. Re-run on 2026-12-18:

| Session | Trials off | Iterations without a pulse | What the DB's fixed vectors did |
|---|---|---|---|
| S8a, rec 905 | 10 of 248, each 1 to 4 short | 19 of 210,569 | replaced 1,336 measured pulses in 23 trials with ViRMEn's times |
| S5, rec 888 | 22 of 255, each 1 to 5 short | 40 of 200,738 (41, less a 0.16 ms glitch pulse counted as one) | replaced 4,176 measured pulses in 32 trials |

The repair didn't fill the gaps: it swapped long runs of good pulses for ViRMEn's times, which sit up to hundreds of
ms from their pulses at stalls. Both sessions convert with `--allow-virmen-borrowed` (each trial's pulse plus ViRMEn's
times, marked lower accuracy). Two of 888's mismatches were first-iteration pulses 6.20 and 7.42 ms ahead of their
trial pulse; those are now assigned correctly, but the missing pulses remain.

## Missing OneBox pulses

Both sessions above, and nearly every OneBox session, lack a few iteration pulses: median 16 of about 190,000. The rig loses
them. `nidaqPulseNewIteration.cpp` starts a thread per pulse, and all of them write one line; when the writes are held up,
pulses overlap, and one that sets a line already high has no rise.

`pulse_gaps.match_pulses` finds which iterations these are. In a trial the pulse follows ViRMEn's logged time by a nearly
constant delay (99 % within 1.7 ms), except that a stall holds it up, by much the same after every stall of the same length (half
within 1 ms, 90 % within 9 ms, of the median of the 15 most alike in the session's complete trials). The recorded pulses are matched to the logged
iterations in order, by an exact least-cost match whose costs are how often pulses are early, late or lost in complete
trials. A pulse too long or cut short marks a hold-up. Then:

- Every recorded pulse keeps its measured time. Trials whose pulses all match the log aren't touched.
- A right count isn't enough. Every trial's pulses are checked against its logged times, its first one against the trial's own
  pulse, and those beside a trial's end against the next trial's pulse, also when ViRMEn's clock restarted in between. A
  trial can have a gap and the right count if it also got the next trial's first pulse, or a pulse after the end of the log.
- Pulses after the end of the log (see [corrections](provisional-corrections.md#after-the-end-of-behavior)) and gaps are solved
  together, and the file has a correction for each.
- An iteration without a pulse gets its logged time plus its trial's usual delay, plus what stalls like the one after it
  add, moved only as far as needed to stay strictly between the measured pulses around it. A straight line between those
  would be off by most of a stall (340 ms after a reward).
- A trial's first iteration gets the time of the trial's own pulse, which the same call sends. The two are about 3.5 ms
  apart, in either order, so no fixed offset does better.
- The session is refused if a stretch lacks over 25 % of its pulses, if under 80 % of a trial's pulses are within 5 ms of
  the log, if a trial other than the last has pulses to spare, if no whole trial gives the usual delay, or if the recording
  ends too early.

`ephys_iteration_edges` says of each iteration where its time comes from (`time_source`), whether another match is at least
1/1,000 as likely (`uncertain`), and how far off it can be (`possible_error`). After a stall
that is the range seen after stalls like it. The correction in the file lists the estimated iterations.

The pulse before a loss is often late: by over 3 ms in half of the 692 gaps looked at and by 12 to 20 ms in 8 %, against 1 in 5,000
other frames. A pulse a whole frame late whose successor is lost looks like that successor's own, and timing can't tell them
apart. Both iterations are then uncertain, with a `possible_error` that covers both readings.

Known pulses were hidden in memory in 51 sessions. When the pulse before the loss is as late as before real gaps, 0 of
1,312 gaps left an iteration with the wrong pulse and no flag (18 with the older rule, which allowed 1/100 and ignored what comes
before a loss). Over 21 other kinds of loss it was 6 of 22,709, at most 2.4 in 1,000 when the loss was put beside a late pulse. The price is
about one flagged iteration more per gap (2,229 in 50 sessions instead of 1,171).

What it can't see: if the log's last iteration lost its pulse and exactly one more pulse followed the log, that pulse looks
like the last iteration's, which is always late (10 ms to 1.7 s in 60 of 67 sessions, up to 34 s in the others). That needs two rare
things at once in one place, and moves one iteration.

A NIDQ with one pulse per iteration gets the same checks, but is never estimated: with a pulse missing it is refused.

## Missing counter writes

A NIDQ that records ViRMEn's iteration counter can lack a write too: one of 330,897 in a session of 2025, the last one before
ViRMEn stopped. The counter's six bits hold the iteration's number modulo 64, so a skipped value says exactly which iteration
is missing (`counter_order.fill_gaps`). Every recorded write keeps its time and only the missing iterations are estimated,
with the usual delay and the session's like stalls as above, and flagged (`time_source`, `possible_error`). It is on by
default, recorded as a provisional correction, and `--no-estimate-missing-pulses` refuses such a session. The session is also
refused if the values don't account for every logged iteration in order, if more than 62 iterations of a trial or 25 % of them are
missing, or if the writes don't follow the log. All six bits are compared for every session: bit 0 can look regular when two even
iterations changed places. In 138 NIDQ sessions, none of the 120 that bit 0 calls regular had such a disagreement. One that
does is refused, with the hint to restore the order.

A 0 as the last value of a recording can be the counter's return to 0 at iteration 64, 128, ... or ViRMEn clearing the lines as it
ends. It is iteration 64's only if the values before it lead there, and it came when that iteration was due. If the place
fits and the time doesn't, the 0 keeps its iteration and is flagged, with a `possible_error` back to when it was due.

Hiding writes of 10 complete sessions (1 to 6 a trial, beside stalls, first, last): the missing iterations were always found
exactly and no other time moved. An estimate is 0.2 ms off in the median and 1.8 ms in 95 % of cases, before a stall 0.6 and
9 ms, and within its `possible_error` in over 99 %. The session's very last write is different: while ViRMEn shuts down it
can come over 30 s late, so if it is missing its `possible_error` reaches to the end of the recording.

## Counter values out of order

On some NIDQ sessions (3 of 25 looked at) every counter value is there once per iteration, but
some are out of order, so bit 0 changes too few times and the pipeline refuses the session. `nidaqSync2.cpp` writes each
value from a thread of its own; when writes are held up the threads queue, by up to 0.15 s, and can write in another
order. With `--restore-counter-order` (off by default, a provisional correction) `counter_order.restore_order` reads all six bits:

- The nth change of the lines is the nth iteration. No time is moved, and trials in order get exactly the pipeline's edges.
- The iterations of a stretch out of order are `uncertain`. `possible_error` reaches back to when they would have been written
  had nothing waited, or to where their own value was written, whichever is further.
- A trial with a value missing or twice is refused.

## Units only

A sorting that nothing ties to a recording, such as a sorting of a clip whose place in the recording isn't recorded
(S7a/b: the clips copy the original's meta, `firstSample` included, but not its first bytes), can be written alone with
`convert_units_only` (`--units-only`). It's never a fallback: the session converter stops when the sync file or the log
is missing. Spike times are seconds since the sorted binary's first sample, `sample / imSampRate` of that binary's meta
file, and electrodes come from the same meta. `processing/ecephys/units_only_clock` says so, and that these times
can't be compared with any other file's. There is no behavior and no trials table.

What such a file can honestly carry: the subject and session ids the caller gives (a sorter folder names neither), the
probe's identity and geometry from the meta file, and the sorter's identity and labels. `session_start_time` is the
meta file's `fileCreateTime`, which for a copied meta is the original recording's, not the clip's first sample; the
file says that too.

## The sorting's sample 0

`spike_times.npy` counts samples of whatever binary the sorter read; the converter takes it as the raw `t0` AP file's
sample 0 only when the sorter's files show it. Kilosort 4 names its input in `kilosort4.log` and `ops.npy`, and
`ops.npy` gives its length to within one batch; `temp_wh.dat` (read with stat only) holds whole padded batches. That
length must contain the raw file's sample count, and no spike may lie past its end. CatGT's `tcat` AP file starts at
the raw file's sample 0: its DB parameters trim nothing, and on S3 the CatGT sorts (jobs 728, 729) and the raw sorts
(1053, 1054) put spikes at the same samples (nearest-spike offset peaks at 0 with ±1–2 samples of detection jitter,
99.99 % within 2 ms).

### When the sorter's files don't say

Some older folders name no input and no length. Then the raw voltage decides (`ephys/raw_evidence.py`; `--no-raw-voltage-check`
refuses such a sorting as before). In five 20 s windows from start to end, the voltage at each of the 20 largest units is
projected on the unit's template and averaged at its spike times, moved by every lag up to 300 samples to each side. In every
window at least 60 % of the units, and at least 10 units, must have their largest average within 3 samples of their spike times.
Only independent units count: one per channel, units that share over half of their spike times once, and together they must
span 150 um or more of the probe. An artifact that many templates were made of is so one unit.

Between the windows a one-second check every 10 s does the same for up to 40 units together, from the file's first sample to its
last. If the spikes of any of them fit the voltage better over 10 samples away, the probe fails: a stretch of the file is moved. Checks that
can't tell, or that are 4 to 10 samples off (as happens for seconds in right sortings), are listed in the correction and in `raw_voltage_stretches_<probe>`; nothing shows that the spikes there are right.

A probe that fails has its units left out; the session is refused if none is left. **Either way the correction is provisional**,
because voltage and spikes that agree are evidence, not a record of which file was sorted. A sorting whose recorded length
disagrees with the raw file is refused without looking. A cut probe with spikes past the end of its file is judged the same way.

The limits come from 48 sortings of the lab (Kilosort 2 to 4). Of the 47 known or believed to be right, 43 pass. Two of the others
fade for part of the recording, and two have no spikes left in the last window, after behavior ended. The 48th, long known
to be of another recording, has no spikes at its times. Against 320 deliberately wrong pairs (sample 0 moved by 5, 20, 60,000 or
-3,000,000 samples, another session's sorting, another probe's) no window passed: the most was 55 % of the units. Of 18,596 short checks
on right sortings, 98.9 % found the spikes at their own samples, and one, in a probe that fails anyway, put them over 10 samples away. With the
spikes moved by 120 samples, 98.6 % of the checks said so.

Because every window has to pass, a weak stretch of a right sorting also fails. A sample 0 that is wrong by 3 samples (0.1 ms) or
less isn't noticed, nor is a stretch of under 10 s that is moved by itself. The numbers are in the file: `raw_voltage_check_<probe>` and `raw_voltage_stretches_<probe>` in `processing/ecephys`, a row of
`provisional_corrections`, and `sample_origin_check` in `sorting_<probe>`.

## How far to trust it

| Source | Size | Seen in the file as |
|---|---|---|
| Iteration time | the sync file's sample period (0.2 ms at 5 kHz); under `pipeline_index`, 1.2 ms early in counter_bit0 mode and the trial pulse for each first iteration | `pipeline.index_lag_seconds` |
| Delay from ViRMEn's logged time to its digital output | not measured; under the rule it doesn't matter for spike alignment, because iterations are timed by their output | `ephys_iteration_edges` against ViRMEn's own times |
| Probe drift, `meta_rates` | up to tens of ms per hour (S3 imec0: 41 ms) | `<probe>.sync_correction_ms` |
| Probe drift, `sync_edges` | about 20 µs (60 µs edge scatter averaged over each segment) | `<probe>.map_residual_*` |
| When the recording started on the wall clock | the rig's clock, to the second | `sync.file_create_time` |

## What the file records

`processing/ecephys` holds `ephys_sync_alignment` (the rule, both choices, the pipeline's status and lag, each probe's
drift and correction, and how many spikes change iteration under the chosen `probe_clock`), `ephys_iteration_edges`
(each iteration: pipeline index, edge sample, edge time, the time used, and `time_on_<probe>`, the same time on each
probe's own clock, `sample / imSampRate` since its AP file's first sample, through the inverse of its sync map, which is
what a probe-native spike time is compared with), `ephys_sync_maps` (each probe's map) and a
`sorting_<probe>` table per probe (sorter, version, input, why sample 0 is the raw file's, cluster tables read).

## The libraries, and the one direct read

neo, SpikeInterface and neuroconv do the reading: the NIDQ or OneBox digital word (or a OneBox's XA inputs) and each SY word come from
SpikeInterface's SpikeGLX reader, a chunk at a time (neo reads every channel of a block before picking one, which took
a 14-channel OneBox file to 3.4 GB), and the geometry, devices, groups and electrodes come from neuroconv and
probeinterface. Two library limits shape how:

- neo 0.14.6 can't open a folder holding a `t0` AP file beside a CatGT `tcat` LF file (`KeyError: (0, 'imec0.ap')`),
  337 of 704 raw folders. Each stream is read from a folder of relative links to just its `.bin` and `.meta`.
- SpikeInterface 0.105.4's Kilosort extractor drops the spikes of clusters missing from an inner merge of the tsv
  files, so trains are split from `spike_times.npy` with numpy. A test shows both give identical trains wherever the
  extractor keeps every spike.

`spikeglx.py` reads the same channels directly from the file's bytes. The conversion compares the two reads on the
first and last million samples, and the tests compare them on synthetic files.
