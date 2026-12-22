# How imaging frames get onto the behavior clock

> The alignment itself (packet decoding, the clock fit and its quality check, the frame labels) is
> [`u19_alignment`](https://github.com/BrainCOGS/U19-pipeline-python/tree/master/packages/u19-alignment), shared with the U19
> pipeline, and its one description is
> [packages/u19-alignment/docs/alignment.md](https://github.com/BrainCOGS/U19-pipeline-python/blob/master/packages/u19-alignment/docs/alignment.md).
> This page says what the converter does with it and what lands in the NWB file. `prepare_session(..., alignment=...)` takes an
> result from `tank_lab_to_nwb.imaging.alignment.align`. The converter checks that the TIFF timing and behavior log
> match the inputs to that result.

Each ScanImage frame has its own timestamp, on ScanImage's clock. ViRMEn's log has its own elapsed clock (see
[virmen-timing.md](virmen-timing.md)). The two computers share no clock signal, but ViRMEn tells ScanImage what it's doing.

## The link

In each iteration, `updateDAQSyncSignals` sends `[block, trial, iteration]` over I2C. ScanImage stamps each packet on its own
clock and stores it in the header of the frame being scanned:

```
I2CData = {{12.807774195, [1,0,1,0,1,0]} }
```

The six bytes are three little-endian uint16 values. So each packet is a pair of times for one event: the arrival on
ScanImage's clock, and the iteration's logged time on the elapsed clock, `trial.start + trial.time(iteration)`.

## The rule

One straight line per acquisition and ViRMEn clock run, from elapsed time to ScanImage time:

1. Match every packet to a logged iteration. A packet that isn't in the log stops the conversion: it's probably the wrong log.
   Until October 2021 ViRMEn also sent packets before its first trial, with block, trial and iteration all 0. Those are left out,
   and their times are in `acquisition.idle_packets`. A 0/0/0 packet after the first real one still stops the conversion.
2. Leave out each trial's first iteration. Trial setup runs between logging its time and sending its packet.
3. Fit by least squares. Reject packets further from the median residual than max(5 x MAD, 5 ms), with MAD scaled by 1.4826, refit,
   and repeat until the kept set stops changing. This removes the one packet per trial that end-of-trial work delays by hundreds of
   milliseconds.
4. A frame's time is then `(frameTimestamps_sec - intercept) / slope + clock_offset`.

Each fit requires at least 100 matched packets after excluding first iterations. The clocks may differ by at most 100 ppm and
the fit may reject up to 5% of eligible packets. The 1st and 95th percentiles of residuals across eligible packets, including
those rejected from the line, must both be within 10 ms of zero. On some rigs ScanImage stamps packets in ~10 ms steps and
about 1% of packets arrive 10 ms to 1 s late during stalls. The alignment rows `fit.gate_residual_p1_ms` and
`fit.gate_residual_p95_ms` record the gated values. The `fit.residual_*` rows summarize all matched packets.

If ViRMEn was restarted within one log (a block whose first iteration is earlier than the previous block's last; m73 2023-06-18), each
clock run gets its own line and its own `clock_offset`. A frame is timed by the run of the latest packet at or before it. Frames
before the first packet use that packet's run. The rows are
then `fit.runs` and `fit.run<N>.*`, and `scanimage_frames.clock_run` says which run timed each frame.

The packets stop when ViRMEn stops, and imaging usually runs longer on both ends, so frames outside the packets are extrapolated
along the same line.

## The trial missing from the log

ViRMEn saves the log with the running trial still unfinished, so its packets have no row in `log.block.trial`. It's in
`log.currentTrial`, with `log.currentIt` saying how many iterations are real, so those packets can be matched too. Its
per-iteration data goes in `processing/behavior` at full precision, because finished trials are rounded to single
precision and this one isn't. It has no row in the trials table.

## Time zero

Imaging usually starts before ViRMEn's `session.start`. NWB times shouldn't be negative, so `session_start_time` moves back to
the first frame, to the microsecond, and every behavior time moves forward by the same amount. The settings table records this
as `derived.session_start_shift_seconds` and `derived.virmen_session_start`. `derived.clock_offset` includes the shift.

## How far to trust it

| Source of error | Size | Seen in the file as |
|---|---|---|
| Packet scatter | about 1 ms. This is how far packets sit from the line, not frame-time error | `fit.kept_std_ms`, `fit.residual_*` |
| Clock rate difference | about 5 ppm, corrected by the slope | `fit.slope` |
| Delay from the logged time to the packet's arrival | A constant. Not measured, and the ViRMEn source sets no upper bound. Frame times run early by it | `fit.send_latency` |
| Time within a frame | A timestamp marks the frame's start, and scanning it takes up to one frame period | `fit.frame_time_meaning` |
| Display delay | The logged time and the packet come before the display updates, by an unmeasured amount | `fit.frame_time_meaning` |
| When the session started | Inherited from the behavior clock, and can be an upper bound. Moves frames and trials together, so it doesn't change their alignment | `derived.clock_anchor` |

Wall clocks aren't used. ScanImage's `epoch` and ViRMEn's clock came from different computers, and on the sessions measured they
disagreed by 0.15 to 0.96 s, with the sign changing between days.

## Relation to the pipeline

The lab's pipeline, `SyncImagingBehavior` in U19-pipeline-matlab, stores labels rather than a clock: the block, trial and iteration
of each frame's first packet, repeated across interior frames with no packet, and cleared for the trial missing from the log (checked in each contiguous run of a block's frames, as the MATLAB does, and listed as
`labels.aborted_trials`).
Since U19-pipeline-matlab#72 it also clears a logged trial that imaging only partly covered: the trial's packets, matched to its
logged iteration times, place it on the ScanImage clock by their median offset, and unless the acquisition ran from its first to its
last iteration, give or take one frame period, its frames get 0. The span checked runs from the trial's first labelled frame to
its last, every frame of it, with or without a packet. The alignment table lists those trials as
`labels.partly_imaged_trials`; the trials table still holds their behavior.
`processing/ophys/scanimage_frames` holds these as `behavior_block`, `behavior_trial` and `behavior_iteration`, so its results can be
compared.

Those labels say which header received a packet, not when the iteration happened. At a trial's onset, the first labelled frame can
have started just before the trial or run up to a frame late. To find a trial's frames, compare the frame timestamps with the trial's
start and stop times.

## What the converter refuses for now

Unsupported saved channel layouts, averaged frames, saved or discarded flyback frames, missing frames or files, and several acquisitions
in one file. Each stops with an error, because guessing would misplace frames. A session with several acquisitions is converted
one acquisition per file, each with its own line.

Nothing in the TIFFs marks the end of an acquisition: `endOfAcquisition` reads 0 on every frame, including the last. So
`acquisition.completeness` says `complete` only when every requested volume is there. A short last file gets `no gap found`, which fits a
recording stopped early but would also fit one cut off on a page boundary. More frames than `numVolumes` asked for stops the conversion.

Files missing from the end of an acquisition can't be seen from their numbering, so two more checks catch them. Any file of the
acquisition beside the given ones but not listed stops the conversion. So does a last file holding a full `logFramesPerFile` frames
when fewer than `numVolumes` volumes are present, because later files may exist. ScanImage's `endOfAcquisition` reads 0 on the last
frame of the data seen so far, so it can't settle this. An acquisition that really does end exactly on a file boundary without
reaching `numVolumes` is refused too, and would need a person to check it. When the TIFFs really are only part of an acquisition,
`--allow-incomplete` converts what's there and records `acquisition.completeness` as not confirmed.

## Mark Ioffe's stimulation recordings

The converter interprets ScanImage `channelSave = [1 2]` as Mark's green imaging and photostim gate. Each frame has two
consecutive pages with matching headers. The first page supplies the channel 1 pixels, frame time and I2C packets. The
second page supplies one sample in `acquisition/PhotostimGating`, the mean of every pixel on that page. Sample times
follow the acquisition frame order on the NWB session clock. Mark's MATLAB preprocessing uses means below `-100` to
identify gated frames. With `--stub`, the gating trace covers the same frame prefix as the images.

Pass only the files for one in-task acquisition. Dark acquisitions have no I2C packets and are explicitly excluded
from the behavior-aligned conversion. They cannot be placed on the ViRMEn clock from these files. For a prefix check,
put symlinks to the first consecutive TIFFs in a separate directory and pass `--allow-incomplete`. The NWB records
that completeness is unconfirmed.

## Multi-ROI imaging

Each plane and ROI becomes its own `TwoPhotonSeriesPlane<p>Roi<r>` with its own `ImagingPlane`. The converter takes either form of a
session, and given a folder it uses the first it finds: `originalStacks`, TIFFs in the folder, then `ROI*_z*` folders.

| | Original stack | Split `ROI<r>_z<d>` folders |
|---|---|---|
| Pixels | As ScanImage saved them, `int16` | The splitter's copy: `uint16`, negatives set to 0 on purpose |
| Pixels between ROIs | Kept in `FlybackLinesPlane<p>`, so every page can be rebuilt exactly | Gone |
| Frame times | ScanImage's | Rounded to 0.1 ms by the splitter |
| When a ROI's frame was scanned | Frame start + first row x line period | Frame start + the splitter's lag, which is the fly-to time per ROI and understates it |
| ROI names, size, position, z, line rate | From the header | From the header if the split files kept it, otherwise unknown |
| Whole acquisition? | Checked against `logFramesPerFile` and `numVolumes` | Needs `--allow-incomplete` when no header says how many files to expect |

Use the original stack when it exists. On the one real session checked, the splitter's lag was 1 and 2 ms where the row positions put the
ROIs 22 and 45 ms into the frame.

Split files are checked against each other: every ROI at a depth must hold the same frames, the same I2C data, and the same clock apart
from a fixed lag, and each frame must belong to its folder's depth. Each depth's lowest ROI speaks for the frame and packet tables.

I2C packet times keep their full precision in split files, with one exception. The splitter replaces the frame's old time anywhere in the
header, so a packet stamped with exactly that time takes each ROI's new frame time. The real session has one, of 192,501. It's recognized by
having the same block, trial and iteration, with a time equal to its own file's frame time, and counted in
`acquisition.split_packet_changes`. Any other difference between ROIs stops the conversion.

Both forms of that session give the same line to within 0.0002 ppm: +3.8601 ppm, 192,501 packets, 0 unmatched, 0.60 ms of scatter.

`origin_coords` is the outer corner of a field's first pixel, `(center - size / 2) x objectiveResolution`, which equals the translation in the
header's `affine`. The header's `pixelToRefTransform` is half a pixel away, because it refers to pixel centers. These are ScanImage reference
coordinates, not measured brain positions. A rotated scanfield, or one whose size or place changes with depth, stops with an error.

ROIs on different planes follow the header's `zs`, and each plane's rows are placed from the top with even gaps, as the splitter does.
A layout that doesn't divide evenly, a ROI on no plane, a plane with no ROI, a ROI of a different width, or several ROIs with `mroiEnable`
off stops with an error. Suite2p output from a multi-ROI session is converted per field; see
[imaging-suite2p.md](imaging-suite2p.md#multi-roi-sessions).

## An acquisition without Suite2p results

`python -m tank_lab_to_nwb.imaging.convert_timing LOG.mat OUTPUT.nwb TIFF [TIFF ...]` writes the behavior and every frame's time,
plane and labels, with no pixels. The alignment, its quality check and the read-back are the same as for the other two files.

## Files for one session

A session's raw and processed files are separate NWB files in one dandiset, told apart by name:
`sub-<subject>_ses-<session>_desc-rawtiff_behavior+ophys.nwb` and `..._desc-suite2p_behavior+ophys.nwb`. Pass `description` to
`organize_for_dandi` to name them. They share a `subject_id`, a `session_id` and a `session_start_time`, and the same
ScanImage record in `processing/ophys`: `scanimage.epoch` in `scanimage_alignment`, the TIFF names and frame counts in
`scanimage_files`, and every frame's number and time in `scanimage_frames`. Comparing those tells whether two files come
from one acquisition. There's no derived ID to trust instead.

## Packets the log can't account for

Every packet must be a logged iteration, in order. An acquisition can hold others: those of the session before, if imaging
ran on across two logs, or one sent twice in a trial that was never logged. Such an acquisition is refused. If you know
which packets belong to the log, `--packets FIRST:STOP` (`packet_range=` in Python; all three imaging commands take it) aligns on those rows of
`scanimage_i2c_packets` only. They get every check. The file keeps all packets, the others have no elapsed time and label
no frame, and the alignment row `fit.packet_range` records the choice.
