"""Behavior and frame times only: a ViRMEn log and one ScanImage acquisition, with no pixels and no Suite2p results.

python -m tank_lab_to_nwb.imaging.convert_timing LOG.mat OUTPUT.nwb TIFF [TIFF ...] [--allow-incomplete] [--packets FIRST:STOP]

For an acquisition Suite2p was never run on. The alignment, its quality check, the ScanImage tables and the read-back are
the ones the raw and Suite2p conversions use. A TIFF argument may be a folder, read as convert_session reads it.
"""

import argparse
import json
from pathlib import Path

import h5py
from pynwb import NWBHDF5IO

from ..corrections import add_notes
from ..virmen.convert import KEYWORDS, PLACEHOLDER_METADATA, build_nwbfile
from ..virmen.verify import _check_series, verify_round_trip
from .convert import NoBehaviorPacketsError, _add_gating_trace, _add_in_progress, _add_scanimage_tables, conversion_report, prepare_session
from .convert_session import _expand, add_packet_range
from .verify import _read_headers, check_gating_trace, check_scanimage_tables

NOTES = (
    "This file has no imaging data: it holds the behavior and the time of every imaging frame. "
    "processing/ophys/scanimage_frames gives each frame's plane, session time and behavior labels; "
    "scanimage_files names the TIFFs that hold the pixels."
)


def build_timing_nwbfile(prepared, metadata=None, notes=""):
    """The NWB file for behavior and frame times, ready to write."""
    nwbfile = build_nwbfile(prepared.session, {
        **PLACEHOLDER_METADATA,
        "keywords": [*KEYWORDS, "two-photon calcium imaging", "ScanImage"],
        "session_description": "ViRMEn behavior and the times of its two-photon imaging frames, without the images.",
        **(metadata or {}),
    })
    add_notes(nwbfile, f"{NOTES} {notes}".strip())
    _add_gating_trace(nwbfile, prepared)
    _add_scanimage_tables(nwbfile, prepared)
    _add_in_progress(nwbfile, prepared)
    return nwbfile


def verify_timing(prepared, path, tiffs):
    """Raise RoundTripError unless the file holds exactly what the log and the TIFF headers hold."""
    verify_round_trip(prepared.session, path)
    headers = _read_headers(tiffs)
    with h5py.File(path) as file:
        check_scanimage_tables(file["processing/ophys"], prepared, headers)
        check_gating_trace(file, prepared, headers)
        for series in prepared.in_progress:
            _check_series(file["processing/behavior"], series)


def convert_timing(log, tiffs, path, file=None, metadata=None, notes="", allow_incomplete=False, packet_range=None):
    """Convert, verify against the sources, and write the report beside the file. Returns what was prepared."""
    path, tiffs = Path(path), _expand(tiffs)
    prepared = prepare_session(log, tiffs, file=file, allow_incomplete=allow_incomplete, packet_range=packet_range)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(build_timing_nwbfile(prepared, metadata, notes))
    verify_timing(prepared, path, tiffs)
    path.with_suffix(".report.json").write_text(json.dumps(conversion_report(prepared), indent=1))
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tiffs", type=Path, nargs="+")
    parser.add_argument("--allow-incomplete", action="store_true", help="Convert TIFFs that can't be shown to be the whole acquisition, and record that.")
    add_packet_range(parser)
    args = parser.parse_args()
    try:
        convert_timing(args.log, args.tiffs, args.output, allow_incomplete=args.allow_incomplete, packet_range=args.packets)
    except NoBehaviorPacketsError as error:
        parser.exit(2, f"{error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
