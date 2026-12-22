"""Convert a trusted Suite2p run with TIFF/behavior timing. Nothing here uploads.

python -m tank_lab_to_nwb.imaging.convert_suite2p LOG SUITE2P OUTPUT TIFF [TIFF ...] [--extra-suite2p DIR ...] [--raw-nwb RAW.nwb] [--allow-incomplete]

SUITE2P is either a Suite2p output folder (holding plane0, plane1, etc.) or Mark Ioffe's suite2pout.mat. A multi-ROI session run the lab's way, once per split
ROI folder, has one such folder per run: give the first as SUITE2P and each other with --extra-suite2p. A TIFF argument may be
a folder: its originalStacks when it has them, then TIFFs in the folder itself, then per-ROI split folders.

OUTPUT/staging/suite2p.nwb and suite2p.report.json are created. With --raw-nwb, the raw TIFF file of this acquisition is
checked and recorded. Name it with virmen.layout.organize_for_dandi(staging, dandiset, description="suite2p"), which can
share a dandiset with the raw file.
"""

import argparse
import json
import shutil
from pathlib import Path

import h5py

from ..corrections import read_corrections
from .convert import NoBehaviorPacketsError, conversion_report
from .convert_session import _expand, add_packet_range
from .suite2p import _mat_source, _relative, _roots, _sources, convert_suite2p, resolve_suite2p_source, source_base
from .suite2p_artifacts import artifact_inventory, verify_combined


def convert(log, root, output, tiffs, raw_nwb=None, extra=(), allow_incomplete=False, extras=(), trim_masks=False, packet_range=None, round_masks=False):
    """Write and verify, then report source inventory and measured alignment beside NWB.

    `extras` add more to the file, such as photostim.PhotostimSession; see build_suite2p_nwbfile.
    `trim_masks`, off by default, is a provisional correction: drop a suite2pout.mat's mask pixels outside the image, and
    note it in the file. `round_masks`, off by default too, writes float64 mask weights as float32, and only those; the
    largest relative change is noted in the file.
    """
    roots = [Path(root), *map(Path, extra)]
    output, tiffs = Path(output), _expand(tiffs)
    source = resolve_suite2p_source(roots, tiffs)
    roots = _roots(source)
    is_mat = _mat_source(source) is not None
    staging = output / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    source_bytes = sum(p.stat().st_size for p in _sources(roots))
    free = shutil.disk_usage(output).free
    if free < source_bytes * 3:
        raise OSError(f"Need {source_bytes * 3} bytes of free disk; found {free}")
    path = staging / "suite2p.nwb"
    base = source_base(roots)
    combined = {_relative(folder, base) if len(roots) > 1 else ".": verify_combined(folder) for folder in roots}
    prepared = convert_suite2p(log, tiffs, source, path, raw_nwb=raw_nwb, allow_incomplete=allow_incomplete, extras=extras, trim_masks=trim_masks, packet_range=packet_range, round_masks=round_masks)
    with h5py.File(path) as f:
        corrections = read_corrections(f)
        evidence = (
            {"checked": "TIFF file order and per-file frame counts", "pixel_identity_verified": False}
            if is_mat
            else json.loads(f["scratch/suite2p_frame_mapping"].asstr()[()])
        )
        table = f["processing/ophys/scanimage_alignment"]
        rows = dict(zip(table["key"].asstr()[()], table["value"].asstr()[()]))
        companion = {key.removeprefix("companion.rawtiff."): value for key, value in rows.items() if key.startswith("companion.rawtiff.")} or None
        ophys = f["processing/ophys"]
        fields_table = ophys["suite2p_fields"]
        fields = {}
        roi_counts = {}
        for index, field in enumerate(fields_table["field"].asstr()[()]):
            fields[field] = {
                key: fields_table[key].asstr()[index]
                if key in ("folder", "roi_name", "input")
                else int(fields_table[key][index])
                for key in ("folder", "plane", "roi", "roi_name", "input")
            }
            suffix = field.removeprefix("Plane")
            roi_counts[field] = len(ophys[f"ImageSegmentation/PlaneSegmentation{suffix}/id"])
    report = conversion_report(prepared) | dict(
        companion=companion,
        **({"corrections": corrections} if corrections else {}),  # the log's and the Suite2p ones, as the file has them
        combined=combined if len(roots) > 1 else combined["."],
        artifacts=artifact_inventory(roots),
        fields=fields,
        mapping=evidence,
        roi_counts=roi_counts,
        frame_counts={field.label: int(field.frame_indices.size) for field in prepared.acquisition.fields},
        output_bytes=path.stat().st_size,
        verification="Exact behavior, headers, timestamps, traces, masks, stat values, images, registration series and archived artifact bytes checked by independent HDF5 read path.",
        **{key: value for extra_object in extras for key, value in extra_object.report().items()},
    )
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=1))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log", type=Path)
    parser.add_argument("suite2p", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("tiffs", type=Path, nargs="+")
    parser.add_argument("--extra-suite2p", type=Path, action="append", default=[], help="Another Suite2p output folder of this acquisition, such as one per split ROI folder.")
    parser.add_argument("--raw-nwb", type=Path, help="The raw TIFF NWB file of this acquisition, to check and record.")
    parser.add_argument("--allow-incomplete", action="store_true", help="Convert TIFFs that can't be shown to be the whole acquisition, such as split copies without ScanImage settings, and record that.")
    parser.add_argument("--trim-masks", action="store_true", help="PROVISIONAL: drop a suite2pout.mat's mask pixels outside the image instead of refusing them, and record it.")
    parser.add_argument("--round-masks", action="store_true", help="PROVISIONAL: write a Suite2p folder's float64 mask weights as float32 instead of refusing them, and record the largest relative change.")
    add_packet_range(parser)
    args = parser.parse_args()
    try:
        path = convert(
            args.log,
            args.suite2p,
            args.output,
            args.tiffs,
            raw_nwb=args.raw_nwb,
            extra=args.extra_suite2p,
            allow_incomplete=args.allow_incomplete,
            trim_masks=args.trim_masks,
            packet_range=args.packets,
            round_masks=args.round_masks,
        )
    except NoBehaviorPacketsError as error:
        parser.exit(2, f"{error}\n")
    print(path)


if __name__ == "__main__":
    main()
