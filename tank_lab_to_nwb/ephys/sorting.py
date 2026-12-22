"""Read a Kilosort or SpikeInterface sorter folder into spike samples, labels and metrics, with what sorted it.

Spike trains are split from `spike_times.npy` by `spike_clusters.npy` with numpy, not with SpikeInterface's Kilosort
extractor (0.105.4). That extractor takes its unit list from the folder's tsv files, joined with an inner merge, and drops
the spikes of any cluster missing from the result without a word: a phy folder whose `cluster_group.tsv` has only its
header (job 1053 of S3) would lose clusters unless `cluster_info.tsv` is present, and a stale `cluster_info.tsv` decides the units on its
own. `tests/test_ephys_sorting.py` shows the two readers give identical trains wherever the extractor keeps every spike.
Labels and metrics are read file by file with pandas, so Kilosort's `KSLabel`, phy's curated `group` and any stale
`cluster_info.tsv` stay apart instead of being merged into one `quality`.

Never read here: `temp_wh.dat`, `pc_features.npy`, `_phy_spikes_subset.waveforms.npy`. Their sizes are read with stat only.
"""

import ast
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ("spike_times.npy", "params.py", "channel_map.npy", "channel_positions.npy", "templates.npy")
LABELS = ("good", "mua", "noise")
MATLAB_BATCH_SAMPLES = 64 * 1024 + 64
# Kilosort's own per-cluster files: column name in the file, column in the units table, and its description.
KILOSORT_TABLES = {
    "cluster_KSLabel.tsv": ("KSLabel", "ks_label", "Kilosort's automatic label: good (single unit by its refractory-period test) or mua."),
    "cluster_Amplitude.tsv": ("Amplitude", "ks_amplitude", "Kilosort's template amplitude (cluster_Amplitude.tsv), in Kilosort's whitened units, not microvolts."),
    "cluster_ContamPct.tsv": ("ContamPct", "ks_contam_pct", "Kilosort's estimated contamination, in percent (cluster_ContamPct.tsv)."),
}
CLUSTER_INFO_COLUMNS = {
    "amp": "phy's amplitude of the cluster's mean waveform on its best channel (cluster_info.tsv amp), in raw units.",
    "ch": "phy's best channel (cluster_info.tsv ch), an index into the sorted recording's channels.",
    "depth": "phy's depth of the cluster (cluster_info.tsv depth), micrometers from the probe tip along the shank.",
    "fr": "phy's firing rate (cluster_info.tsv fr), spikes per second over the recording.",
    "n_spikes": "phy's spike count (cluster_info.tsv n_spikes).",
    "sh": "phy's shank (cluster_info.tsv sh).",
}


class SortingError(ValueError):
    """A sorter folder is missing something, or holds a layout or sorter this converter doesn't support."""


@dataclass(frozen=True)
class Column:
    name: str
    description: str
    data: np.ndarray


@dataclass(frozen=True)
class SortedProbe:
    """One probe's sorting, still in samples of the file the sorter read."""

    folder: Path
    sorter: str  # e.g. "Kilosort 4"
    sorter_version: str  # "4.0.37", or "unknown" when the files don't say
    sorter_evidence: str  # which files said so
    sorted_input: str  # the binary the sorter read, as its files name it, or "unknown"
    sample_origin: str  # what sample 0 of spike_times.npy is
    n_sorted_samples: tuple | None  # (fewest, most) samples the sorter read, from temp_wh.dat or ops.npy, or None if nothing says
    sample_rate_params: float  # params.py sample_rate, usually the nominal 30000; times use the meta's calibrated rate
    unit_ids: np.ndarray  # cluster ids, as in spike_clusters.npy
    spike_samples: list  # per unit, int64 sample indices
    peak_channel: np.ndarray  # per unit, the sorter channel (index into channel_map.npy) of its main template's largest peak-to-peak
    channel_map: np.ndarray
    channel_positions: np.ndarray
    columns: list  # of Column, one value per unit
    files: dict = field(default_factory=dict)  # name -> what was read from it, for the record
    notes: list = field(default_factory=list)
    n_spikes_read: int | None = None  # kept when spike_samples is let go after mapping
    ignored: list = field(default_factory=list)  # files in the folder (and its spikeinterface/ subfolder) this reader didn't use
    # Kilosort 4's nt0min from ops.npy: how far past the file's end it can time a spike (see padded_end_samples), or None
    padded_end_samples: int | None = None

    @property
    def n_spikes(self):
        return self.n_spikes_read if self.n_spikes_read is not None else int(sum(train.size for train in self.spike_samples))


def _read_params(folder):
    text = (folder / "params.py").read_text()
    params = {}
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                params[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                params[node.targets[0].id] = ast.unparse(node.value)
    return params


def check_folder(folder):
    """Raise SortingError naming the folder and what's missing, unless it looks like a Kilosort/phy folder."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SortingError(f"{folder}: not a folder")
    missing = [name for name in REQUIRED if not (folder / name).is_file()]
    if not (folder / "spike_clusters.npy").is_file() and not (folder / "spike_templates.npy").is_file():
        missing.append("spike_clusters.npy or spike_templates.npy")
    if missing:
        hint = ""
        if (folder / "sorter_output").is_dir():
            hint = " It holds a sorter_output folder: SpikeInterface's run_sorter layout, before the lab's pipeline moved the phy files up. Point at sorter_output."
        elif (folder / "spikeinterface").is_dir() and not (folder / "spike_times.npy").is_file():
            hint = " It holds only SpikeInterface's own files; the sorter left no phy folder here."
        raise SortingError(f"{folder}: not a Kilosort/phy folder this converter can read; missing {', '.join(missing)}.{hint}")


def _sorter_candidates(folder):
    return [path for path in sorted(folder.iterdir()) if path.is_dir() and (path / "spike_times.npy").is_file()]


def find_sorter_folders(job_folder):
    """Find immediate sorter output folders by their spike file."""
    job_folder = Path(job_folder)
    found = _sorter_candidates(job_folder) if job_folder.is_dir() else []
    if not found:
        raise SortingError(f"{job_folder}: no sorter folder with spike_times.npy")
    return found


BOMBCELL_LABEL_FILE = "cluster_bc_unitType.tsv"
BOMBCELL_METRICS = ("templates._bc_qMetrics.csv", "templates._bc_qMetrics.parquet")


def _bombcell_folder(sorter, explicit):
    if explicit is not None:
        path = Path(explicit)
        if not any((path / name).is_file() for name in (BOMBCELL_LABEL_FILE, *BOMBCELL_METRICS)):
            raise SortingError(f"{path}: no Bombcell labels or quality metrics table")
        return path

    candidates = sorted(
        {
            path
            for path in (sorter, *sorter.parent.glob("bombcell*"))
            if any((path / name).is_file() for name in BOMBCELL_METRICS)
            or (path != sorter and (path / BOMBCELL_LABEL_FILE).is_file())
        }
    )
    if len(candidates) > 1 or (candidates and candidates[0] != sorter and len(_sorter_candidates(sorter.parent)) > 1):
        choices = ", ".join(str(path) for path in candidates)
        raise SortingError(
            f"{sorter}: ambiguous Bombcell folder ({choices}); choose an explicit path with bombcell_folders or --bombcell"
        )
    return candidates[0] if candidates else sorter


def _bombcell_columns(sorter, explicit, unit_ids, files, notes):
    folder = _bombcell_folder(sorter, explicit)
    columns = []
    label_folder = folder if (folder / BOMBCELL_LABEL_FILE).is_file() else sorter
    labels = _cluster_table(label_folder, BOMBCELL_LABEL_FILE, "bc_unitType")
    if labels is not None:
        bad = set(labels.dropna()) - {"GOOD", "MUA", "NOISE", "NON-SOMA"}
        if bad:
            raise SortingError(f"{label_folder / BOMBCELL_LABEL_FILE}: unexpected Bombcell labels {sorted(bad)}")
        columns.append(
            Column(
                "bombcell_label",
                "Bombcell unit type (cluster_bc_unitType.tsv): GOOD, MUA, NOISE or NON-SOMA. Empty without a label.",
                labels.reindex(unit_ids).fillna("").to_numpy(dtype=str),
            )
        )
        files[os.path.relpath(label_folder / BOMBCELL_LABEL_FILE, sorter.parent)] = f"{len(labels)} rows"

    path = next((folder / name for name in BOMBCELL_METRICS if (folder / name).is_file()), None)
    if path is None:
        return columns
    table = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    if "phy_clusterID" not in table:
        raise SortingError(f"{path}: expected a phy_clusterID column")
    if table["phy_clusterID"].isna().any() or table["phy_clusterID"].duplicated().any():
        raise SortingError(f"{path}: missing or duplicate phy_clusterID values")
    table = table.set_index("phy_clusterID")
    if not table.index.intersection(unit_ids).size and len(unit_ids):
        raise SortingError(f"{path}: none of its phy_clusterID values are clusters of {sorter}")
    if set(table.index) != set(unit_ids):
        notes.append(f"{path.name}: rows matched by phy_clusterID; clusters without a metrics row get NaN")
    files[os.path.relpath(path, sorter.parent)] = f"{len(table)} rows"
    table = table.reindex(unit_ids)
    for name, values in table.items():
        if name.startswith("Unnamed:"):
            continue  # CSV export of the pandas row index
        columns.append(
            Column(
                f"bombcell_{name}",
                f"Bombcell quality metric {name} from templates._bc_qMetrics, matched by phy_clusterID. NaN if unavailable.",
                values.to_numpy(dtype="float64", na_value=np.nan),
            )
        )
    return columns


_KS_VERSION = re.compile(r"Kilosort version (\S+)")
_KS_INPUT = re.compile(r"Sorting \[PosixPath\('([^']+)'\)")


def identify_sorter(folder):
    """(sorter, version, evidence, sorted input) from the files alone."""
    folder = Path(folder)
    provenance = folder / "sorter_provenance.json"
    si_recording = folder / "spikeinterface" / "spikeinterface_recording.json"
    sorted_input = "unknown"
    if si_recording.is_file():
        sorted_input = _si_recording_source(si_recording)
    if provenance.is_file():
        record = json.loads(provenance.read_text())
        name = record.get("sorter", "unknown")
        version = record.get("installed_version") or (record.get("sorter_version", "").partition("@")[2]) or "unknown"
        sorter = {"kilosort2": "Kilosort 2", "kilosort2_5": "Kilosort 2.5", "kilosort3": "Kilosort 3", "kilosort4": "Kilosort 4"}.get(name, name)
        via = f"SpikeInterface {record['spikeinterface']}" if "spikeinterface" in record else "SpikeInterface"
        mode = f", {record['mode']}" if "mode" in record else ""
        evidence = f"sorter_provenance.json: {record.get('sorter_version', name)} through {via}{mode}"
        if (folder / "kilosort4.log").is_file():
            sorted_input = _ks4_input(folder) or sorted_input
        return sorter, version, evidence, sorted_input
    if (folder / "kilosort4.log").is_file():
        text = (folder / "kilosort4.log").read_text(errors="replace")
        match = _KS_VERSION.search(text)
        return "Kilosort 4", match[1] if match else "unknown", "kilosort4.log" + (" names the version" if match else " has no version line"), _ks4_input(folder) or sorted_input
    if (folder / "ops.npy").is_file() and not (folder / "kilosort_overview.fig").is_file():
        return "Kilosort 4", "unknown", "ops.npy without kilosort4.log", sorted_input
    features = (folder / "pc_features.npy").is_file() or (folder / "template_features.npy").is_file()
    if (folder / "kilosort_overview.fig").is_file() and not features:
        return (
            "Kilosort 3",
            "unknown",
            "kilosort_overview.fig is written by the lab's kilosortbatch.m, which runs Kilosort 3 (datashift2, then rezToPhy2); rezToPhy2 writes no pc_features.npy or template_features.npy, and there are none",
            sorted_input,
        )
    if (folder / "template_features.npy").is_file() and (folder / "pc_features.npy").is_file():
        return "Kilosort 2 or 2.5", "unknown", "template_features.npy and pc_features.npy, which only MATLAB rezToPhy (Kilosort 2/2.5) writes", sorted_input
    raise SortingError(f"{folder}: can't tell which sorter wrote this folder: no sorter_provenance.json, kilosort4.log, ops.npy or kilosort_overview.fig")


def _ks4_input(folder):
    match = _KS_INPUT.search((folder / "kilosort4.log").read_text(errors="replace"))
    return match[1] if match else None


def _si_recording_source(path):
    """The first file path in SpikeInterface's serialized recording, which names the binary it read."""
    text = path.read_text(errors="replace")
    match = re.search(r'"(?:file_paths?|folder_path)"\s*:\s*\[?\s*"([^"]+)"', text)
    return match[1] if match else "unknown"


def sample_origin(sorted_input):
    """What sample 0 of spike_times.npy is, from the name of the binary the sorter read."""
    name = Path(sorted_input).name
    if sorted_input == "unknown":
        return "unknown: no file names the binary the sorter read"
    if "_tcat." in name:
        return "sample 0 of CatGT's tcat AP file, which starts at sample 0 of the t0 AP file when the sample counts match"
    if re.search(r"_t\d+\.imec\d+\.ap\.bin$", name):
        return "sample 0 of the raw t0 AP file"
    if "dredge" in sorted_input.lower() or "spikeinterface_output" in sorted_input:
        return "sample 0 of a preprocessed copy of the AP file, which keeps its sample count"
    return f"sample 0 of {name}"


def n_sorted_samples(folder, params, sorter):
    """Samples the sorter read, as (fewest, most): exact from temp_wh.dat's size (stat only), within one batch from a
    Kilosort 4 ops.npy (Nbatches x batch_size), or None if nothing says."""
    folder = Path(folder)
    wh = folder / "temp_wh.dat"
    if wh.is_file():
        channels = int(params.get("n_channels_dat", 0)) or None
        # KS4 writes temp_wh.dat with every saved channel; MATLAB Kilosort with only the mapped ones.
        for count in filter(None, (channels, np.load(folder / "channel_map.npy").size)):
            if wh.stat().st_size % (2 * count) == 0:
                n = wh.stat().st_size // (2 * count)
                # Kilosort pads its last batch, so temp_wh.dat holds whole batches: Kilosort 4's batch_size from
                # ops.npy (S8a: 1,890 x 60,000), MATLAB Kilosort 2/3's ops.NT, which no file in the folder
                # records: Kilosort's default, 64 x 1024 + 64.
                batch = _ks4_batch_size(folder) if sorter == "Kilosort 4" else MATLAB_BATCH_SAMPLES
                return (n - batch + 1, n)
    ops = folder / "ops.npy"
    if sorter == "Kilosort 4" and ops.is_file():
        record = np.load(ops, allow_pickle=True).item()
        if "Nbatches" in record and "batch_size" in record:
            batches, size = int(record["Nbatches"]), int(record["batch_size"])
            return ((batches - 1) * size + 1, batches * size)
    return None


def padded_end_samples(folder, sorter):
    """How many samples past the end of the sorted file Kilosort 4 can time a spike, or None if nothing says.

    Kilosort 4 (4.1.2 through 4.1.7, io.BinaryRWFile.padded_batch_to_torch) fills its last batch by holding the
    last sample, matches templates there too, and times a spike at its template's trough, nt0min samples into the
    template (template_matching.extract). Only the first batch drops spikes outside the file. So a template that
    starts inside the file can put its spike up to nt0min samples past the end, and nothing further out.
    """
    ops = Path(folder) / "ops.npy"
    if sorter != "Kilosort 4" or not ops.is_file():
        return None
    value = np.load(ops, allow_pickle=True).item().get("nt0min")
    return None if value is None else int(value)


def _ks4_batch_size(folder):
    ops = Path(folder) / "ops.npy"
    if ops.is_file():
        return int(np.load(ops, allow_pickle=True).item().get("batch_size", 60000))
    return 60000


def _cluster_table(folder, name, column):
    path = folder / name
    if not path.is_file():
        return None
    table = pd.read_csv(path, sep="\t")
    if "cluster_id" not in table or column not in table:
        raise SortingError(f"{path}: expected columns cluster_id and {column}, found {list(table.columns)}")
    if table["cluster_id"].duplicated().any():
        raise SortingError(f"{path}: a cluster is listed twice")
    return table.set_index("cluster_id")[column]


def _per_unit(series, unit_ids, fill):
    return np.array([series.get(int(unit), fill) for unit in unit_ids])


def _labels(values, name, path):
    bad = sorted(set(map(str, values)) - set(LABELS) - {"", "unsorted"})
    if bad:
        raise SortingError(f"{path}: {name} holds {bad}, not good/mua/noise")
    return values


def _peak_channels(folder, unit_ids, spike_templates, order, starts):
    """Per cluster, the sorter channel (index into channel_map.npy) of the largest peak-to-peak of its most frequent template.

    `order` sorts the spikes by cluster and `starts` is where each of `unit_ids` begins in that order (split_trains').
    """
    templates = np.load(folder / "templates.npy", mmap_mode="r")
    peak_to_peak = np.ptp(np.asarray(templates), axis=1)  # template x sorted channel
    stops = np.append(starts[1:], order.size)
    out = np.empty(len(unit_ids), dtype=np.int64)
    for i, (start, stop) in enumerate(zip(starts, stops)):
        main = np.bincount(spike_templates[order[start:stop]]).argmax()
        out[i] = int(np.argmax(peak_to_peak[main]))
    return out


# Read for every sorting: the trains, channels, templates (for peak channels), params and the sorter's identity.
_ALWAYS_READ = {
    "spike_times.npy", "spike_clusters.npy", "spike_templates.npy", "params.py", "channel_map.npy", "channel_positions.npy",
    "templates.npy", "sorter_provenance.json", "kilosort4.log", "ops.npy", "cluster_info.tsv", "cluster_group.tsv",
    "spikeinterface/spikeinterface_recording.json",
}
# Looked at with stat only, never read.
_STAT_ONLY = {"temp_wh.dat", "kilosort_overview.fig"}


def _ignored(folder, files):
    """Every file under the folder this reader didn't use, as paths relative to it, so the file can say what was left out."""
    folder = Path(folder)
    # Metrics files are named relative to the job folder, as <sorter folder>/spikeinterface/... or ibl_data/...
    used = _ALWAYS_READ | _STAT_ONLY | set(files) | {name.split("/", 1)[1] for name in files if name.startswith(folder.name + "/")}
    found = sorted(str(path.relative_to(folder)) for path in Path(folder).rglob("*") if path.is_file())
    return [name for name in found if name not in used and not name.startswith(".phy/")]


def _as_int64(samples):
    """Spike samples as int64, without a copy when they're stored as uint64 (Kilosort's dtype)."""
    samples = np.asarray(samples).ravel()
    if samples.dtype == np.uint64 and (not samples.size or samples.max() < 2**63):
        return samples.view(np.int64)
    return samples.astype(np.int64)


def split_trains(spike_times, spike_clusters, order=None):
    """(sorted cluster ids, per cluster its spike samples as int64, the cluster sort order, each cluster's start in it).

    The trains are views into one array sorted by cluster, so the whole read holds that array, the order and the
    clusters: about 20 bytes a spike.
    """
    spike_times = _as_int64(spike_times)
    spike_clusters = np.asarray(spike_clusters).ravel()
    if order is None:
        order = np.argsort(spike_clusters, kind="stable")
    by_cluster_id = spike_clusters[order]
    # Already sorted, so a cluster starts wherever the id changes; np.unique would sort it again.
    starts = np.concatenate(([0], np.flatnonzero(by_cluster_id[1:] != by_cluster_id[:-1]) + 1)) if order.size else np.zeros(0, dtype=np.int64)
    unit_ids = by_cluster_id[starts]
    del by_cluster_id
    by_cluster = spike_times[order]
    return unit_ids.astype(np.int64), np.split(by_cluster, starts[1:]), order, starts


def read_sorting(folder, bombcell_folder=None):
    """Read one sorter output folder with optional explicit Bombcell output."""
    folder = Path(folder)
    check_folder(folder)
    sorter, version, evidence, sorted_input = identify_sorter(folder)
    params = _read_params(folder)
    spike_times = _as_int64(np.load(folder / "spike_times.npy"))
    clusters_file = "spike_clusters.npy" if (folder / "spike_clusters.npy").is_file() else "spike_templates.npy"
    spike_clusters = np.load(folder / clusters_file).ravel()
    spike_templates = np.load(folder / "spike_templates.npy").ravel() if (folder / "spike_templates.npy").is_file() else spike_clusters
    if not (spike_times.size == spike_clusters.size == spike_templates.size):
        raise SortingError(f"{folder}: spike_times.npy has {spike_times.size} spikes but {clusters_file} has {spike_clusters.size}")
    if np.any(spike_times[1:] < spike_times[:-1]):
        raise SortingError(f"{folder}: spike_times.npy isn't sorted")
    unit_ids, trains, order, starts = split_trains(spike_times, spike_clusters)
    del spike_times, spike_clusters
    channel_map = np.load(folder / "channel_map.npy").ravel().astype(np.int64)
    channel_positions = np.load(folder / "channel_positions.npy").astype("float64")
    if channel_positions.shape != (channel_map.size, 2):
        raise SortingError(f"{folder}: channel_positions.npy is {channel_positions.shape} for {channel_map.size} mapped channels")
    columns, files, notes = [], {}, []
    for name, (source, column, description) in KILOSORT_TABLES.items():
        table = _cluster_table(folder, name, source)
        if source == "KSLabel" and table is None and _ks_label_group(folder):
            name = "cluster_group.tsv"
            table = _cluster_table(folder, name, source)
        if table is None:
            continue
        missing = [int(u) for u in unit_ids if int(u) not in table.index]
        empty = sorted(set(int(c) for c in table.index) - set(int(u) for u in unit_ids))
        if empty:
            notes.append(f"{name} lists {len(empty)} cluster{'s' if len(empty) != 1 else ''} with no spikes in spike_clusters.npy (e.g. {empty[:5]}); only clusters with spikes are written")
        if missing:
            notes.append(f"{name} has no row for {len(missing)} clusters (merged or split in phy, which doesn't rerun Kilosort); they get an empty value")
        if source == "KSLabel":
            values = _labels(_per_unit(table.astype(str), unit_ids, ""), source, folder / name)
            columns.append(Column(column, description, values.astype(str)))
        else:
            columns.append(Column(column, description + " NaN for a cluster Kilosort didn't make.", _per_unit(table.astype("float64"), unit_ids, np.nan).astype("float64")))
        files[name] = f"{len(table)} rows"
    curated = _curation(folder, unit_ids, np.array([train.size for train in trains]), files, notes)
    columns.extend(curated)
    quality = _quality(columns, unit_ids.size)
    columns.insert(0, quality)
    columns.extend(_metrics(folder, unit_ids, files, notes))
    columns.extend(_bombcell_columns(folder, bombcell_folder, unit_ids, files, notes))
    peak = _peak_channels(folder, unit_ids, spike_templates, order, starts)
    del order, spike_templates
    return SortedProbe(
        folder=folder,
        sorter=sorter,
        sorter_version=version,
        sorter_evidence=evidence,
        sorted_input=sorted_input,
        sample_origin=sample_origin(sorted_input),
        n_sorted_samples=n_sorted_samples(folder, params, sorter),
        padded_end_samples=padded_end_samples(folder, sorter),
        sample_rate_params=float(params.get("sample_rate", np.nan)),
        unit_ids=unit_ids,
        spike_samples=trains,
        peak_channel=peak,
        channel_map=channel_map,
        channel_positions=channel_positions,
        columns=columns,
        files=files,
        notes=notes,
        ignored=_ignored(folder, files),
    )


def _ks_label_group(folder):
    path = folder / "cluster_group.tsv"
    if not path.is_file():
        return False
    headers = pd.read_csv(path, sep="\t", nrows=0).columns
    return "KSLabel" in headers and "group" not in headers


def _curation(folder, unit_ids, spike_counts, files, notes):
    """phy's curated label, from cluster_group.tsv, and cluster_info.tsv's columns, if they belong to this sorting."""
    columns = []
    if _ks_label_group(folder):
        # Kilosort writes cluster_group.tsv as a copy of its KSLabel, under that header; phy renames it to group on save.
        notes.append("cluster_group.tsv is Kilosort's own copy of KSLabel (its header is KSLabel), so it holds no curation")
        files["cluster_group.tsv"] = "Kilosort's KSLabel copy, not curation"
        group = None
    else:
        group = _cluster_table(folder, "cluster_group.tsv", "group")
    info_path = folder / "cluster_info.tsv"
    info = pd.read_csv(info_path, sep="\t") if info_path.is_file() else None
    if info is not None and "cluster_id" not in info and "id" in info:
        info = info.rename(columns={"id": "cluster_id"})  # phy before 2.0b5
    if info is not None:
        counts = pd.Series(spike_counts, index=unit_ids)
        listed = info.set_index("cluster_id")
        same_units = set(listed.index) == set(int(u) for u in unit_ids)
        same_counts = same_units and "n_spikes" in listed and np.array_equal(listed.loc[list(unit_ids), "n_spikes"].to_numpy(), counts.to_numpy())
        if not same_counts:
            raise SortingError(f"{info_path}: lists {len(listed)} clusters whose spike counts don't match spike_clusters.npy ({len(unit_ids)} clusters), so it's from another sorting or another curation. Remove or move it to convert this folder.")
        files["cluster_info.tsv"] = f"{len(listed)} rows, spike counts match"
        for name, description in CLUSTER_INFO_COLUMNS.items():
            if name in listed:
                columns.append(Column(f"phy_{name}", description, listed.loc[list(unit_ids), name].to_numpy()))
        if "group" in listed:
            info_group = listed["group"].fillna("").astype(str)
            if group is not None:
                file_group = group.astype(str)
                differ = [int(c) for c in file_group.index if c in info_group.index and file_group[c] != info_group[c]]
                if differ:
                    raise SortingError(f"{folder}: cluster_group.tsv and cluster_info.tsv disagree on the group of clusters {differ[:5]}")
            group = info_group
    if group is not None:
        values = np.array(["" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in _per_unit(group, unit_ids, "")])
        _labels(values, "group", folder / "cluster_group.tsv")
        files.setdefault("cluster_group.tsv", f"{len(group)} rows")
        columns.append(Column("curated_group", "phy's group label (cluster_group.tsv, or cluster_info.tsv's group): good, mua or noise as set by a person in phy, or Kilosort's label copied there if nobody changed it. Empty where neither file gives one.", values))
    return columns


def _quality(columns, n):
    """One label per unit: the curated group where there is one, else Kilosort's label."""
    by_name = {column.name: column.data for column in columns}
    ks = by_name.get("ks_label")
    curated = by_name.get("curated_group")
    quality = np.full(n, "", dtype=object)
    if ks is not None:
        quality[:] = ks
    if curated is not None:
        quality = np.where(curated != "", curated, quality)
    quality = np.where(quality == "unsorted", "", quality)
    return Column("quality", "good, mua or noise: phy's curated group where one is set, else Kilosort's KSLabel. Empty where neither says.", np.asarray(quality, dtype=str))


def _ibl_belongs(folder, notes):
    """Whether ibl_data beside the folder was made from this sorting: its spikes.samples.npy must be this spike_times.npy.

    A job folder can hold several sorter folders and one ibl_data (S2's job 603 has kilosort3_output and
    kilosort4_output, and its ibl_data is the Kilosort 4 sorting's).
    """
    samples = folder.parent / "ibl_data" / "spikes.samples.npy"
    if not samples.is_file():
        notes.append("ibl_data has no spikes.samples.npy to show which sorting it belongs to, so its metrics weren't read")
        return False
    ours = np.load(folder / "spike_times.npy", mmap_mode="r").ravel()
    theirs = np.load(samples, mmap_mode="r").ravel()
    step = max(1, ours.size // 10_000)
    if ours.shape != theirs.shape or not np.array_equal(np.asarray(ours[::step]).astype(np.int64), np.asarray(theirs[::step]).astype(np.int64)):
        notes.append(f"ibl_data belongs to another sorting ({theirs.size} spikes, this one has {ours.size}), so its metrics weren't read")
        return False
    return True


def _metrics(folder, unit_ids, files, notes):
    """Per-unit metrics beside the phy files: SpikeInterface's quality and template metrics, and the IBL step's cluster_metrics.csv."""
    columns = []
    sources = [
        (folder / "spikeinterface" / "quality_metrics.csv", "unit_id", "si_", "SpikeInterface quality metric {name} (spikeinterface/quality_metrics.csv)."),
        (folder / "spikeinterface" / "template_metrics.csv", "unit_id", "si_", "SpikeInterface template metric {name} (spikeinterface/template_metrics.csv)."),
        (folder / "metrics.csv", "cluster_id", "ecephys_", "Metric {name} from metrics.csv in the sorter folder."),
        (folder.parent / "ibl_data" / "cluster_metrics.csv", "cluster_id", "ibl_", "IBL quality metric {name} from ibl_data/cluster_metrics.csv, which the lab's IBL step computes from this sorting."),
    ]
    for path, key, prefix, description in sources:
        if not path.is_file():
            continue
        if prefix == "ibl_" and not _ibl_belongs(folder, notes):
            continue
        table = pd.read_csv(path)
        if key not in table and "cluster_id" in table:
            key = "cluster_id"
        if key not in table:
            if table.columns[0].startswith("Unnamed") or table.columns[0] == "":
                key = table.columns[0]
            else:
                raise SortingError(f"{path}: no {key} column")
        table = table.set_index(key)
        if not set(table.index) <= set(int(u) for u in unit_ids) or len(table) != len(unit_ids):
            notes.append(f"{path.name}: {len(table)} rows for {len(unit_ids)} clusters; rows are matched by id, and clusters without a row get NaN or an empty value")
            if not set(table.index) & set(int(u) for u in unit_ids):
                raise SortingError(f"{path}: none of its ids are clusters of {folder}, so it belongs to another sorting")
        files[str(path.relative_to(folder.parent))] = f"{len(table)} rows"
        for name in table.columns:
            if name == key:
                continue
            values = table[name]
            if values.dtype.kind in "fiub":
                data = _per_unit(values.astype("float64"), unit_ids, np.nan).astype("float64")
            else:
                data = np.array(["" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in _per_unit(values, unit_ids, "")])
            columns.append(Column(prefix + re.sub(r"\W+", "_", str(name)).strip("_"), description.format(name=name), data))
    return columns
