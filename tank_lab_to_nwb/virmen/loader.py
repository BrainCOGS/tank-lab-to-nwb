"""Load a ViRMEn log with mat-io into plain Python values.

Structs become dicts (or lists of dicts for struct arrays), char arrays become strings, cells stay object arrays with
their MATLAB shape, numeric arrays keep their dtype and shape, and MATLAB objects become dicts of their properties.
"""

import warnings
from collections import namedtuple
from pathlib import Path

import matio
import numpy as np
from matio.utils.matclass import MatConvertWarning

Enum = namedtuple("Enum", "name value")
FunctionHandle = namedtuple("FunctionHandle", "name")


class LogLoadError(ValueError):
    """A log can't be read or fully decoded."""


def _enum_integer(member):
    value = member.value
    if isinstance(value, dict):  # mat-io holds a property map, e.g. {'uint32.Data': array([[1]])}
        value = next(iter(value.values()))
    return np.asarray(value).ravel()[0].item()


def _decode_enum(array):
    members = [Enum(member.name, _enum_integer(member)) for member in array.flat]
    if len(members) == 1:
        return members[0]
    cell = np.empty(array.shape, dtype=object)
    for position, member in enumerate(members):
        cell.flat[position] = member
    return cell


def _decode_function(array):
    handle = array.flat[0]["function_handle"].flat[0]
    return FunctionHandle(str(handle["function"].flat[0]))


def _decode_table(frame):
    rows = [{str(column): decode(value) for column, value in row.items()} for row in frame.to_dict("records")]
    return rows[0] if len(rows) == 1 else rows


def decode(value):
    """Turn one mat-io value into plain Python values."""
    kind = type(value).__name__
    if value is None or isinstance(value, (str, dict)):
        return str(value) if isinstance(value, np.str_) else value
    if kind == "EmptyMatStruct":
        return {}
    if kind == "MatlabCanonicalEmpty":
        return np.zeros((0, 0))
    if kind == "MatlabFunction":
        return _decode_function(value)
    if kind == "MatlabEnumerationArray":
        return _decode_enum(value)
    if kind == "MatlabOpaque":
        return {str(name): decode(member) for name, member in value.properties.items()}
    if kind == "DataFrame":
        return _decode_table(value)
    if np.isscalar(value):
        return np.array([[value]])
    if not isinstance(value, np.ndarray):
        raise LogLoadError(f"cannot decode a value of type {kind}")
    if value.dtype.names is not None:
        items = [{name: decode(item[name]) for name in value.dtype.names} for item in value.flat]
        return items[0] if len(items) == 1 else items
    if value.dtype.kind in "US":
        strings = [str(item) for item in value.flat]
        return strings[0] if len(strings) == 1 else ("" if not strings else strings)
    if value.dtype.kind == "O":
        cell = np.empty(value.shape, dtype=object)
        for position, item in enumerate(value.flat):
            cell.flat[position] = decode(item)
        return cell
    return value


def records(value):
    """A struct field as a list of its elements, whether MATLAB stored it as a scalar, an array or []."""
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return value
    if isinstance(value, np.ndarray) and value.size == 0:
        return []
    raise LogLoadError(f"expected a struct, got {type(value).__name__}")


# The per-trial arrays a ViRMEn trial slot that never ran leaves empty; with start NaN and iterations 0 they mark it.
_EMPTY_WHEN_NEVER_RUN = ("time", "position", "choice")


def never_ran(trial):
    """Whether a trial struct is a slot ViRMEn preallocated and never ran: start NaN, iterations 0 (or none), and
    time, position and choice empty. A slot with any of them logged is not one."""
    start = np.asarray(trial.get("start", np.nan))
    if start.dtype.kind not in "fiu" or start.size != 1 or not np.isnan(start.astype("float64")).all():
        return False
    iterations = np.asarray(trial.get("iterations", 0))
    if iterations.dtype.kind not in "fiub" or np.any(iterations != 0):
        return False
    return all(isinstance(trial.get(name), np.ndarray) and trial[name].size == 0 for name in _EMPTY_WHEN_NEVER_RUN)


def _empty_slot_value(value):
    if isinstance(value, np.ndarray):
        return value.size == 0 or (value.dtype == object and all(_empty_slot_value(cell) for cell in value.flat))
    return value is None or (isinstance(value, (str, dict, list)) and not value)


def populated_slot_fields(trial):
    """Values beyond ExperimentLog's documented initial values in a preallocated slot."""
    fields = {}
    for name, value in trial.items():
        if _empty_slot_value(value):
            continue
        array = np.asarray(value)
        if array.dtype.kind in "fiub":
            if array.size == 1:
                if name in ("start", "duration") and np.isnan(array.item()):
                    continue
                default = {"viStart": 0, "iterations": 0, "timeWriteLiveStats": -1}.get(name)
                if default is not None and array.item() == default:
                    continue
            if name in ("licks", "counter_licks") and array.shape == (2, 1) and np.isnan(array).all():
                continue
        fields[name] = value
    return fields


def ran_trials(block):
    """A block's trials without the never-run slots after its last trial that ran.

    ViRMEn preallocates a block's trial structs; a session that ends partway through a block leaves the rest as
    never-run slots (d1_265_dual_20260209's last block: 12 trials and 488 slots). U19's MATLAB ingestion keeps a
    block's first length([block.trial.choice]) trials (TowersBlock.fixLogs); here only slots that never_ran, after the
    last trial that ran, are dropped. A slot before a real trial, or one with anything logged, is kept and checked.
    """
    trials = records(block["trial"])
    n = len(trials)
    while n and never_ran(trials[n - 1]):
        n -= 1
    return trials[:n]


def drop_never_run_trials(log):
    """(log without the blocks' trailing never-run slots, {block number: (first, last) slot dropped, 1-based}).

    The log is not changed; blocks that lose slots are shallow copies."""
    blocks = records(log["block"])
    kept, dropped = [], {}
    for number, block in enumerate(blocks, start=1):
        trials = records(block["trial"])
        ran = ran_trials(block)
        if len(ran) < len(trials):
            dropped[number] = (len(ran) + 1, len(trials))
            block = {**block, "trial": ran}
        kept.append(block)
    if not dropped:
        return log, dropped
    return {**log, "block": kept if isinstance(log["block"], list) else kept[0]}, dropped


def load_log(path):
    """Load a log file and return its decoded `log` struct. A failed decode raises instead of dropping data."""
    path = Path(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatConvertWarning)
        try:
            contents = matio.load_from_mat(path)
        except MatConvertWarning as warning:
            raise LogLoadError(f"{path}: mat-io could not decode an object: {warning}") from warning
    if "log" not in contents:
        raise LogLoadError(f"{path}: no 'log' variable")
    return decode(contents["log"])
