"""Corrections: source data changed or left out while converting, and written into the NWB file.

Each is a Correction. `record_corrections` puts it in the file twice: as a line of NWBFile.notes, and as a row of the
`provisional_corrections` table in scratch.
"""

from dataclasses import astuple, dataclass, fields

import numpy as np

TABLE = "provisional_corrections"
PROVISIONAL = "provisional"
# Behavior sets the end of a session, so what is left out after it needs no confirmation.
AFTER_BEHAVIOR = "accepted: after the end of behavior"
NO_DATA = "accepted: it holds no data"
# Missing OneBox pulses are estimated and flagged by a rule the lab settled on 2026-12-22.
ESTIMATED = "accepted: missing OneBox pulses are estimated and flagged, by the rule settled on 2026-12-22"
# A log without numTrials gets the number of its trials that ended (virmen.session.derived_num_trials).
DERIVED = "accepted: follows from the log itself, by a rule checked on logs that hold the value"
# A sorting whose files don't name their input is judged against the raw voltage, with limits set on known right and wrong pairs.
RAW_VOLTAGE = "accepted: judged by the raw-voltage check, whose numbers are in processing/ecephys/raw_voltage_check_<probe>"
MEANINGS = {
    "what": "What was changed.",
    "count": "How many source values it changed or left out.",
    "why": "Why.",
    "status": "provisional: made on request while converting, and not yet confirmed by the data's owner; accepted: needs no confirmation, for the reason given.",
}


@dataclass(frozen=True)
class Correction:
    what: str
    count: str
    why: str
    status: str = PROVISIONAL

    def __str__(self):
        kind = "PROVISIONAL CORRECTION, to be confirmed" if self.status == PROVISIONAL else f"CORRECTION ({self.status})"
        return f"{kind}: {self.what} ({self.count}). Why: {self.why}"


def add_notes(nwbfile, text):
    """Put `text` in the file's notes, before the corrections already there."""
    # NWBFile.notes can be set only once, so later text goes in through fields.
    nwbfile.fields["notes"] = " ".join(filter(None, [text, nwbfile.notes]))


def record_corrections(nwbfile, corrections):
    """Add `corrections` to the file's notes and its provisional_corrections table. Nothing is added for none."""
    from hdmf.common import DynamicTable, VectorData

    corrections = list(corrections)
    if not corrections:
        return
    # NWBFile.notes can be set only once, so later lines go in through fields.
    nwbfile.fields["notes"] = " ".join([*filter(None, [nwbfile.notes]), *map(str, corrections)])
    if TABLE in nwbfile.scratch:
        for correction in corrections:
            nwbfile.scratch[TABLE].add_row(**vars(correction))
        return
    rows = np.array([astuple(correction) for correction in corrections], dtype=object)
    columns = [
        VectorData(name=field.name, description=MEANINGS[field.name], data=list(rows[:, i]))
        for i, field in enumerate(fields(Correction))
    ]
    nwbfile.add_scratch(
        DynamicTable(
            name=TABLE,
            description="Source data changed or left out while converting. `status` says which rows are still to be confirmed.",
            columns=columns,
            id=list(range(len(rows))),
        )
    )


def read_corrections(file):
    """The corrections an open h5py NWB file records, as dicts, for the conversion report."""
    if f"scratch/{TABLE}" not in file:
        return []
    table = file[f"scratch/{TABLE}"]
    columns = {field.name: table[field.name].asstr()[()] for field in fields(Correction)}
    return [{name: values[i] for name, values in columns.items()} for i in range(len(table["id"]))]
