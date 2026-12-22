"""ndx-tank-metadata's field registry, with the corrections this converter needs until a release carries them.

Each correction keeps the field's dtype and widens or rewrites only what the logs show is wrong, so no value is
changed or lost; it is applied in one place (converter_registry) so a later ndx-tank-metadata can take it over.
"""

from dataclasses import replace
from functools import cache

from ndx_tank_metadata.registry import Registry, load_registry

LASER_TRIAL_TYPE = "log.block.trial.LaserTrialType"

# ndx-tank-metadata 0.5.0 knows 0-2, as "laser during cue" and "laser during outcome". poisson_blocks_laser_scott.m
# draws LaserTrialType from [1 2 3] under lsrepoch CueHalf1_CueHalf2_Mem and from [1 2] under its other epochs, and the
# number picks a region of the block's lsrepoch. Ryan Cho's logs show it: under CueHalf1_CueHalf2_Mem the laser is
# on from y 0 to 100 cm for 1, 100 to 200 for 2 and 200 to the arms (302-309) for 3; under cueHalf1_cueHalf2, 0 to
# 100 for 1 and 100 to 200 for 2.
LASER_TRIAL_TYPE_CODES = {
    0: "no laser region drawn (laser off, a warm-up or easy block, or an lsrepoch that doesn't set it, such as 'cue')",
    1: "the first region of the block's lsrepoch (CueHalf1_CueHalf2_Mem and cueHalf1_cueHalf2: the cue region's first half)",
    2: "the second region of the block's lsrepoch (CueHalf1_CueHalf2_Mem and cueHalf1_cueHalf2: the cue region's second half)",
    3: "the third region, drawn only under lsrepoch CueHalf1_CueHalf2_Mem: the delay, from the end of the cue region to the arms",
}

CORRECTIONS = {
    LASER_TRIAL_TYPE: dict(
        description="Laser region of the trial; which region a code is depends on the block's lsrepoch.",
        codes=LASER_TRIAL_TYPE_CODES,
        notes="Set by poisson_blocks_laser_scott.m: randsample([1 2 3]) under lsrepoch CueHalf1_CueHalf2_Mem, randsample([1 2]) under its other laser epochs.",
    ),
}


@cache
def converter_registry():
    """The registry ndx-tank-metadata ships, with CORRECTIONS applied."""
    shipped = load_registry()
    return Registry(replace(field, **CORRECTIONS[field.path]) if field.path in CORRECTIONS else field for field in shipped)
