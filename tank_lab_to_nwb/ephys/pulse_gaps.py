"""Which logged ViRMEn iterations have no pulse in a recording that lost some, and when they happened. numpy only.

ViRMEn logs an iteration's time, then sends its pulse. On the lab's rigs the delay between the two is constant to a few
ms within a trial, except when ViRMEn stalls after logging: then the pulse is late, by up to the whole stall. How late is
much the same after every stall of the same length, so the session's complete trials tell. Once that and a trial's usual
delay are known, a pulse says which iteration it belongs to: never a later one than the one just logged, and nearly
always the one it follows by the expected delay.

Pulses are lost while the rig's writes to the line are held up. Each pulse is a thread of its own that sets the shared line
high, waits 2 ms and sets it low; held-up pulses overlap, and one that sets a line already high has no rise. Of the gaps
that times alone place without doubt, 91 % are beside a pulse that lasted too long, though only 0.3 % of all pulses do,
and every pulse cut short (by the low write of the one before) is in a trial that lost some. So a pulse of odd length is
evidence of where a gap is, and each rise is still one iteration's. `match_pulses` finds the assignment of
pulses to logged iterations, in order, that costs least under that description, exactly (dynamic programming), and what
the next-best ones are.

Trials that already have one pulse per logged iteration, each where the log says, are left alone.
"""

from dataclasses import dataclass, field

import numpy as np

# All limits come from the whole trials of 48 OneBox and 23 NIDQ sessions (docs/ephys-timing.md, "Missing OneBox pulses").
EARLY = 0.005  # s: a pulse ahead of its trial's usual delay by more isn't this iteration's; the earliest real one was 4.8 ms
ON_TIME = 0.003  # s: beyond this a pulse counts as late; 99 % of the others are within 2.2 ms
# How often a pulse is late, by the gap to the next logged iteration (up to s, share): short gaps are frames, long ones
# are stalls, which nearly always hold up the pulse. On a frame a late pulse is ever rarer the later it is.
LATE = ((0.012, 0.32), (0.020, 0.0075), (0.040, 0.2), (0.080, 0.3), (np.inf, 0.98))
LATE_SCALE = 3.6  # ms: on frames, 1 in 300 pulses are over 3 ms late, 1 in 2,500 over 10 ms, 1 in 40,000 over 18 ms
STALL = 0.03  # s: a longer gap to the next logged iteration is a stall, and holds up the pulse
LIKE_STALLS, LIKE_LENGTH, MIN_LIKE_STALLS = 15, 0.2, 5  # how many of the most similar stalls, within what share of the length
LIKE_RANGE = 60  # the most similar stalls that bound the pulse's time
OVERTAKEN_COST = 13.0  # a pulse later than the next iteration's: 1 in 20,000 frames, over tens of ms
ODD = 0.2  # a pulse longer or shorter than usual by more than this share had its writes held up; 1 in 300 is
HELD_COST = 3.0  # iterations lost while the pulse before was still high: 1 in 13 such pulses
BESIDE_ODD_COST = 5.5  # iterations lost just before or after an odd pulse: 1 in 250 of them
LOST_COST = 11.0  # iterations lost elsewhere: 1 in 80,000 pulses
# A trial's first pulse is known by the trial's own pulse, since its delay from the log varies by tens of ms: within the
# first window in 99 % of trials, the second in all but 1 in 1,000. It also comes well before the second is due.
FIRST_WINDOWS = ((0.006, np.log(12)), (0.009, np.log(12) + 4), (np.inf, 12.0))  # (s either side, cost)
# The two pulses come in either order, about 3.5 ms apart (2.3 to 5.5), so no constant between them is a better estimate
# of the first iteration than the trial's pulse itself: 3.5 ms off in the median, 5.1 in 95 % and 7.6 in 99.9 % of trials.
FIRST_ERROR = 0.008  # s
FIRST_AHEAD, FIRST_NOT_AHEAD_COST = 0.002, 4.0  # s: 1 in 100 first pulses are less ahead than this
SECOND = ((-0.002, 6.0), (0.0032, 1.9), (0.006, 2.6), (0.007, 3.2), (0.008, 4.7))  # (up to s late, cost): it varies too
MARGIN = np.log(100)  # an assignment at least 1/100 as likely as the best is still possible
MAX_MISSING_FRACTION = 0.25  # of the logged iterations of a stretch of trials
MIN_ON_TIME_FRACTION = 0.8  # of the matched pulses of a trial with a gap
NEIGHBOURS = 5  # whole trials on each side that give the usual delay


class PulseGapError(ValueError):
    """The pulses can't be matched to the log well enough to trust."""


@dataclass(frozen=True)
class PulseMatch:
    """One entry per logged iteration, in session order."""

    pulse: np.ndarray  # index into the pulses given, -1 where the iteration has none
    seconds: np.ndarray  # the pulse's time, or the estimate where there is none
    earliest: np.ndarray  # bounds on the time of an iteration that is estimated or uncertain; its own time elsewhere
    latest: np.ndarray
    uncertain: np.ndarray  # another assignment is nearly as good and gives this iteration another pulse, or none
    from_trial_pulse: np.ndarray  # estimated at the trial's own pulse, as a trial's first iteration is
    trials: list = field(default_factory=list)  # 0-based trials that were matched here, the rest having had every pulse

    @property
    def missing(self):
        return self.pulse < 0

    @property
    def possible_error(self):
        """Seconds the time could be off by, for iterations that are estimated or uncertain; 0 for the rest."""
        return np.maximum(self.latest - self.seconds, self.seconds - self.earliest)


def _usual_delays(logged, pulses, first, last, runs):
    """Each trial's usual delay from log to pulse, from the whole trials around it on the same ViRMEn clock.

    Per trial, the delay at each logged iteration: the clocks drift by a few ms over the longest trials.
    """
    own = np.array([np.median(pulses[a:b] - times) if b - a == times.size and times.size > 2 else np.nan for times, a, b in zip(logged, first, last)])
    middle = np.array([np.median(times) for times in logged])
    delays = [np.full(times.size, np.nan) for times in logged]
    for run in np.unique(runs):
        whole = np.flatnonzero((runs == run) & np.isfinite(own))
        for trial in np.flatnonzero(runs == run):
            at = np.searchsorted(whole, trial)
            near = np.concatenate([whole[max(0, at - NEIGHBOURS) : at], whole[at : at + NEIGHBOURS + 1]])
            if near.size:
                gaps = np.diff(middle[near])
                drift = np.median(np.diff(own[near]) / gaps) if near.size > 2 else 0.0
                delays[trial] = np.median(own[near] - drift * middle[near]) + drift * logged[trial]
    return delays


def _held_up(gaps, seen_gaps, seen_late):
    """How late the pulse is when its iteration is followed by a gap of `gaps` s, from complete trials' (gap, lateness).

    Returns (lateness, least, most) per gap, NaN for one that isn't a stall or has too few stalls like it.
    """
    out = np.full((3, gaps.size), np.nan)
    order = np.argsort(seen_gaps)
    seen_gaps, left = seen_gaps[order], (seen_gaps - seen_late)[order]  # the time left until the next iteration varies least
    for i in np.flatnonzero(gaps > STALL):
        like = np.flatnonzero(np.abs(seen_gaps - gaps[i]) <= LIKE_LENGTH * gaps[i])
        if like.size >= MIN_LIKE_STALLS:
            like = like[np.argsort(np.abs(seen_gaps[like] - gaps[i]), kind="stable")]
            most, least = left[like[:LIKE_RANGE]].min(), left[like[:LIKE_RANGE]].max()
            out[:, i] = gaps[i] - np.array([np.median(left[like[:LIKE_STALLS]]), least, most])
    return np.maximum(out, 0.0)


def _costs(offset, ahead, held):
    """Minus the log of how likely (per ms) a pulse is `offset` s after its iteration's usual time, when the next
    iteration's usual time is `ahead` s after it, and stalls like that hold it up by `held` s (NaN if not known)."""
    away, gap = np.abs(offset) * 1e3, np.clip(ahead, 0.001, 10.0) * 1e3
    on_time = np.minimum(0.3 + away / 0.3, 4.8 + 1.4 * away)  # 85 % within 0.5 ms, 98 % within 1, 1 in 6,000 over 3 early
    late = np.select([ahead <= limit for limit, _ in LATE], [share for _, share in LATE])
    after = np.where(ahead <= LATE[1][0], np.log(LATE_SCALE / late) + away / LATE_SCALE, np.log(gap / late))
    # After a stall the pulse is within 1 ms of its place after stalls like it in half the cases, within 9 ms in 90 %.
    missed = np.abs(offset - held) * 1e3
    like = -np.log(0.3 * np.exp(-missed / 0.8) + 0.03 * np.exp(-missed / 6) + 0.05 / gap)
    after = np.where(np.isnan(held), after, like)
    on_time = np.where(np.isnan(held), on_time, np.inf)
    after = np.where(offset > ahead + ON_TIME, OVERTAKEN_COST, after)
    return np.where(offset < -EARLY, np.inf, np.where((offset > 0) | ~np.isnan(held), np.minimum(on_time, after), on_time))


def _assign(due, held, pulses, falls, width, trial_pulse, following):
    """The least-cost iteration of every pulse, in order, and which others are within MARGIN: (iteration, possible).

    `held` is how long the stall after each holds up its pulse (`_held_up`), `falls` when each pulse ended, `width` how long pulses usually are, `trial_pulse` each first iteration's trial pulse (NaN for the others), and
    `following` when the iteration after these is due.
    """
    n, n_missing = pulses.size, due.size - pulses.size
    ahead = np.diff(np.append(due, following))
    # Pulse i can be iteration i + j, for j missing iterations before it; j never decreases.
    iteration = np.arange(n)[:, None] + np.arange(n_missing + 1)
    offset = pulses[:, None] - due[iteration]
    from_trial = np.abs(pulses[:, None] - trial_pulse[iteration])
    first = np.select([from_trial <= window for window, _ in FIRST_WINDOWS], [cost for _, cost in FIRST_WINDOWS])
    first = first + np.where(offset > ahead[iteration] - FIRST_AHEAD, FIRST_NOT_AHEAD_COST, 0)
    is_first = ~np.isnan(trial_pulse)
    is_second = np.concatenate([[False], is_first[:-1]]) & ~is_first
    other = _costs(offset, ahead[iteration], held[iteration])
    second = np.select([offset < -ON_TIME] + [offset <= limit for limit, _ in SECOND], [np.inf] + [cost for _, cost in SECOND], np.inf)
    other = np.where(is_second[iteration] & np.isfinite(second), second, other)
    cost = np.where(is_first[iteration], np.where(offset < -EARLY, np.inf, first), other)
    # Losing iterations after pulse i, the first of them i + j + 1: likely only beside an odd pulse.
    odd = np.abs(falls - pulses - width) > ODD * width
    held = (odd & (falls - pulses > width))[:, None] & (np.append(due, following)[iteration + 1] <= falls[:, None])
    loss = np.where(held, HELD_COST, np.where((odd | np.append(odd[1:], False))[:, None], BESIDE_ODD_COST, LOST_COST))
    forward, backward = np.empty_like(cost), np.empty_like(cost)
    before = np.full(n_missing + 1, LOST_COST)
    before[0] = 0.0
    for i in range(n):
        forward[i] = before + cost[i]
        fewer = np.minimum.accumulate(forward[i] + loss[i])
        before = np.minimum(forward[i], np.append(np.inf, fewer[:-1]))
    if not np.isfinite(before[-1]):
        return None, None
    after = np.full(n_missing + 1, np.inf)
    after[-1] = 0.0
    for i in range(n - 1, -1, -1):
        more = np.minimum.accumulate(after[::-1])[::-1]
        backward[i] = np.minimum(after, loss[i] + np.append(more[1:], np.inf))
        after = backward[i] + cost[i]
    total = before[-1]
    # Walk back through the forward table, so the choices are one assignment even when several cost the same.
    chosen, j = np.empty(n, dtype=np.int64), n_missing
    for i in range(n - 1, -1, -1):
        if j:
            lost = forward[i, :j] + loss[i, :j]
            if lost.min() < forward[i, j]:
                j = int(np.argmin(lost))
        chosen[i] = i + j
    return chosen, forward + backward <= total + MARGIN


def match_pulses(logged, pulses, falls, trial_pulses, counts, end):
    """Match a session's iteration pulses to its logged iterations when some pulses are missing. All times in seconds.

    `logged`: per trial, each iteration's time on ViRMEn's elapsed clock (the trial's start included). `pulses`: every
    iteration pulse of the recording, sorted, and `falls` when each ended. `trial_pulses`: one per logged trial.
    `counts`: how many of `pulses` each trial has by the usual boundary rule, which puts the pulses before the first
    trial (len(pulses) - sum(counts)) in none. `end`: when the recording stops. Raises PulseGapError when the match can't
    be trusted.
    """
    logged = [np.asarray(times, dtype="float64") for times in logged]
    pulses, falls, trial_pulses = (np.asarray(times, dtype="float64") for times in (pulses, falls, trial_pulses))
    sizes, counts = np.array([times.size for times in logged]), np.asarray(counts)
    if trial_pulses.size != len(logged) or counts.size != len(logged):
        raise PulseGapError(f"{trial_pulses.size} trial pulses for {len(logged)} logged trials")
    last = pulses.size - counts.sum() + np.cumsum(counts)
    first = last - counts
    runs = np.concatenate([[0], np.cumsum([b[0] < a[-1] for a, b in zip(logged, logged[1:])])])
    width = np.median(falls - pulses)
    delays = _usual_delays(logged, pulses, first, last, runs)
    begins = np.concatenate([[0], np.cumsum(sizes)])
    pulse, seconds = np.full(begins[-1], -1, dtype=np.int64), np.full(begins[-1], np.nan)
    earliest, latest, uncertain = seconds.copy(), seconds.copy(), np.zeros(begins[-1], dtype=bool)

    # A trial can have the right count with a gap when it also got the next trial's first pulse, so its pulses are
    # checked against the log as well.
    fine = counts == sizes
    for t in np.flatnonzero(fine & np.array([np.all(np.isfinite(d)) for d in delays])):
        late = pulses[first[t] : last[t]] - logged[t] - delays[t]
        fine[t] = late.min() >= -EARLY and abs(np.median(late)) <= EARLY
    for t in range(len(logged) - 1):
        following = logged[t + 1][0] + delays[t + 1][0]
        if runs[t] == runs[t + 1] and counts[t] and pulses[last[t] - 1] >= following - EARLY:
            fine[t : t + 2] = False
    for t in np.flatnonzero(fine):
        at = slice(begins[t], begins[t + 1])
        pulse[at] = np.arange(first[t], last[t])
        seconds[at] = earliest[at] = latest[at] = pulses[first[t] : last[t]]
    # Each iteration's gap to the next logged one, and how late its pulse was in the trials that need no matching. A
    # trial's last iteration is followed by what happens between trials, so it is compared with other last ones.
    gap = np.full(begins[-1], np.nan)
    for t in range(len(logged)):
        at = slice(begins[t], begins[t + 1])
        gap[at] = np.diff(np.append(logged[t], logged[t + 1][0] if t + 1 < len(logged) and runs[t] == runs[t + 1] else np.nan))
    late = seconds - np.concatenate(logged) - np.concatenate(delays)
    is_last = np.zeros(begins[-1], dtype=bool)
    is_last[begins[1:] - 1] = True
    held = np.full((3, begins[-1]), np.nan)
    after_first = np.ones(begins[-1], dtype=bool)
    after_first[begins[:-1]] = False
    for kind in (is_last, ~is_last & after_first):
        seen = kind & np.isfinite(late) & (gap > STALL)
        wanted = np.flatnonzero(kind & np.isnan(seconds))
        held[:, wanted] = _held_up(gap[wanted], gap[seen], late[seen])
    # Neighbouring trials that are off are matched together, since a pulse at their boundary can be on the wrong side.
    off = np.flatnonzero(~fine)
    for group in np.split(off, np.flatnonzero(np.diff(off) > 1) + 1) if off.size else []:
        a, b = group[0], group[-1]
        name = f"trial {a + 1}" if a == b else f"trials {a + 1} to {b + 1}"
        mine, n = np.arange(first[a], last[b]), int(sizes[a : b + 1].sum())
        n_missing = n - mine.size
        if n_missing < 0:
            raise PulseGapError(f"{name}: {-n_missing} more pulses than the {n} logged iterations")
        if n_missing > MAX_MISSING_FRACTION * n:
            raise PulseGapError(f"{name}: {n_missing} of {n} logged iterations have no pulse, more than {MAX_MISSING_FRACTION:.0%}")
        delay = np.concatenate(delays[a : b + 1])
        if not np.all(np.isfinite(delay)):
            raise PulseGapError(f"{name}: no trial on the same ViRMEn clock has every pulse, so the usual delay from log to pulse isn't known")
        # The last iteration's pulse comes before the next trial's first is due. At the end of the log nothing bounds it.
        following = logged[b + 1][0] + delays[b + 1][0] if b + 1 < len(logged) and runs[b + 1] == runs[b] else np.inf
        trial = np.repeat(group, sizes[a : b + 1])
        times = np.concatenate([logged[t] for t in group])
        start = np.concatenate([[True], np.diff(trial) > 0])
        trial_pulse = np.where(start, trial_pulses[trial], np.nan)
        for _ in range(3):
            due = times + delay
            chosen, possible = _assign(due, held[0, begins[a] : begins[b + 1]], pulses[mine], falls[mine], width, trial_pulse, following)
            if chosen is None:
                raise PulseGapError(f"{name}: no assignment of the pulses to the logged iterations keeps every pulse after its iteration was logged")
            # The trial's own pulses refine its delay.
            late = pulses[mine] - due[chosen]
            moved = np.array([np.median(late[trial[chosen] == t]) if np.any(trial[chosen] == t) else 0.0 for t in group])
            if np.any(np.abs(moved) > EARLY):
                raise PulseGapError(f"{name}: the pulses sit {np.abs(moved).max() * 1e3:.1f} ms from where the neighbouring trials' delay puts them")
            delay = delay + moved[trial - a]
            if np.all(np.abs(moved) < 1e-5):
                break
        for t in group:
            on_time = np.abs(late[trial[chosen] == t]) <= EARLY
            if not on_time.size or on_time.mean() < MIN_ON_TIME_FRACTION:
                raise PulseGapError(f"trial {t + 1}: only {on_time.mean() if on_time.size else 0:.0%} of its pulses follow the log within {EARLY * 1e3:.0f} ms")
        at = slice(begins[a], begins[b + 1])
        found = _place(due, held[:, at], chosen, possible, pulses[mine], trial_pulse, following, end)
        if isinstance(found, str):
            raise PulseGapError(f"{name}: {found}")
        index, seconds[at], earliest[at], latest[at], uncertain[at] = found
        pulse[at] = np.where(index >= 0, index + first[a], -1)
    if np.any(np.diff(seconds) <= 0):
        t = int(np.searchsorted(begins, np.flatnonzero(np.diff(seconds) <= 0)[0], side="right"))
        raise PulseGapError(f"trial {t}: its iterations' times don't increase")
    from_trial_pulse = np.zeros(begins[-1], dtype=bool)
    from_trial_pulse[begins[:-1]] = pulse[begins[:-1]] < 0
    return PulseMatch(pulse, seconds, earliest, latest, uncertain, from_trial_pulse, [int(t) for t in off])


def _place(due, held, chosen, possible, pulses, trial_pulse, following, end):
    """Times and bounds for one group's iterations: measured where a pulse was chosen, estimated elsewhere."""
    n = due.size
    index = np.full(n, -1, dtype=np.int64)
    index[chosen] = np.arange(chosen.size)
    missing = index < 0
    seconds = np.where(missing, np.nan, pulses[np.maximum(index, 0)])
    # A pulse was sent after its iteration was logged and, barring a hold-up, before the next one was. After a stall it
    # comes within the range seen after stalls like it.
    earliest, latest = due - EARLY, np.append(due[1:], following if np.isfinite(following) else end) + ON_TIME
    known = np.isfinite(held[0])
    earliest[known], latest[known] = (due + held[1] - ON_TIME)[known], np.minimum(due + held[2] + ON_TIME, latest)[known]
    is_first = ~np.isnan(trial_pulse)
    earliest[is_first], latest[is_first] = trial_pulse[is_first] - FIRST_ERROR, trial_pulse[is_first] + FIRST_ERROR
    # An estimate is the logged time plus the trial's usual delay, plus what stalls like the one after it add. A trial's
    # first iteration, whose own delay is longer and varies, is at its trial's pulse, which the same call sent.
    due = due + np.where(known, held[0], 0)
    guess = np.where(is_first, trial_pulse, due)
    gaps = np.flatnonzero(missing)
    for run in np.split(gaps, np.flatnonzero(np.diff(gaps) > 1) + 1) if gaps.size else []:
        low = seconds[run[0] - 1] if run[0] else guess[0] - 2 * EARLY
        high = seconds[run[-1] + 1] if run[-1] + 1 < n else min(latest[-1], end)
        value = guess[run]
        if value[0] <= low or value[-1] >= high or np.any(np.diff(value) <= 0):
            # A late or long pulse beside the gap leaves less room than the log: share it out in the log's proportions.
            left = due[run[0] - 1] if run[0] else due[0] - 2 * EARLY
            right = due[run[-1] + 1] if run[-1] + 1 < n else latest[-1]
            value = low + (due[run] - left) / (right - left) * (high - low)
        if value[-1] >= end or not np.all(np.diff(np.concatenate([[low], value, [high]])) > 0):
            return "the recording ends before its last iterations would have had their pulses"
        seconds[run] = value
        earliest[run], latest[run] = np.maximum(earliest[run], low), np.minimum(latest[run], high)
    earliest, latest = np.minimum(earliest, seconds), np.maximum(latest, seconds)
    # Other assignments nearly as good: every pulse an iteration could have, or none.
    uncertain = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(possible.sum(axis=1) > 1):
        could = i + np.flatnonzero(possible[i])
        uncertain[could[0] : could[-1] + 1] = True
        np.minimum.at(earliest, could, pulses[i])
        np.maximum.at(latest, could, pulses[i])
    sure = ~missing & ~uncertain
    return index, seconds, np.where(sure, seconds, earliest), np.where(sure, seconds, latest), uncertain
