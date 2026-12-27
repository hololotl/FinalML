"""Repartition existing shifts without changing their minute-by-minute coverage.

The draft plan is the target, including its existing overcoverage. Orders and
staffing requirements are deliberately not inputs to this optimization.
"""

from collections import Counter
from dataclasses import dataclass
import logging
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class PartitionResult:
    intervals: list[tuple[int, int]]
    status: str
    elapsed_seconds: float


def coverage_minutes(intervals):
    coverage = np.zeros(1440, dtype=int)
    for start, finish in intervals:
        coverage[start:finish] += 1
    return coverage


def partition_quality(
    intervals, preferred_min_minutes=240, *,
    preferred_long_minutes=None, reference_intervals=(),
):
    lengths = [finish - start for start, finish in intervals]
    short_quality = (
        sum(length < preferred_min_minutes for length in lengths),
        sum(max(preferred_min_minutes - length, 0) for length in lengths),
    )
    if preferred_long_minutes is None:
        return short_quality + (len(lengths), sum(length * length for length in lengths))
    reference = Counter(
        interval for interval in reference_intervals
        if interval[1] - interval[0] >= preferred_long_minutes
    )
    retained = sum((reference & Counter(intervals)).values())
    long_minutes = sum(length for length in lengths if length >= preferred_long_minutes)
    return short_quality + (-retained, len(lengths), -long_minutes, sum(length * length for length in lengths))


def optimize_partition(
    intervals, *, max_minutes, open_intervals=(),
    preferred_min_minutes=240, time_limit_seconds=1.0,
    preferred_long_minutes=None,
):
    """Find a better joint partition; retain the draft on failure or timeout.

    Boundaries are whole hours plus the exact boundaries already present in
    the draft/work windows (e.g. 07:30). A short shift is a soft penalty, so an
    isolated one-hour peak is never discarded or silently extended. Locations
    preferring long shifts preserve existing long intervals before balancing;
    adjacent medium shifts are considered even without a short remainder.
    """
    started = time.perf_counter()
    original = sorted((int(start), int(finish)) for start, finish in intervals)

    def result(chosen, status):
        return PartitionResult(chosen, status, time.perf_counter() - started)

    if not original:
        return result(original, "empty")
    if any(not 0 <= start < finish <= 1440 for start, finish in original):
        raise ValueError("Shift boundaries must be integer minutes within one day")
    if any(finish - start > max_minutes for start, finish in original):
        return result(original, "draft_exceeds_limit")
    if (not partition_quality(original, preferred_min_minutes)[0]
            and (preferred_long_minutes is None or len(original) == 1)):
        return result(original, "no_short_shifts")

    def quality(chosen):
        return partition_quality(
            chosen, preferred_min_minutes,
            preferred_long_minutes=preferred_long_minutes, reference_intervals=original,
        )

    target = coverage_minutes(original)
    points = set(range(0, 1441, 60))
    points.update(point for interval in original for point in interval)
    points.update(point for interval in open_intervals for point in interval)
    points = sorted(point for point in points if 0 <= point <= 1440)
    cells = list(zip(points, points[1:]))
    candidates = []
    for index, start in enumerate(points[:-1]):
        for finish in points[index + 1:]:
            if finish - start > max_minutes:
                break
            if not np.all(target[start:finish] > 0):
                break
            if open_intervals and not any(
                left <= start and finish <= right for left, right in open_intervals
            ):
                continue
            candidates.append((start, finish))

    # The original intervals must be feasible in the same model.
    if not set(original).issubset(candidates):
        return result(original, "draft_outside_windows")
    count = len(original)
    cover = np.array([
        [int(start <= left and right <= finish) for start, finish in candidates]
        for left, right in cells
    ], dtype=float)
    reference = Counter(
        interval for interval in original
        if preferred_long_minutes is not None and interval[1] - interval[0] >= preferred_long_minutes
    )
    # Auxiliary integer variables count retained original long intervals. They
    # are capped by the original multiplicity, so duplicates cannot earn extra
    # retention credit merely by creating more copies of one interval.
    reference_items = list(reference.items())
    candidate_count = len(candidates)
    extra_count = len(reference_items)
    cover = np.pad(cover, ((0, 0), (0, extra_count)))
    counts = np.r_[np.ones(candidate_count), np.zeros(extra_count)][None, :]
    matrix = np.vstack((cover, counts))
    expected = np.array([target[left] for left, _ in cells], dtype=float)
    lower = np.append(expected, 0)
    upper = np.append(expected, count)
    constraints = [LinearConstraint(matrix, lower, upper)]
    if reference_items:
        candidate_indices = {interval: index for index, interval in enumerate(candidates)}
        retained_constraints = np.zeros((extra_count, candidate_count + extra_count))
        for index, (interval, _) in enumerate(reference_items):
            retained_constraints[index, candidate_indices[interval]] = -1
            retained_constraints[index, candidate_count + index] = 1
        constraints.append(LinearConstraint(retained_constraints, -np.inf, 0))
    lengths = np.array([finish - start for start, finish in candidates])
    # One fewer short shift dominates every possible change in short deficit.
    short_cost = (
        (lengths < preferred_min_minutes) * (preferred_min_minutes * count + 1)
        + np.maximum(preferred_min_minutes - lengths, 0)
    ).astype(float)
    short_cost = np.pad(short_cost, (0, extra_count))
    bounds = Bounds(
        np.zeros(candidate_count + extra_count),
        np.r_[np.full(candidate_count, count), [n for _, n in reference_items]],
    )

    def solve(cost):
        remaining = time_limit_seconds - (time.perf_counter() - started)
        if remaining <= 0:
            return None
        try:
            return milp(
                cost, integrality=np.ones(candidate_count + extra_count), bounds=bounds,
                constraints=constraints,
                options={"time_limit": remaining, "mip_rel_gap": 0.0},
            )
        except Exception:
            logging.getLogger(__name__).exception("Shift partition solver failed; retaining draft coverage")
            return None

    def unpack(solution):
        if solution is None or solution.x is None:
            return None
        amounts = np.rint(solution.x).astype(int)
        if np.max(np.abs(solution.x - amounts)) > 1e-6 or np.any(amounts < 0):
            return None
        chosen = [interval for interval, n in zip(candidates, amounts[:candidate_count]) for _ in range(n)]
        if len(chosen) > count or not np.array_equal(coverage_minutes(chosen), target):
            return None
        return chosen

    first = solve(short_cost)
    best = unpack(first)
    if best is None:
        return result(original, "solver_fallback")
    short_optimum = float(short_cost @ np.rint(first.x))
    constraints.append(LinearConstraint(short_cost[None, :], short_optimum, short_optimum))
    choices = [original, best]
    if reference_items:
        retention_cost = np.r_[np.zeros(candidate_count), -np.ones(extra_count)]
        retained_solution = solve(retention_cost)
        retained_plan = unpack(retained_solution)
        if retained_plan is not None:
            choices.append(retained_plan)
            retained_optimum = float(retention_cost @ np.rint(retained_solution.x))
            constraints.append(LinearConstraint(retention_cost[None, :], retained_optimum, retained_optimum))
        else:
            # Do not let a later balancing pass discard long shifts simply
            # because the retention pass ran out of time.
            best = min(choices, key=quality)
            return result(sorted(best), "optimized" if quality(best) < quality(original) else "unchanged")
    # With short quality and long retention fixed, prefer fewer shifts. For
    # long-shift locations, maximize hours in 10-14h shifts before balancing.
    existing = Counter(original)
    if preferred_long_minutes is None:
        balance_cost = count + 1 + (lengths / max_minutes) ** 2
    else:
        long_reward = np.where(lengths >= preferred_long_minutes, lengths, 0)
        count_weight = count * max_minutes * (count + 1) + count + 1
        balance_cost = count_weight - long_reward * (count + 1) + (lengths / max_minutes) ** 2
    balance_cost += np.array([0 if interval in existing else 1e-9 for interval in candidates])
    balance_cost = np.pad(balance_cost, (0, extra_count))
    second = solve(balance_cost)
    refined = unpack(second)
    if refined is not None:
        choices.append(refined)
    best = min(choices, key=quality)
    if quality(best) >= quality(original):
        return result(original, "unchanged")
    return result(sorted(best), "optimized")
