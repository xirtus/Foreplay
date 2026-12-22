"""Measure rest conditioning of the shared tissue cage and an interior sliver."""

from itertools import combinations, product
import json
import math

from persona_tissue_reference import fixture, signed_volume


def delta(a, b):
    return tuple(x - y for x, y in zip(a, b))


def norm_squared(v):
    return sum(x * x for x in v)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def assess(points, tetrahedra):
    scaled_volumes = []
    conditions = []
    total_volume = 0.0
    for tet in tetrahedra:
        volume = signed_volume(points, tet)
        if not math.isfinite(volume) or volume <= 1e-10:
            return None
        total_volume += volume
        corners = [points[index] for index in tet]
        determinant = 6 * volume
        longest_edge_squared = max(norm_squared(delta(a, b)) for a, b in combinations(corners, 2))
        scaled_volumes.append(determinant / longest_edge_squared**1.5)
        for i, origin in enumerate(corners):
            a, b, c = [delta(point, origin) for j, point in enumerate(corners) if i != j]
            gradient_squared = sum(norm_squared(v) for v in (a, b, c))
            cofactors_squared = sum(norm_squared(v) for v in (cross(a, b), cross(b, c), cross(c, a)))
            conditions.append(math.sqrt(gradient_squared * cofactors_squared) / (3 * determinant))
    return {
        "minimum_scaled_rest_volume": min(scaled_volumes),
        "maximum_normalized_frobenius_condition": max(conditions),
        "total_rest_volume_m3": total_volume,
    }


def with_interior(boundary, interior):
    return [*boundary, list(interior)]


def improves(measured, previous, condition_tiebreak):
    volume_gain = measured["minimum_scaled_rest_volume"] - previous["minimum_scaled_rest_volume"]
    if volume_gain > 1e-12:
        return True
    return condition_tiebreak and abs(volume_gain) <= 1e-12 and (
        previous["maximum_normalized_frobenius_condition"] - measured["maximum_normalized_frobenius_condition"] > 1e-9
    )


def optimize(boundary, start, tetrahedra, condition_tiebreak=False):
    current = tuple(start)
    best = assess(with_interior(boundary, current), tetrahedra)
    if best is None:
        raise ValueError("conditioning starts from a valid positively oriented cage")
    counts = {"tried": 0, "accepted": 0, "invalid": 0, "no_improvement": 0}
    spans = [max(axis) - min(axis) for axis in zip(*boundary)]
    step = max(spans) / 4
    directions = [direction for direction in product((-1, 0, 1), repeat=3) if any(direction)]
    while step >= 1e-6:
        winner, winner_metrics = current, best
        for direction in directions:
            candidate = tuple(axis + step * dx for axis, dx in zip(current, direction))
            measured = assess(with_interior(boundary, candidate), tetrahedra)
            counts["tried"] += 1
            if measured is None:
                counts["invalid"] += 1
            elif improves(measured, winner_metrics, condition_tiebreak):
                winner, winner_metrics = candidate, measured
            else:
                counts["no_improvement"] += 1
        if winner == current:
            step /= 2
        else:
            counts["accepted"] += 1
            current, best = winner, winner_metrics
    counts["valid_candidates_superseded"] = counts["tried"] - counts["invalid"] - counts["no_improvement"] - counts["accepted"]
    return current, best, counts


def run():
    shared = fixture()
    points = shared["rest_points_m"]
    boundary = points[:-1]
    tets = shared["tetrahedra"]
    centre = tuple(sum(axis) / len(axis) for axis in zip(*boundary))
    report = {}
    for name, initial in (("canonical", points[-1]), ("sliver", (0.0001, 0.064, -0.061))):
        before = assess(with_interior(boundary, initial), tets)
        optimized, after, attempts = optimize(boundary, initial, tets)
        adjusted, after_adjusted, adjusted_attempts = optimize(boundary, initial, tets, condition_tiebreak=True)
        report[name] = {
            "start_m": initial, "optimized_m": optimized,
            "before": before, "after_centroid": assess(with_interior(boundary, centre), tets),
            "after_search": after, "candidates": attempts,
            "condition_tiebreak_m": adjusted, "after_condition_tiebreak": after_adjusted,
            "condition_tiebreak_candidates": adjusted_attempts,
        }
    return report


def verify(report):
    canonical = report["canonical"]
    sliver = report["sliver"]
    assert tuple(canonical["start_m"]) == canonical["optimized_m"]
    assert canonical["before"] == canonical["after_search"]
    before, after = sliver["before"], sliver["after_search"]
    assert after["minimum_scaled_rest_volume"] > 2 * before["minimum_scaled_rest_volume"]
    assert after["maximum_normalized_frobenius_condition"] < 0.5 * before["maximum_normalized_frobenius_condition"]
    assert math.isclose(after["total_rest_volume_m3"], before["total_rest_volume_m3"], abs_tol=1e-12)
    assert math.isclose(after["minimum_scaled_rest_volume"], canonical["before"]["minimum_scaled_rest_volume"], abs_tol=1e-6)
    adjusted = sliver["after_condition_tiebreak"]
    assert adjusted["maximum_normalized_frobenius_condition"] <= after["maximum_normalized_frobenius_condition"]
    assert math.isclose(adjusted["total_rest_volume_m3"], before["total_rest_volume_m3"], abs_tol=1e-12)
    assert sliver["candidates"]["invalid"] > 0
    assert sliver["candidates"]["no_improvement"] > 0


if __name__ == "__main__":
    result = run()
    verify(result)
    print(json.dumps(result, indent=2, allow_nan=False))
