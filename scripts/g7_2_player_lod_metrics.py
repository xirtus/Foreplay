#!/usr/bin/env python3
"""G7-2 Player 1280x720 round-58 metrics against the round-57 contract.

Reads the raw RGBA captures written by
crates/foreplay-player/examples/g7_2_player_lod_capture.rs.
Pure stdlib; no numpy/PIL.
"""
import json
import os
import sys

W, H = 1280, 720
ROOT = sys.argv[1] if len(sys.argv) > 1 else "port_mounts/persona-g7-2-player-round58"
CONTRACT = sys.argv[2] if len(sys.argv) > 2 else "docs/persona/gates/G7-2-tolerance-contract-round57.json"
BOUNDARIES = [
    ("6m", 6.0, "main_d6.0", "prev_d6.0", "nohair_d6.0", "HeroLod0", "NearLod1"),
    ("18m", 18.0, "main_d18.0", "prev_d18.0", "nohair_d18.0", "NearLod1", "CrowdLod2"),
    ("45m", 45.0, "main_d45.0", "prev_d45.0", "nohair_d45.0", "CrowdLod2", "ImpostorLod3"),
]
THRESHOLDS = {
    "adjacent_full_character_silhouette_iou_min": 0.99,
    "uncovered_gap_max_connected_bbox_px": [2, 2],
    "uncovered_hole_area_max_pct_character_mask": 0.05,
    "outside_hair_lod_region_max_channel_delta_255": 8,
    "boundary_pop_cluster_max_bbox_px": [2, 2],
    "anti_alias_band_px": 1,
}


def load(name):
    path = os.path.join(ROOT, name + ".rgba")
    data = open(path, "rb").read()
    if len(data) != W * H * 4:
        raise SystemExit(f"{path}: expected {W*H*4} bytes, got {len(data)}")
    return data


def bg_at_corner(img):
    # Contract: non-background mask = per-channel difference from corner background > 2/255.
    return img[0], img[1], img[2], img[3]


def char_mask(img):
    bg = bg_at_corner(img)
    mask = bytearray(W * H)
    for i in range(W * H):
        j = i * 4
        if (
            abs(img[j] - bg[0]) > 2
            or abs(img[j + 1] - bg[1]) > 2
            or abs(img[j + 2] - bg[2]) > 2
            or abs(img[j + 3] - bg[3]) > 2
        ):
            mask[i] = 1
    return mask


def changed_mask(a, b):
    out = bytearray(W * H)
    for i in range(W * H):
        j = i * 4
        if (
            abs(a[j] - b[j]) > 2
            or abs(a[j + 1] - b[j + 1]) > 2
            or abs(a[j + 2] - b[j + 2]) > 2
            or abs(a[j + 3] - b[j + 3]) > 2
        ):
            out[i] = 1
    return out


def max_channel_delta(a, b, i):
    j = i * 4
    return max(
        abs(a[j] - b[j]),
        abs(a[j + 1] - b[j + 1]),
        abs(a[j + 2] - b[j + 2]),
        abs(a[j + 3] - b[j + 3]),
    )


def components(mask, connectivity=4):
    """Return components as (area, minx, miny, maxx, maxy, touches_border) or
    (area, bbox) without border flag. Pure Python iterative flood fill."""
    n = W * H
    seen = bytearray(n)
    out = []
    if connectivity == 4:
        nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        nbrs = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))
    for start in range(n):
        if not mask[start] or seen[start]:
            continue
        stack = [start]
        seen[start] = 1
        area = 0
        minx = maxx = start % W
        miny = maxy = start // W
        border = False
        while stack:
            p = stack.pop()
            area += 1
            x = p % W
            y = p // W
            if x == 0 or y == 0 or x == W - 1 or y == H - 1:
                border = True
            if x < minx:
                minx = x
            if x > maxx:
                maxx = x
            if y < miny:
                miny = y
            if y > maxy:
                maxy = y
            for dx, dy in nbrs:
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0 or nx >= W or ny >= H:
                    continue
                q = ny * W + nx
                if mask[q] and not seen[q]:
                    seen[q] = 1
                    stack.append(q)
        out.append((area, minx, miny, maxx, maxy, border))
    return out


def bbox_size(c):
    return [c[3] - c[1] + 1, c[4] - c[2] + 1]


def main():
    report = {
        "schema": "foreplay.persona.g7-2-player-metrics/1",
        "round": 58,
        "contract": CONTRACT,
        "capture_root": ROOT,
        "viewport": {"width": W, "height": H, "vertical_fov_deg": 60.0},
        "thresholds": THRESHOLDS,
        "mask_definitions": {
            "character_mask": "max abs RGBA delta from corner pixel > 2",
            "hair_lod_mask": "union of tier and previous-tier captures' changed pixels (>2 max channel) vs the same-distance nohair baseline",
            "gap": "prev character mask minus new character mask, discarding gap pixels whose 3x3 neighbourhood touches the new mask (1px anti-alias band)",
            "hole": "background components fully enclosed by the new character mask (4-connectivity)",
            "boundary_pop": "connected components of pixels whose max channel delta between prev and new capture >2 (4-connectivity)",
        },
        "boundaries": {},
    }
    all_pass = True
    for key, dist, main_name, prev_name, nohair_name, prev_tier, new_tier in BOUNDARIES:
        main = load(main_name)
        prev = load(prev_name)
        nohair = load(nohair_name)
        cm_new = char_mask(main)
        cm_prev = char_mask(prev)
        n_new = sum(cm_new)
        n_prev = sum(cm_prev)
        inter = sum(1 for i in range(W * H) if cm_new[i] and cm_prev[i])
        union = sum(1 for i in range(W * H) if cm_new[i] or cm_prev[i])
        iou = inter / union if union else 1.0
        symdiff = union - inter

        # gap (higher-tier mask minus new-tier mask), drop 1px AA band
        gap_raw = bytearray(W * H)
        for i in range(W * H):
            if cm_prev[i] and not cm_new[i]:
                gap_raw[i] = 1
        gap_filtered = bytearray(W * H)
        for i in range(W * H):
            if not gap_raw[i]:
                continue
            y, x = divmod(i, W)
            aa = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < W and 0 <= ny < H and cm_new[ny * W + nx]:
                        aa = True
                        break
                if aa:
                    break
            if not aa:
                gap_filtered[i] = 1
        gap_comps = components(gap_filtered)
        gap_bbox = max((bbox_size(c) for c in gap_comps), key=lambda b: b[0] * b[1], default=[0, 0])

        # interior holes in the new-tier character mask
        inv = bytearray(1 if not cm_new[i] else 0 for i in range(W * H))
        inv_comps = components(inv)
        holes = [c for c in inv_comps if not c[5]]
        hole_px = sum(c[0] for c in holes)
        hole_pct = (100.0 * hole_px / n_new) if n_new else 0.0
        hole_bbox = max((bbox_size(c) for c in holes), key=lambda b: b[0] * b[1], default=[0, 0])

        # hair/LOD-region mask: union of changed-vs-nohair for both budgets
        hair = changed_mask(main, nohair)
        hp = changed_mask(prev, nohair)
        for i in range(W * H):
            if hp[i]:
                hair[i] = 1
        hair_px = sum(hair)

        # outside-hair preservation
        outside_max = 0
        outside_gt8 = 0
        for i in range(W * H):
            if hair[i]:
                continue
            dlt = max_channel_delta(prev, main, i)
            if dlt > outside_max:
                outside_max = dlt
            if dlt > 8:
                outside_gt8 += 1

        # boundary pop: changed pixels between prev/new same-distance captures
        pop = changed_mask(prev, main)
        pop_px = sum(pop)
        pop_comps = components(pop)
        pop_bbox = max((bbox_size(c) for c in pop_comps), key=lambda b: b[0] * b[1], default=[0, 0])
        pop_area = max((c[0] for c in pop_comps), default=0)

        checks = {
            "silhouette_iou": iou >= THRESHOLDS["adjacent_full_character_silhouette_iou_min"],
            "gap_bbox": gap_bbox[0] <= 2 and gap_bbox[1] <= 2,
            "hole_pct": hole_pct <= THRESHOLDS["uncovered_hole_area_max_pct_character_mask"],
            "outside_lod_delta": outside_max <= THRESHOLDS["outside_hair_lod_region_max_channel_delta_255"],
            "boundary_pop_bbox": pop_bbox[0] <= 2 and pop_bbox[1] <= 2,
        }
        passed = all(checks.values())
        all_pass = all_pass and passed
        report["boundaries"][key] = {
            "distance_m": dist,
            "previous_tier": prev_tier,
            "new_tier": new_tier,
            "eval_size_px": [W, H],
            "character_mask_prev_px": n_prev,
            "character_mask_new_px": n_new,
            "silhouette_intersection_px": inter,
            "silhouette_union_px": union,
            "silhouette_iou": round(iou, 6),
            "silhouette_symmetric_diff_px": symdiff,
            "hair_lod_mask_px": hair_px,
            "gap_components_after_1px_aa": len(gap_comps),
            "gap_pixels_after_1px_aa": sum(c[0] for c in gap_comps),
            "gap_largest_bbox": gap_bbox,
            "interior_hole_px": hole_px,
            "interior_hole_pct_character_mask": round(hole_pct, 4),
            "interior_hole_largest_bbox": hole_bbox,
            "boundary_changed_gt2_px": pop_px,
            "boundary_pop_components": len(pop_comps),
            "boundary_pop_largest_bbox": pop_bbox,
            "boundary_pop_largest_area": pop_area,
            "outside_lod_max_channel_delta": outside_max,
            "outside_lod_px_gt8": outside_gt8,
            "checks": checks,
            "pass": passed,
        }
    # Actual distance-crossing frames (ascending path): 5.9 -> 6.0 etc.
    # These include the ordinary camera perspective change, so they are a
    # conservative upper bound on the boundary switch and fail the 2x2 rule
    # even without any tier change. Reported separately for transparency.
    camera_steps = {}
    for label, a_name, b_name in [
        ("5.9->6.0", "main_d5.9", "main_d6.0"),
        ("17.9->18.0", "main_d17.9", "main_d18.0"),
        ("44.9->45.0", "main_d44.9", "main_d45.0"),
    ]:
        a = load(a_name)
        b = load(b_name)
        change = changed_mask(a, b)
        comps = components(change)
        bbox = max((bbox_size(c) for c in comps), key=lambda x: x[0] * x[1], default=[0, 0])
        area = max((c[0] for c in comps), default=0)
        camera_steps[label] = {
            "changed_gt2_px": sum(change),
            "components": len(comps),
            "largest_bbox": bbox,
            "largest_area": area,
            "pass_2x2": bbox[0] <= 2 and bbox[1] <= 2,
            "note": "contains normal 0.1m camera perspective change; reverse direction masks are symmetric",
        }
    report["camera_step_boundary_pop"] = camera_steps
    report["all_boundaries_pass"] = all_pass
    out = os.path.join(ROOT, "metrics.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
