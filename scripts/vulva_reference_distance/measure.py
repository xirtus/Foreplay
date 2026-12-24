#!/usr/bin/env python3
"""Bidirectional nearest-surface distance: built vulva layer vs Vicky reference.

Inputs
------
--candidate  text dump from `cargo run --release -p foreplay-people \\
                 --example vulva_reference_dump -- FILE`
--reference  .npz cache from `extract_vicky_reference.py` (git-ignored!)
--out-json   derived statistics to write (safe to commit)
--out-heatmap derived side-by-side PNG (safe to commit)

Run with numpy + scipy + matplotlib, e.g.
  uv run --with numpy --with scipy --with matplotlib python measure.py ...

Everything is in the calibrated "our frame":
  s = our_h / H_ref ;  x_our = x_mm*s/1000 ; y_our = up_mm*s/1000
  z_our = 0.0230 + fwd_mm*s/1000  (docs/people/vulva-registration-pass-1.md,
  addendum 3 of vulva-visual-review-14.md)

Regions are reference-anatomy masks (overlapping allowed) in the plate frame:
  anus         core anus quadrants (vertex groups Anus_Left/Right/Top/Bottom)
  clitoris     vertex group Clitoris (hood/glans complex)
  minora_left  vertex group Labia_Minora_Left
  minora_right vertex group Labia_Minora_Right
  majora       vertex groups Labia_Majora_Left + Right
  introitus    calibrated window |x|<=8, up 888.5..900.5, fwd>=20 mm
  perineum     calibrated window |x|<=14, up 890..916, fwd -20..45 mm
`overall` = union of those masks.

Distance measurement is exact point-to-triangle (not vertex-to-vertex):
area-weighted random surface samples on each side are tested against every
triangle of the other side (chunked, deterministic seed). Distances in mm.
"""
import argparse
import json
import os

import numpy as np

GROUPS = [
    "Clitoris", "Labia_Minora_Left", "Labia_Minora_Right",
    "Labia_Majora_Left", "Labia_Majora_Right",
    "Anus", "Anus_Left", "Anus_Right", "Anus_Top", "Anus_Bottom",
    "Anus_Outer_Left", "Anus_Outer_Right", "Genitals",
]
REGIONS = ["anus", "clitoris", "minora_left", "minora_right", "majora",
           "introitus", "perineum"]

# Measured reference anchor landmarks (plate frame mm, addendum 3) used only
# as a printed sanity check of the frame conversion.
LANDMARKS = {"glans": (0.0, 895.9, 50.5), "introitus": (0.0, 893.8, 48.9),
             "fourchette": (0.0, 891.2, 44.5), "anus": (0.0, 911.1, -30.9)}
Z_CENTRE_OUR = 0.0230  # body-depth bbox centre in the Rust frame (m)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-heatmap", default=None)
    p.add_argument("--label", default="candidate")
    p.add_argument("--n-ref", type=int, default=4000)
    p.add_argument("--n-cand", type=int, default=8000)
    p.add_argument("--seed", type=int, default=1515)
    return p.parse_args()


# --------------------------------------------------------------------------
def load_dump(path):
    with open(path) as f:
        lines = f.read().splitlines()
    meta = {}
    toks = lines[1].split()
    i = 1
    while i + 1 < len(toks):
        meta[toks[i]] = float(toks[i + 1])
        i += 2
    parts = {}
    i = 2
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        assert lines[i].startswith("PART "), lines[i]
        name = lines[i].split()[1]
        i += 1
        nv = int(lines[i].split()[1])
        i += 1
        block = lines[i:i + nv]
        V = np.array([[float(a) for a in l.split()[1:4]] for l in block], dtype=np.float64)
        i += nv
        nt = int(lines[i].split()[1])
        i += 1
        block = lines[i:i + nt]
        T = np.array([[int(a) for a in l.split()[1:4]] for l in block], dtype=np.int64).reshape(-1, 3)
        i += nt
        parts[name] = (V, T)
    return meta, parts


def region_masks_ref(ref):
    """Reference vertex masks (plate mm) for the 7 named regions."""
    x, u, f = ref["x_mm"].astype(np.float64), ref["up_mm"].astype(np.float64), ref["fwd_mm"].astype(np.float64)
    m = ref["member_mask"]
    b = lambda i: ((m >> i) & 1).astype(bool)
    anus = b(6) | b(7) | b(8) | b(9)
    clit = b(0)
    ml, mr = b(1), b(2)
    maj = b(3) | b(4)
    intro = (np.abs(x) <= 8.0) & (u >= 888.5) & (u <= 900.5) & (f >= 20.0)
    peri = (np.abs(x) <= 14.0) & (u >= 890.0) & (u <= 916.0) & (f >= -20.0) & (f <= 45.0)
    return {"anus": anus, "clitoris": clit, "minora_left": ml,
            "minora_right": mr, "majora": maj, "introitus": intro,
            "perineum": peri}


def sample_surface(V, T, n, rng):
    """Area-weighted random samples on the triangle set T (indices into V)."""
    a = V[T[:, 0]]; b = V[T[:, 1]]; c = V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    ok = area > 1e-14
    T, area, a, b, c = T[ok], area[ok], a[ok], b[ok], c[ok]
    idx = rng.choice(len(T), size=n, p=area / area.sum())
    u = rng.random(n); v = rng.random(n)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]; v[flip] = 1.0 - v[flip]
    return a[idx] * (1 - u - v)[:, None] + b[idx] * u[:, None] + c[idx] * v[:, None], idx


def _seg_d2(P, A, B):
    """Squared distance point P (Q,1,3) to segment A-B (1,T,3)."""
    ab = B - A
    num = np.sum((P - A) * ab, axis=-1)
    den = np.sum(ab * ab, axis=-1)
    t = np.clip(num / np.maximum(den, 1e-30), 0.0, 1.0)
    q = A + t[..., None] * ab
    d = P - q
    return np.sum(d * d, axis=-1)


def closest_on_triangles(P, V, T, chunk_pairs=1_200_000):
    """Exact point-to-triangle distance for every P (Q,3) to every triangle T.

    Returns (dists (Q,), argmin_tri (Q,)). Chunked over queries so the
    (Q,T,3) temporaries stay bounded.
    """
    A = V[T[:, 0]]; B = V[T[:, 1]]; C = V[T[:, 2]]
    ab = B - A; ac = C - A
    n = np.cross(ab, ac)
    n2 = np.einsum("tk,tk->t", n, n)
    q = len(P)
    qt = max(1, min(q, int(chunk_pairs // max(len(T), 1))))
    out = np.empty(q); arg = np.empty(q, dtype=np.int64)
    for s in range(0, q, qt):
        Pp = P[s:s + qt, None, :]
        Aa = A[None, :, :]; Bb = B[None, :, :]; Cc = C[None, :, :]
        # inside test via signed sub-triangle volumes (unnormalised, sign of n)
        w0 = np.einsum("qtk,tk->qt", np.cross(Bb - Pp, Cc - Pp), n)
        w1 = np.einsum("qtk,tk->qt", np.cross(Cc - Pp, Aa - Pp), n)
        w2 = np.einsum("qtk,tk->qt", np.cross(Aa - Pp, Bb - Pp), n)
        good = n2 > 1e-20
        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0) & good[None, :]
        h = np.einsum("qtk,tk->qt", Pp - Aa, n) / np.sqrt(np.maximum(n2, 1e-30))[None, :]
        d2_plane = h * h
        d2 = np.where(inside, d2_plane, np.inf)
        # boundary candidates for the non-interior case
        e = np.minimum(np.minimum(_seg_d2(Pp, Aa, Bb), _seg_d2(Pp, Bb, Cc)),
                       _seg_d2(Pp, Cc, Aa))
        d2 = np.minimum(d2, e)
        bi = np.argmin(d2, axis=1)
        out[s:s + qt] = np.sqrt(np.take_along_axis(d2, bi[:, None], axis=1)[:, 0])
        arg[s:s + qt] = bi
    return out, arg


def stats(d):
    d = np.asarray(d, dtype=np.float64) * 1000.0  # our frame is metres -> report mm
    if d.size == 0:
        return None
    return {
        "n": int(d.size),
        "mean_mm": round(float(d.mean()), 4),
        "rms_mm": round(float(np.sqrt((d * d).mean())), 4),
        "p50_mm": round(float(np.percentile(d, 50)), 4),
        "p95_mm": round(float(np.percentile(d, 95)), 4),
        "max_mm": round(float(d.max()), 4),
    }


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    ref = np.load(args.reference, allow_pickle=False)
    meta, parts = load_dump(args.candidate)
    h = meta["h"]; y_pubis = meta["y_pubis"]; z_pubis = meta["z_pubis"]
    H_ref = float(ref["H_ref"])
    s = h / H_ref
    print(f"frame: h={h:.5f} H_ref={H_ref:.5f} s={s:.6f} y_pubis={y_pubis:.5f} z_pubis={z_pubis:.5f}")

    # --- reference in our frame -------------------------------------------
    Vref = np.column_stack([
        ref["x_mm"].astype(np.float64) * s / 1000.0,
        ref["up_mm"].astype(np.float64) * s / 1000.0,
        Z_CENTRE_OUR + ref["fwd_mm"].astype(np.float64) * s / 1000.0,
    ])
    Tref = ref["tris"].astype(np.int64)
    masks = region_masks_ref(ref)
    union = np.zeros(len(Vref), bool)
    for m in masks.values():
        union |= m
    # triangle-in-region = all three vertices in the mask
    tri_region = {k: masks[k][Tref].all(axis=1) for k in REGIONS}
    tri_union = union[Tref].all(axis=1)

    # frame check: transform the documented landmarks to our frame
    frame_check = {}
    for name, (lx, ly, lz) in LANDMARKS.items():
        frame_check[name] = [round(lx * s / 1000, 5), round(ly * s / 1000, 5),
                             round(Z_CENTRE_OUR + lz * s / 1000, 5)]

    # --- candidate: build a triangle soup in our frame ---------------------
    cand_parts = {}
    Vc_all = []; Tc_all = []; part_of_tri = []
    # window slightly larger than the reference union bbox (plate mm)
    xlim = (-46.0, 46.0); ulim = (884.0, 968.0); flim = (-62.0, 84.0)
    for pname, (V, T) in parts.items():
        # candidate world (m) -> plate mm (inverse frame) for the window test
        xmm = V[:, 0] * 1000.0 / s
        umm = V[:, 1] * 1000.0 / s
        fmm = (V[:, 2] - Z_CENTRE_OUR) * 1000.0 / s
        tri_ok = (
            (xmm[T].min(axis=1) >= xlim[0]) & (xmm[T].max(axis=1) <= xlim[1])
            & (umm[T].min(axis=1) >= ulim[0]) & (umm[T].max(axis=1) <= ulim[1])
            & (fmm[T].min(axis=1) >= flim[0]) & (fmm[T].max(axis=1) <= flim[1])
        )
        # keep only triangles in the window, remap vertices
        Tw = T[tri_ok]
        ids = np.unique(Tw)
        remap = -np.ones(len(V), np.int64); remap[ids] = np.arange(len(ids))
        Vw = V[ids]; Tww = remap[Tw]
        cand_parts[pname] = (Vw, Tww)
        Vc_all.append(Vw); Tc_all.append(Tww + sum(len(x) for x in Vc_all[:-1]))
        part_of_tri.append(np.full(len(Tww), pname))
        print(f"candidate part {pname}: window {len(Tww)} tris / {len(Vw)} verts")
    if not Vc_all:
        raise SystemExit("no candidate triangles in the vulva window")
    Vc = np.vstack(Vc_all); Tc = np.vstack(Tc_all)

    # --- samples -----------------------------------------------------------
    ref_samples, ref_tri = sample_surface(Vref, Tref[tri_union], args.n_ref, rng)
    # region membership of each reference sample = region of its source triangle
    # (recompute the source triangle list index)
    union_tri_ids = np.where(tri_union)[0]
    src_ref = union_tri_ids[ref_tri]
    cand_samples, _ = sample_surface(Vc, Tc, args.n_cand, rng)

    # --- candidate -> reference (against the full selected ref surface) -----
    d_c2r, near_tri = closest_on_triangles(cand_samples, Vref, Tref)
    # --- reference -> candidate (union region samples) ----------------------
    d_r2c, _ = closest_on_triangles(ref_samples, Vc, Tc)

    res = {
        "label": args.label,
        "method": "exact point-to-triangle, area-weighted surface samples, deterministic seed",
        "seed": args.seed,
        "unit": "mm",
        "frame": {"h": h, "H_ref": H_ref, "scale": s, "y_pubis": y_pubis,
                  "z_pubis": z_pubis, "z_centre": Z_CENTRE_OUR,
                  "landmarks_our_frame": frame_check},
        "samples": {"candidate_to_reference": int(len(cand_samples)),
                     "reference_to_candidate": int(len(ref_samples))},
        "counts": {"reference_verts_selected": int(len(Vref)),
                   "reference_tris_selected": int(len(Tref)),
                   "reference_verts_union": int(union.sum()),
                   "reference_tris_union": int(tri_union.sum()),
                   "candidate_tris_window": int(len(Tc)),
                   "candidate_verts_window": int(len(Vc))},
        "regions_plate_mm": {k: {"verts": int(v.sum()),
                                 "tris_union": int(tri_region[k].sum())}
                             for k, v in masks.items()},
    }
    res["candidate_to_reference"] = stats(d_c2r)
    res["reference_to_candidate"] = stats(d_r2c)
    res["symmetric"] = {
        "chamfer_mean_mm": round(0.5 * 1000.0 * (float(d_c2r.mean()) + float(d_r2c.mean())), 4),
        "chamfer_rms_mm": round(0.5 * 1000.0 * (float(np.sqrt((d_c2r ** 2).mean())) +
                                                float(np.sqrt((d_r2c ** 2).mean()))), 4),
        "hausdorff_mm": round(1000.0 * float(max(d_c2r.max(), d_r2c.max())), 4),
    }
    # per-region, both directions
    per = {}
    for k in REGIONS:
        # reference -> candidate: ref samples from region triangles
        rmask = tri_region[k][src_ref]
        dr = d_r2c[rmask] if rmask.any() else np.array([])
        # candidate -> reference: candidate samples whose nearest ref triangle
        # lies fully inside the region mask
        cmask = tri_region[k][near_tri]
        dc = d_c2r[cmask] if cmask.any() else np.array([])
        per[k] = {"reference_to_candidate": stats(dr),
                  "candidate_to_reference": stats(dc)}
    res["per_region"] = per
    # unattributed candidate samples: nearest ref triangle in no named region
    any_reg = np.zeros(len(Tref), bool)
    for k in REGIONS:
        any_reg |= tri_region[k]
    res["candidate_to_reference_attribution"] = {
        "named_any": int(any_reg[near_tri].sum()),
        "unattributed": int((~any_reg[near_tri]).sum()),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in ("candidate_to_reference", "reference_to_candidate", "symmetric")}, indent=1))
    print("REGION           ref->cand(mean/p95/max)      cand->ref(mean/p95/max)")
    for k in REGIONS:
        a = per[k]["reference_to_candidate"]; b = per[k]["candidate_to_reference"]
        fa = "-" if a is None else f"{a['mean_mm']:.2f}/{a['p95_mm']:.2f}/{a['max_mm']:.2f}"
        fb = "-" if b is None else f"{b['mean_mm']:.2f}/{b['p95_mm']:.2f}/{b['max_mm']:.2f}"
        print(f"{k:16s} {fa:28s} {fb}")

    if args.out_heatmap:
        make_heatmap(args, res, Vref, cand_samples, d_c2r, ref_samples, d_r2c,
                     Tref, Tc, Vc)
    print("WROTE", args.out_json)


def make_heatmap(args, res, Vref, cand_samples, d_c2r, ref_samples, d_r2c, Tref, Tc, Vc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # distances arrive in metres (our frame); plot/label in mm
    d_c2r = np.asarray(d_c2r) * 1000.0
    d_r2c = np.asarray(d_r2c) * 1000.0
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.4), dpi=130)
    # shared colour range: p99 of both directions (so a few extreme samples do not
    # wash out the map); clamp.
    vmax = float(np.percentile(np.concatenate([d_c2r, d_r2c]), 99))
    vmax = max(vmax, 1.0)
    for ax, pts, d, title in (
        (axes[0], ref_samples, d_r2c, "Vicky reference surface\n(colour = distance to built layer)"),
        (axes[1], cand_samples, d_c2r, "Built vulva layer + beds\n(colour = distance to Vicky reference)"),
    ):
        # plate-frame mm for plotting: use our frame back to mm via scale
        s = res["frame"]["scale"]
        xmm = pts[:, 0] * 1000.0 / s
        umm = pts[:, 1] * 1000.0 / s
        order = np.argsort(d)
        sc = ax.scatter(xmm[order], umm[order], c=d[order], s=1.6, cmap="turbo",
                        vmin=0.0, vmax=vmax, linewidths=0, rasterized=True)
        ax.set_xlim(-46, 46); ax.set_ylim(884, 968); ax.set_aspect("equal")
        ax.set_xlabel("x (mm, plate frame)"); ax.set_ylabel("height above feet (mm)")
        ax.set_title(title + f"\nmean {d.mean():.2f}  p95 {np.percentile(d,95):.2f}  "
                     f"max {d.max():.2f} mm", fontsize=10)
    cb = fig.colorbar(sc, ax=axes, shrink=0.78, pad=0.02)
    cb.set_label(f"nearest-surface distance to opposite surface (mm), clamped at p99 = {vmax:.2f}")
    fig.suptitle(f"Vulva reference distance — {args.label} — seed {args.seed}, "
                 "bidirectional exact point-to-triangle, area-weighted samples",
                 fontsize=11)
    fig.savefig(args.out_heatmap, bbox_inches="tight")
    plt.close(fig)
    print("WROTE", args.out_heatmap)


if __name__ == "__main__":
    main()
