#!/usr/bin/env python3
"""Round 44 G5-2: fixed-camera hair coverage / hole metric on the three
full-follower full-body renders (persona_mc_tina_clay G5 block outputs).

Hair mask = pixel differs from the same-camera no-hair full-body image by
>8/255 in any RGB channel. Expected root regions = the source root positions
(converted to the clay Persona frame, including the MessyWavy seat), projected
with the exact `persona_camera_for_bounds` math (bounds read from the run log,
yaw 7 deg, pitch 2 deg, fov 35 deg, 640x960). We report:
  * mask pixels / fraction,
  * unique projected root pixels in frame,
  * fraction of root pixels with hair mask within a 1-px (3x3) neighbourhood,
  * rows whose expected root pixels have no such hair evidence (bald-strip
    candidate rows) and their largest contiguous run.
"""
import json, math, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "port_mounts/persona-tina-g5-1-g5-2"
CLAY = OUT / "clay"
W, H = 640, 960
BASE = CLAY / "mc-tina-full-body-clothed.png"
STYLES = [
    ("updo-dutch-braid", "Hair_M_UpdoDutchBraid", None),
    ("high-ponytail", "Hair_L_HighPonytail", None),
    ("messy", "G_Hair_F_Ponytail_MessyWavy_01", [-0.0175, -0.1416, 0.0031]),
]
THRESH = 8
SHIFT_Y, SHIFT_Z = 0.131, 0.024


def raw(path):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                          capture_output=True, check=True).stdout


def add(a, b): return [a[i] + b[i] for i in range(3)]
def sub(a, b): return [a[i] - b[i] for i in range(3)]
def mul(a, s): return [x * s for x in a]
def dot(a, b): return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
def cross(a, b): return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
def norm(a):
    l = math.sqrt(dot(a, a)) or 1.0
    return [x / l for x in a]


def camera_from_log():
    text = (OUT / "clay-r42b.log").read_text(errors="ignore")
    m = re.search(r"full-body scene bounds[^:]*: min=\(([^)]+)\) max=\(([^)]+)\)", text)
    bmin = [float(x) for x in m.group(1).split(",")]
    bmax = [float(x) for x in m.group(2).split(",")]
    center = [(bmin[i]+bmax[i])*0.5 for i in range(3)]
    ext = [bmax[i]-bmin[i] for i in range(3)]
    yaw, pitch = math.radians(7.0), math.radians(2.0)
    cd = norm([math.sin(yaw)*math.cos(pitch), math.sin(pitch), math.cos(yaw)*math.cos(pitch)])
    tan_y = math.tan(math.radians(35.0)*0.5)
    aspect = W / H
    tan_x = tan_y * aspect
    fit_y = ext[1]*0.5*1.10
    fit_x = (ext[0]*0.5*abs(math.cos(yaw)) + ext[2]*0.5*abs(math.sin(yaw)))*1.08
    dist = max(fit_y/tan_y, fit_x/tan_x) + ext[2]*0.5*0.32
    target = [center[0], center[1]+ext[1]*0.03, center[2]]
    cam = [target[i]+cd[i]*dist for i in range(3)]
    fwd = norm(sub(target, cam))
    right = norm(cross(fwd, [0, 1, 0]))
    up = norm(cross(right, fwd))
    return {"bounds_min": bmin, "bounds_max": bmax, "cam": cam, "fwd": fwd, "right": right, "up": up,
            "tan_y": tan_y, "tan_x": tan_x}


def project(cam, p):
    v = sub(p, cam["cam"])
    z = dot(v, cam["fwd"])
    if z <= 1e-4:
        return None
    nx = dot(v, cam["right"]) / (z * cam["tan_x"])
    ny = dot(v, cam["up"]) / (z * cam["tan_y"])
    return ((nx*0.5+0.5)*W, (0.5-ny*0.5)*H)


def load_roots(style, seats):
    meta = (ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin").read_bytes()
    verts = (ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin").read_bytes()
    manifest = json.loads((ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json").read_text())
    g = next(x for x in manifest["grooms"] if style in x["groom"])
    start, count, vstart = g["strand_start_index"], g["strand_count"], g["vertex_start_index"]
    roots = []
    vi = vstart
    for i in range(start, start+count):
        vc = int.from_bytes(meta[i*12:i*12+4], "little", signed=True)
        # convert: UE (x,y,z) -> Persona (y*.01, z*.01+SHIFT_Y, x*.01+SHIFT_Z) [+ seat]
        po = vi*12
        ux = int.from_bytes(verts[po:po+4], "little", signed=True)  # wrong (float)
        roots.append(vi)
        vi += vc
    # decode float roots
    out = []
    for vi in roots:
        po = vi*12
        ux, uy, uz = [struct.unpack_from("<f", verts, po+4*k)[0] for k in range(3)]
        p = [uy*0.01, uz*0.01+SHIFT_Y, ux*0.01+SHIFT_Z]
        if seats:
            p = add(p, seats)
        out.append(p)
    return out


def main():
    import struct
    cam = camera_from_log()
    b = raw(BASE)
    results = {}
    for slug, name, seat in STYLES:
        img = raw(CLAY / f"g5-full-{slug}-fullbody.png")
        if len(img) != W*H*4 or len(b) != W*H*4:
            raise SystemExit("image size mismatch")
        mask = bytearray(W*H)
        for i in range(W*H):
            o = i*4
            if max(abs(img[o]-b[o]), abs(img[o+1]-b[o+1]), abs(img[o+2]-b[o+2])) > THRESH:
                mask[i] = 1
        mask_px = sum(mask)
        # roots
        mpath = ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin"
        vpath = ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin"
        manifest = json.loads((ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json").read_text())
        g = next(x for x in manifest["grooms"] if name == x["groom"])
        meta = mpath.read_bytes(); verts = vpath.read_bytes()
        vi = g["vertex_start_index"]; total = 0; inframe = 0
        root_px = set()
        for i in range(g["strand_start_index"], g["strand_start_index"] + g["strand_count"]):
            vc = int.from_bytes(meta[i*12:i*12+4], "little", signed=True)
            po = vi*12
            ux, uy, uz = struct.unpack_from("<fff", verts, po)
            p = [uy*0.01, uz*0.01+SHIFT_Y, ux*0.01+SHIFT_Z]
            if seat: p = add(p, seat)
            q = project(cam, p)
            if q is not None:
                x = int(round(q[0])); y = int(round(q[1]))
                if 0 <= x < W and 0 <= y < H:
                    inframe += 1; root_px.add(y*W + x)
            total += 1; vi += vc
        # hit test: mask within 3x3
        hit = 0; unhit_rows = set(); unhit_px = 0
        for idx in root_px:
            y, x = divmod(idx, W)
            ok = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y+dy, x+dx
                    if 0 <= yy < H and 0 <= xx < W and mask[yy*W+xx]:
                        ok = True; break
                if ok: break
            if ok: hit += 1
            else:
                unhit_rows.add(y); unhit_px += 1
        # largest contiguous run of unhit rows
        rows = sorted(unhit_rows); best = 0; cur = 0; prev = None
        for r in rows:
            cur = cur+1 if prev is not None and r == prev+1 else 1
            best = max(best, cur); prev = r
        results[slug] = {
            "groom": name, "hair_mask_px": mask_px, "hair_mask_frac": round(mask_px/(W*H), 5),
            "roots_total": total, "roots_in_frame": inframe, "root_pixels_unique": len(root_px),
            "root_pixels_hit_3x3": hit, "root_pixel_hit_frac": round(hit/max(1, len(root_px)), 4),
            "root_pixels_unhit": unhit_px, "unhit_rows": len(rows), "largest_unhit_row_run": best,
            "unhit_row_range": [rows[0], rows[-1]] if rows else None,
        }
        print(slug, results[slug])
    out = {"schema": "foreplay.g5-2-full-groom-hole-metric/1", "camera": cam,
           "threshold_rgb": THRESH, "baseline": str(BASE.relative_to(ROOT)), "results": results}
    (OUT / "g5_hole_metric.json").write_text(json.dumps(out, indent=2))
    print("wrote", OUT / "g5_hole_metric.json")


if __name__ == "__main__":
    main()
