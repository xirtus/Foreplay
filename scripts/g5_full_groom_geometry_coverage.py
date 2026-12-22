#!/usr/bin/env python3
"""Round 45: distinguish true holes from subpixel gaps on the 3 full-follower
full-body clay renders by rasterising the actual projected source strands.

Builds a geometry mask G by projecting every groom vertex and linking
consecutive vertices of each strand (Bresenham, 1-px centreline), then compares
it with the rendered hair mask M (baseline diff >8) from the Round-44 script.
Reports G px, M px, G∩M, and root-pixel coverage by G (3x3), plus the
fraction of G pixels with no rendered hair (subpixel-dropout candidates).
"""
import json, math, struct, subprocess
from pathlib import Path
from collections import deque

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "port_mounts/persona-tina-g5-1-g5-2"
CLAY = OUT / "clay"
W, H = 640, 960
THRESH = 8


def raw(p):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "rawvideo", "-pix_fmt", "rgba", "-"],
                          capture_output=True, check=True).stdout


def cam_from(shot):
    c = shot["camera"]
    return c


def project(c, p):
    v = [p[i]-c["cam"][i] for i in range(3)]
    z = sum(v[i]*c["fwd"][i] for i in range(3))
    if z <= 1e-4:
        return None
    nx = sum(v[i]*c["right"][i] for i in range(3)) / (z * c["tan_x"])
    ny = sum(v[i]*c["up"][i] for i in range(3)) / (z * c["tan_y"])
    return ((nx*0.5+0.5)*W, (0.5-ny*0.5)*H)


def line(x0, y0, x1, y1, mark):
    dx = abs(x1-x0); dy = abs(y1-y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx-dy
    while True:
        if 0 <= x0 < W and 0 <= y0 < H:
            mark[y0*W+x0] = 1
        if x0 == x1 and y0 == y1:
            break
        e2 = 2*err
        if e2 > -dy:
            err -= dy; x0 += sx
        if e2 < dx:
            err += dx; y0 += sy


def main():
    shot = json.loads((OUT / "g5_hole_metric.json").read_text())
    cam = shot["camera"]
    base = raw(CLAY / "mc-tina-full-body-clothed.png")
    meta = (ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-meta.bin").read_bytes()
    verts = (ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-vertices.bin").read_bytes()
    manifest = json.loads((ROOT / "port_mounts/persona-mc-tina-groom-cpp-strand-manifest.json").read_text())
    seats = {"G_Hair_F_Ponytail_MessyWavy_01": [-0.0175, -0.1416, 0.0031]}
    results = {}
    for slug, gname in [("updo-dutch-braid", "Hair_M_UpdoDutchBraid"),
                        ("high-ponytail", "Hair_L_HighPonytail"),
                        ("messy", "G_Hair_F_Ponytail_MessyWavy_01")]:
        img = raw(CLAY / f"g5-full-{slug}-fullbody.png")
        M = bytearray(W*H)
        for i in range(W*H):
            o = i*4
            if max(abs(img[o]-base[o]), abs(img[o+1]-base[o+1]), abs(img[o+2]-base[o+2])) > THRESH:
                M[i] = 1
        mpx = sum(M)
        g = next(x for x in manifest["grooms"] if x["groom"] == gname)
        seat = seats.get(gname)
        G = bytearray(W*H)
        vi = g["vertex_start_index"]
        inframe = 0
        # iterate strand by strand, project each vertex; link consecutive points
        prev = None
        for i in range(g["strand_start_index"], g["strand_start_index"]+g["strand_count"]):
            vc = int.from_bytes(meta[i*12:i*12+4], "little", signed=True)
            prev = None
            for k in range(vc):
                po = (vi+k)*12
                ux, uy, uz = struct.unpack_from("<fff", verts, po)
                p = [uy*0.01, uz*0.01+0.131, ux*0.01+0.024]
                if seat: p = [p[j]+seat[j] for j in range(3)]
                q = project(cam, p)
                if q is not None:
                    x = int(round(q[0])); y = int(round(q[1]))
                    if 0 <= x < W and 0 <= y < H:
                        inframe += 1
                        if prev is not None:
                            line(prev[0], prev[1], x, y, G)
                        else:
                            G[y*W+x] = 1
                        prev = (x, y)
            vi += vc
        gpx = sum(G)
        gm = sum(1 for i in range(W*H) if G[i] and M[i])
        # mask dilated by 1: counts G pixels with M inside 3x3
        hit = 0
        for i in range(W*H):
            if not G[i]: continue
            y, x = divmod(i, W)
            ok = False
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    yy, xx = y+dy, x+dx
                    if 0 <= yy < H and 0 <= xx < W and M[yy*W+xx]:
                        ok = True; break
                if ok: break
            if ok: hit += 1
        # root pixel coverage by G (3x3)
        rootpx = shot["results"][slug]
        results[slug] = {"geometry_px": gpx, "render_mask_px": mpx, "geometry_and_mask_exact": gm,
                         "geometry_px_with_mask_3x3": hit,
                         "geometry_with_mask_3x3_frac": round(hit/max(1,gpx), 4),
                         "vertices_projected_in_frame": inframe,
                         "root_pixel_hit_frac_round44": rootpx["root_pixel_hit_frac"]}
        print(slug, results[slug])
    (OUT / "g5_geometry_coverage.json").write_text(json.dumps({"schema":"foreplay.g5-2-geometry-coverage/1","results":results}, indent=2))
    print("wrote", OUT / "g5_geometry_coverage.json")


if __name__ == "__main__":
    main()
