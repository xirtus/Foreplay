#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Makes ground.png and streets.txt for the San Francisco example from the USGS 1 m lidar
survey of San Francisco (3DEP project CA_SanFrancisco_B23, public domain, U.S. Geological
Survey). Bare ground: buildings and trees are taken out of the survey, so streets, lots,
retaining walls and park hills are the real ones.

    tiles: https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/CA_SanFrancisco_B23/TIFF/
           USGS_1M_10_{x54y419,x55y419,x54y418,x55y418}_CA_SanFrancisco_B23.tif
    pip install tifffile imagecodecs scipy pillow numpy
    python3 make_ground.py TILE_DIR

The map is turned to the street grid of the Western Addition (9.4 degrees anticlockwise from
east, measured from the survey), so blocks are square to x and z: x runs along the east-west
streets towards the east, z along the north-south streets towards the south, y up. The origin is
the middle of Alamo Square (UTM zone 10 N 549791 E, 4181157 N). The map covers x -2900..2300,
z -700..900 metres: Golden Gate Park's east end, the Panhandle, Haight-Ashbury, Alamo Square,
the Western Addition and Civic Center to Market Street.

ground.png: 16-bit grey, 2 m cells, (height in metres + 10) * 300. streets.txt: the street
centre lines found in the survey (smooth, long, narrow strips of pavement), one per line:
`ns x z0 z1` for streets along z, `ew z x0 x1` for streets along x, metres.
"""
import sys, numpy as np, tifffile
from scipy import ndimage as nd
from PIL import Image

d = sys.argv[1] if len(sys.argv) > 1 else "."
def tile(k):
    import os
    for name in (f"{d}/USGS_1M_10_{k}_CA_SanFrancisco_B23.tif", f"{d}/{k}.tif"):
        if os.path.exists(name):
            return tifffile.imread(name)[:10000, :10000]
    raise SystemExit(f"missing tile {k}")
a = np.concatenate([np.concatenate([tile("x54y419"), tile("x55y419")], 1),
                    np.concatenate([tile("x54y418"), tile("x55y418")], 1)], 0)
a[a < -1000] = 0.0  # no data out on the bay: sea level
E0, N0 = 539994.0, 4190006.0  # upper left corner of x54y419, UTM 10 N
th = np.radians(9.4)
c, s = np.cos(th), np.sin(th)
OE, ON = 549791.0, 4181157.0
X0, Z0, W, H = -2900.0, -700.0, 5200, 1600

def resample(step):
    xs = X0 + np.arange(0, W, step) + step * 0.5 - 0.5
    zs = Z0 + np.arange(0, H, step) + step * 0.5 - 0.5
    X, Z = np.meshgrid(xs, zs)
    E = OE + X * c + Z * s
    N = ON + X * s - Z * c
    src = nd.gaussian_filter(a, 0.4 * step) if step > 1 else a
    return nd.map_coordinates(src, [N0 - N, E - E0], order=1).astype(np.float32)

w1 = resample(1)
w2 = resample(2)
Image.fromarray(np.clip((w2 + 10.0) * 300.0, 0, 65535).astype(np.uint16)).save("ground.png", optimize=True)

# streets: smooth ground in long narrow strips
lap = np.abs(nd.laplace(nd.gaussian_filter(w1, 0.8)))
R = nd.gaussian_filter(lap, 1.5)
smooth = R < np.percentile(R, 55)
ox = nd.binary_opening(smooth, structure=np.ones((1, 90)))
oz = nd.binary_opening(smooth, structure=np.ones((90, 1)))
wide = nd.binary_opening(smooth, structure=np.ones((30, 30)))
street = nd.binary_closing((ox | oz) & ~wide, structure=np.ones((3, 3)))

def runs(m):
    """Streets along the first axis of m: (coordinate, from, to)."""
    segs = []
    for col in range(m.shape[1]):
        lab, _ = nd.label(m[:, col])
        for sl in nd.find_objects(lab):
            a0, b0 = sl[0].start, sl[0].stop
            if b0 - a0 >= 70:
                segs.append((col, a0, b0))
    out = []
    for col, a0, b0 in sorted(segs):
        for q in out:
            if col - q[1] <= 2 and min(b0, q[3]) - max(a0, q[2]) > 0.5 * min(b0 - a0, q[3] - q[2]):
                q[1], q[2], q[3] = col, min(a0, q[2]), max(b0, q[3])
                break
        else:
            out.append([col, col, a0, b0])
    return [((q[0] + q[1]) / 2 + 0.5, q[2], q[3]) for q in out if q[1] - q[0] + 1 >= 6 and q[3] - q[2] >= 90]

def lines(segs, tol=8.0):
    """Street lines: the positions of long runs, those close together merged."""
    pos = sorted((c, b - a) for c, a, b in segs if b - a >= 200)
    out = []
    for c, n in pos:
        if out and c - out[-1][0] / out[-1][1] <= tol:
            out[-1][0] += c * n
            out[-1][1] += n
        else:
            out.append([c * n, n])
    return [q[0] / q[1] for q in out]

ns_runs, ew_runs = runs(street), runs(street.T)
xs, zs = lines(ns_runs), lines(ew_runs)

def smooth_along(axis, c, a, b):
    """Share of smooth ground along a stretch of a street line, 8 m either side of it."""
    c = int(round(c))
    a, b = int(a), int(b)
    strip = smooth[a:b, max(c - 4, 0):c + 4] if axis == 0 else smooth[max(c - 4, 0):c + 4, a:b]
    return strip.mean() if strip.size else 0.0

def found(runs_, c, a, b):
    """How much of the stretch a found run covers."""
    cover = 0.0
    for q, s0, s1 in runs_:
        if abs(q - c) <= 8:
            cover += max(0.0, min(b, s1) - max(a, s0))
    return cover / (b - a)

def parkland(x, z):
    """Golden Gate Park and Buena Vista: no street runs through them (world metres)."""
    gg = x < -1790 and z > -95
    bv = ((x + 690) / 250) ** 2 + ((z - 730) / 200) ** 2 < 1
    return gg or bv

with open("streets.txt", "w") as f:
    f.write("# street centre lines from the USGS survey; see make_ground.py\n")
    for axis, here, across, runs_ in ((0, xs, zs, ns_runs), (1, zs, xs, ew_runs)):
        tag = "ns" if axis == 0 else "ew"
        o0, o1 = (X0, Z0) if axis == 0 else (Z0, X0)
        for c in here:
            stops = [0.0] + list(across) + [float(H if axis == 0 else W)]
            stretches = [(a0, b0) for a0, b0 in zip(stops, stops[1:]) if b0 - a0 >= 20]
            # a stretch between crossings is a street where a run was found along most of it,
            # or where the ground is smooth along it and the run was found on either side
            keep = [found(runs_, c, a0, b0) > 0.45 or (found(runs_, c, a0, b0) > 0.15 and smooth_along(axis, c, a0, b0) > 0.7)
                    for a0, b0 in stretches]
            # the grid runs on through a block the survey hides (parked cars, trees, a steep
            # grade): one stretch missing between two found ones is street too, outside the parks
            for k in range(1, len(stretches) - 1):
                a0, b0 = stretches[k]
                mid = o1 + (a0 + b0) / 2
                x, z = (o0 + c, mid) if axis == 0 else (mid, o0 + c)
                if not keep[k] and keep[k - 1] and keep[k + 1] and b0 - a0 < 200 and not parkland(x, z):
                    keep[k] = "fill"
            for (a0, b0), k in zip(stretches, keep):
                if k:
                    f.write(f"{tag} {o0 + c:.1f} {o1 + a0:.1f} {o1 + b0:.1f}\n")
