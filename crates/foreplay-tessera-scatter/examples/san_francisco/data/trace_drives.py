# SPDX-License-Identifier: MPL-2.0
"""Traces the drives of Golden Gate Park's east end on the USGS survey (ground.png).

Each drive starts as a few rough points read off a hillshade of the survey; every point is then
moved to the middle of the smooth graded band it lies on (the paved drive), searching 16 m
round it, and the line is resampled every 8 m. Writes drives.txt: `drive <name> <half width>`
followed by `x z` lines, in the map frame of make_ground.py. Run from this folder after
make_ground.py:  python3 trace_drives.py
"""
import numpy as np
from PIL import Image
from scipy import ndimage

X0, Z0, CELL = -2899.0, -699.0, 2.0
ROUGH = {
    # Fell and Oak meet at Stanyan and run on into the park as Kezar Drive, which bends south
    # past the stadium and becomes Martin Luther King Jr Drive along the south of the park
    "kezar_mlk": (6.0, [(-1785, 279), (-1860, 304), (-1900, 369), (-1900, 449), (-1890, 529),
                        (-1920, 589), (-2010, 629), (-2110, 649), (-2240, 659), (-2321, 633),
                        (-2393, 615), (-2471, 639), (-2533, 663), (-2625, 647), (-2699, 663),
                        (-2779, 679), (-2829, 687), (-2895, 700)]),
    # John F Kennedy Drive: off Kezar Drive, west under the Conservatory of Flowers
    "jfk": (5.0, [(-1900, 335), (-1960, 285), (-2060, 262), (-2160, 235), (-2250, 205),
                  (-2320, 180), (-2400, 150), (-2500, 110), (-2580, 75), (-2649, 49),
                  (-2780, 12), (-2895, -30)]),
    # Middle Drive East and Bowling Green Drive, along the north rim of the AIDS Memorial Grove
    "middle": (4.0, [(-2340, 300), (-2450, 300), (-2540, 305), (-2600, 309), (-2673, 317),
                     (-2760, 335)]),
}

g = np.array(Image.open("ground.png")).astype(float) / 300 - 10
gy, gx = np.gradient(g, CELL)
lap = np.abs(ndimage.laplace(ndimage.gaussian_filter(g, 1)))
smooth = ndimage.binary_opening((lap < 0.03) & (np.hypot(gx, gy) < 0.10))
dist = ndimage.distance_transform_edt(smooth) * CELL


ridge = (dist >= ndimage.maximum_filter(dist, size=3) - 1e-6) & (dist >= 3.0) & (dist <= 10.0)
ridge_j, ridge_i = np.nonzero(ridge)


def snap(x, z, reach=14.0):
    """The nearest point on the middle line of a smooth band 6 to 20 m wide (a drive)."""
    rx, rz = X0 + CELL * ridge_i, Z0 + CELL * ridge_j
    d2 = (rx - x) ** 2 + (rz - z) ** 2
    k = np.argmin(d2)
    if d2[k] > reach * reach:
        return x, z, False
    return rx[k], rz[k], True


def resample(p, step):
    p = np.asarray(p, float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.arange(0, s[-1], step)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


with open("drives.txt", "w") as f:
    f.write("# drives of Golden Gate Park traced on the USGS survey; see trace_drives.py\n")
    for name, (half, pts) in ROUGH.items():
        dense = resample(pts, 12.0)
        snapped = [snap(x, z) for x, z in dense]
        hits = sum(s[2] for s in snapped)
        line = np.array([(x, z) for x, z, _ in snapped])
        # smooth the snapped line so it bends like a drive, keeping its ends
        for _ in range(4):
            line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
        line = resample(line, 8.0)
        f.write(f"drive {name} {half}\n")
        for x, z in line:
            f.write(f"{x:.1f} {z:.1f}\n")
        print(f"{name}: {len(line)} points, {hits}/{len(snapped)} on a graded band")
