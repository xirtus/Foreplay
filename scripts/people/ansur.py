#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Compare our people with real adults: 1,986 women and 4,082 men of the 2012
US Army survey (ANSUR II, public domain).

Usage: cargo run --release -p foreplay-people --example dump_bodies -- mesh.txt
       cargo run --release -p foreplay-people --example measure_people -- SKINS \
           Statue Dad man@m,1.79,77 woman@f,1.65,60
       python3 -I scripts/people/ansur.py CSV_DIR mesh.txt SKINS [NAME...]

CSV_DIR holds ANSUR_II_FEMALE_Public.csv and ANSUR_II_MALE_Public.csv, which are
not in this repository. Needs numpy and scipy.

One column per person: how far each measurement is from the average of real people
of that height and weight, in cm and in standard deviations. The last lines are
the seat: its depth beside the men or women within 4 cm and 4 kg, and how much it
falls away toward the side (Andreas, 2026-12-27: a flat one looks wrong in jeans;
the survey has no number for that).
"""
import csv, glob, os, sys
import numpy as np
from scipy.spatial import ConvexHull

UP = np.array([0.0, 1.0, 0.0])
ARM_JOINTS = ("uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb")


class Survey:
    def __init__(self, folder):
        self.of = {}
        for name, key in (("FEMALE", "f"), ("MALE", "m")):
            path = os.path.join(folder, f"ANSUR_II_{name}_Public.csv")
            with open(path, encoding="latin1") as f:
                rows = list(csv.DictReader(f))
            names = [c for c in rows[0] if c[0].islower() and c != "subjectid"]
            self.of[key] = {c: np.array([float(r[c]) for r in rows]) for c in names}

    def expect(self, key, what, mm, kg):
        """Average (mm) at this height and weight, and the spread around it."""
        d = self.of[key]
        h, w = d["stature"], d["weightkg"]
        terms = lambda h, w: np.stack([np.ones_like(h), h / 1700, w / 750, (w / 750) ** 2], -1)
        b, *_ = np.linalg.lstsq(terms(h, w), d[what], rcond=None)
        return terms(np.float64(mm), np.float64(kg * 10)) @ b, (d[what] - terms(h, w) @ b).std()

    def like(self, key, what, mm, kg):
        """That measurement (mm) of everybody within 4 cm and 4 kg."""
        d = self.of[key]
        near = (abs(d["stature"] - mm) < 40) & (abs(d["weightkg"] - kg * 10) < 40)
        return d[what][near]


class Mesh:
    """Triangles, and which vertices belong to an arm, from dump_bodies."""

    def __init__(self, path):
        lines = open(path).read().split("\n")
        joints = [l[2:] for l in lines if l.startswith("j ")]
        self.tri = np.array([l.split()[1:] for l in lines if l.startswith("t ")], int)
        w = np.array([l.split()[1:] for l in lines if l.startswith("w ")], float)
        n = w.shape[1] // 2
        bones, share = w[:, :n].astype(int), w[:, n:]
        is_arm = np.array([any(a in j for a in ARM_JOINTS) for j in joints])
        self.arm = (share * is_arm[bones]).sum(1) > 0.5
        self.main = np.array(joints)[bones[np.arange(len(w)), share.argmax(1)]]

    def keep(self, mask):
        return self.tri[mask[self.tri].all(1)]


def cut(v, tri, height_at, across):
    """Points where a plane cuts the skin."""
    a = ((v - height_at) @ across)[tri]
    out = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m = a[:, i] * a[:, j] < 0
        t = (a[m, i] / (a[m, i] - a[m, j]))[:, None]
        out.append(v[tri[m, i]] * (1 - t) + v[tri[m, j]] * t)
    return np.concatenate(out)


def girth(p, across):
    """Tape length, breadth and depth of a cut, mm."""
    if len(p) < 4:
        return 0.0, 0.0, 0.0
    u = np.cross(across, [0, 0, 1.0]) if abs(across[2]) < 0.9 else np.array([1.0, 0, 0])
    u = u / np.linalg.norm(u)
    hull = ConvexHull(np.c_[p @ u, p @ np.cross(across, u)])
    return hull.area * 1000, np.ptp(p[:, 0]) * 1000, np.ptp(p[:, 2]) * 1000


def load(path):
    r = np.fromfile(path, "<f4")
    v = r[3:].reshape(-1, 3).astype(float)
    v[:, 1] -= v[:, 1].min()
    return ("f" if r[0] < 0.5 else "m"), v, v[:, 1].max(), float(r[2])


def measure(mesh, survey, path):
    """Sex, height (mm), mass (kg) and the measurements by their ANSUR names (mm)."""
    sex, v, h, kg = load(path)
    trunk = ~mesh.arm
    body, left = mesh.keep(trunk), v[:, 0] > 0
    leg, arm = mesh.keep(trunk & left), mesh.keep(mesh.arm & left)
    level = lambda y, tri=body: girth(cut(v, tri, UP * y, UP), UP)
    m = {}

    # The crotch: the highest cut that falls into two legs.
    def parted(y):
        p = cut(v, body, UP * y, UP)
        return len(p) and np.abs(p[:, 0]).min() > 0.002

    crotch = max((y for y in np.arange(0.42, 0.52, 0.002) * h if parted(y)), default=0.45 * h)
    m["crotchheight"] = crotch * 1000
    at = np.where(trunk & (abs(v[:, 1] / h - 0.735) < 0.045) & (abs(abs(v[:, 0]) - 0.095) < 0.065))[0]
    chest = v[at[v[at, 2].argmax()], 1] if sex == "f" else 0.725 * h
    m["chestcircumference"], m["chestbreadth"], m["chestdepth"] = level(chest)
    d = survey.of[sex]
    waist = (d["waistheightomphalion"] / d["stature"]).mean() * h
    m["waistcircumference"], m["waistbreadth"], m["waistdepth"] = level(waist)
    at = np.where(trunk & (abs(v[:, 1] / h - 0.515) < 0.065))[0]
    seat = v[at[v[at, 2].argmin()], 1]
    m["buttockheight"] = seat * 1000
    m["buttockcircumference"], _, m["buttockdepth"] = level(seat)
    m["hipbreadth"] = max(level(y)[1] for y in np.arange(0.46, 0.56, 0.01) * h)
    m["thighcircumference"] = level(crotch - 0.012 * h, leg)[0]
    m["lowerthighcircumference"] = level(0.305 * h, leg)[0]
    m["calfcircumference"] = max(level(y, leg)[0] for y in np.arange(0.16, 0.25, 0.01) * h)
    m["anklecircumference"] = min(level(y, leg)[0] for y in np.arange(0.05, 0.09, 0.005) * h)

    joint = lambda *names: v[np.isin(mesh.main, names)].mean(0)
    upper = joint("l_uparm_twist1_proc", "l_uparm_twist2_proc")
    elbow = v[np.char.startswith(mesh.main.astype(str), "l_lowarm_twist1")].mean(0)
    wrist = v[np.char.startswith(mesh.main.astype(str), "l_lowarm_twist4")].mean(0)

    def along(a, b, steps):
        way = (b - a) / np.linalg.norm(b - a)
        return [girth(cut(v, arm, a + way * s, way), way)[0] for s in steps]

    long = np.linalg.norm(wrist - elbow)
    m["bicepscircumferenceflexed"] = max(along(upper, elbow, np.arange(0, 0.10, 0.01)))
    m["forearmcircumferenceflexed"] = max(along(elbow, wrist, np.arange(-0.02, 0.06, 0.01)))
    m["wristcircumference"] = min(along(elbow, wrist, np.arange(long * 0.8, long * 1.5, 0.01)))
    whole = [level(y, mesh.tri) for y in np.arange(0.72, 0.82, 0.01) * h]
    m["bideltoidbreadth"] = max(g[1] for g in whole)
    m["shouldercircumference"] = max(g[0] for g in whole[2:])
    tilt = np.array([0, 1, 0.35]) / np.hypot(1, 0.35)
    neck = np.arange(0.83, 0.88, 0.005) * h
    m["neckcircumference"] = min(girth(cut(v, body, UP * y, tilt), tilt)[0] for y in neck)
    return sex, h * 1000, kg, m


def falls(mesh, path):
    """How far the skin 12 cm out lies before the fullest place of the seat, cm."""
    _, v, h, _ = load(path)
    trunk = v[~mesh.arm]
    band = trunk[abs(trunk[:, 1] / h - 0.52) < 0.05]
    top = band[band[:, 2].argmin()]
    p = cut(v, mesh.keep(~mesh.arm), UP * top[1], UP)
    side = p[abs(abs(p[:, 0]) - 0.12) < 0.012]
    return (side[:, 2].min() - top[2]) * 100


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    survey, mesh, folder = Survey(sys.argv[1]), Mesh(sys.argv[2]), sys.argv[3]
    names = sys.argv[4:] or sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{folder}/*.bin"))
    paths = [f"{folder}/{n}.bin" for n in names]
    people = [measure(mesh, survey, p) for p in paths]
    row = lambda title, cells: print(f"{title:27}" + " ".join(f"{c:>11}" for c in cells))
    row("cm off (deviations)", [n[:11] for n in names])
    for what in people[0][3]:
        cells = []
        for sex, mm, kg, m in people:
            mean, spread = survey.expect(sex, what, mm, kg)
            cells.append(f"{(m[what] - mean) / 10:+.1f} ({(m[what] - mean) / spread:+.1f})")
        row(what, cells)
    row("seat depth, cm", [f"{m['buttockdepth'] / 10:.1f}" for *_, m in people])
    around = [survey.like(s, "buttockdepth", mm, kg) / 10 for s, mm, kg, _ in people]
    tenths = [np.percentile(a, [10, 90]) if len(a) > 5 else None for a in around]
    row("  middle 80% of real people", ["too few" if t is None else f"{t[0]:.1f}-{t[1]:.1f}" for t in tenths])
    row("seat falls to the side, cm", [f"{falls(mesh, p):.1f}" for p in paths])


if __name__ == "__main__":
    main()
