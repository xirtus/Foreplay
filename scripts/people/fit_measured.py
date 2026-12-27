#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Work out slider amounts that bring our average bodies to the survey's averages:
the raw numbers behind the table in crates/foreplay-people/src/measured.rs.

Usage: cargo build --release -p foreplay-people --example measure_people
       python3 scripts/people/fit_measured.py CSV_DIR mesh.txt WORK_DIR [ROUNDS]

See ansur.py for the first two. Prints one line of sliders per body; the table was
then read off these, smoothed over weight and held back by hand where they are
strong. Run it again when the average body changes. About a minute.
"""
import os, subprocess, sys
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ansur

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOOL = os.path.join(REPO, "target", "release", "examples", "measure_people")
BODIES = [("f", 1.628, kg) for kg in (50.4, 58.3, 66.3, 74.3, 84.9, 95.5)]
BODIES += [("m", 1.756, kg) for kg in (58.6, 67.9, 77.1, 86.4, 98.7, 111.0)]
# Slider: how strongly it is held near zero.
SLIDERS = {
    "shoulder_width": 0.8, "neck": 0.8, "ribcage": 2.5, "back": 1.5, "waist": 0.8,
    "belly": 3, "hips": 0.5, "buttocks": 1.5, "thighs": 0.5, "calves": 1,
    "upper_arms": 1, "forearms": 1, "leg_length": 1.5,
}
# Measurement: how much it counts.
COUNTS = {
    "crotchheight": 0.5, "chestcircumference": 0.7, "chestdepth": 0.5, "waistcircumference": 1,
    "waistbreadth": 0.7, "waistdepth": 0.7, "buttockcircumference": 1, "buttockdepth": 0.6,
    "hipbreadth": 0.7, "thighcircumference": 1, "lowerthighcircumference": 0.7,
    "calfcircumference": 1, "bicepscircumferenceflexed": 1, "forearmcircumferenceflexed": 1,
    "bideltoidbreadth": 0.7, "shouldercircumference": 0.7, "neckcircumference": 1,
}
# The survey's arms are tensed, ours hang.
RELAXED = {"bicepscircumferenceflexed": 0.95, "forearmcircumferenceflexed": 0.98}
# Millimetres added to the survey's averages. GUESS: soldiers are fitter than most,
# and our cut finds the crotch and the bust at slightly other places than their tape.
SHIFT = {"crotchheight": -20, "waistcircumference": 15, "waistdepth": 15}
STEP = 0.6


def setup(csv_dir, mesh):
    global SURVEY, MESH
    SURVEY, MESH = ansur.Survey(csv_dir), ansur.Mesh(mesh)


def off(path):
    """Weighted distance of each measurement from the survey, then the mass."""
    sex, mm, kg, m = ansur.measure(MESH, SURVEY, path)
    out = []
    for what, count in COUNTS.items():
        mean, spread = SURVEY.expect(sex, what, mm, kg)
        mean = mean * RELAXED.get(what, 1) + SHIFT.get(what, 0)
        if what == "chestcircumference" and sex == "f":
            mean -= 20
        out.append(count * (m[what] - mean) / spread)
    return np.array(out + [kg])


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    csv_dir, mesh, work = sys.argv[1:4]
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    hold = np.diag(list(SLIDERS.values()))
    x = np.zeros((len(BODIES), len(SLIDERS)))
    mass = np.array([b[2] for b in BODIES])
    with Pool(initializer=setup, initargs=(csv_dir, mesh)) as pool:
        for k in range(rounds):
            jobs = []
            for (sex, h, _), kg, now in zip(BODIES, mass, x):
                for a in range(-1, len(SLIDERS)):
                    s = now.copy()
                    if a >= 0:
                        s[a] += STEP
                    sliders = "".join(f";{n}={v:.3f}" for n, v in zip(SLIDERS, s))
                    jobs.append(f"{len(jobs)}@{sex},{h},{kg:.2f}{sliders};measured=0")
            subprocess.run([TOOL, work, *jobs], check=True)
            found = np.array(pool.map(off, [f"{work}/{i}.bin" for i in range(len(jobs))], 8))
            for i, r in enumerate(found.reshape(len(BODIES), len(SLIDERS) + 1, -1)):
                here, moved = r[0, :-1], r[1:, :-1]
                j = ((moved - here) / STEP).T
                step = np.linalg.solve(j.T @ j + hold, -(j.T @ here) - hold @ x[i])
                x[i] = np.clip(x[i] + np.clip(step, -1, 1), -1.6, 1.6)
                mass[i] += BODIES[i][2] - r[0, -1]
                print(f"round {k + 1}, {BODIES[i]}: {(here ** 2).sum():.1f} off")
    print(" ".join(SLIDERS))
    for b, now in zip(BODIES, x):
        print(*b, " ".join(f"{v:+.1f}" for v in now))


if __name__ == "__main__":
    main()
