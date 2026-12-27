"""Rows of a bird's head out of its outline on ONE sharp photograph from the side.

Lay a grid over the photograph and read off, in its points: the outline above
(`top`, from the forehead over the crown down the nape), the one below (`low`,
from the chin down the throat), and a line inside (`spine`) that starts behind
the corner of the mouth, near the chin, and bends evenly into the neck, always
nearer the throat than the nape. `corner` is the corner of the mouth, `mm` the
size of a point, `turn` how far the head is tilted, in radians.
Prints [up, ahead, up from there, down from there, half width] for `stand.line`;
then run fly.py on the file and the test `no_neck_folds_into_itself`.
A bend between two rows close together makes a ridge on the forehead: keep the
first three rows at the height of the mouth."""
import math
import numpy as np

# Read off free photographs, in points of a picture 1400 wide.
GOOSE = dict(
    corner=(845, 452), mm=0.168, turn=0.0, eye=(690, 275),
    top=[(815,200),(780,165),(730,135),(680,118),(600,114),(530,122),(440,145),(340,190),(300,240),(262,300),(238,370),(220,470),(214,590),(228,690),(245,800),(255,900)],
    low=[(850,545),(800,558),(750,582),(712,602),(690,625),(676,650),(670,700),(668,760),(672,800),(676,900)],
    spine=[(795,440),(752,438),(708,442),(664,454),(622,474),(585,504),(556,544),(535,592),(520,645),(508,705),(498,770),(490,840)],
    wide=[18,21,23.5,25,25.5,25.5,25.2,25,24.5,24,23.5,23.5])
# The bill of a pure mallard drake: corner of the mouth (612, 412), eye (690, 265),
# opening of the eye 41 by 29 points with its front corner 22 degrees low.
MALLARD_BILL = dict(
    ridge=[(526,345),(515,358),(500,380),(480,405),(455,428),(430,447),(400,472),(375,490),(358,503),(349,518)],
    mouth=[(612,412),(600,420),(560,447),(500,487),(470,503),(440,518),(400,532),(356,538)],
    under=[(605,432),(580,445),(540,468),(500,497),(470,514),(430,530),(400,540),(372,544)],
    feathers=[(515,352),(545,338),(570,318),(574,345),(580,370),(590,390),(605,405),(612,412),(606,432),(585,445)],
    nostril=[(518,398),(535,388)])


def rows(b):
    c, s = math.cos(b["turn"]), math.sin(b["turn"])
    def mm(p):
        x, y = (p[0] - b["corner"][0]) * b["mm"], (b["corner"][1] - p[1]) * b["mm"]
        return np.array([c * y - s * x, c * x + s * y])
    def far(p, n, line):
        best = None
        for u, v in zip(line, line[1:]):
            try:
                t, k = np.linalg.solve(np.array([n, u - v]).T, u - p)
            except np.linalg.LinAlgError:
                continue
            if t > 0 and -0.02 <= k <= 1.02 and (best is None or t < best):
                best = t
        return best
    top, low, spine = ([mm(p) for p in b[k]] for k in ("top", "low", "spine"))
    run = np.gradient(np.array(spine), axis=0)
    for p, d, w in zip(spine, run, b["wide"]):
        n = np.array([-d[1], d[0]]) / np.hypot(*d)
        yield [*p, far(p, n, top), far(p, -n, low), w]


if __name__ == "__main__":
    for r in rows(GOOSE):
        print("            [" + ", ".join(f"{v:.1f}" for v in r) + "],")
