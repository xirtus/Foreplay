#!/usr/bin/env python3
"""The script of a film: one day in Fernbank's town, seven hours of it, four seconds each.

  python3 scripts/town_film.py OUT.json          every picture (672, 24 a second)
  python3 scripts/town_film.py OUT.json trial    three pictures an hour, to look at first

Then, with the settings of scripts/town_pictures.sh:

  FP_CROWD=16 FP_HURT="0=ShoulderOut/9,4=BrokenArm/12,3=ShoulderOut/9,5=BlackEye/3" \\
    target/release/suprasurfer_island --play-script OUT.json --capture DIR --spawn fountain \\
    --time 6.85 --weather clear --width 2560 --height 1440 > DIR/log 2>&1
  python3 scripts/town_film_cut.py DIR OUT.mp4

FP_NEAR=45 leaves out what is far from the start (the harbour among it), so stay on the square.
Lines with [play] in the log say who is in each picture and what they are about: the captions.
"still;" before the names: the camera stands on its own feet, takes the first of them who can be
seen for the whole shot, and turns after them.
"""
import json
import sys

# hour (None = the hour it starts at), seconds the town gets to settle, whom to watch
DAY = [
    (None, 20, "sling,3.2,30;cafe table,3.4,35;anybody,3.4,25"),
    (10.4, 14, "sling,3.4,20;bench,3.4,25;anybody,3.4,25"),
    (12.3, 26, "cafe table,3.6,-50;anybody,3.4,25"),
    (15.0, 14, "chat,3.6,70;bench,3.4,25;anybody,3.4,25"),
    (17.6, 30, "cafe table,3.8,30;bench,3.4,25;anybody,3.4,25"),
    (18.6, 28, "chat,3.6,70;cafe table,3.6,30;bench,3.4,25;anybody,3.4,25"),
    (21.0, 28, "chat,3.6,70;cafe table,3.8,30;anybody,3.4,25"),
]
RATE, LONG = 24, 4.0
N = int(RATE * LONG)
wanted = {0, N // 2, N - 1} if sys.argv[2:] == ["trial"] else set(range(N))

events, t = [{"t": 0, "live": False, "hud": False, "watch": DAY[0][2]}], 0.0
for k, (hour, settle, who) in enumerate(DAY):
    if k:
        events.append({"t": round(t, 3), "hour": hour, "watch": who, "live": False})
    start = t + settle
    events.append({"t": round(start - 1.5, 3), "live": True})
    events.append({"t": round(start - 0.3, 3), "watch": "still;" + who})
    events += [{"t": round(start + i / RATE, 4), "shot": f"k{k}_{i:03d}"} for i in range(N) if i in wanted]
    t = start + LONG + 0.1
json.dump(events, open(sys.argv[1], "w"))
