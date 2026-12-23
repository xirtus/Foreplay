#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.
"""Draw docs/people/figures/face-fit-scorecard.svg from reference-face-fits.json."""
import json
import os
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DOC = os.path.join(ROOT, "docs", "people")
D = json.load(open(os.path.join(DOC, "reference-face-fits.json")))
NAMES = ["vicki", "mandy", "nicole", "jason", "james", "halloween"]
DISP = ["Vicky", "Mandy", "Nicole", "Jason", "James", "Halloween"]

BG="#111a26"; FM="#e8f0fa"; MUTED="#93a7bc"; GRID="#2a3b50"
COLS=[("#ffb86c","baseline · sex-mean GNM"),("#7bc8ff","GNM only · 170 numbers"),("#64d7c4","as-built fitted")]
W,H=1160,560
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">']
s.append(f'<rect width="{W}" height="{H}" fill="{BG}"/>')
s.append(f'<text x="26" y="34" font-size="21" font-weight="700" fill="{FM}">Face-shape likeness — as-built vs baseline (gate ≥ 99 %)</text>')
s.append(f'<text x="26" y="56" font-size="12.5" fill="{MUTED}">landmark RMS after an optimal 2D similarity; 100 × (1 − RMS / reference facial height). Grey line = 99 % gate.</text>')
for i,(c,lbl) in enumerate(COLS):
    x=26+i*250; s.append(f'<circle cx="{x}" cy="86" r="5" fill="{c}"/>')
    s.append(f'<text x="{x+10}" y="90" font-size="12" fill="{MUTED}">{lbl}</text>')
x0,x1=80,1120; ytop,ybot=140,450; ymin,ymax=94.0,100.0
def Y(v): return ybot-(v-ymin)/(ymax-ymin)*(ybot-ytop)
for v in (94,96,98,99,100):
    y=Y(v); s.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
    s.append(f'<text x="{x0-8}" y="{y+4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{v}%</text>')
y99=Y(99); s.append(f'<line x1="{x0}" y1="{y99:.1f}" x2="{x1}" y2="{y99:.1f}" stroke="#ff6b7a" stroke-width="1.5" stroke-dasharray="5 4"/>')
gw=(x1-x0)/6; bw=gw*0.24
for i,n in enumerate(NAMES):
    r=D["references"][n]; sc=r["score"]; base=sc["baseline"]["landmark_likeness_rms_pct"]; g=sc["gnm_only"]["landmark_likeness_rms_pct"]; f=sc["as_built"]["landmark_likeness_rms_pct"]
    for j,val in enumerate((base,g,f)):
        x=x0+i*gw+gw*0.5-bw*1.5+j*bw
        s.append(f'<rect x="{x:.1f}" y="{Y(val):.1f}" width="{bw-2:.1f}" height="{ybot-Y(val):.1f}" fill="{COLS[j][0]}" opacity="{0.95 if j==2 else 0.75}"/>')
    s.append(f'<text x="{x0+i*gw+gw*0.5:.1f}" y="{ybot+22}" text-anchor="middle" font-size="14" fill="{FM}" font-weight="650">{DISP[i]}</text>')
    s.append(f'<text x="{x0+i*gw+gw*0.5:.1f}" y="{Y(f)-6:.1f}" text-anchor="middle" font-size="12" fill="#64d7c4" font-weight="700">{f:.2f}%</text>')
    s.append(f'<text x="{x0+i*gw+gw*0.5:.1f}" y="{ybot+40}" text-anchor="middle" font-size="10.5" fill="{MUTED}">IoU {sc["as_built"]["silhouette_front"]:.3f} / {sc["as_built"]["silhouette_side"]:.3f}</text>')
s.append(f'<text x="26" y="{H-30}" font-size="11" fill="{MUTED}">Fitted = shipped BodyPreset::person(1) (body scan + 170 GNM numbers + dense numeric warp), FaceMeasure. Silhouettes = front / side face-band IoU.</text>')
s.append('</svg>')
open(os.path.join(DOC,"figures","face-fit-scorecard.svg"),"w").write("\n".join(s)+"\n")
print("wrote docs/people/figures/face-fit-scorecard.svg")
