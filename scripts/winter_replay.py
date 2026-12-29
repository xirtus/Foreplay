# SPDX-License-Identifier: GPL-3.0-only
"""Build the offline viewer from the simulation's two exports and local Three.js r160."""
from pathlib import Path
import argparse
import json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('three', type=Path,help='three package directory containing LICENSE and build/')
    args=parser.parse_args()
    src=Path(__file__).resolve().parents[1]/'crates/foreplay-showcase/examples/winter/viewer.html'
    template=src.read_text().replace('/*GLASS*/',Path(__file__).with_name('sexos-glass.css').read_text())
    lib=(args.three/'build/three.min.js').read_text()
    license_text=(args.three/'LICENSE').read_text()
    record=json.loads((args.directory/'crossing.json').read_text())
    models=json.loads((args.directory/'winter-geometry.json').read_text())
    assert len(record['frames'])>0 and len(models['actor']['inverseBind'])==28*16
    for pair,_ in record['frames']:
        for actor in pair:
            assert len(actor['b'])==196 and abs(sum(actor['mix'])-1)<1e-4
    data=json.dumps({**record,**models},allow_nan=False,separators=(',',':')).replace('</','<\\/')
    page=template.replace('/*THREE*/','/*'+license_text+'*/\n'+lib).replace('/*RECORD*/',data)
    (args.directory/'winter-crossing.html').write_text(page)
    print(len(record['frames']),'frames,',len(page),'characters')
if __name__=='__main__':
    main()
