#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Bake the G5-3 body-control shape (muscle_mass=1.0) into Tina GLBs.

Reads the neutral GLB, replaces the POSITION data for body mesh `body_lod0_mesh`
(index 1) and top mesh `Tina • vivi tt101` (index 2) from the arrays produced by
`g5_3_eval.rs` via the public BodyControl evaluator, updates accessor min/max
and writes a new GLB. All other bytes stay as in the neutral GLB.
"""
import json, struct, sys
from pathlib import Path

def shape(data):
    jlen = struct.unpack_from('<I', data, 12)[0]
    j = json.loads(data[20:20+jlen]); bin_ = bytearray(data[20+jlen+8:])
    return j, bin_

def replace(j, bin_, mesh_index, floats_path):
    raw = Path(floats_path).read_bytes(); vals = struct.unpack('<%df' % (len(raw)//4), raw)
    prim = j['meshes'][mesh_index]['primitives'][0]; ai = prim['attributes']['POSITION']; a = j['accessors'][ai]
    bv = j['bufferViews'][a['bufferView']]; off = bv.get('byteOffset',0) + a.get('byteOffset',0)
    n = a['count'] * 3
    assert len(vals) == n
    bin_[off:off + n*4] = raw
    a['min'] = [min(vals[k::3]) for k in range(3)]; a['max'] = [max(vals[k::3]) for k in range(3)]

def main(src, out):
    data = Path(src).read_bytes(); j, bin_ = shape(data)
    replace(j, bin_, 0, str(Path(out).parent / 'shape2_head_f32.bin'))
    replace(j, bin_, 1, str(Path(out).parent / 'shape2_body_f32.bin'))
    replace(j, bin_, 2, str(Path(out).parent / ('shape2_baseline_top_f32.bin' if 'baseline' in out else 'shape2_g1_top_f32.bin')))
    replace(j, bin_, 3, str(Path(out).parent / 'shape2_shorts_f32.bin'))
    content = json.dumps(j, separators=(',', ':'), ensure_ascii=False).encode(); content += b' ' * (-len(content) % 4)
    size = 28 + len(content) + len(bin_)
    Path(out).write_bytes(struct.pack('<4sIII4s', b'glTF', 2, size, len(content), b'JSON') + content + struct.pack('<I4s', len(bin_), b'BIN\0') + bytes(bin_))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
