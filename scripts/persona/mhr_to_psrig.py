#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Convert Meta's MHR rig (Apache-2.0) into Persona's skeleton + skin weight file (.psrig).

Usage: python3 -I mhr_to_psrig.py lodN.npz rig.npz out.psrig

Reads only plain arrays (allow_pickle=False); runs no MHR code. Pairs with the
.pssp made from the same lodN.npz (same vertex order).
Layout (little endian):
  b"PSRG" u32 version=1 u32 joints u32 verts u32 influences
  per joint: u8 name[32] (utf-8, zero padded) i32 parent f32 rest_position[3]
             (metres, same frame as the .pssp mean)
  u32 skin_joint[verts*influences]
  f32 skin_weight[verts*influences]
"""
import struct, sys
import numpy as np

def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2])

def qrot(q, v):
    u, w = np.array(q[:3]), q[3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)

def main():
    lod, rig, out = sys.argv[1:4]
    L = np.load(lod, allow_pickle=False)
    R = np.load(rig, allow_pickle=False)
    names = [str(n) for n in R["joint_names"]]
    par = R["joint_parents"].astype(np.int64)
    off = R["joint_offsets"].astype(np.float64)
    pre = R["joint_prerotations"].astype(np.float64)
    nj = len(names)
    rot = [None] * nj
    pos = np.zeros((nj, 3))
    for i in range(nj):  # parents come first in MHR order
        if par[i] < 0:
            rot[i], pos[i] = pre[i], off[i]
        else:
            pos[i] = pos[par[i]] + qrot(rot[par[i]], off[i])
            rot[i] = qmul(rot[par[i]], pre[i])
    pos *= 0.01
    idx = L["skin_indices"].astype("<u4")
    w = L["skin_weights"].astype("<f4")
    nv, k = idx.shape
    with open(out, "wb") as f:
        f.write(b"PSRG" + struct.pack("<4I", 1, nj, nv, k))
        for i, n in enumerate(names):
            f.write(n.encode()[:32].ljust(32, b"\0"))
            f.write(struct.pack("<i3f", int(par[i]), *pos[i]))
        f.write(np.ascontiguousarray(idx).tobytes())
        f.write(np.ascontiguousarray(w).tobytes())
    print(f"wrote {out}: {nj} joints, {nv} verts x {k} influences")

if __name__ == "__main__":
    main()
