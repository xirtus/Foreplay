#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Convert Meta's MHR lodN.npz (Apache-2.0) into Persona's shape-space file (.pssp).

Usage: python3 -I mhr_to_pssp.py lodN.npz rig.npz out.pssp [body_components=20] [--face]

--face writes version 3: the version 2 layout plus sparse blocks for the
head identity (MHR components 20-39), hands (40-44) and the 72 facial
expression shapes (45-116). Use it with lod0 (73,639 vertices) for faces.

Reads only plain arrays (allow_pickle=False); runs no MHR code.
Layout (little endian), all lengths in elements:
  b"PSSP" u32 version=2 u32 nv u32 nf u32 k u32 nuv
  f32 base[nv*3]          mean body, metres, Y up, feet near y=0
  f32 vectors[k*nv*3]     body identity components (metres per unit coefficient)
  u32 faces[nf*3]
  f32 uv[nuv*2]
  u32 uv_faces[nf*3]
  u8  region[nv]          0 torso/legs, 1 left thigh core, 2 left upper-arm core,
                          3 other arm/hand; tape measures use regions 0 and 1
Version 3 appends:
  u32 nblocks, then per block:
  u32 kind (1 head identity, 2 hand identity, 3 expression) u32 k u32 count
  u32 index[count]        vertices the block moves
  f32 vectors[k*count*3]  metres per unit coefficient
"""
import struct, sys
import numpy as np

def main():
    face = "--face" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--face"]
    lod, rig, out = args[:3]
    k = int(args[3]) if len(args) > 3 else 20
    L = np.load(lod, allow_pickle=False)
    R = np.load(rig, allow_pickle=False)
    base = (L["base_shape"].astype(np.float64) * 0.01).astype("<f4")
    vec = (L["shape_vectors"][:k].astype(np.float64) * 0.01).astype("<f4")
    faces = L["faces"].astype("<u4")
    uv = L["texcoords"].astype("<f4")
    uvf = L["texcoord_faces"].astype("<u4")
    names = [str(n) for n in R["joint_names"]]
    arm = np.array([any(s in n for s in ("uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb")) for n in names])
    w = (L["skin_weights"] * arm[L["skin_indices"]]).sum(1)
    def core(prefix):
        j = np.array([n == prefix or n.startswith(prefix + "_twist") for n in names])
        return (L["skin_weights"] * j[L["skin_indices"]]).sum(1) > 0.6
    region = np.where(w < 0.2, 0, 3).astype("u1")
    region[core("l_upleg") & (w < 0.2)] = 1
    region[core("l_uparm")] = 2
    nv, nf, nuv = base.shape[0], faces.shape[0], uv.shape[0]
    with open(out, "wb") as f:
        f.write(b"PSSP" + struct.pack("<5I", 3 if face else 2, nv, nf, k, nuv))
        for a in (base, vec, faces, uv, uvf, region):
            f.write(np.ascontiguousarray(a).tobytes())
        if face:
            S = L["shape_vectors"]
            blocks = [(1, 20, 40), (2, 40, 45), (3, 45, S.shape[0])]
            f.write(struct.pack("<I", len(blocks)))
            for kind, lo, hi in blocks:
                d = np.asarray(S[lo:hi], dtype=np.float64) * 0.01
                idx = np.where(np.abs(d).max(axis=(0, 2)) > 1e-7)[0].astype("<u4")
                f.write(struct.pack("<3I", kind, hi - lo, len(idx)))
                f.write(idx.tobytes())
                f.write(np.ascontiguousarray(d[:, idx, :].astype("<f4")).tobytes())
                print(f"  block {kind}: {hi - lo} shapes over {len(idx)} verts")
    print(f"wrote {out}: {nv} verts, {nf} tris, {k} body components")

if __name__ == "__main__":
    main()
