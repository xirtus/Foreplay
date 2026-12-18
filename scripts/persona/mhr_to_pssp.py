#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Convert Meta's MHR lod1.npz (Apache-2.0) into Persona's shape-space file (.pssp).

Usage: python3 -I mhr_to_pssp.py lod1.npz rig.npz out.pssp [body_components=20]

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
"""
import struct, sys
import numpy as np

def main():
    lod, rig, out = sys.argv[1:4]
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 20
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
        f.write(b"PSSP" + struct.pack("<5I", 2, nv, nf, k, nuv))
        for a in (base, vec, faces, uv, uvf, region):
            f.write(np.ascontiguousarray(a).tobytes())
    print(f"wrote {out}: {nv} verts, {nf} tris, {k} body components")

if __name__ == "__main__":
    main()
