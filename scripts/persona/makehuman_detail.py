#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Build Persona's detail mesh (.psdm): MakeHuman's CC0 base mesh (real toes,
fingers, ankles) wrapped onto the learned shape space's mean body, with a
binding that carries every learned body shape over to it.

Usage: python3 -I makehuman_detail.py base.obj lod1.npz rig.npz out.psdm

base.obj: makehuman/data/3dobjs/base.obj from github.com/makehumancommunity/makehuman (CC0).
Reads plain arrays only (allow_pickle=False); needs numpy and scipy.

Steps: scale/centre MakeHuman onto the mean body, non-rigid ICP (per-vertex
affine with edge stiffness, Amberg et al. 2007) with a falling stiffness;
feet follow loosely (the learned body has mitten feet), fingers and head
follow the wrist and neck only (its fingers are fused), so MakeHuman's
detail survives.
Binding: each detail vertex blends the displacement of its 12 nearest
learned-body vertices with Gaussian weights.

Layout (little endian): b"PSDM" u32 version=1 u32 nv u32 nf u32 k
  f32 rest[nv*3] (metres, feet at y=0, same frame as the mean body)
  u32 faces[nf*3]  u32 idx[nv*k]  f32 w[nv*k]  u8 region[nv]
"""
import struct, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

def load_makehuman(path):
    V, F, g = [], [], None
    for line in open(path):
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            g = line.split()[1]
        elif line.startswith("f ") and g == "body":
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            for k in range(1, len(idx) - 1):
                F.append([idx[0], idx[k], idx[k + 1]])
    V, F = np.array(V), np.array(F)
    used = np.unique(F)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]

def vnormals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

def main():
    base, lod, rig, out = sys.argv[1:5]
    S, SF = load_makehuman(base)
    L = np.load(lod, allow_pickle=False)
    R = np.load(rig, allow_pickle=False)
    Tv = L["base_shape"].astype(float) * 0.01
    Tv[:, 1] -= Tv[:, 1].min()
    TF = L["faces"].astype(int)
    S[:, 1] -= S[:, 1].min()
    S *= Tv[:, 1].max() / S[:, 1].max()
    S[:, 0] += Tv[:, 0].mean() - S[:, 0].mean()
    S[:, 2] += Tv[:, 2].mean() - S[:, 2].mean()
    names = [str(n) for n in R["joint_names"]]
    si, sw = L["skin_indices"], L["skin_weights"]
    def wsum(keys):
        j = np.array([any(k in n for k in keys) for n in names])
        return (sw * j[si]).sum(1)
    loose = wsum(["foot", "ball", "talocrural", "subtalar", "transversetarsal"]) > 0.5
    fingers = wsum(["pinky", "ring", "middle", "index", "thumb"]) > 0.3
    head = wsum(["c_head", "c_jaw", "eye", "teeth", "tongue"]) > 0.5
    TN0 = vnormals(Tv, TF)
    TS = np.r_[Tv, Tv[TF].mean(1)]
    TN = np.r_[TN0, TN0[TF].mean(1)]
    TN /= np.linalg.norm(TN, axis=1, keepdims=True)
    loose_s = np.r_[loose, loose[TF].any(1)]
    head_s = np.r_[head, head[TF].any(1)]
    # Fingers are fused in the learned body: never pull MakeHuman's fingers onto them.
    free = head | fingers
    free_s = np.r_[free, free[TF].any(1)]
    tree = cKDTree(TS)
    n = len(S)
    E = np.unique(np.sort(np.r_[SF[:, [0, 1]], SF[:, [1, 2]], SF[:, [2, 0]]], axis=1), axis=0)
    m = len(E)
    Mi = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[E[:, 0], E[:, 1]])), shape=(m, n))
    MG = sp.kron(Mi, sp.eye(4)).tocsr()
    D = sp.csr_matrix((np.c_[S, np.ones(n)].ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
    X = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))]), (n, 1))
    for alpha in [80, 40, 20, 10, 5, 2.5, 1.2, 0.6, 0.3]:
        for _ in range(3):
            V = D @ X
            d, idx = tree.query(V)
            w = np.ones(n)
            w[np.einsum("ij,ij->i", vnormals(V, SF), TN[idx]) < 0.3] = 0
            w[d > 0.08] = 0
            w[loose_s[idx]] *= 0.12
            w[free_s[idx]] = 0
            A = sp.vstack([alpha * MG, sp.diags(w) @ D]).tocsc()
            B = np.r_[np.zeros((MG.shape[0], 3)), w[:, None] * TS[idx]]
            X = splu((A.T @ A).tocsc()).solve(A.T @ B)
        d, _ = tree.query(D @ X)
        print(f"stiffness {alpha}: mean {d.mean()*1000:.1f} mm", flush=True)
    V = D @ X
    K = 12
    d, idx = cKDTree(Tv).query(V, k=K)
    r = np.maximum(0.025, d[:, 0] * 1.6)[:, None]
    wt = np.exp(-(d / r) ** 2)
    wt /= wt.sum(1, keepdims=True)
    arm = np.array([any(s in n for s in ("uparm", "lowarm", "wrist", "pinky", "ring", "middle", "index", "thumb")) for n in names])
    armw = (sw * arm[si]).sum(1)
    def core(prefix):
        j = np.array([nm == prefix or nm.startswith(prefix + "_twist") for nm in names])
        return (sw * j[si]).sum(1) > 0.6
    treg = np.where(armw < 0.2, 0, 3).astype("u1")
    treg[core("l_upleg") & (armw < 0.2)] = 1
    treg[core("l_uparm")] = 2
    region = treg[idx[:, 0]]
    with open(out, "wb") as f:
        f.write(b"PSDM" + struct.pack("<4I", 1, n, len(SF), K))
        for a in (V.astype("<f4"), SF.astype("<u4"), idx.astype("<u4"), wt.astype("<f4"), region.astype("u1")):
            f.write(np.ascontiguousarray(a).tobytes())
    print(f"wrote {out}: {n} verts, {len(SF)} tris")

if __name__ == "__main__":
    main()
