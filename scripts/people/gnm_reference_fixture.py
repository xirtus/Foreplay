#!/usr/bin/env python3
"""Write small GNM-shaped test models plus the vertices Google's NumPy code
gives for them. foreplay-gnm's reference test compares its own result.

The models are random numbers in GNM's file layout. No Google weights are used.

  pip install numpy absl-py jaxtyping 'etils[enp,epath]' immutabledict
  PYTHONPATH=<clone of github.com/google/GNM> python3 gnm_reference_fixture.py OUT_DIR
"""
import sys

import numpy as np
from gnm.shape import gnm_numpy, semantic_sampler

NV, NI, NE = 40, 5, 6


def model(rng, body):
    nj = 6 if body else 4
    parents = np.array([0, 0, 1, 2, 1, 4][:nj])
    f = lambda *s: rng.normal(size=s).astype(np.float32)
    q = np.linalg.qr(rng.normal(size=(nj, 3, 3)))[0]
    q *= np.sign(np.linalg.det(q))[:, None, None]
    w = rng.random((nj, NV)).astype(np.float32) * (rng.random((nj, NV)) > 0.4)
    w[0] += 0.1
    w /= w.sum(0)
    exp = f(NE, NV, 3) * 0.01
    exp[:, rng.random(NV) > 0.5] = 0
    d = dict(
        version='4.0', variant='body' if body else 'head',
        template_vertex_positions=f(NV, 3), template_joint_positions=f(nj, 3),
        vertex_identity_basis=f(NI, NV, 3) * 0.02, joint_identity_basis=f(NI, nj, 3) * 0.02,
        expression_basis=exp,
        identity_names=np.array([f'head_{i:03}' for i in range(NI)]),
        joint_names=np.array([f'joint_{i}' for i in range(nj)]),
        expression_names=np.array([f'lower_face_region_{i:03}' for i in range(NE)]),
        joint_parent_indices=parents, skinning_weights=w,
        quads=rng.integers(0, NV, (9, 4)), triangles=rng.integers(0, NV, (18, 3)),
        quad_uvs=f(9, 4, 2), triangle_uvs=f(18, 3, 2),
        mesh_component_names=np.array(['skin']), mirror_indices=np.arange(NV),
        joint_regressor=f(nj, NV), vertex_groups=np.ones((1, NV), np.float32),
        bone_aligned_template_joint_orientations=q.astype(np.float32),
        vertex_group_names=np.array(['skin']),
    )
    if body:
        nd = nj + 2
        rw = rng.random((nd, NV)).astype(np.float32)
        rw /= rw.sum(0)
        d |= {
            'rotation_frame': 'bone_aligned',
            'deformation_rig/joint_names': np.array([*d['joint_names'], 'twist_1', 'twist_2']),
            'deformation_rig/skinning_weights': rw,
            'deformation_rig/control_joint_indices': np.array([*range(nj), 1, 2], np.int32),
            'deformation_rig/twist_driver_indices': np.array([-1, 1, -1, -1, 4, -1, 1, 3], np.int32),
            'deformation_rig/twist_fractions': np.array([0, 0, 0, 0, 0, 0, .5, .25], np.float32),
        }
    else:
        d['pose_correctives_regressor'] = f(9 * nj, 3 * NV) * 0.01
    return d


out = sys.argv[1]
for name, seed in (('head', 1), ('body', 2)):
    rng = np.random.default_rng(seed)
    path = f'{out}/synthetic_{name}.npz'
    np.savez_compressed(path, **model(rng, name == 'body'))
    gnm = gnm_numpy.GNM.from_custom_file(path)
    p = dict(
        identity=rng.normal(size=NI).astype(np.float32),
        expression=rng.normal(size=NE).astype(np.float32),
        rotations=rng.normal(size=(gnm.num_joints, 3)).astype(np.float32) * 0.8,
        translation=rng.normal(size=3).astype(np.float32),
    )
    np.savez_compressed(f'{out}/expected_{name}.npz', vertices=gnm(**p).astype(np.float32), **p)
    print(name, 'ok')

rng = np.random.default_rng(3)
f = lambda *s: rng.normal(size=s).astype(np.float32)
path = f'{out}/synthetic_decoder.npz'
np.savez_compressed(path, latent_dim=np.int32(4), condition_dim=np.int32(3),
                    activations=np.array(['relu', 'linear']),
                    kernel_0=f(7, 8), bias_0=f(8), kernel_1=f(8, 5), bias_1=f(5))
z, c = f(1, 4), f(1, 3)
np.savez_compressed(f'{out}/expected_decoder.npz', latent=z, condition=c,
                    output=semantic_sampler._MlpDecoder(path).predict([z, c]))
print('decoder ok')
