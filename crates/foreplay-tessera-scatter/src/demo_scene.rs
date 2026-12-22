// SPDX-License-Identifier: MPL-2.0
//! A small forest-floor test scene for Tessera scatter: ground, moss tufts, curled leaves,
//! pebbles and twigs, all procedural. Used by the `scatter_demo` bin and the tests.

use crate::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

/// Deterministic xorshift so the scene is identical on every machine.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
    /// Uniform in [0, 1).
    pub fn f(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
}

fn v(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2], aux: f32) -> ScatterVertex {
    ScatterVertex {
        pos,
        normal,
        uv,
        aux,
    }
}

fn norm(a: [f32; 3]) -> [f32; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Ground quad, `half` metres each way, subdivided `n` x `n`.
#[must_use]
pub fn ground(half: f32, n: u32) -> ScatterPrototype {
    let mut vs = Vec::new();
    let mut is = Vec::new();
    for j in 0..=n {
        for i in 0..=n {
            let (u, w) = (i as f32 / n as f32, j as f32 / n as f32);
            vs.push(v(
                [(u * 2.0 - 1.0) * half, 0.0, (w * 2.0 - 1.0) * half],
                [0.0, 1.0, 0.0],
                [u, w],
                0.0,
            ));
        }
    }
    for j in 0..n {
        for i in 0..n {
            let a = j * (n + 1) + i;
            is.extend_from_slice(&[a, a + n + 1, a + 1, a + 1, a + n + 1, a + n + 2]);
        }
    }
    ScatterPrototype {
        lods: vec![ScatterLod {
            vertices: vs,
            indices: is,
            min_px: 0.0,
        }],
        material: 0,
        two_sided: false,
    }
}

/// A tuft of `blades` thin bent blades (2 triangles each, two-sided), `h` metres tall.
fn tuft_lod(blades: u32, h: f32, radius: f32, width: f32, seed: u64, min_px: f32) -> ScatterLod {
    let mut r = Rng::new(seed);
    let mut vs = Vec::new();
    let mut is = Vec::new();
    for _ in 0..blades {
        let ang = r.range(0.0, std::f32::consts::TAU);
        let rad = radius * r.f().sqrt();
        let (bx, bz) = (rad * ang.cos(), rad * ang.sin());
        let lean = r.range(0.1, 0.6);
        let tall = h * r.range(0.6, 1.0);
        let (dx, dz) = (ang.cos() * lean * tall, ang.sin() * lean * tall);
        let side = [-ang.sin() * width, 0.0, ang.cos() * width];
        let up = norm([dx, tall, dz]);
        let nrm = norm([
            up[1] * side[2] - up[2] * side[1],
            up[2] * side[0] - up[0] * side[2],
            up[0] * side[1] - up[1] * side[0],
        ]);
        let base = vs.len() as u32;
        vs.push(v([bx - side[0], 0.0, bz - side[2]], nrm, [0.0, 0.0], 0.0));
        vs.push(v([bx + side[0], 0.0, bz + side[2]], nrm, [1.0, 0.0], 0.0));
        vs.push(v([bx + dx, tall, bz + dz], nrm, [0.5, 1.0], 1.0));
        vs.push(v(
            [
                bx + dx * 0.5 + side[0] * 0.6,
                tall * 0.55,
                bz + dz * 0.5 + side[2] * 0.6,
            ],
            nrm,
            [0.8, 0.55],
            0.55,
        ));
        is.extend_from_slice(&[base, base + 1, base + 3, base, base + 3, base + 2]);
    }
    ScatterLod {
        vertices: vs,
        indices: is,
        min_px,
    }
}

/// Moss tuft, about 3 cm across.
#[must_use]
pub fn moss_tuft() -> ScatterPrototype {
    ScatterPrototype {
        lods: vec![
            tuft_lod(48, 0.018, 0.015, 0.0012, 11, 24.0),
            tuft_lod(14, 0.018, 0.015, 0.0028, 12, 6.0),
            tuft_lod(4, 0.016, 0.012, 0.0070, 13, 1.5),
        ],
        material: 1,
        two_sided: true,
    }
}

/// A leaf `len` metres long, curled across and bent along, as an `nx` x `ny` grid.
fn leaf_lod(len: f32, nx: u32, ny: u32, min_px: f32) -> ScatterLod {
    let mut vs = Vec::new();
    let mut is = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            let (s, t) = (i as f32 / nx as f32, j as f32 / ny as f32);
            let wid = 0.32 * len * (std::f32::consts::PI * t).sin().max(0.05);
            let x = (s * 2.0 - 1.0) * wid;
            let z = (t - 0.5) * len;
            let y = 0.07 * len * (s * 2.0 - 1.0).powi(2) + 0.05 * len * (t - 0.5).powi(2) * 4.0;
            let nrm = norm([
                -(0.36 * len * (s * 2.0 - 1.0)) / wid.max(1e-4) * 0.3,
                1.0,
                -0.48 * len * (t - 0.5),
            ]);
            vs.push(v(
                [x, y + 0.001, z],
                nrm,
                [s, t],
                (y / (0.3 * len)).min(1.0) * 0.6 + 0.4,
            ));
        }
    }
    for j in 0..ny {
        for i in 0..nx {
            let a = j * (nx + 1) + i;
            is.extend_from_slice(&[a, a + nx + 1, a + 1, a + 1, a + nx + 1, a + nx + 2]);
        }
    }
    ScatterLod {
        vertices: vs,
        indices: is,
        min_px,
    }
}

/// Fallen leaf, 4.5 cm.
#[must_use]
pub fn leaf() -> ScatterPrototype {
    ScatterPrototype {
        lods: vec![
            leaf_lod(0.045, 4, 8, 20.0),
            leaf_lod(0.045, 2, 3, 6.0),
            leaf_lod(0.045, 1, 1, 1.5),
        ],
        material: 2,
        two_sided: true,
    }
}

/// Flattened, lumpy pebble about 2.5 cm across.
fn pebble_lod(seg: u32, ring: u32, min_px: f32) -> ScatterLod {
    let mut vs = Vec::new();
    let mut is = Vec::new();
    for j in 0..=ring {
        let th = std::f32::consts::PI * j as f32 / ring as f32;
        for i in 0..=seg {
            let ph = std::f32::consts::TAU * i as f32 / seg as f32;
            let bump = 1.0 + 0.12 * (3.0 * ph).sin() * th.sin() + 0.07 * (5.0 * th + ph).cos();
            let n = [th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()];
            let p = [
                0.0125 * n[0] * bump,
                0.006 + 0.007 * n[1] * bump,
                0.010 * n[2] * bump,
            ];
            vs.push(v(
                p,
                norm([n[0], n[1] * 1.8, n[2]]),
                [i as f32 / seg as f32, j as f32 / ring as f32],
                (n[1] * 0.5 + 0.5).max(0.2),
            ));
        }
    }
    for j in 0..ring {
        for i in 0..seg {
            let a = j * (seg + 1) + i;
            is.extend_from_slice(&[a, a + 1, a + seg + 1, a + 1, a + seg + 2, a + seg + 1]);
        }
    }
    ScatterLod {
        vertices: vs,
        indices: is,
        min_px,
    }
}

#[must_use]
pub fn pebble() -> ScatterPrototype {
    ScatterPrototype {
        lods: vec![pebble_lod(16, 10, 16.0), pebble_lod(6, 4, 3.0)],
        material: 3,
        two_sided: false,
    }
}

/// Twig: a bent 6-sided tube, 12 cm.
#[must_use]
pub fn twig() -> ScatterPrototype {
    let lod = |sides: u32, segs: u32, min_px: f32| {
        let mut vs = Vec::new();
        let mut is = Vec::new();
        for j in 0..=segs {
            let t = j as f32 / segs as f32;
            let z = (t - 0.5) * 0.12;
            let yc = 0.0025 + 0.004 * (std::f32::consts::PI * t).sin();
            for i in 0..=sides {
                let a = std::f32::consts::TAU * i as f32 / sides as f32;
                let (c, s) = (a.cos(), a.sin());
                let r = 0.0022 * (1.0 - 0.4 * t);
                vs.push(v(
                    [r * c, yc + r * s, z],
                    [c, s, 0.0],
                    [i as f32 / sides as f32, t],
                    (s * 0.5 + 0.5).max(0.25),
                ));
            }
        }
        for j in 0..segs {
            for i in 0..sides {
                let a = j * (sides + 1) + i;
                is.extend_from_slice(&[
                    a,
                    a + sides + 1,
                    a + 1,
                    a + 1,
                    a + sides + 1,
                    a + sides + 2,
                ]);
            }
        }
        ScatterLod {
            vertices: vs,
            indices: is,
            min_px,
        }
    };
    ScatterPrototype {
        lods: vec![lod(6, 6, 16.0), lod(3, 2, 3.0)],
        material: 4,
        two_sided: false,
    }
}

/// The five prototypes in id order: ground, moss, leaf, pebble, twig.
#[must_use]
pub fn prototypes() -> Vec<ScatterPrototype> {
    vec![ground(3.0, 8), moss_tuft(), leaf(), pebble(), twig()]
}

fn place(yaw: f32, tilt: f32, scale: f32, x: f32, y: f32, z: f32) -> [[f32; 4]; 3] {
    let (cy, sy) = (yaw.cos(), yaw.sin());
    let (ct, st) = (tilt.cos(), tilt.sin());
    // R = Ry(yaw) * Rx(tilt), uniform scale.
    [
        [cy * scale, sy * st * scale, sy * ct * scale, x],
        [0.0, ct * scale, -st * scale, y],
        [-sy * scale, cy * st * scale, cy * ct * scale, z],
    ]
}

fn patch_noise(x: f32, z: f32) -> f32 {
    0.5 + 0.25 * (x * 2.1 + 0.7).sin() * (z * 1.7 - 0.3).cos()
        + 0.25 * (x * 4.3 - z * 3.1).sin() * 0.8
}

/// About `n` instances over a `half`-metre square: moss in patches, leaves between them,
/// pebbles and twigs sparse. Instance 0 is the ground.
#[must_use]
pub fn instances(n: usize, half: f32, seed: u64) -> Vec<ScatterInstance> {
    let mut r = Rng::new(seed);
    let mut out = Vec::with_capacity(n + 1);
    out.push(ScatterInstance {
        m: place(0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        proto: 0,
        seed: 1,
        a: 0.0,
        sat: 0.2,
    });
    while out.len() < n + 1 {
        let (x, z) = (r.range(-half, half), r.range(-half, half));
        let moss = patch_noise(x, z);
        let pick = r.f();
        let (proto, scale, tilt, y) = if pick < 0.015 {
            (4, r.range(0.6, 1.4), r.range(-0.1, 0.1), 0.0)
        } else if pick < 0.05 {
            (3, r.range(0.5, 1.6), r.range(-0.2, 0.2), -0.002)
        } else if r.f() < moss {
            (1, r.range(0.7, 1.5), r.range(-0.15, 0.15), 0.0)
        } else {
            (
                2,
                r.range(0.7, 1.3),
                r.range(-0.12, 0.12),
                r.range(0.0, 0.004),
            )
        };
        out.push(ScatterInstance {
            m: place(r.range(0.0, std::f32::consts::TAU), tilt, scale, x, y, z),
            proto,
            seed: r.next_u32(),
            a: r.f(),
            sat: 0.2,
        });
    }
    out
}
