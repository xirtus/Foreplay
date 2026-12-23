// SPDX-License-Identifier: MPL-2.0
//! Ornament of the Palace of Fine Arts (`foreplay-polyamour::fair_palace_ornament`): the enriched
//! bands that run along its mouldings, fluted flat columns, urns and lion masks.
//!
//! Licensed under `MPL-2.0`.
//!
//! A band is cast in lengths of a few units, as the real precast concrete was, and the same
//! length is set many times. Units are drawn with X along the band, Y up and Z out of the wall.
//! All of it is drawn here from the look of the photographs; the sizes are given by the caller.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::building_trim::{join, lathe, shifted, soft_box, tube};
use crate::classical::*;
use crate::classical_column::{ball, lods};
use crate::classical_run::yaw_of;
use crate::roman_arch::outward;
use bevy_math::{DMat3, DVec2, DVec3};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

/// What a band shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Band {
    /// Eggs in shells with darts between.
    Egg,
    /// Upright leaves that bend outwards.
    Leaf,
    /// Round beads and pairs of discs.
    Bead,
    /// Greek key.
    Fret,
    /// Scrolls of leaves round roses, one up and one down.
    Rinceau,
    /// Rows of round scales, like the roll below the dome.
    Scale,
    /// Fans of leaves on S-shaped stems, along a gutter.
    Palmette,
    /// Leaf scroll of the crowning gutter with a rose at every turn.
    Scroll,
}

/// Turns and moves a mesh.
pub(crate) fn turned_by(mut m: PieceMesh, t: DMat3, at: DVec3) -> PieceMesh {
    for v in &mut m.vertices {
        v.pos = (t * DVec3::from(v.pos.map(f64::from)) + at)
            .as_vec3()
            .to_array();
        v.normal = (t * DVec3::from(v.normal.map(f64::from)))
            .as_vec3()
            .to_array();
    }
    m
}

/// Tongue-shaped leaf standing on the origin, `w` wide and `h` high, its tip bending out by
/// `bend`; `lobes` cuts its edge.
pub(crate) fn tongue(w: f64, h: f64, bend: f64, thick: f64, lobes: f64, fine: usize) -> PieceMesh {
    let (nu, nv) = [(2, 3), (4, 7), (8, 16)][fine.min(2)];
    let rows: Vec<Vec<DVec3>> = (0..=nv)
        .map(|i| {
            let v = i as f64 / nv as f64;
            let round = (1.0 - (v * 1.02 - 0.45).max(0.0).powi(2) / 0.33)
                .max(0.0)
                .sqrt();
            let cut = if lobes > 0.0 {
                1.0 - 0.28 * (1.0 - (PI * lobes * v).sin().abs()).powi(2)
            } else {
                1.0
            };
            let half = w * 0.5 * (0.72 + 0.28 * (PI * v).sin()) * round.max(0.10) * cut;
            let out = bend * v.powi(3);
            let y = h * (v - 0.10 * v.powi(6) * (bend / h).min(1.0));
            let p = |u: f64, back: f64| {
                let rib = thick * (0.55 * (-(u * 5.0).powi(2)).exp() + 0.35 * (1.0 - u * u));
                v3(u * half, y, out + rib - back)
            };
            (0..=nu)
                .map(|j| p(-1.0 + 2.0 * j as f64 / nu as f64, 0.0))
                .chain(
                    (0..=nu)
                        .rev()
                        .map(|j| p(-1.0 + 2.0 * j as f64 / nu as f64, thick * 1.2)),
                )
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[nv], DVec3::Y));
    outward(m)
}

/// Rose of five petals round a knob, facing +Z.
pub(crate) fn rose(r: f64, fine: usize) -> PieceMesh {
    let mut m = ball(
        v3(0.0, 0.0, r * 0.22),
        v3(r * 0.30, r * 0.30, r * 0.30),
        [3, 4, 8][fine.min(2)],
    );
    if fine > 0 {
        for i in 0..6 {
            let a = TAU * f64::from(i) / 6.0;
            let p = tongue(r * 0.85, r, r * 0.30, r * 0.16, 0.0, fine - 1);
            join(
                &mut m,
                &turned_by(p, DMat3::from_rotation_z(a), DVec3::ZERO),
            );
        }
    }
    m
}

/// Round bar along points of the plane Z = 0 whose thickness changes from `r0` to `r1`.
pub(crate) fn taper(path: &[DVec3], r0: f64, r1: f64, sides: usize) -> PieceMesh {
    let n = path.len();
    let mut m = tube(path, 1.0, sides);
    // tube() lays its rings in order, then the two ends; squeeze each about its own point
    let ring = sides + 1;
    for (i, v) in m.vertices.iter_mut().enumerate() {
        let k = if i < n * ring {
            i / ring
        } else if i <= n * ring + ring {
            0
        } else {
            n - 1
        };
        let r = r0 + (r1 - r0) * k as f64 / (n - 1).max(1) as f64;
        let c = path[k];
        let p = DVec3::from(v.pos.map(f64::from));
        v.pos = (c + (p - c) * r).as_vec3().to_array();
    }
    m
}

/// Scroll of a rinceau in a square of side `h` about the origin: a stem rolling in to a rose,
/// leaves on its back.
fn scroll(h: f64, fine: usize) -> PieceMesh {
    let r = h * 0.44;
    let n = [10, 18, 34][fine.min(2)];
    let at = |t: f64| {
        let a = -PI * 0.5 + t * TAU * 1.25;
        let q = r * (1.0 - 0.52 * t);
        v3(q * a.cos(), q * a.sin(), h * 0.05)
    };
    let path: Vec<DVec3> = (0..=n).map(|i| at(i as f64 / n as f64)).collect();
    let mut m = taper(&path, h * 0.055, h * 0.028, [3, 5, 8][fine.min(2)]);
    join(&mut m, &rose(h * 0.17, fine));
    let leaves = [0, 9, 17][fine.min(2)];
    for i in 0..leaves {
        let t = 0.04 + 0.80 * f64::from(i) / f64::from(leaves);
        let (p, q) = (at(t), at(t + 0.02));
        let along = (q - p).normalize_or(DVec3::X);
        // swept back along the stem, alternately in and out
        let side = if i % 3 == 2 { 1.0 } else { -1.0 };
        let d = (along + DVec3::Z.cross(along) * -0.75 * side).normalize_or(DVec3::Y);
        let turn = DMat3::from_cols(d.cross(DVec3::Z), d, DVec3::Z);
        let l = h * if side < 0.0 { 0.34 } else { 0.22 } * (1.0 - 0.3 * t);
        join(
            &mut m,
            &turned_by(
                tongue(l * 0.85, l, l * 0.35, h * 0.040, 2.5, fine),
                turn,
                p * 0.98 + DVec3::Z * h * 0.01,
            ),
        );
    }
    m
}

/// One unit of a band, `w` long and `h` high.
fn unit(kind: Band, w: f64, h: f64, fine: usize) -> PieceMesh {
    let q = [4, 6, 10][fine.min(2)];
    match kind {
        Band::Egg => {
            let mut m = ball(
                v3(0.0, h * 0.54, h * 0.02),
                v3(w * 0.25, h * 0.44, h * 0.32),
                q,
            );
            if fine > 0 {
                let k = q + 2;
                let path: Vec<DVec3> = (0..=k)
                    .map(|i| {
                        let a = PI * (1.05 + 0.90 * i as f64 / k as f64);
                        v3(w * 0.37 * a.cos(), h * 0.96 + h * 0.92 * a.sin(), h * 0.10)
                    })
                    .collect();
                join(&mut m, &tube(&path, w * 0.055, 4 + fine));
                let dart = tongue(w * 0.13, h * 0.85, h * 0.02, h * 0.10, 0.0, fine - 1);
                join(
                    &mut m,
                    &turned_by(
                        dart,
                        DMat3::from_rotation_z(PI),
                        v3(w * 0.5, h * 0.95, h * 0.02),
                    ),
                );
            }
            m
        }
        Band::Leaf => {
            let mut m = tongue(w * 0.96, h, h * 0.42, h * 0.10, 0.0, fine);
            if fine > 0 {
                join(
                    &mut m,
                    &shifted(
                        tongue(w * 0.40, h * 0.82, h * 0.16, h * 0.07, 0.0, fine - 1),
                        v3(w * 0.5, 0.0, -h * 0.02),
                    ),
                );
            }
            m
        }
        Band::Bead => {
            let mut m = ball(v3(0.0, h * 0.5, 0.0), v3(w * 0.34, h * 0.5, h * 0.5), q);
            if fine > 0 {
                for x in [0.40, 0.52] {
                    join(
                        &mut m,
                        &ball(
                            v3(w * x, h * 0.5, 0.0),
                            v3(w * 0.055, h * 0.46, h * 0.46),
                            4,
                        ),
                    );
                }
            }
            m
        }
        Band::Fret => {
            // bars on a net of 8 by 7
            let (cx, cy) = (w / 8.0, h / 7.0);
            let d = h * 0.075;
            let mut m = PieceMesh::default();
            for [x0, y0, x1, y1] in [
                [0.0, 0.0, 8.0, 1.0],
                [0.0, 1.0, 1.0, 7.0],
                [1.0, 6.0, 7.0, 7.0],
                [6.0, 2.0, 7.0, 6.0],
                [2.0, 2.0, 6.0, 3.0],
                [2.0, 3.0, 3.0, 5.0],
                [3.0, 4.0, 5.0, 5.0],
            ] {
                let b = if fine > 1 { d * 0.25 } else { 0.0005 };
                join(
                    &mut m,
                    &soft_box(
                        v3(x0 * cx - w * 0.5, y0 * cy, -d),
                        v3(x1 * cx - w * 0.5, y1 * cy, d),
                        b,
                    ),
                );
            }
            m
        }
        Band::Rinceau => shifted(scroll(h, fine), v3(0.0, h * 0.5, 0.0)),
        Band::Scale => {
            let mut m = PieceMesh::default();
            for i in 0..2 {
                let x = w * 0.5 * f64::from(i);
                let leaf = tongue(w * 0.98, h * 0.62, h * 0.10, h * 0.09, 0.0, fine);
                join(
                    &mut m,
                    &shifted(
                        leaf,
                        v3(x, h * 0.42 * f64::from(1 - i), h * 0.05 * f64::from(i)),
                    ),
                );
            }
            m
        }
        Band::Palmette => {
            let mut m = shifted(scallop(h * 0.60, fine), v3(0.0, h * 0.30, h * 0.05));
            let k = [5, 10, 18][fine.min(2)];
            for s in [-1.0, 1.0] {
                // stem that rolls up under the fan and out to the next one
                let path: Vec<DVec3> = (0..=k)
                    .map(|i| {
                        let t = i as f64 / k as f64;
                        let a = PI * (0.5 - 2.3 * t);
                        let r = h * (0.17 - 0.09 * t);
                        v3(
                            s * (w * 0.24 + r * a.cos()),
                            h * 0.20 + r * a.sin(),
                            h * 0.06,
                        )
                    })
                    .collect();
                join(&mut m, &tube(&path, h * 0.045, 3 + 2 * fine));
                if fine > 0 {
                    let l = tongue(h * 0.30, h * 0.62, h * 0.14, h * 0.05, 2.5, fine - 1);
                    join(
                        &mut m,
                        &turned_by(
                            l,
                            DMat3::from_rotation_z(-s * 0.25),
                            v3(s * w * 0.44, h * 0.10, 0.0),
                        ),
                    );
                }
            }
            m
        }
        Band::Scroll => {
            let k = [8, 14, 26][fine.min(2)];
            let path: Vec<DVec3> = (0..=k)
                .map(|i| {
                    let t = i as f64 / k as f64;
                    v3((t - 0.5) * w, h * (0.5 + 0.32 * (TAU * t).sin()), h * 0.03)
                })
                .collect();
            let mut m = tube(&path, h * 0.055, 3 + fine);
            for s in [-1.0, 1.0] {
                join(
                    &mut m,
                    &shifted(
                        rose(h * 0.24, fine),
                        v3(w * 0.25 * s, h * (0.5 + 0.16 * s), h * 0.02),
                    ),
                );
                if fine > 0 {
                    for a in [0.9, 2.3, 4.0, 5.4] {
                        let t = DMat3::from_rotation_z(a);
                        join(
                            &mut m,
                            &turned_by(
                                tongue(h * 0.22, h * 0.40, h * 0.14, h * 0.04, 2.5, fine - 1),
                                t,
                                v3(w * 0.25 * s, h * (0.5 + 0.14 * s), 0.0),
                            ),
                        );
                    }
                }
            }
            m
        }
    }
}

/// Lays bands and remembers the lengths it has already drawn.
#[derive(Clone, Debug, Default)]
pub struct Bands {
    made: HashMap<(Band, i64, i64, usize), u32>,
}

impl Bands {
    /// Band of the height `h` from `a` to `b` (its lower edge), standing on a face that looks along
    /// `out`, in units about `pitch` long. `lean` tips its top outwards (radians).
    #[allow(clippy::too_many_arguments)]
    pub fn lay(
        &mut self,
        m: &mut BuildingModel,
        kind: Band,
        a: DVec3,
        b: DVec3,
        out: DVec3,
        h: f64,
        pitch: f64,
        lean: f64,
        stuff: Stuff,
    ) {
        let l = a.distance(b);
        if l < pitch * 0.45 {
            return;
        }
        let pairs = kind == Band::Rinceau;
        let mut n = (l / pitch).round().max(1.0) as usize;
        if pairs && n > 1 {
            n += n % 2;
        }
        let w = l / n as f64;
        // about 1.2 m in one casting
        let per = ((1.2 / w).round() as usize)
            .clamp(1, 12)
            .max(if pairs { 2 } else { 1 })
            .min(n);
        let along = (b - a) / l;
        let yaw = yaw_of(out);
        let mut i = 0;
        while i < n {
            let k = per.min(n - i);
            let id = self.casting(m, kind, w, h, k, stuff);
            let at = a + along * (w * (i as f64 + k as f64 * 0.5));
            m.place(
                id,
                at,
                DMat3::from_rotation_y(yaw) * DMat3::from_rotation_x(lean),
                DVec3::ONE,
            );
            i += k;
        }
    }

    /// One casting about `l` long; the second number stretches it to exactly `l`. For bands that
    /// lie on a slope, to be placed by the caller.
    pub fn length(
        &mut self,
        m: &mut BuildingModel,
        kind: Band,
        l: f64,
        h: f64,
        pitch: f64,
        stuff: Stuff,
    ) -> (u32, f64) {
        let n = (l / pitch).round().max(1.0) as usize;
        (
            self.casting(m, kind, pitch, h, n, stuff),
            l / (n as f64 * pitch),
        )
    }

    /// `k` units of the length `w`.
    fn casting(
        &mut self,
        m: &mut BuildingModel,
        kind: Band,
        w: f64,
        h: f64,
        k: usize,
        stuff: Stuff,
    ) -> u32 {
        let pairs = kind == Band::Rinceau;
        let key = (kind, (w * 2e3).round() as i64, (h * 1e3).round() as i64, k);
        if let Some(&id) = self.made.get(&key) {
            return id;
        }
        let make = |fine: usize| {
            let mut s = PieceMesh::default();
            // the bed it is cast on
            if matches!(kind, Band::Egg | Band::Leaf | Band::Bead | Band::Palmette) {
                join(
                    &mut s,
                    &soft_box(
                        v3(-w * k as f64 * 0.5, 0.0, -h * 0.30),
                        v3(
                            w * k as f64 * 0.5,
                            h,
                            h * if fine == 0 { 0.14 } else { 0.02 },
                        ),
                        0.001,
                    ),
                );
            }
            for j in 0..k {
                let x = (j as f64 + 0.5 - k as f64 * 0.5) * w;
                let mut u = unit(kind, w, h, fine);
                if pairs {
                    // every other scroll hangs from the top, and a stem joins the two
                    if j % 2 == 1 {
                        u = turned_by(u, DMat3::from_rotation_x(PI), v3(0.0, h, 0.0));
                        u.vertices.iter_mut().for_each(|v| {
                            v.pos[2] = -v.pos[2];
                            v.normal[2] = -v.normal[2];
                        });
                        u.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
                    }
                    let up = if j % 2 == 0 { 1.0 } else { -1.0 };
                    let path: Vec<DVec3> = (0..=8)
                        .map(|i| {
                            let t = f64::from(i) / 8.0;
                            v3(w * t, h * (0.5 - 0.44 * up * (PI * t).cos()), h * 0.04)
                        })
                        .collect();
                    if j + 1 < k {
                        join(&mut u, &tube(&path, h * 0.045, 4 + fine));
                    }
                }
                join(&mut s, &shifted(u, v3(x, 0.0, 0.0)));
            }
            s
        };
        let id = m.shape_lods(lods(make(2), make(1), make(0), [120.0, 36.0]), stuff);
        self.made.insert(key, id);
        id
    }

    /// Band along a half circle in the face `(o, x, out)`: middle `o`, radius `r`, from the angle
    /// `a0` to `a1` (0 along `x`, growing upwards). The foot of the band looks to the middle.
    #[allow(clippy::too_many_arguments)]
    pub fn arc(
        &mut self,
        m: &mut BuildingModel,
        kind: Band,
        o: DVec3,
        x: DVec3,
        out: DVec3,
        r: f64,
        a: [f64; 2],
        h: f64,
        pitch: f64,
        stuff: Stuff,
    ) {
        let l = (a[1] - a[0]) * (r + h * 0.5);
        let n = (l / pitch).round().max(1.0) as usize;
        let w = l / n as f64;
        let per = 2usize;
        let key = (
            kind,
            (w * 2e3).round() as i64,
            (h * 1e3).round() as i64 + (r * 1e6) as i64,
            per,
        );
        let id = *self.made.entry(key).or_insert_with(|| {
            let make = |fine: usize| {
                let mut s = PieceMesh::default();
                let bend = |mut u: PieceMesh| {
                    for v in &mut u.vertices {
                        let [px, py, pz] = v.pos.map(f64::from);
                        let t = px / (r + h * 0.5);
                        v.pos = [
                            ((r + py) * t.sin()) as f32,
                            ((r + py) * t.cos() - r) as f32,
                            pz as f32,
                        ];
                    }
                    u
                };
                for j in 0..per {
                    join(
                        &mut s,
                        &bend(shifted(
                            unit(kind, w, h, fine),
                            v3((j as f64 + 0.5 - per as f64 * 0.5) * w, 0.0, 0.0),
                        )),
                    );
                }
                s
            };
            m.shape_lods(lods(make(2), make(1), make(0), [150.0, 40.0]), stuff)
        });
        let k = n.div_ceil(per);
        for i in 0..k {
            let t = a[0] + (a[1] - a[0]) * (i as f64 + 0.5) / k as f64;
            let up = x * t.cos() + DVec3::Y * t.sin();
            m.place(
                id,
                o + up * r,
                DMat3::from_cols(up.cross(out), up, out),
                DVec3::ONE,
            );
        }
    }
}

/// Outline in plan of a flat fluted shaft: `w` wide, face at `front`, back at `back`, as `(x, -z)`
/// anticlockwise.
pub(crate) fn fluted_strip(
    w: f64,
    front: f64,
    back: f64,
    flutes: u32,
    open: f64,
    steps: usize,
) -> Vec<DVec2> {
    let mut p = vec![v2(-w * 0.5, -back)];
    p.push(v2(-w * 0.5, -front));
    let margin = w * 0.07;
    let pitch = (w - 2.0 * margin) / f64::from(flutes);
    let half = pitch * 0.39;
    for i in 0..flutes {
        let c = -w * 0.5 + margin + pitch * (f64::from(i) + 0.5);
        for j in 0..=steps {
            let q = -(PI * j as f64 / steps as f64).cos();
            p.push(v2(
                c + q * half,
                -(front - half * 0.80 * open * (1.0 - q * q).max(0.0).sqrt()),
            ));
        }
    }
    p.push(v2(w * 0.5, -front));
    p.push(v2(w * 0.5, -back));
    p
}

/// Shaft of a flat fluted column between two heights, standing out from Z = 0 by `out`.
pub fn fluted_pilaster(w: f64, out: f64, y: [f64; 2], flutes: u32, steps: usize) -> PieceMesh {
    let d = w * 0.10;
    let mut ys = vec![(y[0], 0.0), (y[0] + d, 0.0)];
    for i in 1..=4 {
        let t = f64::from(i) / 4.0;
        ys.push((
            y[0] + d + d * 0.45 * (1.0 - (t * PI * 0.5).cos()),
            (t * PI * 0.5).sin(),
        ));
    }
    for i in (1..=4).rev() {
        let t = f64::from(i) / 4.0;
        ys.push((
            y[1] - d - d * 0.45 * (1.0 - (t * PI * 0.5).cos()),
            (t * PI * 0.5).sin(),
        ));
    }
    ys.extend([(y[1] - d, 0.0), (y[1], 0.0)]);
    let rows: Vec<Vec<DVec3>> = ys
        .iter()
        .map(|&(y, open)| {
            fluted_strip(w, out, -0.04, flutes, open, steps)
                .iter()
                .map(|p| v3(p.x, y, -p.y))
                .collect()
        })
        .collect();
    let mut m = skin(&rows, true);
    join(&mut m, &lid(&rows[0], -DVec3::Y));
    join(&mut m, &lid(&rows[rows.len() - 1], DVec3::Y));
    outward(m)
}

/// The great egg-shaped urn with a lid: gadroons below, a figured band, two swan handles. Height 1,
/// largest diameter about 0.52.
pub fn urn(fine: usize) -> PieceMesh {
    let n = [12, 24, 56][fine.min(2)];
    let mut m = PieceMesh::default();
    join(
        &mut m,
        &soft_box(v3(-0.155, 0.0, -0.155), v3(0.155, 0.045, 0.155), 0.004),
    );
    let mut foot = vec![v2(0.0, 0.044), v2(0.145, 0.045)];
    foot.extend(round(0.128, 0.05, 0.075));
    foot.extend([
        v2(0.105, 0.085),
        v2(0.065, 0.115),
        v2(0.052, 0.140),
        v2(0.060, 0.152),
        v2(0.075, 0.158),
        v2(0.072, 0.168),
    ]);
    join(&mut m, &turned(&foot, n));
    // the belly, ribbed below the band and above it
    let ribs = 28.0;
    let body = |y: f64| {
        // an egg, fullest at two thirds of its height
        let t = ((y - 0.165) / 0.625).clamp(0.0, 1.0);
        0.262
            * (1.0 - (1.0 - (t / 0.66).min(1.0)).powf(2.0))
                .max(0.0)
                .sqrt()
            * (1.0 - 0.60 * ((t - 0.66).max(0.0) / 0.34).powf(2.2))
    };
    let nv = [8, 18, 34][fine.min(2)];
    let m_round = if fine == 0 { 12 } else { 28 * [0, 4, 8][fine] };
    let rows: Vec<Vec<DVec3>> = (0..=nv)
        .map(|i| {
            let y = 0.165 + 0.625 * i as f64 / nv as f64;
            let band = (0.485..0.625).contains(&y);
            let depth = if band || fine == 0 { 0.0 } else { 0.010 };
            let r = body(y).max(0.055) + if band { 0.004 } else { 0.0 };
            (0..m_round)
                .map(|k| {
                    let a = TAU * k as f64 / m_round as f64;
                    let q = r - depth * (1.0 - (a * ribs * 0.5).sin().abs());
                    v3(q * a.cos(), y, -q * a.sin())
                })
                .collect()
        })
        .collect();
    join(&mut m, &skin(&rows, true));
    for y in [0.480, 0.628] {
        let ring: Vec<DVec2> = round(body(y) - 0.002, y - 0.007, y + 0.007);
        join(&mut m, &turned(&ring, n));
    }
    // lid with a bud
    let mut cap = vec![v2(0.112, 0.785), v2(0.150, 0.790)];
    cap.extend(round(0.150, 0.792, 0.812));
    cap.extend([
        v2(0.130, 0.820),
        v2(0.118, 0.850),
        v2(0.075, 0.878),
        v2(0.040, 0.890),
        v2(0.032, 0.905),
        v2(0.046, 0.912),
    ]);
    cap.extend((0..=6).map(|i| {
        let t = f64::from(i) / 6.0;
        v2(0.044 * (1.0 - t * t).sqrt() + 0.001, 0.915 + 0.085 * t)
    }));
    join(&mut m, &turned(&cap, n));
    // handles: up from the shoulder, over and down to a curl
    let hn = [6, 12, 24][fine.min(2)];
    for s in [-1.0, 1.0] {
        let path: Vec<DVec3> = (0..=hn)
            .map(|i| {
                let t = i as f64 / hn as f64;
                let a = t * 4.6 - 0.9;
                let r = 0.058 * (1.0 - 0.45 * (t - 0.6).max(0.0));
                let low = v3(s * 0.245, 0.655, 0.0);
                let top = v3(s * (0.215 + r * a.cos() * 0.9), 0.795 + r * a.sin(), 0.0);
                if t < 0.25 {
                    low.lerp(top, t * 4.0)
                } else {
                    top
                }
            })
            .collect();
        join(&mut m, &tube(&path, 0.017, [3, 6, 9][fine.min(2)]));
    }
    // figures' garlands on the band: swags between roses
    if fine > 0 {
        for i in 0..8 {
            let a = TAU * f64::from(i) / 8.0;
            let r = body(0.55);
            let turn = DMat3::from_rotation_y(a);
            join(
                &mut m,
                &turned_by(
                    rose(0.040, fine - 1),
                    turn,
                    turn * v3(0.0, 0.585, r + 0.002),
                ),
            );
            let sw: Vec<DVec3> = (0..=8)
                .map(|k| {
                    let t = f64::from(k) / 8.0;
                    let b = a + TAU / 8.0 * t;
                    v3(
                        b.sin() * (r + 0.006),
                        0.575 - 0.050 * (PI * t).sin(),
                        b.cos() * (r + 0.006),
                    )
                })
                .collect();
            join(&mut m, &tube(&sw, 0.011, 5));
        }
    }
    m
}

/// Lion's mask about 1 high, facing +Z with its back at Z = 0.
pub fn lion_mask(fine: usize) -> PieceMesh {
    let q = [4, 7, 12][fine.min(2)];
    let mut m = ball(v3(0.0, 0.0, 0.10), v3(0.36, 0.40, 0.26), q);
    let mut add = |c: DVec3, r: DVec3, n: usize| join(&mut m, &ball(c, r, n));
    // brow, muzzle, nose, cheeks, jaw
    add(v3(0.0, 0.17, 0.26), v3(0.24, 0.10, 0.12), q);
    add(v3(-0.075, -0.09, 0.33), v3(0.115, 0.10, 0.13), q);
    add(v3(0.075, -0.09, 0.33), v3(0.115, 0.10, 0.13), q);
    add(v3(0.0, 0.04, 0.36), v3(0.065, 0.15, 0.09), q);
    add(v3(0.0, -0.235, 0.25), v3(0.11, 0.065, 0.12), q);
    if fine > 0 {
        for s in [-1.0, 1.0] {
            add(v3(0.13 * s, 0.085, 0.31), v3(0.045, 0.030, 0.035), 5);
            add(v3(0.27 * s, 0.30, 0.12), v3(0.085, 0.10, 0.06), 6);
            add(v3(0.20 * s, -0.05, 0.22), v3(0.12, 0.15, 0.12), 6);
        }
    }
    // the mane: two rings of locks
    let locks = [8, 15, 19][fine.min(2)];
    for (ring, (r, l)) in [(0.30, 0.26), (0.36, 0.24)].into_iter().enumerate() {
        for i in 0..locks {
            let a = TAU * (f64::from(i) + 0.5 * ring as f64) / f64::from(locks);
            let t = DMat3::from_rotation_z(a) * DMat3::from_rotation_x(0.55 + 0.35 * ring as f64);
            join(
                &mut m,
                &turned_by(
                    tongue(0.15, l, 0.10, 0.045, 0.0, fine.saturating_sub(1)),
                    t,
                    DMat3::from_rotation_z(a) * v3(0.0, r, 0.14 - 0.10 * ring as f64),
                ),
            );
        }
    }
    m
}

/// Shell of a scallop, `r` in radius, its hinge at the origin and its fan upwards.
pub fn scallop(r: f64, fine: usize) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = [5, 7, 9][fine.min(2)];
    for i in 0..n {
        let a = (f64::from(i) / f64::from(n - 1) - 0.5) * 2.7;
        join(
            &mut m,
            &turned_by(
                tongue(r * 0.42, r, r * 0.25, r * 0.10, 0.0, fine.saturating_sub(1)),
                DMat3::from_rotation_z(a),
                DVec3::ZERO,
            ),
        );
    }
    join(
        &mut m,
        &ball(v3(0.0, 0.0, r * 0.10), v3(r * 0.16, r * 0.12, r * 0.12), 5),
    );
    m
}

/// Lathe-turned bowl of a big garden pot: `r` at the lip, `h` high.
pub fn pot(r: f64, h: f64, sides: usize) -> PieceMesh {
    let mut p = vec![v2(0.0, 0.0), v2(r * 0.66, 0.0), v2(r * 0.68, h * 0.06)];
    p.extend(s_curve(
        v2(r * 0.68, h * 0.08),
        v2(r * 0.90, h * 0.78),
        true,
    ));
    p.extend(round(r * 0.93, h * 0.80, h));
    p.extend([v2(r * 0.84, h), v2(r * 0.82, h * 0.80), v2(0.0, h * 0.78)]);
    lathe(&p, DVec3::ZERO, sides)
}
