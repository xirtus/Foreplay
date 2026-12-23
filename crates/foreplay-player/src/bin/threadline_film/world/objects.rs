// SPDX-License-Identifier: MPL-2.0
//! Surveyed obstacle pairs override the scatter. Their clearance envelope
//! also sets the inward face used by the near-field bark and stone meshes.
use super::*;
use std::f32::consts::TAU;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Tree,
    Rock,
    Stump,
}
pub(super) struct Solid {
    pub base: Vec3,
    pub near: bool,
    radius: f32,
    height: f32,
    kind: Kind,
    face: Vec3,
    seed: u64,
    pin: bool,
}

impl Solid {
    pub fn distance(&self, p: Vec3) -> f32 {
        let v = p - self.base;
        (v.xz().length() - self.radius)
            .max(v.y - self.height)
            .max(-v.y - 0.75)
    }
}

pub(super) fn radial(a: f32) -> Vec3 {
    Vec3::new(a.cos(), 0., a.sin())
}

impl World {
    pub(super) fn populate(&self) -> Vec<Solid> {
        use Kind::*;
        let mut objects = Vec::new();
        let mut put =
            |s: f32, side: f32, radius: f32, kind: Kind, height: f32, seed: u64, pin: bool| {
                let a = self.sample(s);
                let right = a.tangent.cross(Vec3::Y).normalize();
                let mut p = a.position + right * side;
                let hit = self.ground.hit(p.xz());
                if !pin
                    && (hit.d < radius + 0.57
                        || self.data.on_deck(hit.s)
                        || (matches!(self.route, Route::Ravine) && (hit.s - 390.).abs() < 1.3))
                {
                    return;
                }
                if objects.iter().any(|o: &Solid| {
                    p.xz().distance_squared(o.base.xz()) < (radius + o.radius).powi(2)
                }) {
                    return;
                }
                p.y = if pin {
                    a.position.y
                } else {
                    self.height(p.x, p.z)
                };
                objects.push(Solid {
                    base: p,
                    radius,
                    height,
                    kind,
                    face: -side.signum() * right,
                    seed,
                    pin,
                    near: true,
                });
            };
        let pins: &[(f32, Kind, Kind)] = match self.route {
            Route::Alder => &[
                (55., Tree, Tree),
                (108., Tree, Tree),
                (236., Tree, Tree),
                (375., Rock, Tree),
            ],
            Route::Hemlock => &[
                (74., Tree, Rock),
                (140., Tree, Rock),
                (220., Rock, Rock),
                (335., Tree, Tree),
                (485., Stump, Tree),
            ],
            Route::Ravine => &[
                (110., Rock, Tree),
                (185., Rock, Rock),
                (260., Rock, Tree),
                (390., Tree, Rock),
                (560., Rock, Rock),
            ],
        };
        for &(s, left, right) in pins {
            let mut rng = self.data.rng(s as i32, 0);
            for (sign, kind) in [(-1., left), (1., right)] {
                let mut radius = match kind {
                    Tree => rng.range_f32(0.25, 0.43),
                    Rock => rng.range_f32(0.68, 1.03),
                    Stump => 0.56,
                };
                let mut height = match kind {
                    Tree => rng.range_f32(14., 27.),
                    Rock => rng.range_f32(1.42, 2.45),
                    Stump => 0.86,
                };
                if s == 185. && sign > 0. {
                    height = 0.51;
                    radius = 0.53;
                }
                let at = if s == 108. { s + sign * 0.37 } else { s };
                put(
                    at,
                    sign * (self.sample(s).width * 0.5 + radius),
                    radius,
                    kind,
                    height,
                    rng.next_u64(),
                    true,
                );
            }
        }
        for i in 0..self.route.length() as i32 {
            let mut rng = self.data.rng(i, 1);
            if rng.chance(0.16) {
                continue;
            }
            let s = i as f32 + rng.next_f32();
            let kind = if rng.chance(match self.route {
                Route::Alder => 0.21,
                Route::Hemlock => 0.37,
                Route::Ravine => 0.52,
            }) {
                Rock
            } else if rng.chance(0.07) {
                Stump
            } else {
                Tree
            };
            let r = if kind == Rock {
                rng.range_f32(0.25, 1.48)
            } else {
                rng.range_f32(0.11, 0.51)
            };
            let h = match kind {
                Rock => r * rng.range_f32(0.58, 2.07),
                Tree => rng.range_f32(11., 26.),
                Stump => rng.range_f32(0.29, 1.69),
            };
            let d = r + self.sample(s).width * 0.5 + rng.next_f32().powi(2) * 2.95 + 0.09;
            put(
                s,
                if rng.chance(0.5) { d } else { -d },
                r,
                kind,
                h,
                rng.next_u64(),
                false,
            );
        }
        // Stable world-cell addressing keeps distant stands independent of
        // work on the close-up foliage or the number of trail stations.
        let step = 3.04;
        let lo = self
            .path
            .control_points
            .iter()
            .copied()
            .fold(Vec3::ZERO, Vec3::min)
            .xz()
            - Vec2::splat(46.);
        let hi = self
            .path
            .control_points
            .iter()
            .copied()
            .fold(Vec3::ZERO, Vec3::max)
            .xz()
            + Vec2::splat(46.);
        for x in 0..((hi.x - lo.x) / step).ceil() as i32 {
            for z in 0..((hi.y - lo.y) / step).ceil() as i32 {
                let mut rng = self.data.rng(x + 10_000, z);
                let p = lo + Vec2::new(x as f32 + rng.next_f32(), z as f32 + rng.next_f32()) * step;
                let dh = self.ground.hit(p).d;
                let grove = ground::noise(p * 0.065) + 0.39 * ground::noise(p * 0.14);
                if !(3.25..44.).contains(&dh) || rng.chance((0.24 + 0.48 * grove).clamp(0.04, 0.80))
                {
                    continue;
                }
                let rock = rng.chance(0.12 + 0.23 * grove.max(0.));
                let r = if rock {
                    rng.range_f32(0.7, 2.6)
                } else {
                    0.06 + 0.65 * rng.next_f32().powf(1.56)
                };
                if dh < r + 1.7 {
                    continue;
                }
                let base = Vec3::new(p.x, self.height(p.x, p.y), p.y);
                objects.push(Solid {
                    base,
                    radius: r,
                    height: if rock {
                        r * 1.5
                    } else {
                        (r * 22. + rng.range_f32(5.4, 19.8)).max(9.4)
                    },
                    near: dh < 5.,
                    pin: false,
                    kind: if rock { Rock } else { Tree },
                    face: Vec3::X,
                    seed: rng.next_u64(),
                });
            }
        }
        // Young stems fill bays between the mature trees. Use independent
        // addresses so edits to this belt leave the foreground gates intact.
        for cell in 0..self.route.length() as i32 / 2 {
            let mut rng = self.data.rng(cell, 802);
            for sign in [-1., 1.] {
                let (p, dir) = self.plan(cell as f32 * 2. + rng.range_f32(0., 2.));
                let a = p + sign * dir.cross(Vec3::Y) * rng.range_f32(6.4, 18.8);
                if self.ground.hit(a.xz()).d < 5.7 || ground::noise(a.xz() * 0.09) < -0.39 {
                    continue;
                }
                let height = rng.range_f32(8.2, 17.5);
                objects.push(Solid {
                    base: Vec3::new(a.x, self.height(a.x, a.z), a.z),
                    near: false,
                    kind: Tree,
                    radius: rng.range_f32(0.06, 0.21),
                    height,
                    face: Vec3::X,
                    seed: rng.next_u64(),
                    pin: false,
                });
            }
        }
        if matches!(self.route, Route::Ravine) {
            // Partitioned vertical face around the falls. The cap meets
            // the fan source and smaller, broken lobes flank the plunge.
            use super::crossings::{FALL_SETBACK, FALL_STATION, POOL_Y};
            let (at, dir) = self.plan(FALL_STATION);
            let right = dir.cross(Vec3::Y);
            // Keep the pinned jaws. Clear only the inside of the basin
            // and its narrow window from the approach.
            objects.retain(|o| {
                let delta = o.base - at;
                o.pin
                    || delta.dot(right) < 0.7
                    || delta.dot(right) > FALL_SETBACK + 0.2
                    || !(-7.0..=1.78).contains(&delta.dot(dir))
            });
            let mut rng = self.data.rng(560, 91);
            for (dist, along, radius, height) in [
                (1.19, 0., 1.63, 3.88),
                (0.89, -1.84, 1.16, 4.18),
                (0.84, 1.82, 1.29, 4.28),
                (-0.31, 1.97, 0.87, 2.95),
                (-0.15, -1.92, 0.76, 1.29),
                (-0.83, -1.94, 0.67, 1.08),
                (-0.94, 1.58, 0.56, 1.62),
                (-1.29, 1.24, 0.43, 0.59),
                (-1.39, -1.42, 0.45, 0.38),
            ] {
                let p = at + dir * along + right * (FALL_SETBACK + dist);
                objects.push(Solid {
                    base: Vec3::new(p.x, POOL_Y, p.z),
                    radius,
                    height,
                    near: true,
                    kind: Rock,
                    pin: false,
                    face: -right,
                    seed: rng.next_u64(),
                });
            }
        }
        objects
    }

    fn tree(&self, mesh: &mut Mesh, o: &Solid) {
        let mut rng = Rng::from_seed(o.seed);
        let alder = matches!(self.route, Route::Alder) && rng.chance(0.67);
        let tint = if alder {
            Vec3::new(0.45, 0.41, 0.35)
        } else {
            Vec3::new(0.28, 0.20, 0.15)
        };
        let bark = tint * rng.range_f32(0.72, 1.27);
        let lean =
            radial(rng.next_f32() * TAU) * rng.range_f32(0.01, if o.near { 0.136 } else { 0.204 });
        let bend = radial(rng.next_f32() * TAU) * rng.range_f32(0.01, 0.15);
        let center = |y: f32| {
            let rise = (y - if o.near { 2.1 } else { 0. }).max(0.);
            o.base + Vec3::Y * y + lean * rise + bend * rise * (rise * 0.204).sin() * 0.51
        };
        let n = if o.near {
            if o.pin { 32 } else { 14 }
        } else {
            6
        };
        let rings: &[(f32, f32)] = if o.near && o.kind != Kind::Stump {
            &[
                (-1.8, 1.48),
                (0., 1.27),
                (0.34, 1.08),
                (1.08, 1.),
                (2.1, 0.97),
                (4.7, 0.83),
                (o.height * 0.60, 0.54),
                (o.height, 0.05),
            ]
        } else {
            &[
                (-2.8, 1.38),
                (0., 1.14),
                (o.height * 0.5, 0.76),
                (o.height, if o.kind == Kind::Stump { 0.89 } else { 0.05 }),
            ]
        };
        let start = mesh.vertices.len() as u32;
        let shape: Vec<_> = (0..n).map(|_| rng.range_f32(0.86, 1.)).collect();
        for (i, &(y, r)) in rings.iter().enumerate() {
            let offset = center(y) - o.base - Vec3::Y * y;
            for j in 0..n {
                let a = TAU * j as f32 / n as f32;
                let face = o.face * a.cos() + o.face.cross(Vec3::Y) * a.sin();
                let growth = if o.pin && j == 0 {
                    1.
                } else {
                    shape[j as usize]
                };
                let growth = growth * (1. + 0.15 * ramp(1.4, 0., y) * ((j as f32) * 2.53).sin());
                let radius = if o.pin && (0.0..=2.1).contains(&y) {
                    r.min(1. / growth)
                } else {
                    r
                };
                let broken = if i == rings.len() - 1 && o.kind == Kind::Stump {
                    rng.range_f32(-0.17, 0.09)
                } else {
                    0.
                };
                let p =
                    o.base + offset + face * radius * o.radius * growth + Vec3::Y * (y + broken);
                let color = bark * (0.96 + 1.32 * (growth - 0.91)) * rng.range_f32(0.88, 1.13);
                let moss = Vec3::new(0.26, 0.33, 0.15);
                let c = color.lerp(moss, ramp(1.8, 0., y) * rng.next_f32() * 0.78);
                let k = vertex(mesh, p, face, c, 4.);
                if i > 0 {
                    let next = if j + 1 == n { k + 1 - n } else { k + 1 };
                    quad(mesh, k - n, k, next, next - n);
                }
            }
        }
        if o.kind == Kind::Stump {
            let top = start + (rings.len() as u32 - 1) * n;
            for j in 1..n - 1 {
                mesh.indices.extend_from_slice(&[top, top + j + 1, top + j])
            }
        }
        if o.near {
            for _ in 0..5 {
                let axis = radial(rng.next_f32() * TAU);
                let d = rng.range_f32(0.52, 1.42) + o.radius;
                let bend = axis.cross(Vec3::Y) * rng.range_f32(-0.26, 0.26);
                let mut points: Vec<(Vec3, f32)> = vec![];
                for k in 0..=7 {
                    let t = k as f32 / 7.;
                    let mut p = o.base
                        + axis * mix(o.radius * 0.61, d, t)
                        + bend * (t * std::f32::consts::PI).sin();
                    if self.ground.hit(p.xz()).d < 0.43 {
                        if let Some((last, radius)) = points.last_mut() {
                            last.y -= 0.12;
                            *radius = 0.018;
                        }
                        break;
                    }
                    p.y = self.height(p.x, p.z) + mix(0.32, -0.08, t.sqrt());
                    points.push((p, o.radius * mix(0.49, 0.034, t.sqrt())));
                }
                tube(mesh, &points, bark, 6);
            }
        }
        if o.kind == Kind::Stump {
            return;
        }
        let crown = if alder {
            Vec3::new(0.29, 0.40, 0.17)
        } else {
            Vec3::new(0.13, 0.27, 0.16)
        };
        let count = if o.near { 32 } else { 15 };
        let skirt = if o.near {
            rng.range_f32(3.9, 8.3)
        } else {
            rng.range_f32(2.1, 8.3)
        };
        if o.near {
            // Snapped and shed lower limbs below the live crown.
            for _ in 0..rng.range_u32(3, 10) {
                let y = rng.range_f32(1.62, skirt);
                let dir = radial(TAU * rng.next_f32());
                let len = rng.range_f32(0.09, 0.55) + o.radius;
                let tip = center(y) + dir * len + Vec3::Y * rng.range_f32(-0.27, 0.31);
                if self.ground.hit(tip.xz()).d < 0.67 {
                    continue;
                }
                tube(mesh, &[(center(y), 0.045), (tip, 0.013)], bark, 5);
            }
        }
        for j in 0..count {
            let t = j as f32 / count as f32;
            let y = mix(skirt, o.height, t);
            let hub = center(y);
            let dir = radial(2.39996 * j as f32 + rng.next_f32() * 0.92);
            let len = rng.range_f32(1.13, 3.56) * (1. - 0.84 * t);
            let end = hub + dir * len + Vec3::Y * len * if alder { 0.34 } else { -0.15 };
            let col = crown * rng.range_f32(0.68, 1.21);
            // Low boughs on the downhill side can intersect the moving
            // lens even when the trunk is well outside the camera arm.
            if [hub, end, hub.lerp(end, 0.6)].into_iter().any(|p| {
                let hit = self.ground.hit(p.xz());
                hit.d < 1.76
                    && p.y
                        < self
                            .data
                            .profile(hit.s.clamp(0., self.route.length()), self.route)
                            .0
                            + 3.62
            }) {
                continue;
            }
            if o.near {
                let mid = hub.lerp(end, 0.62) - Vec3::Y * 0.18;
                tube(mesh, &[(hub, 0.047), (mid, 0.019), (end, 0.006)], bark, 3);
            }
            let fans = if o.near { 12 } else { 5 };
            for i in 0..fans {
                let a = i as f32 / fans as f32;
                let start = 0.09 + 0.82 * a;
                let base = hub.lerp(end, start) - Vec3::Y * (0.18 * mound(start - 0.62, 0.5));
                let flank = dir.cross(Vec3::Y) * if i % 2 == 0 { 1. } else { -1. };
                let ext = base
                    + (dir * rng.range_f32(0.18, 0.34) + flank * rng.range_f32(0.11, 0.36)
                        - Vec3::Y * rng.range_f32(0.01, 0.25))
                        * len
                        * (1. - 0.35 * a);
                let wing = (ext - base).cross(Vec3::Y).normalize_or(flank)
                    * len
                    * rng.range_f32(0.067, 0.139)
                    * (1. - 0.27 * a);
                let edge = self.ground.hit(ext.xz());
                if edge.d < 1.37
                    && ext.y
                        < self
                            .data
                            .profile(edge.s.clamp(0., self.route.length()), self.route)
                            .0
                            + 3.05
                {
                    continue;
                }
                let k = vertex(mesh, base, Vec3::Y, col * 0.63, 5.);
                let mid = base.lerp(ext, 0.51) + Vec3::Y * 0.041;
                vertex(
                    mesh,
                    mid - wing,
                    (Vec3::Y - flank * 0.33).normalize(),
                    col,
                    5.1,
                );
                vertex(mesh, ext, (dir + Vec3::Y).normalize(), col * 1.18, 5.2);
                vertex(
                    mesh,
                    mid + wing,
                    (Vec3::Y + flank * 0.33).normalize(),
                    col,
                    5.3,
                );
                quad(mesh, k, k + 1, k + 2, k + 3);
            }
        }
    }

    pub(super) fn structures(&self, mesh: &mut Mesh) {
        for o in &self.objects {
            if o.kind == Kind::Rock {
                rock(mesh, o, matches!(self.route, Route::Ravine));
            } else {
                self.tree(mesh, o);
            }
        }
        for &(s, rise, skew) in self.data.roots {
            let mut points: Vec<(Vec3, f32)> = vec![];
            for j in -8..=8 {
                let side = j as f32 * 0.16;
                let at = s + side * skew + 0.08 * (side * 5.1).sin() * side.abs();
                let (p, t) = self.plan(at);
                let mut pos = p + t.cross(Vec3::Y) * side;
                let radius = rise * (1.03 + side * 0.28);
                pos.y =
                    self.surface(pos.xz(), false).0 + rise * ramp(1.2, 0.51, side.abs()) - radius;
                points.push((pos, radius));
            }
            tube(mesh, &points, Vec3::new(0.37, 0.24, 0.14), 10);
        }
        // Fracture debris forms small groups in eroded pockets. Use
        // the same envelope and bedding generator as the large rocks.
        for cell in 0..self.route.length() as i32 {
            let mut rng = self.data.rng(cell, 803);
            if rng.chance(0.35) {
                continue;
            }
            let s = cell as f32 + rng.next_f32();
            if self.data.on_deck(s) {
                continue;
            }
            let (p, t) = self.plan(s);
            let right = t.cross(Vec3::Y);
            let anchor =
                p + right * if rng.chance(0.5) { -1. } else { 1. } * rng.range_f32(0.59, 2.31);
            let scale = rng.range_f32(0.089, 0.36);
            for j in 0..rng.range_u32(3, 7) {
                let r = scale / (1. + j as f32 * 0.72);
                let dir = radial(rng.next_f32() * TAU);
                let pos = anchor + dir * rng.range_f32(0.14, 0.55);
                let (h, hit) = self.surface(pos.xz(), false);
                if hit.d < 0.29 + r || self.data.on_deck(hit.s) {
                    continue;
                }
                let o = Solid {
                    base: Vec3::new(pos.x, h - r * 0.18, pos.z),
                    near: false,
                    kind: Kind::Rock,
                    radius: r,
                    height: r * rng.range_f32(0.51, 1.18),
                    face: dir,
                    seed: rng.next_u64(),
                    pin: false,
                };
                rock(mesh, &o, matches!(self.route, Route::Ravine));
            }
        }
        self.crossings(mesh);
    }
}

fn tube(mesh: &mut Mesh, points: &[(Vec3, f32)], color: Vec3, n: u32) {
    if points.len() < 2 {
        return;
    }
    for (i, &(p, r)) in points.iter().enumerate() {
        let dir = (points[(i + 1).min(points.len() - 1)].0 - points[i.saturating_sub(1)].0)
            .normalize_or(Vec3::X);
        let across = dir.cross(Vec3::Y).normalize_or(Vec3::Z);
        let up = across.cross(dir);
        for j in 0..n {
            let a = TAU * j as f32 / n as f32;
            let normal = across * a.sin() + up * a.cos();
            let k = vertex(
                mesh,
                p + normal * r,
                normal,
                color * (0.85 + 0.18 * a.cos()),
                4.,
            );
            if i > 0 {
                let next = if j + 1 == n { k + 1 - n } else { k + 1 };
                quad(mesh, k - n, next - n, next, k);
            }
        }
    }
}

fn rock(mesh: &mut Mesh, o: &Solid, wet: bool) {
    let rock = foreplay_core::weathered_rock::WeatheredRock {
        radius: o.radius,
        height: o.height,
        seed: o.seed,
        pin_front: o.pin,
        subdivisions: if o.pin {
            28
        } else if o.near {
            6
        } else {
            2
        },
    }
    .build()
    .expect("valid authored outcrop dimensions");
    let side = o.face.cross(Vec3::Y);
    let orient = |p: Vec3| o.face * p.x + side * p.z + Vec3::Y * p.y;
    let stone = if wet {
        Vec3::new(0.34, 0.35, 0.36)
    } else {
        Vec3::new(0.39, 0.37, 0.34)
    };
    let moss = Vec3::new(0.255, 0.30, 0.16);
    let first = mesh.vertices.len() as u32;
    for v in rock.vertices {
        let hue = stone.lerp(moss, v.deposition * 0.78) * (0.64 + 0.65 * v.mineral);
        vertex(
            mesh,
            o.base + orient(v.position),
            orient(v.normal),
            hue,
            if wet { 9. } else { 3. },
        );
    }
    mesh.indices
        .extend(rock.indices.into_iter().map(|i| first + i));
}
