//! What is inside a snake: some two hundred vertebrae with their ribs, a
//! skull that is loose in all its joints, the long ropes of muscle along the
//! back, and organs drawn out one behind the other. The order and the places
//! of the organs follow the usual tables for vipers and pythons, as shares of
//! the way from snout to vent.

use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, MEAT, RED, SINEW, SOFT};
use crate::macaw::tube;
use crate::{corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::{hash, noise};
use foreplay_fauna::shape::{cut, egg, join, limb, nets};
use foreplay_fauna::snake::{Plan, Spine};
use std::f32::consts::{PI, TAU};

const BLUE: Vec3 = Vec3::new(0.050, 0.055, 0.150);
const ARTERY: Vec3 = Vec3::new(0.42, 0.030, 0.022);
const LUNG: Vec3 = Vec3::new(0.50, 0.15, 0.115);
const LIVER: Vec3 = Vec3::new(0.140, 0.034, 0.022);
const GUT: Vec3 = Vec3::new(0.52, 0.29, 0.20);
const FAT: Vec3 = Vec3::new(0.66, 0.46, 0.16);
const KIDNEY: Vec3 = Vec3::new(0.22, 0.050, 0.036);

pub struct Inside<'a> {
    pub plan: &'static Plan,
    pub spine: &'a Spine,
    pub k: f32,
}

impl Inside<'_> {
    /// A place in the body: how far to the vent, and across and up, as
    /// shares of its half width and heights there.
    fn at(&self, t: f32, x: f32, y: f32) -> Vec3 {
        let s = t * self.plan.vent * self.plan.long;
        self.lay(s, x, y)
    }

    fn lay(&self, s: f32, x: f32, y: f32) -> Vec3 {
        let z = self.plan.size(s);
        let p = vec3(x * z.x, y * if y > 0.0 { z.y } else { z.z }, -s);
        self.spine.put(self.plan, p)
    }

    /// A small bone or string, with few faces.
    fn thin(&self, c: &mut Clay, kind: u16, colour: Vec3, way: &[Vec3], size: impl Fn(f32) -> f32) {
        let from = c.tris.len();
        let way: Vec<Vec3> = way.iter().map(|p| *p * self.k).collect();
        tube(c.tris, kind, &way, |t| size(t) * self.k, 8, 5 * way.len());
        for t in &mut c.tris[from..] {
            for v in &mut t.c {
                v.colour = colour;
            }
        }
    }

    /// Spine and ribs. `cut` is how far round the ribs reach, 0 at the back
    /// and 0.5 under the belly.
    pub fn bones(&self, c: &mut Clay, cut: f32) {
        let p = self.plan;
        let vent = p.vent * p.long;
        let from = 0.86 * p.skull.long;
        let step = (vent - from) / p.plates[0] as f32;
        let many = ((p.end() - from) / step) as usize;
        for i in 0..many {
            let s = from + (i as f32 + 0.5) * step;
            let z = p.size(s);
            let tail = smooth(vent - 2.0 * step, vent + step, s);
            let big = (0.20 * z.x).min(0.75 * step);
            let y = 0.42;
            let on =
                |x: f32, up: f32, back: f32| self.spine.put(p, vec3(x, y * z.y + up, -(s + back)));
            // Body, arch and thorn of one vertebra.
            let bone = |c: &mut Clay, a: Vec3, b: Vec3, r: f32| {
                self.thin(c, BONE, IVORY, &[a, a.lerp(b, 0.5), b], |t| {
                    r * (0.70 + 0.35 * (2.0 * t - 1.0).powi(2))
                });
            };
            bone(
                c,
                on(0.0, 0.0, -0.48 * step),
                on(0.0, 0.0, 0.48 * step),
                0.62 * big,
            );
            bone(
                c,
                on(0.0, 0.3 * big, -0.1 * step),
                on(0.0, 1.7 * big, 0.25 * step),
                0.24 * big,
            );
            for side in [1.0f32, -1.0] {
                bone(
                    c,
                    on(0.2 * big * side, 0.35 * big, -0.35 * step),
                    on(1.15 * big * side, 0.25 * big, 0.35 * step),
                    0.26 * big,
                );
                if tail > 0.5 {
                    bone(
                        c,
                        on(0.4 * big * side, -0.2 * big, 0.0),
                        on(1.7 * big * side, -0.9 * big, 0.2 * step),
                        0.18 * big,
                    );
                    continue;
                }
                // A rib follows the wall of the body.
                let from_v = 0.085;
                let way: Vec<Vec3> = (0..=9)
                    .map(|j| {
                        let f = j as f32 / 9.0;
                        let v = from_v + (cut - from_v) * f;
                        let back = 0.9 * step * (f * PI * 0.55).sin();
                        let (q, n) = p.out(s + back, v * side);
                        let q = q - n * (0.14 * z.x);
                        let near = vec3(0.7 * big * side, y * z.y, -s);
                        self.spine.put(p, near.lerp(q, smooth(0.0, 0.16, f)))
                    })
                    .collect();
                self.thin(c, BONE, IVORY, &way, |t| {
                    0.115 * step.min(6.0) * (1.25 - 0.75 * t) + 0.10
                });
            }
        }
    }

    /// The skull and its jaws, in lengths of the head.
    pub fn skull(&self, c: &mut Clay) {
        let p = self.plan;
        let k = &p.skull;
        let mm = k.long;
        let on = |x: f32, y: f32, far: f32| self.spine.put(p, vec3(x, y, -far) * mm);
        let (lip, back) = (k.form(0.15, 4.0) / mm, k.form(k.corner, 4.0) / mm);
        // Each bone is a form of its own: they hang together by strings only.
        let strap = |p: Vec3, way: &[[f32; 4]], flat: Vec3| {
            way.windows(2).fold(1.0f32, |d, w| {
                let at = |q: [f32; 4]| vec3(q[0], q[1], q[2]);
                let (a, b) = (at(w[0]) * flat, at(w[1]) * flat);
                join(d, limb(p * flat, a, b, w[0][3], w[1][3]), 0.012)
            })
        };
        let all = Vec3::ONE;
        let viper = k.fang > 0.10;
        let long = if viper { 0.27 } else { 0.52 };
        let bone = |q: Vec3| {
            let p = vec3(q.x.abs(), q.y, q.z);
            // Brain case with its crest and the knob it turns on.
            let mut case = egg(p - vec3(0.0, 0.090, 0.555), vec3(0.082, 0.068, 0.205));
            case = join(
                case,
                egg(p - vec3(0.052, 0.085, 0.665), vec3(0.055, 0.050, 0.085)),
                0.04,
            );
            case = join(
                case,
                limb(
                    p,
                    vec3(0.0, 0.150, 0.50),
                    vec3(0.0, 0.132, 0.76),
                    0.007,
                    0.012,
                ),
                0.022,
            );
            case = join(
                case,
                limb(
                    p,
                    vec3(0.0, 0.070, 0.76),
                    vec3(0.0, 0.050, 0.815),
                    0.034,
                    0.022,
                ),
                0.03,
            );
            // Roof between the eyes, its rim, the spur behind the eye.
            case = join(
                case,
                egg(p - vec3(0.034, 0.132, 0.325), vec3(0.052, 0.020, 0.095)),
                0.03,
            );
            case = join(
                case,
                limb(
                    p,
                    vec3(0.0, 0.085, 0.24),
                    vec3(0.0, 0.070, 0.45),
                    0.028,
                    0.040,
                ),
                0.04,
            );
            case = join(
                case,
                strap(
                    p,
                    &[
                        [0.078, 0.137, 0.395, 0.013],
                        [0.122, 0.120, 0.425, 0.010],
                        [0.142, 0.085, 0.440, 0.005],
                    ],
                    all,
                ),
                0.02,
            );
            case = join(
                case,
                strap(
                    p,
                    &[
                        [0.066, 0.135, 0.25, 0.012],
                        [0.092, 0.125, 0.222, 0.012],
                        [0.100, 0.085, 0.212, 0.010],
                    ],
                    all,
                ),
                0.02,
            );
            // Snout.
            let nose = egg(p - vec3(0.026, 0.112, 0.155), vec3(0.030, 0.012, 0.070));
            let nose = join(
                nose,
                limb(
                    p,
                    vec3(0.0, 0.10, 0.10),
                    vec3(0.0, 0.060, 0.062),
                    0.012,
                    0.020,
                ),
                0.02,
            );
            let nose = join(
                nose,
                limb(
                    p,
                    vec3(0.0, 0.055, 0.065),
                    vec3(0.055, 0.050, 0.078),
                    0.013,
                    0.006,
                ),
                0.015,
            );
            let nose = join(
                nose,
                limb(
                    p,
                    vec3(0.022, 0.045, 0.10),
                    vec3(0.026, 0.045, 0.21),
                    0.016,
                    0.012,
                ),
                0.02,
            );
            // The bones that carry the jaws swing out and back.
            let hang = strap(
                p,
                &[
                    [0.075, 0.128, 0.60, 0.009],
                    [0.125, 0.122, 0.70, 0.015],
                    [0.165, 0.100, 0.790, 0.012],
                ],
                vec3(1.0, 1.7, 1.0),
            );
            let beam = strap(
                p,
                &[
                    [0.165, 0.088, 0.785, 0.026],
                    [0.215, 0.022, 0.825, 0.015],
                    [0.258, -0.042, 0.865, 0.024],
                ],
                all,
            );
            // Palate: a small bone in front, then the long one, broad behind.
            let roof = strap(
                p,
                &[
                    [0.040, 0.012, 0.13, 0.010],
                    [0.052, 0.006, 0.26, 0.014],
                    [0.060, 0.002, 0.34, 0.010],
                ],
                all,
            );
            let wing = strap(
                p,
                &[
                    [0.066, 0.000, 0.36, 0.011],
                    [0.088, -0.006, 0.52, 0.020],
                    [0.150, -0.025, 0.70, 0.024],
                    [0.232, -0.045, 0.835, 0.012],
                ],
                vec3(1.0, 1.6, 1.0),
            );
            let link = strap(
                p,
                &[
                    [lip.x * 0.80, 0.012, long - 0.05, 0.015],
                    [0.150, 0.0, long + 0.10, 0.014],
                    [0.105, -0.004, 0.52, 0.010],
                ],
                vec3(1.0, 1.5, 1.0),
            );
            let jaw = if viper {
                // Short and high, with the pit in its side.
                let j = join(
                    limb(
                        p,
                        vec3(0.108, 0.080, 0.205),
                        vec3(lip.x * 0.80, 0.022, 0.190),
                        0.021,
                        0.027,
                    ),
                    egg(
                        p - vec3(lip.x * 0.80, 0.012, 0.185),
                        vec3(0.030, 0.026, 0.040),
                    ),
                    0.02,
                );
                cut(
                    j,
                    egg(p - vec3(0.148, 0.058, 0.185), vec3(0.020, 0.022, 0.020)),
                    0.012,
                )
            } else {
                strap(
                    p,
                    &[
                        [lip.x * 0.45, 0.030, 0.085, 0.015],
                        [lip.x * 0.82, 0.018, 0.19, 0.023],
                        [lip.x * 0.98, 0.0, 0.34, 0.020],
                        [0.175, -0.018, long, 0.008],
                    ],
                    all,
                )
            };
            // Lower jaw: it does not meet the other one at the chin.
            let mut low = strap(
                p,
                &[
                    [0.026, lip.y - 0.048, 0.060, 0.013],
                    [lip.x * 0.72, lip.y - 0.066, 0.17, 0.019],
                    [back.x * 0.76, back.y - 0.055, 0.44, 0.022],
                    [back.x * 0.90, back.y - 0.030, 0.68, 0.033],
                    [0.262, -0.085, 0.865, 0.022],
                    [0.262, -0.088, 0.925, 0.012],
                ],
                vec3(1.25, 1.0, 1.0),
            );
            low = join(
                low,
                limb(
                    p,
                    vec3(back.x * 0.84, back.y + 0.002, 0.62),
                    vec3(back.x * 0.92, back.y - 0.002, 0.74),
                    0.010,
                    0.012,
                ),
                0.03,
            );
            low = cut(
                low,
                egg(
                    p - vec3(back.x * 0.97, back.y - 0.012, 0.70),
                    vec3(0.014, 0.018, 0.075),
                ),
                0.012,
            );
            [case, nose, hang, beam, roof, wing, link, jaw, low]
                .into_iter()
                .fold(1.0f32, |d, x| join(d, x, 0.004))
                + 0.0012 * foreplay_fauna::shape::noise(q * 60.0)
        };
        let skin = nets(
            vec3(-0.36, -0.30, 0.0),
            vec3(0.36, 0.24, 1.0),
            0.0045,
            &bone,
        );
        let turn = self.spine.frame(mm).1;
        let at = |i: usize| {
            let (p, n) = (skin.p[i], skin.n[i]);
            // Seams between the plates of the case, brown in the hollows.
            let seam = (p.z - 0.415 - 0.012 * (p.x.abs() * 160.0).sin()).abs();
            let line = if p.y > 0.09 {
                smooth(0.005, 0.001, seam)
            } else {
                0.0
            };
            let deep = smooth(0.0, 0.012, bone(p + n * 0.020) - 0.004);
            let dye = IVORY * (0.88 + 0.16 * foreplay_fauna::shape::noise(p * 22.0));
            let dye = dye.lerp(vec3(0.30, 0.19, 0.10), 0.55 * (1.0 - deep) + 0.5 * line);
            let mut c = corner(
                on(p.x, p.y, p.z) * self.k,
                (turn * vec3(n.x, n.y, -n.z)).normalize_or(Vec3::Y),
                dye,
            );
            c.uv = vec2(p.x * 3.0, p.z * mm);
            c
        };
        for t in &skin.tris {
            c.tris.push(crate::trace::Tri {
                c: t.map(at),
                kind: BONE,
            });
        }
        for s in [1.0f32, -1.0] {
            let mut tooth = |x: f32, y: f32, far: f32, long: f32, up: f32| {
                let way = [
                    on(x, y, far),
                    on(x, y + 0.6 * long * up, far + 0.12 * long),
                    on(x, y + long * up, far + 0.55 * long),
                ];
                self.thin(c, BONE, vec3(0.74, 0.68, 0.56), &way, |t| {
                    0.13 * long * mm * (1.0 - t).max(0.03)
                });
            };
            for i in 0..10 {
                let f = i as f32 / 10.0;
                tooth((0.048 + 0.05 * f) * s, 0.0, 0.16 + 0.38 * f, 0.040, -1.0);
                let x = 0.030 + (back.x * 0.72 - 0.030) * f;
                tooth(x * s, lip.y - 0.045 - 0.02 * f, 0.07 + 0.36 * f, 0.045, 1.0);
                if k.fang < 0.10 {
                    tooth(
                        (lip.x * 0.55 + 0.055 * f) * s,
                        0.01,
                        0.10 + 0.36 * f,
                        0.055 - 0.02 * f,
                        -1.0,
                    );
                }
            }
            if k.fang > 0.0 {
                // Folded along the roof of the mouth.
                let long = k.fang;
                let r = [lip.x * 0.74 * s, -0.02, 0.17];
                let way = [
                    on(r[0], r[1], r[2]),
                    on(r[0], r[1] - 0.32 * long, r[2] + 0.42 * long),
                    on(r[0], r[1] - 0.36 * long, r[2] + 0.98 * long),
                ];
                self.thin(c, BONE, vec3(0.78, 0.72, 0.60), &way, |t| {
                    0.105 * long * mm * (1.0 - t.powf(1.5)).max(0.02)
                });
            }
        }
    }

    /// The ropes of muscle: on each side three run along the back, tied by
    /// slanted sinews from rib to rib, over thin sheets on the flank.
    pub fn muscles(&self, c: &mut Clay, from: f32, to: f32) {
        let p = self.plan;
        let step = (p.vent * p.long - p.skull.long) / p.plates[0] as f32;
        let place = |u: f32, v: f32| {
            let s = from + (to - from) * u;
            let w = (v - 0.5) * 2.0 * 0.46;
            let a = w.abs();
            // Ropes swell between their borders.
            const EDGE: [f32; 5] = [0.0, 0.062, 0.135, 0.215, 0.46];
            let i = EDGE.iter().rposition(|e| a >= *e).unwrap_or(0).min(3);
            let f = (a - EDGE[i]) / (EDGE[i + 1] - EDGE[i]);
            let round = if i == 3 { 0.35 } else { 1.0 };
            let edge = (f.min(1.0 - f)) * (EDGE[i + 1] - EDGE[i]);
            // Each kind slants its own way.
            let slant = [9.0f32, -7.0, 6.0, -5.0][i];
            let x = s / step / [1.0f32, 1.0, 1.0, 1.0][i] + slant * f;
            let seam = (x - x.round()).abs();
            let z = p.size(s);
            let (q, n) = p.out(s, w);
            let sink = 0.07
                + 0.075 * (1.0 - smooth(0.0, 0.020, edge)) * round
                + 0.016 * smooth(0.22, 0.05, seam);
            (q - n * sink * z.x, i, f, seam, x.round(), edge, s, w)
        };
        let m = |u: f32, v: f32| {
            self.spine
                .put(p, place(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)).0)
                * self.k
        };
        let nu = ((to - from) / step * 9.0) as usize;
        sheet(c.tris, MEAT, nu.min(2400), 420, |u, v| {
            let (_, i, f, seam, own, edge, s, w) = place(u, v);
            let (e, g) = (0.4 / nu as f32, 0.0012);
            let n = (m(u + e, v) - m(u - e, v))
                .cross(m(u, v + g) - m(u, v - g))
                .normalize_or(Vec3::Y);
            let (q, out) = p.out(s, w);
            let hint = self.spine.put(p, q + out * 9.0) - self.spine.put(p, q);
            let meat = (RED * 0.72).lerp(DEEP, 0.55 * hash(vec2(own, i as f32)));
            let meat = if i == 3 {
                meat.lerp(vec3(0.36, 0.080, 0.055), 0.6)
            } else {
                meat
            };
            let mut colour = meat.lerp(
                SINEW,
                0.72 * smooth(0.12, 0.02, seam) * smooth(0.0, 0.25, f),
            );
            // Long sinews shine on the ropes.
            let silver = smooth(0.25, 0.75, noise(vec2(w * 260.0, s * 0.020)));
            colour = colour.lerp(SINEW, 0.22 * silver * smooth(0.0, 0.02, edge));
            colour *= 1.0 - 0.45 * smooth(0.006, 0.0, edge);
            let mut t = corner(m(u, v), if n.dot(hint) < 0.0 { -n } else { n }, colour);
            t.uv = vec2(v * 7.0 + 0.4 * f, s * 0.001);
            t
        });
    }

    /// A long organ through places in the body.
    fn long(
        &self,
        c: &mut Clay,
        kind: u16,
        colour: Vec3,
        way: &[[f32; 3]],
        size: impl Fn(f32) -> f32,
    ) {
        let way: Vec<Vec3> = way.iter().map(|q| self.at(q[0], q[1], q[2])).collect();
        let from = c.tris.len();
        let lay: Vec<Vec3> = way.iter().map(|p| *p * self.k).collect();
        let rows = (way.len() * 9).max(120);
        tube(c.tris, kind, &lay, |t| size(t) * self.k, 26, rows);
        for t in &mut c.tris[from..] {
            for v in &mut t.c {
                v.colour = colour;
            }
        }
    }

    /// The wall of the opened body: thin muscle from rib to rib.
    pub fn wall(&self, c: &mut Clay, from: f32, to: f32, edge: f32) {
        let p = self.plan;
        let step = (p.vent * p.long - p.skull.long) / p.plates[0] as f32;
        let nu = ((to - from) / step * 8.0) as usize;
        sheet(c.tris, MEAT, nu, 90, |u, v| {
            let s = from + (to - from) * u;
            let w = (v - 0.5) * 2.0 * edge;
            let (q, n) = p.out(s, w);
            let k = s / step + 1.2 * w.abs() * 8.0;
            let seam = (k - k.round()).abs();
            let deep = 0.10 * p.size(s).x;
            let colour = vec3(0.34, 0.105, 0.075)
                .lerp(DEEP, 0.35 * smooth(0.2, 0.45, seam))
                .lerp(SINEW, 0.35 * smooth(0.10, 0.02, w.abs()));
            let at = self.spine.put(p, q - n * deep);
            let inward = self.spine.put(p, q - n * (deep + 5.0)) - at;
            let mut t = corner(at * self.k, inward.normalize_or(Vec3::Y), colour);
            t.uv = vec2(u * 60.0, w * p.round(s) * 0.001);
            t
        });
    }

    /// Everything between throat and vent, seen from the belly.
    pub fn organs(&self, c: &mut Clay) {
        let p = self.plan;
        let wide = |t: f32| p.size(t * p.vent * p.long).x;
        let line = |a: f32, z: f32, n: usize, f: &dyn Fn(f32) -> [f32; 2]| -> Vec<[f32; 3]> {
            (0..=n)
                .map(|i| {
                    let t = i as f32 / n as f32;
                    let [x, y] = f(t);
                    [a + (z - a) * t, x, y]
                })
                .collect()
        };
        let sack = |t: f32| (1.0 - (2.0 * t - 1.0).abs().powi(6)).max(0.0).sqrt();
        let b = wide(0.5);
        // The gullet, wide and in folds, and the stomach.
        self.long(
            c,
            SOFT,
            GUT,
            &line(0.05, 0.64, 40, &|_| [-0.25, 0.02]),
            |t| b * (0.15 + 0.05 * t + 0.012 * (t * 210.0).sin()),
        );
        self.long(
            c,
            SOFT,
            vec3(0.60, 0.30, 0.22),
            &line(0.62, 0.755, 14, &|t| [-0.22 + 0.25 * t, -0.12]),
            |t| b * 0.40 * sack(t) * (1.0 - 0.35 * t),
        );
        // The windpipe with its rings runs into one long lung.
        self.long(
            c,
            SOFT,
            vec3(0.70, 0.62, 0.54),
            &line(0.045, 0.34, 90, &|t| [0.10 + 0.05 * (t * 9.0).sin(), -0.42]),
            |t| b * (0.075 + 0.009 * (t * 620.0).sin()),
        );
        self.long(
            c,
            SOFT,
            LUNG,
            &line(0.25, 0.66, 40, &|t| [0.46 - 0.05 * t, 0.02]),
            |t| {
                b * 0.36
                    * smooth(0.0, 0.14, t)
                    * (1.0 - 0.55 * smooth(0.55, 1.0, t))
                    * (1.0 - t.powi(12)).max(0.0).sqrt()
                    * (1.0 + 0.025 * (t * 230.0).sin())
            },
        );
        // The heart in its sac, its great vessels and the glands before it.
        let heart = |x: f32, y: f32, t: f32| self.at(0.33 + t, x, y);
        let along = |s: f32| {
            let (_, q) = self.spine.frame(s * p.vent * p.long);
            [q * Vec3::X, q * Vec3::Y, q * Vec3::Z]
        };
        let [x, y, z] = along(0.34);
        c.egg(
            SOFT,
            vec3(0.30, 0.030, 0.026),
            heart(0.02, -0.50, 0.012),
            [x * 0.26 * b, y * 0.24 * b, z * 0.52 * b],
            0.05,
        );
        c.egg(
            SOFT,
            vec3(0.20, 0.022, 0.030),
            heart(0.17, -0.42, -0.012),
            [x * 0.17 * b, y * 0.18 * b, z * 0.26 * b],
            0.07,
        );
        c.egg(
            SOFT,
            vec3(0.20, 0.022, 0.030),
            heart(-0.16, -0.42, -0.010),
            [x * 0.15 * b, y * 0.17 * b, z * 0.24 * b],
            0.07,
        );
        c.egg(
            SOFT,
            vec3(0.62, 0.30, 0.22),
            heart(0.02, -0.46, -0.036),
            [x * 0.10 * b, y * 0.09 * b, z * 0.17 * b],
            0.05,
        );
        for (off, dye) in [(0.09, ARTERY), (-0.10, ARTERY), (0.22, BLUE), (-0.24, BLUE)] {
            self.long(
                c,
                SOFT,
                dye,
                &line(0.045, 0.325, 24, &|t| [off * (1.5 - 0.7 * t), -0.36]),
                |t| b * (0.022 + 0.022 * t),
            );
        }
        self.long(
            c,
            SOFT,
            ARTERY,
            &line(0.335, 0.96, 50, &|t| [0.03 * (t * 20.0).sin(), 0.30]),
            |t| b * (0.075 - 0.035 * t),
        );
        // The liver: a long dark ribbon in two lobes, a vein between them.
        for (x0, a, z0) in [(0.13, 0.375, 0.625), (-0.12, 0.385, 0.59)] {
            self.long(
                c,
                SOFT,
                LIVER,
                &line(a, z0, 30, &|t| [x0 + 0.03 * (t * 7.0).sin(), -0.44]),
                |t| b * 0.185 * smooth(0.0, 0.10, t) * (1.0 - t.powi(7)).max(0.0).sqrt(),
            );
        }
        self.long(
            c,
            SOFT,
            BLUE,
            &line(0.345, 0.92, 50, &|t| {
                [
                    0.01 + 0.05 * (t * 16.0).sin(),
                    -0.62 + 0.55 * smooth(0.35, 0.6, t),
                ]
            }),
            |t| b * (0.042 - 0.018 * t),
        );
        // Gall bladder, spleen and the gland behind the stomach.
        let [x, y, z] = along(0.765);
        c.egg(
            SOFT,
            vec3(0.030, 0.062, 0.028),
            self.at(0.760, 0.20, -0.42),
            [x * 0.15 * b, y * 0.15 * b, z * 0.30 * b],
            0.03,
        );
        c.egg(
            SOFT,
            vec3(0.18, 0.016, 0.022),
            self.at(0.768, -0.12, -0.44),
            [x * 0.09 * b, y * 0.09 * b, z * 0.10 * b],
            0.05,
        );
        c.egg(
            SOFT,
            vec3(0.66, 0.40, 0.29),
            self.at(0.777, 0.05, -0.46),
            [x * 0.15 * b, y * 0.10 * b, z * 0.17 * b],
            0.14,
        );
        // The small gut in tight bends, then the wide last one.
        let gut: Vec<[f32; 3]> = (0..=220)
            .map(|i| {
                let t = i as f32 / 220.0;
                // Loops that fold back on themselves, none like the last.
                let a = t * 7.5 * TAU + 0.7 * (t * 17.0).sin();
                [
                    0.768 + 0.150 * t + 0.0075 * (2.0 * a).sin(),
                    -0.02 + 0.33 * a.sin() * smooth(0.0, 0.05, t) * smooth(1.0, 0.94, t),
                    -0.32 + 0.12 * (a * 0.5 + 0.4).cos(),
                ]
            })
            .collect();
        self.long(c, SOFT, vec3(0.54, 0.27, 0.19), &gut, |t| {
            b * 0.115 * (1.0 + 0.07 * (t * 260.0).sin())
        });
        self.long(
            c,
            SOFT,
            vec3(0.40, 0.27, 0.19),
            &line(0.915, 0.995, 12, &|_| [0.0, -0.25]),
            |t| wide(0.95) * 0.36 * sack(t) * (1.0 + 0.05 * (t * 60.0).sin()),
        );
        // Kidneys in lobes like stacked coins, the right one further ahead.
        for (x0, a, z0) in [(0.42, 0.83, 0.905), (-0.42, 0.86, 0.935)] {
            self.long(c, SOFT, KIDNEY, &line(a, z0, 12, &|_| [x0, -0.05]), |t| {
                b * 0.165 * sack(t) * (0.90 + 0.10 * (t * 95.0).sin())
            });
        }
        // Fat in lobes along both sides.
        for i in 0..64 {
            let f = i as f32;
            let own = hash(vec2(f, 3.0));
            let t = 0.60 + 0.31 * (f / 64.0);
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let [x, y, z] = along(t);
            let r = b * (0.10 + 0.07 * own) * smooth(0.95, 0.80, t);
            c.egg(
                SOFT,
                FAT * (0.85 + 0.3 * own),
                self.at(
                    t,
                    side * (0.60 + 0.08 * own),
                    -0.20 + 0.25 * hash(vec2(f, 8.0)),
                ),
                [x * r, y * r * 0.8, z * r * 1.7],
                0.10,
            );
        }
    }
}
