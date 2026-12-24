//! The green turtle without its horn: the bone of its shell and its muscles,
//! or with the left half of the shell off its skeleton, organs, vessels and
//! nerves.
//!
//! What is its own: ribs grown into plates that make the shell, shoulder
//! blades inside the ribs, a hand drawn out into a wing, large glands behind
//! the eyes that weep salt, a gullet lined with spines, a heart of three
//! rooms, lungs along the roof of the shell, and the long gut of one that
//! eats grass. Numbers of bones are those of the books; places follow what
//! is known of them, not a dissection. Places are thousandths of the shell.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi::noise;
use crate::hummingbird_inside::{BONE, Clay, MEAT, SOFT};
use crate::trace::Tri;
use crate::turtle::Pose;
use crate::whale_inside::{RED, SINEW};
use crate::{bent, corner, sheet, smooth};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_fauna::garibaldi::along;
use foreplay_fauna::turtle::{BALL, LIMBS, Limb, SNOUT, back, eyes, iris, skull, under};
use std::f32::consts::{PI, TAU};

const IVORY: Vec3 = vec3(0.41, 0.35, 0.245);
const FAT: Vec3 = vec3(0.42, 0.40, 0.17);
/// Roof and floor of the room in the shell.
const ROOF: &[[f32; 2]] = &[
    [0.0, 12.0],
    [50.0, 32.0],
    [140.0, 72.0],
    [270.0, 146.0],
    [420.0, 174.0],
    [580.0, 153.0],
    [740.0, 86.0],
    [880.0, 14.0],
    [1000.0, -14.0],
];

struct Frame<'a> {
    pose: &'a Pose,
    c: Clay<'a>,
}

type Way<'a> = &'a (dyn Fn(f32) -> Vec3 + Sync);

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

pub fn build(tris: &mut Vec<Tri>, pose: &Pose, deep: bool) {
    let mut f = Frame {
        pose,
        c: Clay { tris, mm: 0.001 },
    };
    f.spine();
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        f.shell(s, open);
        f.head(s, open);
        f.girdles(s);
        f.muscles(s, open);
    }
    for limb in LIMBS {
        let open = deep && limb.side() > 0.0;
        f.limb(limb, open);
    }
    f.floor();
    if deep {
        f.organs();
        f.vessels();
    }
}

impl Frame<'_> {
    fn w(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.pose.at(vec3(x, y, z) * 0.001) * 1000.0
    }

    /// In the neck and the head, which turn within the shell.
    fn n(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.pose.neck(vec3(x, y, z) * 0.001) * 1000.0
    }

    /// Within a flipper, half way between its faces.
    fn l(&self, limb: Limb, u: f32, v: f32) -> Vec3 {
        let p = (limb.at(1.0, u, v).0 + limb.at(-1.0, u, v).0) * 0.5;
        self.pose.limb(limb, p, v) * 1000.0
    }

    fn turned(&self, half: [Vec3; 3]) -> [Vec3; 3] {
        half.map(|h| self.pose.turn * h)
    }

    /// A muscle spread between two lines, swelling by `belly`.
    fn fan(&mut self, from: Way, to: Way, belly: Vec3, cords: f32, colour: Vec3) {
        let place = |u: f32, v: f32| {
            let edge = (4.0 * u * (1.0 - u)).max(0.0).powf(0.4);
            let swell = (v * PI).sin().max(0.0).powf(0.7);
            let seam = (2.0 * (u * cords).fract() - 1.0).abs().powi(6);
            let p = from(u).lerp(to(u), v);
            (p + belly * edge * swell - belly.normalize_or_zero() * 1.1 * seam * swell) * 0.001
        };
        sheet(self.c.tris, MEAT, 160, 90, |u, v| {
            let n = bent(place, u.clamp(0.004, 0.996), v.clamp(0.01, 0.99));
            let n = if n.dot(belly) < 0.0 { -n } else { n };
            let ragged = 0.03 * noise(vec2(u * cords * 2.0, cords));
            let sinew = smooth(0.12, 0.03, v + ragged).max(smooth(0.80, 0.96, v + ragged));
            let own = 1.0 + 0.10 * noise(vec2((u * cords).floor() * 3.1, cords));
            let seam = (2.0 * (u * cords).fract() - 1.0).abs().powi(10);
            let red = (colour * own).lerp(SINEW, 0.80 * sinew);
            let mut q = corner(
                place(u, v),
                n,
                red.lerp(vec3(0.46, 0.20, 0.16), 0.35 * seam),
            );
            q.uv = vec2(u * cords * 0.42, v * 90.0);
            q
        });
    }

    fn spine(&mut self) {
        let line = |x: f32| along(ROOF, x) - 4.0;
        for i in 0..11 {
            let (a, b) = (68.0 + 67.0 * i as f32, 68.0 + 67.0 * (i as f32 + 0.95));
            let m = (a + b) * 0.5;
            let way = [
                self.w(a, line(a) - 5.0, 0.0),
                self.w(m, line(m) - 5.0, 0.0),
                self.w(b, line(b) - 5.0, 0.0),
            ];
            self.c.rod(BONE, IVORY, &way, |t| {
                8.0 * (0.72 + 0.34 * (2.0 * t - 1.0).powi(2)) * (1.0 - (2.0 * t - 1.0).powi(40))
            });
        }
        for i in 0..15 {
            let t = i as f32 / 15.0;
            let (a, b) = (812.0 + 215.0 * t, 812.0 + 215.0 * (t + 0.058));
            let y = |x: f32| {
                let to = smooth(812.0, 930.0, x);
                (line(812.0) - 5.0) * (1.0 - to) - 40.0 * to - 0.12 * (x - 930.0).max(0.0)
            };
            let (p, q) = (self.w(a, y(a), 0.0), self.w(b, y(b), 0.0));
            self.c.bone(p, q, 7.0 * (1.0 - 0.75 * t));
        }
        // Eight bones in the neck.
        let bow = Bow::new(&[
            self.w(78.0, line(78.0) - 6.0, 0.0),
            self.n(40.0, 14.0, 0.0),
            self.n(-20.0, 2.0, 0.0),
            self.n(-70.0, 12.0, 0.0),
            self.n(-108.0, 28.0, 0.0),
        ]);
        for i in 0..8 {
            let t = |k: f32| (i as f32 + k) / 8.0;
            let (p, q) = (bow.at(t(0.04)), bow.at(t(0.94)));
            self.c.bone(p, q, 9.0);
            let m = bow.at(t(0.5));
            let up = self.pose.turn * Vec3::Y;
            self.c.bone(m + up * 4.0, m + up * 13.0, 3.0);
            for s in [1.0f32, -1.0] {
                let out = self.pose.turn * vec3(2.0, -2.0, 15.0 * s);
                self.c.bone(m, m + out, 3.4);
            }
        }
    }

    fn shell(&mut self, s: f32, open: bool) {
        let from = if open { 0.885 } else { 0.0 };
        let pose = self.pose;
        // How far to the nearest seam between plates, and whether bone is
        // still missing between the ends of two ribs.
        let look = |t: f32, r: f32| {
            let p = back(t, r, 1.0).0 * 1000.0;
            let jag = 2.4 * noise(vec2(p.x, p.z) * 0.12) + 1.2 * noise(vec2(p.x, p.z) * 0.33);
            let lean = |k: f32| 0.24 * (k - 2.6) / 3.0;
            let rib = |k: f32| 140.0 + 84.0 * k + p.z * lean(k);
            let mut seam = 99.0f32;
            let mut near = 99.0f32;
            for k in 0..9 {
                let k = k as f32;
                seam = seam.min((p.x - rib(k - 0.5) + jag).abs());
                near = near.min((p.x - rib(k)).abs());
            }
            let ring = (r - 0.885 + 0.0012 * jag).abs() * 380.0;
            let gap = smooth(0.70, 0.76, r)
                * smooth(0.885, 0.865, r)
                * smooth(11.0, 17.0, near)
                * smooth(0.17, 0.22, t);
            let mut out = if p.z < 21.0 {
                // The small ones over the spine.
                let k = (p.x + 26.0 + jag) / 84.0;
                ((k - k.round()).abs() * 84.0).min((21.0 - p.z + jag).abs())
            } else {
                seam.min((p.z - 21.0 + jag).abs())
            };
            if r > 0.885 {
                let k = t * 11.5;
                out = (k - k.round()).abs() * 105.0 + 0.4 * jag.abs();
            }
            (out.min(ring), gap)
        };
        let place = |t: f32, v: f32| {
            let r = from + (1.0 - from) * v;
            let (seam, gap) = look(t, r);
            dome(pose, t, r, s)
                - pose.turn * Vec3::Y * (0.0055 * gap + 0.0009 * smooth(1.6, 0.4, seam))
        };
        let up = pose.turn * Vec3::Y;
        sheet(
            self.c.tris,
            BONE,
            700,
            if open { 60 } else { 360 },
            |t, v| {
                let n = bent(place, t.clamp(0.002, 0.998), v.clamp(0.004, 0.996));
                let n = if n.dot(up) < 0.0 { -n } else { n };
                let (seam, gap) = look(t, from + (1.0 - from) * v);
                let p = place(t, v) * 1000.0;
                let grain = noise(vec2(p.x, p.z) * 0.10) + 0.5 * noise(vec2(p.x, p.z) * 0.5);
                let bone = IVORY * (1.0 + 0.09 * grain);
                let bone = bone.lerp(vec3(0.16, 0.10, 0.06), 0.75 * smooth(1.5, 0.5, seam));
                let hide = vec3(0.36, 0.13, 0.10) * (1.0 + 0.10 * grain);
                let mut q = corner(place(t, v), n, bone.lerp(hide, gap));
                q.uv = vec2(t * 6.0, v * 300.0);
                q
            },
        );
        if open {
            // Ribs sawn off near the spine.
            for k in 0..9 {
                let k = k as f32;
                let x = 140.0 + 84.0 * k;
                let y = along(ROOF, x);
                let way = [
                    self.w(x - 6.0, y - 8.0, 3.0),
                    self.w(x, y - 4.0, 20.0),
                    self.w(x + 9.0 * (k - 2.6) / 3.0, y - 8.0, 46.0),
                ];
                self.c.rod(BONE, IVORY, &way, |t| 6.0 + 2.6 * t);
            }
        }
    }

    /// The belly plate from above, with its lining.
    fn floor(&mut self) {
        let pose = self.pose;
        let up = pose.turn * Vec3::Y;
        for s in [1.0f32, -1.0] {
            for (lift, kind) in [(0.010f32, MEAT), (0.001, BONE)] {
                let place = |t: f32, v: f32| {
                    let r = 0.93 * v;
                    let p = under(t, r, s).0;
                    pose.at(vec3(p.x, p.y + lift * smooth(1.0, 0.9, v), p.z * 0.985))
                };
                sheet(self.c.tris, kind, 240, 120, |t, v| {
                    let n = bent(place, t.clamp(0.004, 0.996), v.clamp(0.01, 0.99));
                    let n = if n.dot(up) * (lift - 0.005) < 0.0 {
                        -n
                    } else {
                        n
                    };
                    let p = place(t, v) * 60.0;
                    let grain = noise(vec2(p.x, p.z)) + 0.5 * noise(vec2(p.x, p.z) * 3.0);
                    let colour = if kind == MEAT {
                        vec3(0.40, 0.17, 0.13)
                    } else {
                        IVORY
                    };
                    let mut q = corner(place(t, v), n, colour * (1.0 + 0.10 * grain));
                    q.uv = vec2(t * 3.0, v * 60.0);
                    q
                });
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn head(&mut self, s: f32, open: bool) {
        let pose = self.pose;
        let eye = eyes()[0] * 1000.0;
        // The skull is one roof from the beak to behind the cheeks.
        let ends = if open { 0.088 } else { 0.168 };
        let bone = |u: f32, v: f32| {
            let x = 0.0002 + (ends - 0.0002) * u * (0.25 + 0.75 * u);
            let low = 0.505 - 0.10 * smooth(0.08, 0.15, x);
            let a = low + (1.0 - low) * v;
            let p = skull(x, a);
            let mid = vec3(p.x, 0.022, 0.0);
            let look = vec2((p.x - SNOUT - 0.055) / 0.0225, (p.y - 0.038) / 0.0205).length();
            let deep = 0.93 - 0.05 * smooth(0.04, 0.12, x) - 0.46 * smooth(1.0, 0.80, look);
            // Notched from behind over each ear.
            let ear = vec2((x - 0.160) / 0.030, (p.y + 0.004) / 0.018).length();
            let deep = deep - 0.35 * smooth(1.0, 0.7, ear);
            let p = mid + (p - mid) * vec3(1.0, deep.max(0.86), deep);
            let grain = 0.0005 * noise(vec2(x * 160.0, a * 24.0));
            pose.neck(vec3(p.x, p.y + grain, p.z * s))
        };
        sheet(self.c.tris, BONE, 260, 160, |u, v| {
            let n = bent(bone, u.clamp(0.004, 0.996), v.clamp(0.006, 0.994));
            let p = bone(u, v);
            let out = p - pose.neck(vec3(-0.18, 0.015, 0.0));
            let x = 0.0002 + (ends - 0.0002) * u * (0.25 + 0.75 * u);
            // The horn of the beak stays on.
            let horn = smooth(0.036, 0.028, x + 0.02 * v);
            let jag = 0.05 * noise(vec2(x * 210.0, v * 20.0));
            let seams = [0.30f32, 0.52, 0.74]
                .iter()
                .fold(9.0f32, |a, k| a.min((x / 0.168 - k + jag).abs()))
                .min((v - 0.62 + jag).abs() * 0.5);
            let colour = IVORY.lerp(vec3(0.17, 0.11, 0.07), 0.7 * smooth(0.012, 0.004, seams));
            let colour = colour.lerp(vec3(0.17, 0.095, 0.045), horn);
            let mut q = corner(p, if n.dot(out) < 0.0 { -n } else { n }, colour);
            q.uv = vec2(v * 2.0, u * 120.0);
            q
        });
        // Lower jaw: a deep blade each side, horn in front.
        let blade = |u: f32, v: f32| {
            let x = 0.0002 + 0.1198 * u * (0.25 + 0.75 * u);
            let low = 0.27 * smooth(0.020, 0.055, x) + 0.05 * smooth(0.075, 0.110, x);
            let a = low + (0.475 - 0.03 * smooth(0.05, 0.09, x) - low) * v;
            let p = skull(x, a);
            let mid = vec3(p.x, 0.006, 0.0);
            let p = mid + (p - mid) * vec3(1.0, 0.90, 0.88);
            pose.neck(vec3(p.x, p.y - 0.0015, p.z * s))
        };
        sheet(self.c.tris, BONE, 200, 70, |u, v| {
            let n = bent(blade, u.clamp(0.006, 0.994), v.clamp(0.01, 0.99));
            let p = blade(u, v);
            let out = p - pose.neck(vec3(-0.19, 0.012, 0.0));
            let jag = 0.04 * noise(vec2(u * 26.0, v * 7.0));
            let horn = smooth(0.40, 0.34, u + jag);
            let mut q = corner(
                p,
                if n.dot(out) < 0.0 { -n } else { n },
                IVORY.lerp(vec3(0.20, 0.12, 0.06), horn),
            );
            q.uv = vec2(v, u * 100.0);
            q
        });
        for v in [0.0f32, 1.0] {
            let way: Vec<Vec3> = (0..11)
                .map(|k| blade(0.03 + 0.96 * k as f32 / 10.0, v) * 1000.0)
                .collect();
            self.c.rod(BONE, IVORY * 0.9, &way, |t| 2.2 + t);
        }
        let half = self.turned(axes(15.5, 15.0, 13.0));
        let at = self.n(eye.x, eye.y, (eye.z - 5.0) * s);
        self.c.egg(SOFT, vec3(0.60, 0.58, 0.54), at, half, 0.0);
        // Cornea and iris.
        let ball = BALL * 0.72;
        sheet(self.c.tris, SOFT, 40, 24, |u, v| {
            let (rho, deep) = (v * 1.05).sin_cos();
            let (sa, ca) = (u * TAU).sin_cos();
            let d = vec3(rho * ca, rho * sa, deep);
            let p = vec3(eye.x, eye.y, eye.z - 2.2) * 0.001 + d * ball;
            corner(
                pose.neck(p * vec3(1.0, 1.0, s)),
                pose.turn * d * vec3(1.0, 1.0, s),
                iris(d),
            )
        });
        for k in 0..6 {
            let (sa, ca) = (k as f32 / 6.0 * TAU).sin_cos();
            let way = [
                self.n(eye.x + 26.0, eye.y + 3.0, eye.z * 0.30 * s),
                self.n(
                    eye.x + 10.0 + 12.0 * ca,
                    eye.y + 14.0 * sa,
                    eye.z * 0.62 * s,
                ),
                self.n(eye.x + 13.0 * ca, eye.y + 13.0 * sa, (eye.z - 3.0) * s),
            ];
            self.c.meat(RED * 1.2, &way, 3.4);
        }
        if open {
            // The gland that weeps salt, larger than the brain.
            for i in 0..46 {
                let (a, t) = (i as f32 * 2.399, (i as f32 + 0.5) / 46.0);
                let r = 13.5 * (4.0 * t * (1.0 - t)).powf(0.4);
                let at = self.n(
                    eye.x + 24.0 + 40.0 * t,
                    eye.y + 4.0 + r * a.sin(),
                    (30.0 + 0.7 * r * a.cos()) * s,
                );
                let half = self.turned(axes(4.2, 3.7, 3.7));
                self.c.egg(SOFT, vec3(0.47, 0.21, 0.13), at, half, 0.05);
            }
        }
        // Muscles of the jaw, up into the back of the skull.
        let (from, to): (Way, Way) = (
            &|u| {
                self_n(
                    pose,
                    -152.0 + 40.0 * u,
                    58.0 - 26.0 * u,
                    (20.0 + 30.0 * u) * s,
                )
            },
            &|u| self_n(pose, -178.0 + 26.0 * u, -8.0, 47.0 * s),
        );
        if !open {
            let belly = pose.turn * vec3(0.0, 0.0, 9.0 * s);
            self.fan(from, to, belly, 6.0, RED * 1.1);
        }
        // Tongue bone.
        let way = [
            self.n(-190.0, -24.0, 5.0 * s),
            self.n(-160.0, -30.0, 14.0 * s),
            self.n(-125.0, -26.0, 34.0 * s),
        ];
        self.c.rod(BONE, IVORY, &way, |t| 3.4 - 1.2 * t);
    }

    fn girdles(&mut self, s: f32) {
        let j = self.l(Limb::Fore(s), 0.46, 0.0);
        // A blade up to the roof, a strut in to the middle, a long flat one
        // back over the belly plate.
        let up = self.w(124.0, 46.0, 44.0 * s);
        self.c.bone(j, up, 11.0);
        let inner = self.w(150.0, -106.0, 26.0 * s);
        self.c.bone(j, inner, 9.0);
        let rear = self.w(372.0, -118.0, 92.0 * s);
        let mid = (j + rear) * 0.5 - self.pose.turn * Vec3::Y * 10.0;
        self.c.rod(BONE, IVORY, &[j, mid, rear], |t| {
            8.0 + 7.0 * smooth(0.35, 1.0, t)
        });
        let half = self.turned(axes(16.0, 15.0, 15.0));
        self.c.egg(BONE, IVORY, j, half, 0.04);
        // Hips.
        let h = self.l(Limb::Hind(s), 0.46, 0.0);
        let top = self.w(822.0, 48.0, 44.0 * s);
        self.c.bone(h, top, 10.0);
        let half = self.turned(axes(38.0, 6.0, 36.0));
        let pubis = self.w(722.0, -92.0, 48.0 * s);
        self.c.egg(BONE, IVORY, pubis, half, 0.05);
        self.c.bone(h, pubis, 10.0);
        let sit = self.w(842.0, -72.0, 30.0 * s);
        self.c.bone(h, sit, 9.0);
        self.c.bone(sit, self.w(800.0, -84.0, 5.0 * s), 8.0);
        let half = self.turned(axes(13.0, 13.0, 13.0));
        self.c.egg(BONE, IVORY, h, half, 0.04);
    }

    #[allow(clippy::too_many_lines)]
    fn limb(&mut self, limb: Limb, open: bool) {
        let s = limb.side();
        let fore = matches!(limb, Limb::Fore(_));
        // Upper bone, the two below it, wrist, five fingers.
        let (elbow, wrist, big) = if fore {
            (0.27, 0.40, 1.0)
        } else {
            (0.33, 0.54, 0.72)
        };
        let head = self.l(limb, 0.46, 0.0);
        let to = self.l(limb, 0.46, elbow);
        let mid = (head + to) * 0.5;
        self.c.rod(BONE, IVORY, &[head, mid, to], |t| {
            (12.0 + 9.0 * (2.0 * t - 1.0).powi(2)) * big * (1.0 - (2.0 * t - 1.0).powi(30))
        });
        for u in [0.36f32, 0.60] {
            let (p, q) = (self.l(limb, u, elbow + 0.012), self.l(limb, u, wrist));
            self.c.bone(p, q, 10.0 * big);
        }
        for i in 0..8 {
            let i = i as f32;
            let (u, v) = (
                0.24 + 0.17 * (i % 4.0),
                wrist + 0.022 + 0.034 * (i / 4.0).floor(),
            );
            let half = self.turned(axes(9.5 * big, 5.5 * big, 8.5 * big));
            let at = self.l(limb, u, v);
            self.c.egg(BONE, IVORY, at, half, 0.08);
        }
        let start = wrist + 0.085;
        let fingers: [(f32, usize, f32); 5] = if fore {
            [
                (0.13, 3, 0.64),
                (0.29, 4, 0.83),
                (0.44, 4, 0.975),
                (0.61, 4, 0.93),
                (0.79, 3, 0.70),
            ]
        } else {
            [
                (0.12, 3, 0.84),
                (0.29, 4, 0.94),
                (0.46, 4, 0.965),
                (0.64, 4, 0.94),
                (0.83, 3, 0.85),
            ]
        };
        for (u, n, end) in fingers {
            // Each a little shorter than the one before.
            let sum: f32 = (0..n).map(|k| 1.0 - 0.13 * k as f32).sum();
            let mut v = start;
            for k in 0..n {
                let long = (end - start) * (1.0 - 0.13 * k as f32) / sum;
                let from = 0.46 + (u - 0.46) * (0.86 + 0.14 * k as f32 / n as f32);
                let (p, q) = (
                    self.l(limb, from, v + 0.003),
                    self.l(limb, from, v + long * 0.95),
                );
                self.c.bone(p, q, (7.6 - 1.2 * k as f32) * big);
                v += long;
            }
        }
        let pose = self.pose;
        // Flesh of the arm, then only sinew over the hand.
        if !open {
            for face in [1.0f32, -1.0] {
                let place = |u: f32, v: f32| {
                    let v = 0.02 + (wrist + 0.06) * v;
                    let u = 0.10 + 0.80 * u;
                    let top = limb.at(face, u, v).0;
                    let mid = (top + limb.at(-face, u, v).0) * 0.5;
                    let cord = (2.0 * (u * 7.0).fract() - 1.0).abs().powi(6);
                    let slim = 0.86 - 0.05 * cord - 0.42 * smooth(wrist - 0.08, wrist + 0.05, v);
                    pose.limb(limb, mid + (top - mid) * slim, v)
                };
                let out = pose.turn * limb.up() * face;
                sheet(self.c.tris, MEAT, 120, 140, |u, v| {
                    let n = bent(place, u.clamp(0.01, 0.99), v.clamp(0.006, 0.994));
                    let t = 0.10 + 0.80 * u;
                    let seam = (2.0 * (t * 7.0).fract() - 1.0).abs().powi(10);
                    let own = 1.0 + 0.12 * noise(vec2((t * 7.0).floor() * 3.1, s));
                    let ragged = 0.05 * noise(vec2(t * 21.0, 2.0));
                    let red = (RED * own).lerp(SINEW, 0.85 * smooth(0.62, 0.92, v + ragged));
                    let red = red.lerp(vec3(0.46, 0.20, 0.16), 0.35 * seam);
                    let mut q = corner(place(u, v), if n.dot(out) < 0.0 { -n } else { n }, red);
                    q.uv = vec2(t * 3.0, v * 120.0);
                    q
                });
            }
        }
        for (u, _, end) in fingers {
            let line = |k: f32| {
                let v = wrist - 0.02 + (end - 0.03 - wrist) * k;
                let from = 0.46 + (u - 0.46) * (0.80 + 0.20 * k);
                let p = limb.at(1.0, from, v).0.lerp(limb.at(-1.0, from, v).0, 0.18);
                pose.limb(limb, p, v) * 1000.0
            };
            let way: Vec<Vec3> = (0..7).map(|k| line(k as f32 / 6.0)).collect();
            self.c.rod(SOFT, SINEW, &way, |t| (2.3 - 1.2 * t) * big);
        }
        if open {
            let run = |face: f32, u: f32, from: f32, to: f32| -> Vec<Vec3> {
                (0..9)
                    .map(|k| {
                        let v = from + (to - from) * k as f32 / 8.0;
                        let p = limb.at(face, u, v).0.lerp(limb.at(-face, u, v).0, 0.20);
                        pose.limb(limb, p, v) * 1000.0
                    })
                    .collect()
            };
            for (u, colour, r) in [
                (0.30f32, ARTERY, 4.0f32),
                (0.24, VEIN, 4.4),
                (0.52, NERVE, 3.4),
            ] {
                self.c.rod(SOFT, colour, &run(1.0, u, 0.0, 0.93), |t| {
                    r * big * (1.0 - 0.75 * t)
                });
                for (k, end) in [(0.45f32, 0.78f32), (0.70, 0.72)] {
                    let way: Vec<Vec3> = (0..7)
                        .map(|i| {
                            let t = i as f32 / 6.0;
                            let v = wrist - 0.04 + (end - wrist) * t;
                            let at = u + (k + u * 0.12 - u) * smooth(0.0, 0.6, t);
                            let p = limb.at(1.0, at, v).0.lerp(limb.at(-1.0, at, v).0, 0.18);
                            pose.limb(limb, p, v) * 1000.0
                        })
                        .collect();
                    self.c
                        .rod(SOFT, colour, &way, |t| r * 0.55 * big * (1.0 - 0.7 * t));
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn muscles(&mut self, s: f32, open: bool) {
        let pose = self.pose;
        let at = move |x: f32, y: f32, z: f32| pose.at(vec3(x, y, z * s) * 0.001) * 1000.0;
        let neck = move |x: f32, y: f32, z: f32| self_n(pose, x, y, z * s);
        let arm = |u: f32, v: f32| self.l(Limb::Fore(s), u, v);
        let (a, b, d) = (arm(0.25, 0.12), arm(0.70, 0.12), arm(0.46, 0.17));
        let leg = |u: f32, v: f32| self.l(Limb::Hind(s), u, v);
        let (e, g) = (leg(0.20, 0.20), leg(0.80, 0.20));
        let up = pose.turn * Vec3::Y;
        let out = pose.turn * Vec3::Z * s;
        // The great one that pulls the flipper down lies on the belly plate.
        self.fan(
            &|u| {
                at(
                    118.0 + 330.0 * u,
                    -112.0 - 14.0 * (u * PI).sin(),
                    14.0 + 26.0 * u,
                )
            },
            &|u| a.lerp(b, u),
            up * 30.0,
            12.0,
            RED * 1.02,
        );
        if !open {
            // Those that lift it, from the blade and the roof.
            self.fan(
                &|u| at(90.0 + 180.0 * u, 26.0 + 76.0 * u, 58.0 + 20.0 * u),
                &|u| a.lerp(d, u),
                (up + out) * 22.0,
                9.0,
                RED * 1.08,
            );
        }
        self.fan(
            &|u| at(250.0 + 120.0 * u, -108.0, 86.0 + 22.0 * u),
            &|u| d.lerp(b, u),
            (up + out) * 15.0,
            7.0,
            RED * 0.94,
        );
        // Neck: long ones above and below, and those that turn it.
        let sides: [(f32, f32, f32, f32, f32); 4] = [
            (62.0, 30.0, 52.0, 10.0, 6.0),
            (38.0, 48.0, 36.0, 42.0, 7.0),
            (4.0, 54.0, -10.0, 66.0, 7.0),
            (-26.0, 26.0, -48.0, 46.0, 6.0),
        ];
        if !open {
            let round = |v: f32, a: f32| {
                let p = skull(0.142 + 0.165 * v, a);
                let cord = (2.0 * (a * 11.0).fract() - 1.0).abs().powi(6);
                let mid = vec3(p.x, 0.5 * (p.y + skull(p.x - SNOUT, 1.0 - a).y), 0.0);
                let p = mid + (p - mid) * (0.90 - 0.05 * cord);
                pose.neck(vec3(p.x, p.y, p.z * s))
            };
            sheet(self.c.tris, MEAT, 140, 200, |v, a| {
                let n = bent(round, v.clamp(0.006, 0.994), a.clamp(0.004, 0.996));
                let p = round(v, a);
                let out = p - (round(v, 0.0) + round(v, 1.0)) * 0.5;
                let own = 1.0 + 0.14 * noise(vec2((a * 11.0).floor() * 3.1, s));
                let ragged = 0.05 * noise(vec2(a * 30.0, 4.0));
                let sinew = smooth(0.16, 0.03, v + ragged);
                let seam = (2.0 * (a * 11.0).fract() - 1.0).abs().powi(10);
                let red = (RED * 1.06 * own).lerp(SINEW, 0.8 * sinew);
                let red = red.lerp(vec3(0.46, 0.20, 0.16), 0.35 * seam);
                let mut q = corner(p, if n.dot(out) < 0.0 { -n } else { n }, red);
                q.uv = vec2(a * 4.6, v * 160.0);
                q
            });
        }
        for (i, (y0, z0, y1, z1, cords)) in sides.into_iter().enumerate() {
            if !open || i < 2 {
                continue;
            }
            let (from, to) = (
                move |u: f32| neck(-112.0, y0 - 26.0 * u, z0 + 12.0 * (u * PI).sin()),
                move |u: f32| neck(36.0, y1 - 44.0 * u, z1 + 14.0 * (u * PI).sin()),
            );
            let belly = (up * (y0 - 10.0) + out * z0).normalize() * 9.0;
            self.fan(&from, &to, belly, cords, RED * (1.10 - 0.04 * i as f32));
        }
        // Hips.
        self.fan(
            &|u| at(690.0 + 170.0 * u, -88.0 + 8.0 * u, 26.0),
            &|u| e.lerp(g, u),
            up * 22.0,
            8.0,
            RED,
        );
        if !open {
            self.fan(
                &|u| at(745.0 + 115.0 * u, 62.0 - 50.0 * u, 60.0),
                &|u| e.lerp(g, u),
                (up + out) * 16.0,
                7.0,
                RED * 1.08,
            );
        }
    }

    #[allow(clippy::too_many_lines)]
    fn organs(&mut self) {
        let gut = vec3(0.56, 0.29, 0.22);
        let gutter = vec3(0.40, 0.25, 0.13);
        // The gullet with its spines, and the air pipe beside it.
        let gullet = Bow::new(&[
            self.n(-190.0, -14.0, 4.0),
            self.n(-120.0, -16.0, 10.0),
            self.n(-30.0, -26.0, 16.0),
            self.w(80.0, -34.0, 24.0),
            self.w(200.0, -30.0, 40.0),
            self.w(300.0, -34.0, 90.0),
        ]);
        let way: Vec<Vec3> = (0..=16).map(|k| gullet.at(k as f32 / 16.0)).collect();
        self.c.rod(SOFT, gut * 1.05, &way, |t| 13.0 + 4.0 * t);
        let pipe = Bow::new(&[
            self.n(-165.0, -28.0, 0.0),
            self.n(-90.0, -36.0, -2.0),
            self.n(0.0, -46.0, -4.0),
            self.w(110.0, -44.0, -4.0),
            self.w(190.0, -6.0, 0.0),
        ]);
        for i in 0..44 {
            let t = i as f32 / 44.0;
            let (p, q) = (pipe.at(t), pipe.at(t + 0.014));
            self.c
                .rod(SOFT, vec3(0.62, 0.56, 0.46), &[p, (p + q) * 0.5, q], |_| {
                    8.0
                });
        }
        for s in [1.0f32, -1.0] {
            let way = [
                self.w(188.0, -4.0, 2.0 * s),
                self.w(215.0, 18.0, 26.0 * s),
                self.w(250.0, 50.0, 54.0 * s),
            ];
            self.c.rod(SOFT, vec3(0.62, 0.56, 0.46), &way, |_| 6.5);
            // Lungs, flat under the roof, all the way back.
            let way: Vec<Vec3> = [
                (165.0, 40.0, 52.0),
                (235.0, 84.0, 74.0),
                (330.0, 120.0, 84.0),
                (440.0, 124.0, 86.0),
                (550.0, 112.0, 80.0),
                (650.0, 88.0, 68.0),
                (720.0, 48.0, 56.0),
            ]
            .map(|(x, y, z): (f32, f32, f32)| self.w(x, y, z * s))
            .to_vec();
            self.c.rod(SOFT, vec3(0.60, 0.25, 0.23), &way, |t| {
                let round = (1.0 - (2.0 * t - 1.0).abs().powf(3.0)).max(0.0).powf(0.55);
                // Many rooms show through as swellings.
                40.0 * round * (1.0 + 0.035 * (t * 66.0).sin())
            });
        }
        // Heart: one thick room, two thin ones over it.
        let heart = self.w(215.0, -74.0, 6.0);
        let half = self.turned([
            vec3(30.0, -4.0, 0.0),
            vec3(4.0, 24.0, 0.0),
            vec3(0.0, 0.0, 34.0),
        ]);
        self.c
            .egg(SOFT, vec3(0.36, 0.030, 0.026), heart, half, 0.06);
        for s in [1.0f32, -1.0] {
            let at = self.w(190.0, -52.0, 6.0 + 30.0 * s);
            let half = self.turned(axes(24.0, 18.0, 25.0));
            self.c.egg(SOFT, vec3(0.27, 0.026, 0.034), at, half, 0.12);
        }
        // Liver: a wide lobe on each side of the heart.
        for (x, y, z, h) in [
            (322.0f32, -58.0f32, 118.0f32, vec3(84.0, 30.0, 74.0)),
            (330.0, -50.0, -122.0, vec3(98.0, 40.0, 96.0)),
            (318.0, -62.0, 0.0, vec3(48.0, 22.0, 64.0)),
        ] {
            let at = self.w(x, y, z);
            let half = self.turned(axes(h.x, h.y, h.z));
            self.c.egg(SOFT, vec3(0.185, 0.050, 0.030), at, half, 0.08);
        }
        let at = self.w(400.0, -66.0, -116.0);
        let half = self.turned(axes(20.0, 13.0, 13.0));
        self.c.egg(SOFT, vec3(0.05, 0.13, 0.05), at, half, 0.02);
        // The stomach along the left side.
        let way = [
            self.w(286.0, -34.0, 88.0),
            self.w(330.0, -18.0, 168.0),
            self.w(410.0, -16.0, 226.0),
            self.w(500.0, -26.0, 226.0),
            self.w(560.0, -48.0, 172.0),
            self.w(545.0, -64.0, 104.0),
        ];
        self.c.rod(SOFT, gut * 1.05, &way, |t| {
            18.0 + 26.0 * (t * PI).sin().max(0.0).powf(0.8) + 0.8 * (t * 44.0).sin()
        });
        let half = self.turned(axes(22.0, 13.0, 14.0));
        let at = self.w(552.0, -20.0, 60.0);
        self.c.egg(SOFT, vec3(0.20, 0.018, 0.034), at, half, 0.06);
        // The thin gut in loops, then the wide one that ferments grass.
        let mut way = Vec::new();
        for i in 0..=13 {
            let t = i as f32 / 13.0;
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            let sway = noise(vec2(i as f32 * 2.3, 0.7));
            let x = 460.0 + 190.0 * t;
            way.push(self.w(x - 6.0, -92.0 + 10.0 * sway, 10.0 + 92.0 * side));
            way.push(self.w(x + 10.0, -86.0 + 12.0 * sway, 10.0 + 108.0 * side));
        }
        let line = Bow::new(&way);
        for part in 0..9 {
            let piece: Vec<Vec3> = (0..=28)
                .map(|i| line.at((part as f32 + i as f32 / 28.0) / 9.0))
                .collect();
            self.c
                .rod(SOFT, gut, &piece, |t| 9.5 + 0.4 * (t * 60.0).sin());
        }
        let mut way = Vec::new();
        for (x, y, z) in [
            (640.0f32, -50.0f32, -150.0f32),
            (560.0, -36.0, -190.0),
            (490.0, -30.0, -150.0),
            (500.0, -24.0, -50.0),
            (560.0, -20.0, 40.0),
            (630.0, -26.0, 130.0),
            (690.0, -34.0, 156.0),
            (738.0, -30.0, 110.0),
            (720.0, -24.0, 40.0),
            (680.0, -22.0, -40.0),
            (720.0, -26.0, -96.0),
            (790.0, -30.0, -60.0),
            (850.0, -40.0, -8.0),
            (920.0, -44.0, 0.0),
        ] {
            way.push(self.w(x, y, z));
        }
        let line = Bow::new(&way);
        for part in 0..5 {
            let piece: Vec<Vec3> = (0..=28)
                .map(|i| line.at((part as f32 + i as f32 / 28.0) / 5.0))
                .collect();
            self.c.rod(SOFT, gutter.lerp(gut, 0.35), &piece, |t| {
                let all = (part as f32 + t) / 5.0;
                (20.0 + 1.5 * (all * 95.0).sin()) * (1.0 - 0.45 * smooth(0.6, 1.0, all))
            });
        }
        // Kidneys against the roof behind the lungs, and the bladder.
        for s in [1.0f32, -1.0] {
            let at = self.w(776.0, 30.0, 58.0 * s);
            let half = self.turned(axes(50.0, 13.0, 25.0));
            self.c.egg(SOFT, vec3(0.29, 0.040, 0.034), at, half, 0.16);
        }
        let at = self.w(792.0, -66.0, 30.0);
        let half = self.turned(axes(42.0, 18.0, 34.0));
        self.c.egg(SOFT, vec3(0.62, 0.50, 0.30), at, half, 0.04);
        // Its green fat lies in the corners.
        for i in 0..70 {
            let (a, b) = (
                noise(vec2(i as f32 * 1.7, 3.0)),
                noise(vec2(i as f32 * 2.9, 8.0)),
            );
            let t = (i as f32 + 0.5) / 70.0;
            let x = 430.0 + 330.0 * t;
            let z = 318.0 - 340.0 * (t - 0.12).max(0.0).powi(2) + 12.0 * a;
            let at = self.w(x, -50.0 + 14.0 * b, z);
            let half = self.turned(axes(17.0, 11.0, 14.0));
            self.c.egg(SOFT, FAT, at, half, 0.06);
        }
        // Brain: a narrow row, with large bulbs for smelling in front.
        for (x, y, z, r) in [
            (-214.0f32, 50.0f32, 5.0f32, 4.5f32),
            (-182.0, 56.0, 9.0, 11.0),
            (-160.0, 56.0, 7.0, 8.0),
            (-143.0, 57.0, 4.0, 7.0),
        ] {
            for s in [1.0f32, -1.0] {
                let at = self.n(x, y, z * s);
                let half = self.turned(axes(r * 1.35, r, r * 0.9));
                self.c.egg(SOFT, vec3(0.64, 0.44, 0.38), at, half, 0.04);
            }
        }
        let way = [
            self.n(-214.0, 50.0, 3.0),
            self.n(-195.0, 53.0, 4.0),
            self.n(-150.0, 54.0, 0.0),
            self.n(-118.0, 44.0, 0.0),
        ];
        self.c.rod(SOFT, NERVE, &way, |_| 4.0);
    }

    fn vessels(&mut self) {
        let heart = self.w(200.0, -56.0, 6.0);
        for s in [1.0f32, -1.0] {
            // The two great arteries bend round and meet under the spine.
            let way = [
                heart,
                self.w(166.0, -30.0, 22.0 * s),
                self.w(170.0, 16.0, 44.0 * s),
                self.w(240.0, 54.0, 32.0 * s),
                self.w(340.0, 96.0, 9.0 * s),
                self.w(430.0, 132.0, 3.0 * s),
            ];
            self.c.rod(SOFT, ARTERY, &way, |t| 7.5 - 1.8 * t);
            for (y, colour, r) in [(0.0f32, ARTERY, 4.2f32), (-9.0, VEIN, 4.8)] {
                let way = [
                    self.w(172.0, -34.0 + y, 20.0 * s),
                    self.w(80.0, -34.0 + y, 40.0 * s),
                    self.n(-20.0, -20.0 + y, 36.0 * s),
                    self.n(-110.0, -4.0 + y, 40.0 * s),
                    self.n(-170.0, 18.0 + y, 30.0 * s),
                ];
                self.c.rod(SOFT, colour, &way, |t| r * (1.0 - 0.55 * t));
                let way = [
                    self.w(176.0, -28.0 + y, 24.0 * s),
                    self.w(150.0, -16.0 + y, 110.0 * s),
                    self.l(Limb::Fore(s), 0.28, 0.02),
                ];
                self.c.rod(SOFT, colour, &way, |t| r * (1.0 - 0.15 * t));
                let way = [
                    self.w(690.0, 74.0 + y, 8.0 * s),
                    self.w(748.0, 26.0 + y, 62.0 * s),
                    self.l(Limb::Hind(s), 0.28, 0.02),
                ];
                self.c
                    .rod(SOFT, colour, &way, |t| r * 0.9 * (1.0 - 0.3 * t));
            }
            for k in 0..5 {
                let k = k as f32;
                let way = [
                    self.w(52.0 + 14.0 * k, 16.0 + 5.0 * k, 6.0 * s),
                    self.w(100.0 + 8.0 * k, 24.0 + 4.0 * k, 88.0 * s),
                    self.l(Limb::Fore(s), 0.50, 0.03),
                ];
                self.c.rod(SOFT, NERVE, &way, |t| 2.4 - 0.6 * t);
            }
            for k in 0..9 {
                let x = 182.0 + 84.0 * k as f32;
                let y = along(ROOF, x) - 14.0;
                let far = if x > 700.0 { 40.0 } else { 62.0 };
                for (o, colour) in [(0.0f32, ARTERY), (7.0, VEIN), (-7.0, NERVE)] {
                    let way = [
                        self.w(x + o, y - 8.0, 4.0 * s),
                        self.w(x + o + 4.0, y - 4.0, 24.0 * s),
                        self.w(x + o + 8.0, y - 10.0, far * s),
                    ];
                    self.c.rod(SOFT, colour, &way, |t| 2.4 - 1.2 * t);
                }
            }
        }
        let line = |dy: f32, z: f32| -> Vec<Vec3> {
            (0..=12)
                .map(|k| {
                    let x = 420.0 + 390.0 * k as f32 / 12.0;
                    self.w(x, along(ROOF, x) - 24.0 + dy, z)
                })
                .collect()
        };
        let (a, b) = (line(0.0, 0.0), line(-7.0, 9.0));
        self.c.rod(SOFT, ARTERY, &a, |t| 6.0 - 3.2 * t);
        self.c.rod(SOFT, VEIN, &b, |t| 6.4 - 3.2 * t);
        for k in 0..9 {
            let k = k as f32;
            for (o, colour) in [(0.0f32, ARTERY), (6.0, VEIN)] {
                let way = [
                    self.w(520.0 + o, along(ROOF, 520.0) - 28.0, 4.0),
                    self.w(520.0 + 9.0 * k + o, 20.0, 60.0 + 4.0 * k),
                    self.w(470.0 + 24.0 * k + o, -58.0, 112.0 - 4.0 * k),
                ];
                self.c.rod(SOFT, colour, &way, |t| 2.8 - 1.6 * t);
            }
        }
    }
}

fn self_n(pose: &Pose, x: f32, y: f32, z: f32) -> Vec3 {
    pose.neck(vec3(x, y, z) * 0.001) * 1000.0
}

/// Bone of the shell, a little below the horn.
fn dome(pose: &Pose, t: f32, r: f32, s: f32) -> Vec3 {
    let p = back(t, r, s).0;
    pose.at(vec3(0.46 + (p.x - 0.46) * 0.985, p.y - 0.007, p.z * 0.985))
}
