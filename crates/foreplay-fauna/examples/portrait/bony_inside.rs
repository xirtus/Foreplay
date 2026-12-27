//! A bony fish without its skin: folded sheets of muscle, or with its left
//! side opened skeleton, gills, organs, vessels and nerves. All of it follows
//! from the plan of the kind, in thousandths of its length.
//!
//! What sets a fish apart from beasts and birds: a skull of many loose bones
//! that swing the jaws forward and pump water; plates over four arches of
//! gills; no neck; vertebrae hollow at both ends, with a spine above each and,
//! behind the belly, one below; fins on blades of bone that stand free in the
//! muscle; muscle in folded sheets, one for each vertebra; a two-chambered
//! heart under the throat, and a bladder of gas under the kidney. Places are
//! from general anatomy of each family, not from one dissection.

use crate::flamingo_inside::{ARTERY, Bow, NERVE, VEIN};
use crate::garibaldi_inside::{Fillet, comb, fillet};
use crate::hummingbird_inside::{BONE, Clay, DEEP, IVORY, RED, SOFT};
use crate::macaw::hash;
use crate::trace::Tri;
use crate::{corner, sheet, smooth};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::bony::{Hide, Plan, Seat, Teeth};
use foreplay_fauna::garibaldi::{Line, along, trail};
use std::f32::consts::{PI, TAU};

/// Where things are in this kind.
struct Frame<'a> {
    hide: &'a Hide,
    plan: &'static Plan,
    put: &'a (dyn Fn(Vec3) -> Vec3 + Sync),
    /// Its greatest height, against that of a trout: what is thick in the one
    /// is thick in the other.
    k: f32,
    /// Back edge of the gill cover, the vent, and where the spine begins.
    gill: f32,
    vent: f32,
    neck: f32,
}

fn axes(x: f32, y: f32, z: f32) -> [Vec3; 3] {
    [Vec3::X * x, Vec3::Y * y, Vec3::Z * z]
}

fn thousand(l: &'static Line, x: f32) -> f32 {
    along(l, x * 0.001) * 1000.0
}

impl Frame<'_> {
    fn w(&self, x: f32, y: f32, z: f32) -> Vec3 {
        (self.put)(vec3(x, y, z) * 0.001) * 1000.0
    }

    fn section(&self, x: f32) -> (f32, f32, f32) {
        let at = |l| thousand(l, x);
        (at(self.plan.back), at(self.plan.belly), at(self.plan.wide))
    }

    /// On its flank, `deep` under the skin; `s` from -1 at the belly to 1.
    fn wall(&self, x: f32, s: f32, deep: f32) -> Vec3 {
        let (top, low, wide) = self.section(x);
        let (mid, half) = ((top + low) * 0.5, ((top - low) * 0.5 - deep).max(1.0));
        let z = (wide - deep).max(1.0) * (1.0 - s * s).max(0.0).sqrt().powf(self.plan.full);
        vec3(x, mid + half * s, z)
    }

    /// How wide it is at a height.
    fn side(&self, x: f32, y: f32, deep: f32) -> f32 {
        let (top, low, _) = self.section(x);
        let s = (y - (top + low) * 0.5) / ((top - low) * 0.5).max(1.0);
        self.wall(x, s.clamp(-0.97, 0.97), deep).z
    }

    fn chord(&self, x: f32) -> f32 {
        self.plan.spine(x * 0.001) * 1000.0
    }

    /// From the roof of the belly 1 to its floor 0, just behind the gills 0
    /// to the vent 1.
    fn belly(&self, t: f32, up: f32) -> Vec2 {
        let x = self.gill + (self.vent - self.gill) * t;
        let (_, low, _) = self.section(x);
        let (a, b) = (low + 9.0 * self.k, self.chord(x) - 12.0 * self.k);
        vec2(x, a + (b - a) * up)
    }
}

pub fn build(tris: &mut Vec<Tri>, hide: &Hide, put: &(dyn Fn(Vec3) -> Vec3 + Sync), deep: bool) {
    let plan = hide.plan;
    let most = (0..50)
        .map(|i| along(plan.back, i as f32 / 50.0) - along(plan.belly, i as f32 / 50.0))
        .fold(0.0, f32::max);
    let vent = plan
        .fins
        .iter()
        .find_map(|f| match f.seat {
            Seat::Belly(a, _) => Some(a),
            _ => None,
        })
        .unwrap_or(0.6);
    let gill = plan.cover.iter().map(|p| p[0]).fold(0.0, f32::max);
    let f = Frame {
        hide,
        plan,
        put,
        k: (most / 0.226).clamp(0.5, 1.7),
        gill: gill * 1000.0,
        vent: (vent * 1000.0 - 12.0).max(gill * 1000.0 + 120.0),
        neck: plan.neck() * 1000.0,
    };
    let mut c = Clay { tris, mm: 0.001 };
    let bones = (plan.inside.trunk + plan.inside.tail) as f32;
    let step = (1000.0 - f.neck) / bones;
    for s in [1.0f32, -1.0] {
        let open = deep && s > 0.0;
        if !open {
            let (top, gill) = (plan.cover[0], f.gill);
            fillet(
                &mut c,
                s,
                &Fillet {
                    wall: &|x, s, deep| f.wall(x, s, deep),
                    high: &|x| f.section(x).0 - f.section(x).1,
                    swim: put,
                    // Its front edge lies behind the gills, and over the head
                    // it runs forward to the crest of the skull.
                    from: &|s| {
                        let over = gill + 14.0 - (top[0] * 1000.0 - 40.0 * f.k).min(gill);
                        gill + 14.0
                            - (over + 30.0 * f.k * (f.k - 0.6).max(0.0)) * smooth(0.0, 0.75, s)
                            - 0.22 * gill * smooth(-0.55, -0.95, s)
                    },
                    to: 990.0,
                    step,
                    fold: (2.2 * step).clamp(26.0, 62.0),
                    deep: 4.5,
                    red: plan.inside.red * 1000.0,
                    flesh: plan.inside.flesh,
                },
            );
            girdle(&mut c, &f, s);
        }
        head(&mut c, &f, s, open);
    }
    for (way, thick) in hide.teeth() {
        c.rod(BONE, IVORY * 1.3, &way.map(|p| put(p) * 1000.0), |t| {
            thick * 1000.0 * (1.05 - t).powf(0.7)
        });
    }
    spine(&mut c, &f, step, deep);
    blades(&mut c, &f, deep);
    if deep {
        gills(&mut c, &f);
        organs(&mut c, &f);
        if plan.inside.warm {
            warmth(&mut c, &f);
        }
    }
}

#[allow(clippy::too_many_lines)]
fn head(c: &mut Clay, f: &Frame, s: f32, open: bool) {
    let (plan, k) = (f.plan, f.k);
    let at = |x: f32, y: f32, z: f32| f.w(x, y, z * s);
    let eye = plan.eye.at * 1000.0;
    let ball = plan.eye.open * 1140.0;
    let end = f.neck + 6.0;
    // Roof and case of the skull; between the eyes only a thin wall.
    let bone = |u: f32, v: f32| {
        let x = 10.0 + (end - 10.0) * u;
        let (top, _, wide) = f.section(x);
        let back = smooth(eye.x + ball, end, x);
        let roof = top - 5.0 * k - (top - f.chord(end) - 26.0 * k).max(0.0) * back.powi(3);
        let mouth = thousand(plan.mouth.cleft, x.min(eye.x)) + 7.0 * k;
        let floor = mouth + (f.chord(end) - 14.0 * k - mouth) * smooth(eye.x - ball, end, x);
        let y = floor + (roof - floor).max(4.0) * v;
        let case = (-((y - f.chord(end) - 4.0 * k) / (24.0 * k)).powi(2)).exp() * back;
        let brow = (-((y - roof) / (11.0 * k)).powi(2)).exp() * smooth(0.0, eye.x, x);
        let shut = (v * (1.0 - v) * 5.0).sqrt().min(1.0) * (u * (1.0 - u) * 14.0).min(1.0).sqrt();
        let orbit = smooth(0.90, 1.25, vec2(x, y).distance(eye) / ball);
        let snout = 0.30 * wide * smooth(eye.x, 0.2 * eye.x, x);
        let rough = 0.6 * (0.13 * x + 0.07 * y).sin();
        let z = 4.0 + orbit * (22.0 * k * case + 0.44 * wide * brow + snout + rough);
        at(x, y, z * shut) * 0.001
    };
    sheet(c.tris, BONE, 220, 140, |u, v| {
        let n = crate::bent(bone, u.clamp(0.002, 0.998), v.clamp(0.002, 0.998));
        let n = if n.z * s < 0.0 { -n } else { n };
        corner(bone(u, v), n, IVORY)
    });
    // Ring of thin bones round the eye, broad below and behind it.
    let ring: Vec<Vec3> = (0..=28)
        .map(|i| {
            let a = i as f32 / 28.0 * TAU;
            let r = ball * 1.16;
            let (x, y) = (eye.x + r * a.cos(), eye.y + r * a.sin());
            at(x, y, f.side(x, y, 4.0))
        })
        .collect();
    c.rod(BONE, IVORY, &ring, |t| {
        ball * (0.075 + 0.09 * smooth(0.5, -0.8, (t * TAU + 0.6).sin()))
    });
    // Jaws: the bones that carry teeth run along the lips.
    let corner_at = Vec2::from(plan.mouth.cleft[plan.mouth.cleft.len() - 1]);
    let deep = 0.0045 * k;
    for upper in [true, false] {
        let from = f.hide.front(true).max(f.hide.front(false)) + 0.002;
        let to = if upper {
            corner_at.x
        } else {
            corner_at.x * 1.05
        };
        let line: Vec<Vec3> = (0..=14)
            .map(|i| {
                let x = from + (to - from) * i as f32 / 14.0;
                let a = f.hide.split(x, upper);
                let p = f.hide.skin(x, a, s, upper);
                let up = if upper { 1.0 } else { -1.0 };
                let deep = deep + 0.0025 * k * (i as f32 / 14.0);
                (f.put)(vec3(p.x + 0.4 * deep, p.y + up * deep, p.z * 0.86)) * 1000.0
            })
            .collect();
        c.rod(BONE, IVORY, &line, |t| {
            k * if upper { 3.0 - t } else { 3.2 + 3.4 * t }
        });
    }
    let hinge = vec2(corner_at.x + 0.028 * k, corner_at.y - 0.012 * k) * 1000.0;
    // The blade of the lower jaw, back to its hinge.
    let blade = |u: f32, v: f32| {
        let from = f.hide.front(false) + 0.004;
        let x = from + (corner_at.x - from) * u;
        let a = f.hide.split(x, false);
        let p = f.hide.skin(x, a * (0.94 - 0.50 * v), s, false);
        let q = vec3(
            hinge.x * 0.001,
            (hinge.y - 6.0 * k * (v - 0.3)) * 0.001,
            p.z,
        );
        let p = p.lerp(q, smooth(0.80, 1.0, u));
        (f.put)(vec3(p.x, p.y, p.z * 0.88))
    };
    sheet(c.tris, BONE, 60, 30, |u, v| {
        let n = crate::bent(blade, u.clamp(0.01, 0.99), v.clamp(0.01, 0.99));
        let n = if n.z * s < 0.0 { -n } else { n };
        corner(blade(u, v), n, IVORY)
    });
    // The strap that lies free on the cheek and swings the mouth open.
    if plan.mouth.strap.len() > 1 {
        let line: Vec<Vec3> = (0..=10)
            .map(|i| {
                let p = trail(plan.mouth.strap, i as f32 / 10.0) * 1000.0;
                at(p.x, p.y, f.side(p.x, p.y, 2.0))
            })
            .collect();
        c.rod(BONE, IVORY * 1.05, &line, |t| {
            plan.mouth.strap_wide * 1000.0 * (0.35 + 0.35 * t)
        });
    }
    let edge = |t: f32, deep: f32| {
        let p = trail(plan.ridge, t) * 1000.0;
        at(p.x, p.y, f.side(p.x, p.y, deep))
    };
    // What the jaw hangs on: from its hinge to the skull.
    let top = trail(plan.ridge, 0.0) * 1000.0;
    let mid = vec2(0.55 * hinge.x + 0.45 * top.x, 0.55 * hinge.y + 0.45 * top.y);
    let z = |p: Vec2, deep: f32| f.side(p.x, p.y, deep * k);
    c.rod(
        BONE,
        IVORY,
        &[
            at(hinge.x, hinge.y, z(hinge, 9.0)),
            at(mid.x, mid.y, z(mid, 12.0)),
            at(top.x - 8.0 * k, top.y + 6.0 * k, z(top, 14.0)),
        ],
        |t| k * (4.5 + 4.0 * (t * PI).sin()),
    );
    if open {
        // Brain, small in its case, with two great lobes that see, and the
        // nerve from the eye.
        let b = vec2(0.5 * (eye.x + ball + end), f.chord(end) + 8.0 * k);
        for (dx, dy, z, r, colour) in [
            (-14.0f32, -1.0f32, 5.0f32, 8.0f32, vec3(0.64, 0.49, 0.43)),
            (2.0, 2.0, 7.0, 10.5, vec3(0.68, 0.51, 0.45)),
            (20.0, 3.0, 4.0, 8.5, vec3(0.62, 0.46, 0.41)),
        ] {
            c.egg(
                SOFT,
                colour,
                at(b.x + dx * k, b.y + dy * k, (z + 20.0) * k),
                axes(1.25 * r * k, 0.85 * r * k, 0.9 * r * k),
                0.05,
            );
        }
        c.rod(
            SOFT,
            NERVE,
            &[
                at(eye.x, eye.y, f.side(eye.x, eye.y, ball * 0.9)),
                at(eye.x + 0.8 * ball, eye.y + 2.0, 24.0 * k),
                at(b.x - 8.0 * k, b.y - 4.0 * k, 24.0 * k),
            ],
            |_| 2.4 * k,
        );
        return;
    }
    let line: Vec<Vec3> = (0..=10).map(|i| edge(i as f32 / 10.0, 4.0)).collect();
    c.rod(BONE, IVORY, &line, |t| k * (3.4 + 2.2 * (t * PI).sin()));
    // Plates over the gills, thin, with lines of growth.
    let plate = |u: f32, v: f32| {
        let a = trail(plan.ridge, v) * 1000.0;
        let b = trail(plan.cover, 0.02 + 0.94 * v) * 1000.0;
        let p = a.lerp(b, u);
        at(p.x, p.y, f.side(p.x, p.y, 5.0) + 2.0 * k * (u * PI).sin()) * 0.001
    };
    sheet(c.tris, BONE, 110, 110, |u, v| {
        let r = vec2(u, v - 0.12).length();
        let line = 0.95 + 0.05 * (r * 90.0).sin();
        // Three plates meet along two seams.
        let seam = (v - 0.62 - 0.16 * u).abs().min((v - 0.90).abs());
        let n = crate::bent(plate, u, v);
        let n = if n.z * s < 0.0 { -n } else { n };
        let colour = vec3(0.56, 0.45, 0.33) * line * (0.6 + 0.4 * smooth(0.004, 0.014, seam));
        corner(plate(u, v), n, colour)
    });
    // The great muscle of the cheek shuts the jaw; it is huge in those that
    // bite rock.
    let strong = if matches!(plan.mouth.teeth, Teeth::Beak(_)) {
        1.7
    } else {
        1.0
    };
    let n = (8.0 * strong) as usize;
    for i in 0..n {
        let t = i as f32 / (n - 1) as f32;
        let from = edge(0.04 + 0.86 * t, 6.0);
        let to = hinge + vec2(-4.0 + 5.0 * t, 14.0 - 14.0 * t) * k;
        let to = at(to.x, to.y, f.side(to.x, to.y, 7.0));
        let mid = from.lerp(to, 0.5) + Vec3::Z * s * 3.0 * k;
        let colour = if i % 3 == 1 { DEEP * 1.4 } else { RED * 1.35 };
        c.meat(colour, &[from, mid, to], 7.5 * k);
    }
    // Small ones lift the plates.
    let (a, b) = (
        trail(plan.ridge, 0.0) * 1000.0,
        trail(plan.cover, 0.02) * 1000.0,
    );
    for i in 0..5 {
        let p = a.lerp(b, 0.1 + 0.2 * i as f32);
        let on = |dx: f32, dy: f32, deep: f32| {
            let q = p + vec2(dx, dy) * k;
            at(q.x, q.y, f.side(q.x, q.y, deep))
        };
        c.meat(
            RED * 1.3,
            &[on(-6.0, 20.0, 8.0), on(0.0, 6.0, 5.0), on(4.0, -8.0, 4.0)],
            5.0 * k,
        );
    }
    // Rays that hold the skin of the throat.
    let throat = trail(plan.cover, 1.0) * 1000.0;
    let many = plan.inside.throat;
    for i in 0..many {
        let t = i as f32 / (many - 1).max(1) as f32;
        let x = throat.x - (30.0 - 34.0 * t) * k;
        let low = |x: f32| f.section(x).1 + 5.0 * k + 9.0 * k * t;
        let end = x + (40.0 + 26.0 * t) * k;
        c.rod(
            BONE,
            IVORY,
            &[
                at(x, low(x) + 4.0 * k, (6.0 + 8.0 * t) * k),
                at(
                    0.5 * (x + end),
                    low(0.5 * (x + end)) - 1.0,
                    (13.0 + 10.0 * t) * k,
                ),
                at(end, low(end) + 3.0 * k, (16.0 + 13.0 * t) * k),
            ],
            |t| k * (2.1 - 1.1 * t),
        );
    }
}

/// The arch behind the gills that carries the breast fin.
fn girdle(c: &mut Clay, f: &Frame, s: f32) {
    let k = f.k;
    let at = |p: Vec2| f.w(p.x, p.y, f.side(p.x, p.y, 5.0) * s);
    let line: Vec<Vec3> = (0..=10)
        .map(|i| at(trail(f.plan.cover, i as f32 / 10.0) * 1000.0 + vec2(8.0 * k, 0.0)))
        .collect();
    c.rod(BONE, IVORY, &line, |t| k * (3.0 + 3.0 * (t * PI).sin()));
    let hinge = f.plan.fins.iter().find_map(|n| match n.seat {
        Seat::Breast { at, base, .. } => Some((at * 1000.0, base * 1000.0)),
        _ => None,
    });
    let Some((hinge, base)) = hinge else { return };
    for i in 0..6 {
        let t = i as f32 / 5.0;
        let to = hinge + vec2(4.0 * k, -base * t);
        let mut from = hinge + vec2(-2.0 * k, 34.0 * k - 78.0 * k * t);
        // Never out of a shallow throat.
        from.y = from.y.max(f.plan.belly_at(from.x * 0.001) * 1000.0 + 9.0 * k);
        c.meat(
            RED * 1.35,
            &[at(from), at(from.lerp(to, 0.5)), at(to)],
            5.5 * k,
        );
    }
}

#[allow(clippy::too_many_lines)]
fn spine(c: &mut Clay, f: &Frame, step: f32, deep: bool) {
    let (k, trunk) = (f.k, f.plan.inside.trunk as usize);
    let bones = trunk + f.plan.inside.tail as usize;
    let fat = (0.034 * 226.0 * k).min(0.62 * step);
    for i in 0..bones - 1 {
        let n = i as f32 / bones as f32;
        let a = f.neck + step * i as f32;
        let b = a + 0.90 * step;
        let p = |x: f32| f.w(x, f.chord(x), 0.0);
        let thin = 1.0 - 0.55 * smooth(0.55, 1.0, n);
        // Hollow at both ends, like an hourglass.
        c.rod(BONE, IVORY, &[p(a), p(0.5 * (a + b)), p(b)], |t| {
            fat * thin * (0.60 + 0.40 * (2.0 * t - 1.0).powi(2))
        });
        let m = (a + b) * 0.5;
        let y = f.chord(m);
        let (top, low, _) = f.section(m);
        let lean = 0.9 * step + 0.18 * (top - y);
        let arch = |c: &mut Clay, up: f32| {
            c.rod(
                BONE,
                IVORY,
                &[
                    f.w(m - 0.1 * step, y + up.signum() * 0.6 * fat, 0.0),
                    f.w(m + 0.40 * lean, y + 0.5 * up, 0.0),
                    f.w(m + lean, y + up, 0.0),
                ],
                |t| (2.4 * k).min(0.2 * step) * thin * (1.0 - 0.7 * t),
            );
        };
        if i + 3 < bones {
            arch(c, (top - y) * 0.60);
        }
        // Behind the belly another arch and spine below.
        if i >= trunk && i + 3 < bones {
            arch(c, (low - y) * 0.62);
        }
        // Ribs round the belly.
        if i > 0 && i < trunk {
            for s in [1.0f32, -1.0] {
                if deep && s > 0.0 && i + trunk / 6 < trunk && (trunk < 20 || i % 3 != 0) {
                    continue;
                }
                let long = 1.0 - 0.45 * smooth(0.65, 1.0, i as f32 / trunk as f32);
                let sweep = 1.3 * step.max(16.0) + 12.0 * k;
                let line: Vec<Vec3> = (0..=8)
                    .map(|j| {
                        let t = j as f32 / 8.0;
                        let (top, low, _) = f.section(m + sweep * t);
                        let from = (y - 0.5 * (top + low)) / (0.5 * (top - low));
                        let s1 = from - 0.04 - (from + 0.80) * long * t;
                        let q = f.wall(m + sweep * t, s1.clamp(-0.95, 0.95), 14.0 * k);
                        let p = vec3(m, y - 0.4 * fat, 0.8 * fat).lerp(q, smooth(0.0, 0.36, t));
                        f.w(p.x, p.y, p.z * s)
                    })
                    .collect();
                c.rod(BONE, IVORY, &line, |t| {
                    (1.7 * k).min(0.16 * step) * (1.0 - 0.6 * t)
                });
            }
        }
    }
    // The fan of plates that carries the tail; the last bones have grown into it.
    let (top, low, _) = f.section(1000.0);
    let from = 1000.0 - (1.7 * step).clamp(24.0, 44.0);
    for i in 0..7 {
        let t = i as f32 / 6.0;
        let a = f.w(from, f.chord(from) + 2.0 * (0.5 - t), 0.0);
        let b = f.w(1003.0, top - 4.0 + (low - top + 8.0) * t, 0.0);
        c.rod(BONE, IVORY, &[a, a.lerp(b, 0.5), b], |t| {
            0.055 * (top - low) * (0.2 + 0.9 * t) * (1.02 - t).sqrt() * 1.6
        });
    }
    // Cord above the spine, the great vessels under it.
    for (dy, colour, thick, a) in [
        (1.35f32, NERVE, 2.4f32, 0.0f32),
        (-1.30, ARTERY, 2.9, 20.0),
        (-2.00, VEIN, 3.1, 90.0),
    ] {
        let from = f.neck + a;
        let line: Vec<Vec3> = (0..=24)
            .map(|i| {
                let x = from + (965.0 - from) * i as f32 / 24.0;
                f.w(
                    x,
                    f.chord(x) + dy * fat * (1.0 - 0.45 * smooth(600.0, 960.0, x)),
                    0.0,
                )
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| k.sqrt() * thick * (1.0 - 0.6 * t));
    }
}

/// Every ray of a fin stands on a blade of its own between the spines, with
/// small muscles that raise and lay it.
fn blades(c: &mut Clay, f: &Frame, deep: bool) {
    let k = f.k;
    for fin in f.plan.fins {
        let (a, b, sign) = match fin.seat {
            Seat::Back(a, b) => (a, b, 1.0f32),
            Seat::Belly(a, b) => (a, b, -1.0),
            Seat::Pelvic(a, _, _) => {
                // The plates that carry the pair under the belly.
                for s in [1.0f32, -1.0] {
                    let x = a * 1000.0;
                    let low = |x: f32| f.section(x).1 + 7.0 * k;
                    let line = [
                        f.w(x + 6.0 * k, low(x), s * 9.0 * k),
                        f.w(x - 20.0 * k, low(x - 20.0 * k), s * 6.0 * k),
                        f.w(x - 52.0 * k, low(x - 52.0 * k) + 2.0, s * 3.0 * k),
                    ];
                    c.rod(BONE, IVORY, &line, |t| k * 4.2 * (1.0 - 0.75 * t));
                }
                continue;
            }
            _ => continue,
        };
        let many = fin.rays as usize;
        if many < 2 {
            continue;
        }
        let line = if sign > 0.0 {
            f.plan.back
        } else {
            f.plan.belly
        };
        for i in 0..many {
            let t = i as f32 / (many - 1) as f32;
            let x = (a + (b - a) * t) * 1000.0;
            let y = thousand(line, x);
            let long = (y - f.chord(x)).abs() * 0.52 * (1.0 - 0.25 * t);
            let lean = 0.30 * long;
            let stout = if (i as f32) < fin.spines { 1.25 } else { 1.0 };
            c.rod(
                BONE,
                IVORY,
                &[
                    f.w(x, y - 2.0 * sign, 0.0),
                    f.w(x - 0.4 * lean, y - sign * long * 0.5, 0.0),
                    f.w(x - lean, y - sign * long, 0.0),
                ],
                |t| (2.7 * k.sqrt() * stout).min((b - a) * 420.0 / many as f32) * (1.0 - 0.7 * t),
            );
            if deep {
                c.meat(
                    RED * 1.4,
                    &[
                        f.w(x + 3.0, y - sign * long * 0.8, 4.0 * k),
                        f.w(x + 4.0, y - sign * long * 0.4, 5.0 * k),
                        f.w(x + 3.0, y - 2.0 * sign, 3.0 * k),
                    ],
                    3.2 * k.sqrt(),
                );
            }
        }
    }
}

/// Four arches with their combs, each before the next.
fn gills(c: &mut Clay, f: &Frame) {
    let k = f.k;
    let ridge = trail(f.plan.ridge, 0.5) * 1000.0;
    let (from, to) = (ridge.x - 0.18 * f.gill, f.gill - 0.13 * f.gill);
    let tops = trail(f.plan.ridge, 0.05).y * 1000.0 - 4.0;
    let lows = trail(f.plan.cover, 0.92).y * 1000.0 + 14.0 * k;
    let high = tops - lows;
    // Tongue bone, and the wall of the throat.
    let mid = 0.5 * (tops + lows);
    c.egg(
        SOFT,
        vec3(0.62, 0.27, 0.22),
        f.w(0.5 * (from + to), mid, -6.0),
        [
            Vec3::X * (to - from) * 0.75,
            Vec3::Y * high * 0.42,
            Vec3::Z * 9.0 * k,
        ],
        0.05,
    );
    for i in (0..4).rev() {
        let n = i as f32;
        let wide = f.section(0.5 * (from + to)).2;
        let z = (0.72 - 0.15 * n) * wide;
        let x = from + (to - from) * (0.10 + 0.15 * n);
        let deep = 0.42 * (to - from);
        let arch = Bow::new(&[
            f.w(x + 0.05 * deep, tops, z * 0.62),
            f.w(x + 0.75 * deep, tops - 0.16 * high, z),
            f.w(x + deep, mid, z * 1.04),
            f.w(x + 0.55 * deep, lows + 0.16 * high, z * 0.86),
            f.w(x - 0.35 * deep, lows, z * 0.40),
        ]);
        let line: Vec<Vec3> = (0..=20).map(|i| arch.at(i as f32 / 20.0)).collect();
        c.rod(BONE, IVORY, &line, |_| 2.4 * k);
        comb(c, &arch, 110, 0.30 * (to - from), 0.72 * k);
        // Rakers sieve what it eats from the water.
        for i in 0..30 {
            let p = arch.at(0.06 + 0.029 * i as f32);
            let q = p + vec3(-12.0, 2.5, 0.0) * k;
            c.rod(BONE, IVORY, &[p, p.lerp(q, 0.5), q], |t| {
                k * (0.75 - 0.5 * t)
            });
        }
        c.rod(
            SOFT,
            VEIN * 1.3,
            &[
                f.w(f.gill + 6.0 * k, lows - 2.0, 3.0),
                f.w(x + 0.3 * deep, lows - 3.0, z * 0.3),
                line[20] - Vec3::Y * 3.0,
            ],
            |_| 2.1 * k,
        );
    }
    if matches!(f.plan.mouth.teeth, Teeth::Beak(_)) {
        // The mill in the throat, which grinds rock to sand: teeth in rows on
        // two bones above and a hollow one below.
        let at = vec2(to + 6.0 * k, tops - 0.30 * high);
        for (dy, sign) in [(12.0f32, 1.0f32), (-14.0, -1.0)] {
            c.egg(
                BONE,
                IVORY,
                f.w(at.x, at.y + dy * k, 10.0 * k),
                axes(26.0 * k, 9.0 * k, 13.0 * k),
                0.06,
            );
            for i in 0..10 {
                for j in 0..3 {
                    let p = f.w(
                        at.x + (4.6 * i as f32 - 21.0) * k,
                        at.y + (dy - sign * 8.5) * k,
                        (8.0 + 7.0 * j as f32) * k,
                    );
                    c.egg(BONE, IVORY * 1.45, p, axes(1.6 * k, 3.0 * k, 3.4 * k), 0.0);
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn organs(c: &mut Clay, f: &Frame) {
    let (k, inside) = (f.k, &f.plan.inside);
    let gut = vec3(0.60, 0.31, 0.22);
    let long = f.vent - f.gill;
    let at = |t: f32, up: f32, z: f32| {
        let p = f.belly(t, up);
        f.w(p.x, p.y, z * k)
    };
    // Heart, under the throat before the arch of the breast: a thin sack, a
    // strong three-cornered chamber, and a white bulb before it.
    let throat = f.section(f.gill).1 + 19.0 * k;
    let h = if inside.warm { 1.45 } else { 1.0 };
    for (dx, dy, z, colour, [a, b, w]) in [
        (
            4.0f32,
            13.0f32,
            6.0f32,
            vec3(0.23, 0.022, 0.034),
            [13.0f32, 9.0f32, 13.0f32],
        ),
        (
            -4.0,
            -2.0,
            9.0,
            vec3(0.40, 0.024, 0.022),
            [14.0, 11.0, 12.0],
        ),
        (-22.0, -2.0, 6.0, vec3(0.70, 0.58, 0.52), [9.0, 6.0, 6.0]),
    ] {
        c.egg(
            SOFT,
            colour,
            f.w(f.gill + (dx - 6.0) * k * h, throat + dy * k, z * k),
            axes(a * k * h, b * k * h, w * k * h),
            0.05,
        );
    }
    // Kidney, dark, thick in front, under the whole spine.
    let line: Vec<Vec3> = (0..=14)
        .map(|i| {
            let x = f.gill - 12.0 + (long + 10.0) * i as f32 / 14.0;
            f.w(x, f.chord(x) - 21.0 * k, 7.0 * k)
        })
        .collect();
    c.rod(SOFT, vec3(0.16, 0.018, 0.020), &line, |t| {
        k * (12.0 - 6.5 * smooth(0.0, 0.5, t)) * (1.0 + 0.08 * (t * 60.0).sin())
    });
    // Bladder of gas.
    if inside.gas > 0.0 {
        let span = (inside.gas * 1000.0).min(0.94 * long);
        let line: Vec<Vec3> = (0..=40)
            .map(|i| {
                let t = i as f32 / 40.0;
                let p = f.belly((14.0 + span * t) / long, 0.76);
                f.w(p.x, p.y, 7.0 * k)
            })
            .collect();
        c.rod(SOFT, vec3(0.68, 0.64, 0.62), &line, |t| {
            let round = |t: f32| (1.0 - (2.0 * t - 1.0).abs().powi(3)).max(0.01).sqrt();
            let w = inside.waist;
            if w == 0.0 {
                21.0 * k * round(t)
            } else if t < w {
                25.0 * k * round(t / w).max(0.22)
            } else {
                // The hind room runs out to a point.
                let s = (t - w) / (1.0 - w);
                23.0 * k * (round(0.12 + 0.88 * s) * (1.0 - 0.45 * s)).max(0.22 * (1.0 - s))
            }
        });
    }
    // Liver, in lobes behind the heart, with its bladder of gall.
    for (t, up, z, [a, b, w]) in [
        (0.13f32, 0.26f32, 28.0f32, [40.0f32, 25.0f32, 22.0f32]),
        (0.24, 0.36, 37.0, [32.0, 14.0, 14.0]),
        (0.15, 0.26, -24.0, [40.0, 25.0, 22.0]),
        (0.13, 0.09, 8.0, [34.0, 12.0, 22.0]),
    ] {
        c.egg(
            SOFT,
            vec3(0.36, 0.110, 0.045),
            at(t, up, z),
            axes(a * k.min(1.2), b * k, w * k),
            0.05,
        );
    }
    c.egg(
        SOFT,
        vec3(0.060, 0.170, 0.050),
        at(0.31, 0.20, 40.0),
        axes(12.0 * k, 6.0 * k, 6.0 * k),
        0.02,
    );
    // Gullet, and the stomach, a long J, where there is one.
    let gullet = trail(f.plan.cover, 0.35) * 1000.0;
    let start = f.w(gullet.x - 34.0 * k, gullet.y - 8.0 * k, 0.0);
    let mut way;
    if inside.stomach {
        way = vec![
            start,
            at(0.04, 0.52, 4.0),
            at(0.18, 0.50, 12.0),
            at(0.40, 0.42, 20.0),
            at(0.53, 0.28, 24.0),
            at(0.50, 0.13, 26.0),
            at(0.38, 0.12, 28.0),
        ];
        c.rod(SOFT, gut, &way, |t| {
            k * (8.0 + 9.0 * smooth(0.20, 0.45, t) - 8.0 * smooth(0.75, 1.0, t))
        });
        way = vec![at(0.38, 0.12, 28.0)];
    } else {
        way = vec![start, at(0.03, 0.50, 6.0), at(0.12, 0.48, 20.0)];
    }
    // A brush of blind fingers where the gut begins.
    for i in 0..inside.fingers {
        let luck = |n: f32| hash(i as f32 * 0.37, n);
        let t = luck(1.0);
        let from = at(0.38 - 0.10 * t, 0.12 + 0.03 * t, 28.0);
        let a = (luck(2.0) - 0.42) * 3.4;
        let long = (24.0 + 19.0 * luck(3.0)) * k;
        let to = from
            + vec3(
                (12.0 + 24.0 * luck(4.0)) * k,
                a.sin() * long * 0.62,
                a.cos().abs() * long * 0.42,
            );
        let mid = from.lerp(to, 0.5) + Vec3::Z * 5.0;
        c.rod(
            SOFT,
            vec3(0.66, 0.36, 0.23) * (0.88 + 0.24 * luck(5.0)),
            &[from, mid, to],
            |t| 3.3 * k * (1.0 - (2.0 * t - 1.0).max(0.0).powi(6)).max(0.02).sqrt(),
        );
    }
    // The gut: straight to the vent in hunters, in many turns in those that
    // graze.
    for i in 0..=inside.loops * 8 {
        let t = i as f32 / 8.0;
        let turn = (t * TAU).sin_cos();
        let all = t / inside.loops.max(1) as f32;
        way.push(at(
            0.50 + 0.17 * turn.0 + 0.16 * all,
            0.30 + 0.15 * turn.1,
            30.0 - 26.0 * all + 6.0 * turn.0,
        ));
    }
    way.extend([
        at(0.66, 0.10, 18.0),
        at(0.84, 0.14, 12.0),
        at(0.95, 0.20, 5.0),
        at(1.02, 0.02, 0.0),
    ]);
    // A plain grazer's gut is dark with what it scraped off the rock.
    let full = if inside.stomach {
        gut
    } else {
        vec3(0.40, 0.30, 0.20)
    };
    c.rod(SOFT, full * vec3(0.95, 0.85, 0.8), &way, |_| 6.2 * k);
    // Spleen, and the long glands that ripen in season.
    c.egg(
        SOFT,
        vec3(0.20, 0.014, 0.026),
        at(0.60, 0.40, 30.0),
        axes(20.0 * k, 8.0 * k, 6.0 * k),
        0.05,
    );
    // Vessels of gut and liver.
    for (o, colour) in [(0.0f32, ARTERY), (0.035, VEIN)] {
        let way = [
            at(0.02 + o, 0.98, 5.0),
            at(0.10 + o, 0.66, 28.0),
            at(0.30 + o, 0.50, 42.0),
            at(0.52, 0.34 + o, 44.0),
            at(0.74, 0.24 + o, 32.0),
            at(0.92, 0.24 + o, 12.0),
        ];
        c.rod(SOFT, colour, &way, |t| k * (2.4 - 1.6 * t));
    }
}

/// A tuna keeps the warmth of its red muscle: that lies deep along the spine,
/// and arteries and veins pass one another in mats of thousands of fine
/// vessels before they reach the cold skin.
fn warmth(c: &mut Clay, f: &Frame) {
    let k = f.k;
    let (a, b) = (f.gill + 60.0, 860.0);
    for (dy, z, colour) in [
        (13.0f32, 13.0f32, DEEP),
        (2.0, 19.0, DEEP * 1.25),
        (-9.0, 14.0, DEEP * 0.9),
    ] {
        let line: Vec<Vec3> = (0..=16)
            .map(|i| {
                let t = i as f32 / 16.0;
                let x = f.vent - 40.0 + (b - f.vent + 40.0) * t;
                let thin = 1.0 - 0.6 * t;
                f.w(x, f.chord(x) + dy * k * thin, z * k * thin)
            })
            .collect();
        c.meat(colour, &line, 12.0 * k);
    }
    // The mats, between the great vessels of the side and the muscle.
    for i in 0..90 {
        let x = a + (b - a) * i as f32 / 89.0;
        let y = f.chord(x);
        let out = f.side(x, y, 16.0 * k);
        let colour = if i % 2 == 0 { ARTERY } else { VEIN };
        let line = [
            f.w(x, y + 2.0, out),
            f.w(x + 3.0, y + 7.0 * k, 0.72 * out),
            f.w(x + 7.0, y + 4.0 * k, (0.42 * out).max(9.0 * k)),
        ];
        c.rod(SOFT, colour, &line, |t| 1.5 - 0.6 * t);
    }
    for (dy, colour) in [(3.5f32, ARTERY), (-2.5, VEIN)] {
        let line: Vec<Vec3> = (0..=16)
            .map(|i| {
                let x = a + (b - a) * i as f32 / 16.0;
                let y = f.chord(x) + dy;
                f.w(x, y, f.side(x, y, 16.0 * k))
            })
            .collect();
        c.rod(SOFT, colour, &line, |t| 3.2 - 1.6 * t);
    }
}
