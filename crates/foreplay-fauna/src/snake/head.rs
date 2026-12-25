//! The head: its form, the shields on it, eye, nostril and pit, and a mouth
//! that opens.
//!
//! Its form is a cross cut every little way behind the snout. A cut runs from
//! the middle of the crown (0) over the brow (2), the cheek (3), the lip (4)
//! and the edge of the lower jaw (5) to the middle of the chin (6). All in
//! lengths of the head.

use super::{Part, Place, Plan, read};
use crate::coat::smooth;
use crate::decapod::Look;
use crate::garibaldi::hash;
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::PI;

/// Where a shield lies: beside the head, on its top, or along a lip.
#[derive(Clone, Copy, Debug)]
pub enum On {
    /// Behind the snout, and how high.
    Side([f32; 2], [f32; 2]),
    /// Behind the snout, and off the middle.
    Top([f32; 2], [f32; 2]),
}

/// One shield, drawn from one end to the other with this half width.
#[derive(Clone, Copy, Debug)]
pub struct Shield {
    pub on: On,
    pub half: f32,
    /// Lifts it off the head, and what it is: see the constants here.
    pub lift: f32,
    pub kind: usize,
}

pub const PLAIN: usize = 0;
pub const BROW: usize = 1;
pub const LIP: usize = 2;
pub const JAW: usize = 3;
pub const NOSE: usize = 4;
pub const SMALL: usize = 9;

pub const fn side(a: [f32; 2], b: [f32; 2], half: f32) -> Shield {
    Shield {
        on: On::Side(a, b),
        half,
        lift: 0.0,
        kind: PLAIN,
    }
}

pub const fn top(a: [f32; 2], b: [f32; 2], half: f32) -> Shield {
    Shield {
        on: On::Top(a, b),
        half,
        lift: 0.0,
        kind: PLAIN,
    }
}

impl Shield {
    #[must_use]
    pub const fn of(mut self, kind: usize, lift: f32) -> Self {
        self.kind = kind;
        self.lift = lift;
        self
    }
}

/// A hole: behind the snout and how high, half its length and height, how
/// deep, and how far it leans forward.
#[derive(Clone, Copy, Debug)]
pub struct Hole {
    pub at: [f32; 2],
    pub size: [f32; 2],
    pub deep: f32,
    pub lean: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Skull {
    /// Snout to the hind corner of the jaw, in millimetres.
    pub long: f32,
    /// Behind the snout; height of the crown; brow: half width and height;
    /// cheek; lip; edge of the jaw; height of the chin.
    pub cuts: &'static [[f32; 11]],
    /// Over this length the snout rounds off, about this height.
    pub tip: [f32; 2],
    /// Behind the snout, how high, and the radius of what is seen of it.
    pub eye: [f32; 3],
    /// How far it looks ahead, and up.
    pub gaze: [f32; 2],
    /// The brow juts out over the eye like a roof: how high over its middle,
    /// and how far out.
    pub ledge: [f32; 2],
    pub holes: &'static [Hole],
    pub shields: &'static [Shield],
    /// Shields along the upper lip and the lower one, on each side.
    pub lips: [usize; 2],
    /// How tall those of the upper lip stand, in their own lengths.
    pub tall: f32,
    /// Room of the small scales: crown in front and behind, cheek, chin.
    pub small: [f32; 4],
    /// How far their hind edges stand off, and their keels.
    pub rough: [f32; 2],
    /// Where the mouth ends, and where the jaw turns: behind the snout, and
    /// how high.
    pub corner: f32,
    pub hinge: [f32; 2],
    /// Length of a fang, 0 for none, and whether it folds.
    pub fang: f32,
    pub tongue: Vec3,
}

/// How it holds its mouth.
#[derive(Clone, Copy, Debug, Default)]
pub struct Gape {
    /// How far the lower jaw is down, in radians.
    pub jaw: f32,
    /// 0 is the fang folded away, 1 stands ready.
    pub fang: f32,
    /// Share of its tongue that is out, and where it waves.
    pub tongue: f32,
    pub time: f32,
    /// How far a hood is spread, 0 folded to 1.
    pub hood: f32,
}

impl Skull {
    /// The bare form at `far` behind the snout and `u` round it, 0 to 6, on
    /// its left, in millimetres.
    #[must_use]
    pub fn form(&self, far: f32, u: f32) -> Vec3 {
        let [_, crown, bw, by, cw, cy, lw, ly, jw, jy, chin] = read(self.cuts, far);
        let way = [
            vec2(0.0, crown),
            vec2(0.56 * bw, crown + 0.16 * (by - crown)),
            vec2(bw, by),
            vec2(cw, cy),
            vec2(lw, ly),
            vec2(jw, jy),
            vec2(0.0, chin),
        ];
        let i = (u.max(0.0) as usize).min(5);
        let f = u - i as f32;
        let get = |k: isize| {
            // Past the middle it is the other side.
            if k < 0 {
                way[1] * vec2(-1.0, 1.0)
            } else if k > 6 {
                way[5] * vec2(-1.0, 1.0)
            } else {
                way[k as usize]
            }
        };
        let k = i as isize;
        let (a, b, c, d) = (get(k - 1), get(k), get(k + 1), get(k + 2));
        // Even speed through uneven points.
        let (l0, l1, l2) = (
            a.distance(b).max(1e-4),
            b.distance(c).max(1e-4),
            c.distance(d).max(1e-4),
        );
        let m = ((b - a) / l0 * l1 + (c - b) / l1 * l0) / (l0 + l1) * l1;
        let n = ((c - b) / l1 * l2 + (d - c) / l2 * l1) / (l1 + l2) * l1;
        let (f2, f3) = (f * f, f * f * f);
        let p = b * (2.0 * f3 - 3.0 * f2 + 1.0)
            + m * (f3 - 2.0 * f2 + f)
            + c * (3.0 * f2 - 2.0 * f3)
            + n * (f3 - f2);
        let k = (1.0 - far / self.tip[0]).clamp(0.0, 1.0);
        let shut = (1.0 - k * k).max(0.0).sqrt();
        let mid = vec2(0.0, self.tip[1]);
        let p = mid + (p - mid) * shut;
        vec3(p.x.max(0.0), p.y, -far) * self.long
    }

    /// How far round it is the height `y` beside it, or `x` off its middle.
    fn round(&self, far: f32, want: f32, top: bool) -> f32 {
        let (mut a, mut b) = if top { (0.0, 2.2) } else { (0.6, 5.4) };
        for _ in 0..18 {
            let m = 0.5 * (a + b);
            let p = self.form(far, m) / self.long;
            if if top { p.x < want } else { p.y > want } {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    }

    /// Where its left eye is: the middle of what is seen of it on the skin,
    /// and which way it looks.
    #[must_use]
    pub fn sight(&self) -> (Vec3, Vec3) {
        let [far, high, _] = self.eye;
        let p = self.form(far, self.round(far, high, false));
        (p, vec3(1.0, self.gaze[1], self.gaze[0]).normalize())
    }
}

/// A shield where it lies.
#[derive(Clone, Copy, Debug)]
struct Cell {
    a: Vec3,
    b: Vec3,
    half: f32,
    lift: f32,
    kind: usize,
    own: f32,
    room: f32,
}

/// A head ready to be drawn, its small scales laid out.
#[derive(Clone, Debug)]
pub struct Head {
    plan: &'static Plan,
    cells: Vec<Cell>,
    /// Which cells are near, by slices along the head.
    near: Vec<Vec<u16>>,
    holes: Vec<(Hole, Vec3, Vec3)>,
    eye: (Vec3, Vec3),
}

const SLICES: usize = 60;
/// How far behind the snout there are shields.
pub const LAST: f32 = 1.16;

impl Head {
    /// Round the head for a `v` round the whole animal.
    #[must_use]
    pub fn param(v: f32) -> f32 {
        v.abs() * 12.0
    }

    #[must_use]
    pub fn new(plan: &'static Plan) -> Self {
        let k = &plan.skull;
        let mm = k.long;
        let mut cells: Vec<Cell> = Vec::new();
        let put = |cells: &mut Vec<Cell>, a: Vec3, b: Vec3, half, lift, kind, room| {
            let own = hash(vec2(cells.len() as f32 * 1.37, 4.0));
            for flip in [1.0f32, -1.0] {
                let turn = vec3(flip, 1.0, 1.0);
                if flip < 0.0 && a.x.abs().max(b.x.abs()) < 1e-3 {
                    continue;
                }
                cells.push(Cell {
                    a: a * turn,
                    b: b * turn,
                    half,
                    lift: lift * mm,
                    kind,
                    own: (own + 0.37 * (1.0 - flip)).fract(),
                    room,
                });
            }
        };
        for s in k.shields {
            let at = |[far, w]: [f32; 2], top: bool| k.form(far, k.round(far, w, top));
            let (a, b) = match s.on {
                On::Side(a, b) => (at(a, false), at(b, false)),
                On::Top(a, b) => (at(a, true), at(b, true)),
            };
            put(
                &mut cells,
                a,
                b,
                s.half * mm,
                s.lift,
                s.kind,
                2.0 * s.half * mm + a.distance(b),
            );
        }
        // Along the lips, larger in front of the eye.
        for (many, lip) in [(k.lips[0], LIP), (k.lips[1], JAW)] {
            for i in 0..many {
                let step = (k.corner - 0.045) / many as f32;
                let own = hash(vec2(i as f32, lip as f32)) - 0.5;
                let far = 0.045 + (i as f32 + 0.5 + 0.30 * own) * step;
                let (u, v) = if lip == LIP {
                    (3.82, 3.44)
                } else {
                    (4.14, 4.50)
                };
                // Few ones are tall ones.
                let tall = if lip == LIP {
                    k.tall * step
                } else {
                    0.05 * step
                } * mm;
                let lean = if lip == LIP { 0.012 } else { -0.010 };
                let a = k.form(far + lean, u);
                let b = k.form(far, v);
                let b = a + (b - a).normalize_or(Vec3::Y) * tall;
                put(&mut cells, a, b, 0.40 * step * mm, 0.0, lip, step * mm);
            }
        }
        let fixed = cells.clone();
        // Small ones fill the rest, each row set off against the last.
        let eye = k.sight();
        let ring = k.eye[2] * mm;
        // A ring of them round the eye.
        for i in 0..15 {
            let a = i as f32 / 15.0 * std::f32::consts::TAU;
            let far = k.eye[0] + 1.36 * k.eye[2] * a.cos();
            let high = k.eye[1] + 1.36 * k.eye[2] * a.sin();
            let p = k.form(far, k.round(far, high, false));
            if fixed.iter().any(|c| Self::off(c, p).0 < 0.10 * ring) {
                continue;
            }
            put(&mut cells, p, p, 0.10 * ring, 0.0, SMALL, 0.55 * ring);
        }
        let mut row = 0;
        let mut far = 0.02f32;
        while far < LAST + 0.05 {
            let mut u = 0.0f32;
            let mut col = 0;
            let mut least = f32::MAX;
            while u <= 6.0 {
                let front = smooth(0.35, 0.75, far);
                let crown = k.small[0] + (k.small[1] - k.small[0]) * front;
                let cheek = k.small[2];
                let mut room = crown + (cheek - crown) * smooth(1.7, 2.7, u);
                room += (k.small[3] - room) * smooth(4.0, 4.8, u);
                room *= 1.0 - 0.30 * smooth(0.30, 0.10, far);
                least = least.min(room);
                let pace = k
                    .form(far, (u + 0.05).min(6.0))
                    .distance(k.form(far, u - 0.05))
                    / (0.10 * mm);
                let du = room * 0.92 / pace.max(0.02);
                let shift = if row % 2 == 0 { 0.0 } else { 0.5 };
                let (h1, h2) = (
                    hash(vec2(row as f32, col as f32 * 1.9)) - 0.5,
                    hash(vec2(col as f32 * 2.3, row as f32 + 0.4)) - 0.5,
                );
                let at = (u + (shift + 0.28 * h1) * du).max(0.0);
                let at = if row % 2 == 0 && col == 0 { 0.0 } else { at };
                // The front of the snout has shields only.
                if at <= 6.0 && (far > 0.055 || at > 4.6) {
                    let f = (far + 0.30 * h2 * room).max(0.0);
                    let p = k.form(f, at);
                    let crowded = fixed.iter().any(|c| Self::off(c, p).0 < 0.30 * room * mm)
                        || p.distance(eye.0) < 1.72 * ring;
                    if !crowded {
                        // They are longer than wide.
                        let long = 0.22 + 0.18 * smooth(0.3, 0.8, far);
                        let a = k.form((f - long * room).max(0.0), at);
                        let b = k.form(f + long * room, at);
                        put(&mut cells, a, b, 0.0, 0.0, SMALL, room * mm);
                    }
                }
                u += du;
                col += 1;
            }
            far += least.min(0.08) * 1.05;
            row += 1;
        }
        let mut near = vec![Vec::new(); SLICES];
        let wide = 0.10 * mm;
        for (i, c) in cells.iter().enumerate() {
            let (lo, hi) = (-c.a.z.max(c.b.z) - wide, -c.a.z.min(c.b.z) + wide);
            for (j, n) in near.iter_mut().enumerate() {
                let (a, b) = (
                    j as f32 / SLICES as f32 * LAST * mm,
                    (j + 1) as f32 / SLICES as f32 * LAST * mm,
                );
                if hi >= a && lo <= b {
                    n.push(i as u16);
                }
            }
        }
        let holes = k
            .holes
            .iter()
            .map(|h| {
                let u = k.round(h.at[0], h.at[1], false);
                let p = k.form(h.at[0], u);
                let e = 0.02;
                let du = k.form(h.at[0], u + e) - k.form(h.at[0], u - e);
                let ds = k.form(h.at[0] + e, u) - k.form(h.at[0] - e, u);
                let n = du.cross(ds).normalize_or(Vec3::X);
                (*h, p, if n.x < 0.0 { -n } else { n })
            })
            .collect();
        Self {
            plan,
            cells,
            near,
            holes,
            eye,
        }
    }

    /// How far `p` is outside of a cell, and how far along behind its middle.
    fn off(c: &Cell, p: Vec3) -> (f32, f32) {
        let ab = c.b - c.a;
        let t = ((p - c.a).dot(ab) / ab.length_squared().max(1e-9)).clamp(0.0, 1.0);
        let d = p.distance(c.a + ab * t) - c.half;
        (d, 0.5 * (c.a.z + c.b.z) - p.z)
    }

    /// The skin at `far` behind the snout and `u` round it, on its left or
    /// right, the mouth shut.
    #[must_use]
    pub fn skin(&self, far: f32, u: f32, side: f32) -> (Vec3, Look) {
        let k = &self.plan.skull;
        let mm = k.long;
        let flip = vec3(side, 1.0, 1.0);
        let v = u / 12.0;
        let (p, n) = self.plan.out(far * mm, v * side);
        // On the left, for all that is the same on both sides.
        let own = p * flip;
        // Its shield, and how far the next one is.
        let slice = ((far / LAST * SLICES as f32) as usize).min(SLICES - 1);
        let (mut one, mut two, mut who) = ((f32::MAX, 0.0), f32::MAX, None);
        for &i in &self.near[slice] {
            let c = &self.cells[i as usize];
            let d = Self::off(c, p);
            if d.0 < one.0 {
                two = one.0;
                one = d;
                who = Some(c);
            } else if d.0 < two {
                two = d.0;
            }
        }
        let c = who.expect("a head has shields");
        let gap = 0.5 * (two - one.0);
        let edge = smooth(0.0, 0.16, gap / c.room.min(0.055 * mm));
        let behind = (one.1 / c.room).clamp(-0.6, 0.6);
        let small = c.kind == SMALL;
        let mut look = (self.plan.paint)(&Place {
            part: if small { Part::Crown } else { Part::Shield },
            nth: c.kind,
            s: far * mm,
            t: far * mm / self.plan.long,
            v: v * side,
            on: vec2(behind, edge),
            own: c.own,
            p,
            mid: 0.5 * (c.a + c.b),
        });
        let [rough, keel] = k.rough;
        // Small ones lie like tiles, large ones side by side.
        let lap = if small {
            0.55 + 0.45 * smooth(0.25, 0.6, far)
        } else {
            0.25
        };
        let mut high = rough
            * c.room.min(0.08 * mm)
            * (edge * (1.0 - 0.5 * lap) + lap * (behind + 0.3) * smooth(0.0, 0.05, gap / c.room));
        high += 0.35 * rough * c.room.min(0.08 * mm) * smooth(0.10, 0.5, gap / c.room);
        if small {
            let mid = 0.5 * (c.a + c.b);
            let along = (c.b - c.a).normalize_or(Vec3::NEG_Z);
            let away = (p - mid - along * (p - mid).dot(along)).length() / c.room;
            high += keel * c.room * (-(away / 0.10).powi(2)).exp() * edge * smooth(4.2, 3.4, u);
        }
        high += c.lift * smooth(0.0, 0.22, gap / c.room);
        // Towards the neck it lies down flat, for the scales of the body.
        look.lift += high * smooth(LAST, LAST - 0.12, far);
        let mut dark = 1.0 - 0.40 * smooth(0.06, 0.0, gap / c.room.min(0.055 * mm));
        let mut out = n * look.lift;
        if c.kind == BROW {
            // The brow hangs over the eye.
            out += vec3(side, 0.0, 0.0) * c.lift * 1.2 * smooth(0.0, 0.22, gap / c.room);
        }
        // The slit of the mouth.
        if far < k.corner + 0.02 {
            let lip = (own - k.form(far, 4.0)).truncate().length() / mm;
            let end = smooth(k.corner + 0.02, k.corner - 0.03, far);
            let slit = (-(lip / 0.0034).powi(2)).exp() * end;
            out -= n * slit * 0.020 * mm;
            dark *= 1.0 - 0.8 * slit;
        }
        // Nostril and pit.
        for (h, at, face) in &self.holes {
            let q = own - *at;
            if q.length() > 3.0 * h.size[0].max(h.size[1]) * mm {
                continue;
            }
            let flat = q - *face * q.dot(*face);
            let turn = Quat::from_axis_angle(*face, h.lean);
            let flat = turn * flat;
            let up = (Vec3::Y - *face * face.y).normalize();
            let on = up.cross(*face);
            let r = vec2(
                flat.dot(on) / (h.size[0] * mm),
                flat.dot(up) / (h.size[1] * mm),
            )
            .length();
            let deep = smooth(1.05, 0.55, r);
            let rim = (-((r - 1.25) / 0.25).powi(2)).exp();
            out += *face * flip * (0.10 * h.size[0] * rim - h.deep * deep) * mm;
            dark *= 1.0 - 0.93 * smooth(1.0, 0.65, r);
        }
        // The brow over the eye.
        let over = (own - self.eye.0) / mm;
        let along = 1.0 - smooth(0.8, 2.1, (over.z / k.eye[2]).abs());
        let roof = smooth(k.ledge[0] - 0.004, k.ledge[0] + 0.004, over.y)
            * along
            * f32::from(u8::from(k.ledge[1] > 0.0));
        let thin = smooth(
            k.ledge[0] + 0.75 * k.eye[2] + 0.02,
            k.ledge[0] + 0.01,
            over.y,
        );
        out += vec3(side, 0.0, 0.0) * k.ledge[1] * mm * roof * thin;
        // The hole that the eye sits in.
        let r = own.distance(self.eye.0) / (k.eye[2] * mm);
        if r < 1.6 {
            let gaze = self.eye.1 * flip;
            let deep = smooth(1.04, 0.90, r) * (1.0 - roof);
            let rim = (-((r - 1.14) / 0.09).powi(2)).exp() * (1.0 - roof);
            out += gaze * k.eye[2] * mm * (0.13 * rim - 1.0 * deep);
            dark *= 1.0 - 0.80 * smooth(1.12, 1.0, r) * (1.0 - roof);
        }
        look.colour *= dark;
        (p + out, look)
    }

    /// How much of the jaw's turn a place on the head takes.
    #[must_use]
    pub fn jaw(&self, far: f32, u: f32) -> f32 {
        let c = self.plan.skull.corner;
        let lip = smooth(c, c - 0.20, far);
        let chin = smooth(c + 0.24, c - 0.10, far);
        if u < 4.0 {
            0.0
        } else {
            lip + (chin - lip) * smooth(4.0, 5.2, u)
        }
    }

    /// The same for the floor of the mouth, from the lip 0 to the middle 1.
    #[must_use]
    pub fn floor(&self, far: f32, w: f32) -> f32 {
        let (lip, chin) = (self.jaw(far, 4.0001), self.jaw(far, 6.0));
        lip + (chin - lip) * w
    }

    /// The point the lower jaw turns about.
    #[must_use]
    pub fn hinge(&self) -> Vec3 {
        let [far, y] = self.plan.skull.hinge;
        vec3(0.0, y, -far) * self.plan.skull.long
    }

    /// Inside of the mouth: `far` behind the snout and `w` from the lip 0 to
    /// the middle 1, on the roof or the floor.
    #[must_use]
    pub fn lining(&self, far: f32, w: f32, side: f32, roof: bool) -> (Vec3, Look) {
        let k = &self.plan.skull;
        let mm = k.long;
        let lip = k.form(far, 4.0);
        let deep = (w * PI * 0.5).sin();
        let room = smooth(k.corner + 0.04, k.corner - 0.20, far) * smooth(0.0, 0.10, far);
        let arch = if roof { 0.055 } else { -0.026 } * mm * room;
        // Folds of skin along the row of teeth.
        let fold = 0.007 * mm * (w * 34.0).sin() * smooth(0.5, 0.1, w) * room;
        // A fold of flesh sheathes the root of a long fang.
        let sheath = if roof && k.fang > 0.10 {
            let (a, b) = ((far - 0.180) / 0.050, (w - 0.38) / 0.16);
            0.060 * mm * (-(a * a + b * b)).exp()
        } else {
            0.0
        };
        let fold = fold - sheath;
        let p = vec3(
            lip.x * (1.0 - w) * (1.0 - 0.06 * (1.0 - w)) * side,
            lip.y + arch * deep + fold,
            lip.z,
        );
        let look = (self.plan.paint)(&Place {
            part: Part::Mouth,
            nth: usize::from(roof),
            s: far * mm,
            t: 0.0,
            v: 0.0,
            on: vec2(w, far / k.corner),
            own: 0.5,
            p,
            mid: p,
        });
        (p, look)
    }

    /// Its eye: the middle of the ball, which way it looks, and the radii of
    /// the ball and of what is seen of it.
    #[must_use]
    pub fn ball(&self, side: f32) -> (Vec3, Vec3, [f32; 2]) {
        let k = &self.plan.skull;
        let seen = k.eye[2] * k.long;
        let r = seen / 0.88;
        let flip = vec3(side, 1.0, 1.0);
        let (at, gaze) = self.eye;
        // Its front stands a little out of the hole.
        let sunk = r * 0.50;
        ((at - gaze * sunk) * flip, gaze * flip, [r, seen * 0.98])
    }

    /// Where a fang is rooted.
    #[must_use]
    pub fn fang_root(&self, side: f32) -> Vec3 {
        let k = &self.plan.skull;
        let lip = k.form(0.165, 4.0);
        vec3(lip.x * 0.62 * side, lip.y + 0.035 * k.long, lip.z)
    }

    /// A fang on its left or right: along it `t`, round it `u`.
    #[must_use]
    pub fn fang(&self, t: f32, u: f32, side: f32, out: f32) -> Vec3 {
        let k = &self.plan.skull;
        let mm = k.long;
        let root = self.fang_root(1.0);
        // Folded it points back along the roof.
        let turn = Quat::from_rotation_x((1.0 - out) * 1.35);
        let long = k.fang * mm;
        let bend = vec3(0.0, -t * long, -0.26 * long * t * t + 0.05 * long * t);
        let r = 0.085 * long * (1.0 - t.powf(1.6)) + 0.002 * mm;
        let (s, c) = (u * 2.0 * PI).sin_cos();
        (root + turn * (bend + vec3(s, 0.0, c) * r)) * vec3(side, 1.0, 1.0)
    }

    /// The tongue: `t` along it from the mouth, `u` across a fork 0 or 1.
    #[must_use]
    pub fn tongue(&self, t: f32, g: &Gape) -> (Vec3, f32) {
        let k = &self.plan.skull;
        let [long, thick, bend] = k.tongue.to_array();
        let (long, thick) = (long * k.long * g.tongue, thick * k.long);
        let wave = bend + 0.35 * (g.time * 17.0).sin();
        let from =
            vec3(0.0, k.form(0.05, 4.0).y + 0.002 * k.long, 0.0) + Vec3::NEG_Z * 0.04 * k.long;
        let p = from
            + vec3(
                0.0,
                long * wave * t * t * (1.0 - 0.45 * t),
                (long + 0.04 * k.long) * t * (1.0 - 0.10 * wave.abs() * t),
            );
        (p, thick * (1.0 - 0.45 * t))
    }

    /// The skin of the tongue, `t` along it and `u` round it in radians, and
    /// which way is out. Its left and right halves make one stem that splits
    /// into two threads.
    #[must_use]
    pub fn prong(&self, t: f32, u: f32, side: f32, g: &Gape) -> (Vec3, Vec3) {
        let (a, _) = self.tongue((t - 0.01).max(0.0), g);
        let (b, _) = self.tongue((t + 0.01).min(1.0), g);
        let (p, r) = self.tongue(t, g);
        let up = (b - a).normalize_or(Vec3::Z).cross(Vec3::X);
        let fork = smooth(0.52, 1.0, t);
        let (s, c) = u.sin_cos();
        let half =
            r * (0.5 + 0.5 * smooth(0.60, 0.50, t)) * (1.0 - 0.75 * fork) * (1.0 - t.powi(40));
        let off =
            side * (0.25 * r * smooth(0.5, 0.56, t) + 0.16 * self.plan.skull.long * fork * fork);
        (
            p + Vec3::X * (off + s * half) + up * c * half * 0.55,
            Vec3::X * s + up * c,
        )
    }

    /// Turns a place with the jaw.
    #[must_use]
    pub fn opened(&self, p: Vec3, weight: f32, g: &Gape) -> Vec3 {
        if g.jaw == 0.0 || weight == 0.0 {
            return p;
        }
        let h = self.hinge();
        h + Quat::from_rotation_x(g.jaw * weight) * (p - h)
    }

    #[must_use]
    pub fn plan(&self) -> &'static Plan {
        self.plan
    }

    /// Places on the head as pairs of `far` and `u`, for a net of so many
    /// steps along and round it. Lines run along the lips.
    #[must_use]
    pub fn net(along: usize, i: usize) -> f32 {
        // Closer together where the snout turns.
        let t = i as f32 / along as f32;
        LAST * (t - 0.75 * t * (1.0 - t) * (1.0 - t))
    }

    #[must_use]
    pub fn spot(&self) -> Vec2 {
        vec2(self.plan.skull.eye[0], self.plan.skull.eye[1])
    }
}
