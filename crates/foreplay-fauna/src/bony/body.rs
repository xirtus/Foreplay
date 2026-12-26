//! The shape of a bony fish: flanks, jaws that open, mouth, teeth, fins, and
//! the body a game gets.

use super::hide::Hide;
use super::{Fin, Lure, Plan, Seat, Teeth, soft_noise};
use crate::coat::smooth;
use crate::flesh::Body;
use crate::garibaldi::{along, hash, trail};
use crate::lids::Eyeball;
use crate::swim::{Swimmer, soft, spine_held};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec2, Vec3, vec2, vec3};
use std::f32::consts::{PI, TAU};

/// Where its spine bends, back from the snout.
const JOINTS: [f32; 6] = [0.36, 0.50, 0.63, 0.76, 0.88, 0.985];
const END: f32 = 1.034;

impl Plan {
    /// Where the skin of the body ends over the root of the tail: it thins out
    /// there to nothing, unless flesh runs on over the fin.
    #[must_use]
    pub fn end(&self) -> f32 {
        if self.thins() { END } else { 1.02 }
    }

    pub(super) fn thins(&self) -> bool {
        self.dress.fleshy == 0.0 || self.dress.trap.is_some()
    }
}

/// What stands out of the skin like a thorn: its line, its radius at the root
/// and its colour.
#[derive(Clone, Copy, Debug)]
pub struct Rod {
    pub way: [Vec3; 4],
    pub thick: f32,
    pub colour: Vec3,
}

/// One of the small fins behind the others: root in front and behind, tip.
pub type Finlet = [Vec3; 3];

impl Hide {
    fn corner(&self) -> Vec2 {
        let c = self.plan.mouth.cleft;
        Vec2::from(c[c.len() - 1])
    }

    /// Where a jaw begins, back from the snout.
    #[must_use]
    pub fn front(&self, upper: bool) -> f32 {
        let tip = self.plan.mouth.tip;
        if upper { (-tip).max(0.0) } else { tip.max(0.0) }
    }

    /// Where the upper half of the flank meets the lower: at the lips, and
    /// behind them somewhere along the side.
    #[must_use]
    pub fn split(&self, x: f32, upper: bool) -> f32 {
        let plan = self.plan;
        let c = self.corner();
        if x < c.x {
            return plan.height_at(x, along(self.lip(upper), x));
        }
        let at = plan.height_at(c.x, c.y);
        at + (0.5 - at) * smooth(c.x, c.x + 0.16, x)
    }

    /// The edge of a jaw while the mouth is shut.
    #[must_use]
    pub fn lip(&self, upper: bool) -> &'static crate::garibaldi::Line {
        match self.plan.dress.trap {
            Some(trap) if !upper => trap.lower,
            _ => self.plan.mouth.cleft,
        }
    }

    /// How far a place of a jaw that opens like a trap goes along with it, 0
    /// to 1: the whole jaw swings, and the skin of the throat gives way.
    fn swings(&self, p: Vec3) -> f32 {
        let h = self.corner();
        let back = vec2(p.x, p.y) - h;
        if back.length_squared() < 1e-12 {
            return 0.0;
        }
        let to = Vec2::from(self.plan.mouth.cleft[1]) - h;
        let mut round = to.angle_to(back);
        if round < -0.6 {
            round += TAU;
        }
        smooth(2.70, 1.05, round)
    }

    /// Lets the lower jaw down.
    fn gaping(&self, p: Vec3) -> Vec3 {
        let h = self.corner();
        let long = h.x - self.plan.mouth.tip.max(0.0);
        let back = vec2(p.x, p.y) - h;
        if self.plan.dress.trap.is_some() {
            let t = self.swings(p);
            let q = h + Vec2::from_angle(self.gape * t).rotate(back);
            return vec3(q.x, q.y, p.z);
        }
        // A deep chin or belly far below it stays where it is.
        let t = smooth(0.0, 0.45, (-back.x - 0.55 * back.y) / long)
            * smooth(3.2, 1.5, back.length() / long);
        let q = h + Vec2::from_angle(self.gape * t).rotate(back);
        // The hinge itself lies deeper than the corner of the lips.
        vec3(q.x, q.y, p.z)
    }

    /// How wide a jaw that opens like a trap is at a height: it closes round
    /// in front, and grows into the cheek at the corner.
    fn jowl(&self, x: f32, y: f32) -> f32 {
        let plan = self.plan;
        let line = self.lip(false);
        let tip = line
            .iter()
            .map(|p| vec2(p[1], p[0]))
            .max_by(|a, b| a.x.total_cmp(&b.x));
        let tip = tip.expect("a jaw has an edge").y;
        let back = along(plan.back, x);
        let on = ((x - tip) / (self.corner().x - tip)).clamp(0.0, 1.0);
        let crown = back.min(along(line, x) + 0.0002 + 0.30 * on.powf(0.8));
        let crown = crown + (back - crown) * smooth(0.6, 1.0, on);
        let low = along(plan.belly, x);
        let s = ((y - 0.5 * (crown + low)) / (0.5 * (crown - low)).max(1e-5)).clamp(-1.0, 1.0);
        plan.flat(x, s.asin() / PI + 0.5).y
    }

    /// A point of the skin of the half above the lips or below them.
    #[must_use]
    pub fn skin(&self, x: f32, a: f32, side: f32, upper: bool) -> Vec3 {
        let p = self.shut(x, a, side, upper);
        if upper { p } else { self.gaping(p) }
    }

    /// The same while the mouth is shut.
    fn shut(&self, x: f32, a: f32, side: f32, upper: bool) -> Vec3 {
        let plan = self.plan;
        let q = plan.flat(x, a);
        let e = 0.004;
        let d = plan.flat(x, (a + e).min(1.0)) - plan.flat(x, (a - e).max(0.0));
        let mut out = vec2(-d.y, d.x).normalize_or(Vec2::Y);
        if a > 0.985 {
            out = Vec2::X;
        } else if a < 0.015 {
            out = Vec2::NEG_X;
        }
        let mut lift = self.relief(x, q.x, side) * smooth(0.0, 0.012, x);
        if let Some(folds) = plan.dress.folds {
            lift += folds(vec2(x, q.x), a)[0] * smooth(0.0, 0.010, x);
        }
        // Lips: round, and full.
        let c = self.corner();
        if x < c.x {
            let (lip, full) = match plan.dress.skull {
                Some(skull) => (skull.lips[usize::from(!upper)], 0.55),
                None => (plan.mouth.lip, 0.32),
            };
            let r = lip * smooth(c.x, c.x - 0.22 * (c.x - self.front(upper)), x);
            let mut far = (q.x - along(self.lip(upper), x)).abs();
            if plan.dress.trap.is_some() {
                // Its lips stand upright.
                far *= 0.4;
            }
            let blunt = smooth(0.0, 2.0 * r, x - self.front(upper));
            if r > 1e-5 {
                let t = (1.0 - far / r).clamp(0.0, 1.0);
                lift -= r * (1.0 - (1.0 - t * t).sqrt()) * 0.9;
                lift +=
                    blunt * plan.crisp * full * r * (-((far - 1.1 * r) / (0.75 * r)).powi(2)).exp();
                lift -=
                    blunt * plan.crisp * 0.17 * r * (-((far - 2.7 * r) / (0.5 * r)).powi(2)).exp();
            }
        }
        let round = match plan.dress.trap {
            Some(_) if !upper => self.jowl(x, q.x),
            _ => q.y,
        };
        let mut z = (round * plan.thick(side) + lift * out.y).max(0.0);
        if plan.thins() {
            let end = self.ends(a);
            z *= 0.02 + 0.98 * smooth(end, end - 0.049, x);
        }
        if upper && plan.dress.trap.is_some() {
            // The snout is round, seen from above.
            let t = 1.0 - ((x - self.front(true)) / 0.075).clamp(0.0, 1.0);
            z *= (1.0 - t * t).max(0.0).sqrt();
        }
        vec3(x, q.x + lift * out.x * smooth(0.0, 0.03, x), z * side)
    }

    /// How far back the skin reaches. Where loose hide climbs onto the rays of
    /// the tail it ends in tongues, not along a line.
    #[must_use]
    pub fn ends(&self, a: f32) -> f32 {
        let end = self.plan.end();
        if self.plan.dress.trap.is_none() {
            return end;
        }
        let tongue = 0.5 + 0.5 * soft_noise(vec2(a * 17.0, 3.0));
        end - 0.024 * smooth(0.15, 0.85, tongue)
    }

    /// What a place of the skin hangs on, in a game.
    fn held(&self, x: f32, a: f32, side: f32, upper: bool) -> Held {
        let spine = spine_held(&JOINTS, x);
        if self.plan.dress.trap.is_none() {
            return spine;
        }
        let p = self.shut(x, a, side, upper);
        let jaw = if upper { 0.0 } else { self.swings(p) };
        // The sack of its throat and belly, soft in its middle and firm where
        // the tail begins; and the flank under and before the breast fin.
        let low = smooth(-0.02, -0.24, p.y);
        let belly = 0.90 * low * smooth(0.24, 0.42, x) * smooth(0.78, 0.55, x);
        let far = ((vec2(p.x, p.y) - vec2(0.55, -0.02)) / vec2(0.19, 0.17)).length();
        let gill = 0.90 * smooth(1.0, 0.1, far) * smooth(0.02, 0.12, p.z.abs());
        let gill = gill * (1.0 - belly);
        let bone = |k: usize| (JOINTS.len() + 2 + k) as u8;
        let flank = soft::GILLS + usize::from(side < 0.0);
        // No jaw reaches as far back as the second joint of the spine.
        let left = 1.0 - jaw;
        let (b, w) = spine;
        let mut by = [
            (b[0], w[0] * left * (1.0 - belly - gill)),
            (b[1], w[1] * left * (1.0 - belly - gill)),
            (bone(soft::BELLY), left * belly),
            (bone(flank), left * gill),
        ];
        if jaw > 0.0 {
            // Before that joint there is only the trunk.
            by[0].1 += by[1].1;
            by[1] = (bone(soft::JAW), jaw);
        }
        (by.map(|p| p.0), by.map(|p| p.1))
    }

    /// The skin within the mouth: `t` from the front back into the throat,
    /// `q` from the lip to the middle.
    #[must_use]
    pub fn inner(&self, t: f32, q: f32, side: f32, upper: bool) -> (Vec3, Vec3) {
        let c = self.corner();
        if let Some(trap) = self.plan.dress.trap {
            let lip = |t: f32| self.rim(t, side, upper);
            let e = lip(t);
            // From the middle of the jaw's front it runs back to the throat.
            let front = lip(0.0).truncate();
            let to = if upper {
                front + vec2(0.16, -0.03)
            } else {
                front.lerp(c, 0.55) + Vec2::from_angle(self.gape).rotate(vec2(-0.09, -0.05))
            };
            let mid = front.lerp(to, t).lerp(to.lerp(trap.throat, t), t);
            let k = smooth(0.0, 1.0, q);
            let p = e.truncate().lerp(mid, k);
            // The lining lies in fine wrinkles that run back to the throat.
            let at = vec2(
                t * 26.0 + 2.0 * q,
                q * 9.0 + side + if upper { 5.0 } else { 0.0 },
            );
            let own = crate::bony::soft_noise;
            let crease = |p: Vec2| 1.0 - 2.0 * own(p + 0.5 * own(p * 0.7)).abs();
            let wrinkle = 0.6 * crease(at) + 0.4 * crease(at * vec2(2.3, 2.0) + 9.0);
            let folds = 0.45 + 1.3 * wrinkle.max(0.0).powi(2);
            let p = p + 0.0050
                * wrinkle
                * smooth(0.0, 0.2, q)
                * (c - e.truncate()).perp().normalize_or(Vec2::Y);
            let deep = smooth(0.0, 0.7, q) * smooth(0.0, 0.8, t);
            let colour = trap.maw * folds * (1.0 - 0.75 * deep);
            return (
                p.extend(e.z * (1.0 - q) * (1.0 - 0.10 * (PI * q).sin())),
                colour,
            );
        }
        let from = self.front(upper).max(self.front(!upper)) + 0.0005;
        let x = from + (c.x * 1.45 + 0.02 - from) * t;
        let a = self.split(x, upper);
        let e = self.skin(x, a, side, upper);
        // Behind the corner it lies under the cheek.
        let under = smooth(c.x * 0.92, c.x * 1.08, x);
        let z = e.z * (1.0 - 0.25 * under) * (1.0 - q);
        let room = if upper {
            along(self.plan.back, x) - e.y
        } else {
            e.y - self.gaping(vec3(x, along(self.plan.belly, x), 0.0)).y
        };
        let deep = (0.55 * room).min(0.9 * e.z.abs()).max(0.0) * (1.0 - 0.9 * under);
        let mut y = deep * smooth(0.0, 0.65, q);
        let mut colour = vec3(0.42, 0.235, 0.205);
        if !upper {
            // The tongue.
            let on = smooth(0.42, 0.70, q) * smooth(0.10, 0.28, t);
            y -= on * deep * 0.55;
            colour = colour.lerp(vec3(0.50, 0.30, 0.27), on);
        }
        colour *= 1.0 - 0.93 * smooth(0.25, 0.85, t);
        let y = if upper { e.y + y } else { e.y - y };
        (vec3(e.x, y, z), colour)
    }

    /// The skin and bones between the jaws of an open mouth, if they close it
    /// at the sides: `t` from the front back to the corner, `q` from the upper
    /// lip down to the lower. With it how much of it is bone.
    #[must_use]
    pub fn curtain(&self, t: f32, q: f32, side: f32) -> Option<(Vec3, f32)> {
        let (reach, _) = self.plan.dress.jaw?;
        let c = self.corner().x;
        let from = self.front(true) + 0.02 * c;
        let lip = |x: f32, upper: bool| self.skin(x, self.split(x, upper), side, upper);
        let above = lip(from + (c - from) * t, true);
        let below = lip(c * (reach + (1.0 - reach) * t), false);
        let long = above.distance(below);
        // One blade makes its front edge; a broader one lies aslant behind it.
        let front = smooth(0.24, 0.16, t);
        let slant = t - 0.36 - 0.34 * q;
        let blade = smooth(0.17, 0.11, slant.abs());
        let bone = front.max(blade);
        let round = 1.0 - (t / 0.24).min(1.0) * 2.0;
        let lift = 0.040 * front * (1.0 - round * round).max(0.0).sqrt()
            + 0.055 * blade * (1.0 - (slant / 0.17).powi(2)).max(0.0).sqrt()
            + 0.05 * (PI * q).sin();
        let p = above.lerp(below, q) + Vec3::Z * side * long * lift;
        // Its front edge is bent a little forward.
        let bow = -0.05 * long * (PI * q).sin() * (1.0 - t);
        Some((p + Vec3::X * bow, bone))
    }

    /// Teeth that stand alone: root, middle and tip, with their thickness.
    #[must_use]
    pub fn teeth(&self) -> Vec<([Vec3; 3], f32)> {
        if let Teeth::Fangs(many, long) = self.plan.mouth.teeth {
            return self.fangs(many, long);
        }
        let (many, long, stout) = match self.plan.mouth.teeth {
            Teeth::Cones(many, long) => (many, long, 0.17),
            Teeth::Blades(many, long) => (many, long, 0.58),
            Teeth::Pegs(many, long) => (many, long, 0.27),
            _ => return Vec::new(),
        };
        // Closed lips hide them.
        let long = match self.plan.dress.skull {
            Some(_) => long * smooth(0.02, 0.09, self.gape),
            None => long,
        };
        if long <= 0.0 {
            return Vec::new();
        }
        let c = self.corner();
        let mut all = Vec::new();
        for (k, (side, upper)) in [(1.0f32, true), (1.0, false), (-1.0, true), (-1.0, false)]
            .into_iter()
            .enumerate()
        {
            let from = self.front(true).max(self.front(false)) + 0.03 * c.x;
            for i in 0..many {
                let own = |n: f32| hash(vec2(i as f32 * 3.1 + n, k as f32 + 0.5));
                let t = (i as f32 + 0.5 + 0.3 * (own(4.0) - 0.5)) / many as f32;
                let to = if matches!(self.plan.mouth.teeth, Teeth::Pegs(..)) {
                    0.52
                } else {
                    0.86
                };
                let x = from + (to * c.x - from) * t;
                let e = self.skin(x, self.split(x, upper), side, upper);
                let pegs = matches!(self.plan.mouth.teeth, Teeth::Pegs(..));
                let blades = matches!(self.plan.mouth.teeth, Teeth::Blades(..));
                let own_long = if blades {
                    0.9 + 0.2 * own(1.0)
                } else if pegs {
                    0.45 + 0.9 * own(1.0)
                } else {
                    0.7 + 0.6 * own(1.0)
                };
                let long = long * (1.0 - 0.45 * t) * own_long;
                let down = if upper { -1.0 } else { 1.0 };
                let root = vec3(e.x, e.y - 0.5 * long * down, e.z * 0.84);
                let lean = vec3(
                    if blades { 0.12 } else { 0.35 } * long,
                    0.0,
                    -0.12 * long * side,
                );
                all.push((
                    [
                        root,
                        root + vec3(0.0, 0.85 * long * down, 0.0) + lean * 0.3,
                        root + vec3(0.0, 1.55 * long * down, 0.0) + lean,
                    ],
                    stout * long,
                ));
            }
        }
        all
    }

    /// The edge of a jaw that opens like a trap, from its tip to the corner.
    #[must_use]
    pub fn rim(&self, t: f32, side: f32, upper: bool) -> Vec3 {
        let line = self.lip(upper);
        // The lower one starts at its highest place, over the chin.
        let top = (0..line.len())
            .max_by(|a, b| line[*a][1].total_cmp(&line[*b][1]))
            .filter(|_| !upper)
            .unwrap_or(0);
        let x = trail(&line[top..], t).x.min(self.corner().x - 1e-4);
        self.skin(x, self.split(x, upper), side, upper)
    }

    fn fangs(&self, many: u32, long: f32) -> Vec<([Vec3; 3], f32)> {
        let mut all = Vec::new();
        for (k, (side, upper)) in [(1.0f32, true), (1.0, false), (-1.0, true), (-1.0, false)]
            .into_iter()
            .enumerate()
        {
            for i in 0..many {
                let own = |n: f32| hash(vec2(i as f32 * 3.1 + n, k as f32 + 0.5));
                let t = (i as f32 + 0.6 + 0.6 * (own(4.0) - 0.5)) / many as f32;
                let t = 0.02 + 0.94 * t;
                let e = self.rim(t, side, upper);
                let run = (self.rim((t + 0.03).min(1.0), side, upper)
                    - self.rim((t - 0.03).max(0.0), side, upper))
                .truncate()
                .normalize_or(Vec2::NEG_Y);
                // Into the mouth, and those above lean down it.
                let into = if upper {
                    -run.perp() * 0.86 + run * 0.50
                } else {
                    run.perp()
                };
                // Every third is a great one, and small ones stand between.
                let great = if i % 3 == 1 {
                    0.52 + 0.58 * own(1.0)
                } else {
                    0.22 + 0.28 * own(2.0)
                };
                let long = long
                    * great
                    * if upper { 0.85 } else { 1.0 }
                    * (1.0 - 0.72 * smooth(0.55, 1.0, t));
                let root = vec3(e.x, e.y, e.z * if upper { 0.98 } else { 0.94 });
                let at = |v: f32| {
                    let bent = into * v + run * if upper { -0.20 } else { 0.22 } * v * v;
                    root + (bent * long).extend(-0.18 * long * side * v)
                };
                all.push(([at(-0.15), at(0.5), at(1.0)], 0.105 * long + 0.0012));
            }
        }
        all
    }

    /// Its sword, its spines and the rags of its skin.
    #[must_use]
    pub fn rods(&self) -> Vec<Rod> {
        let d = &self.plan.dress;
        let mut all = Vec::new();
        if d.bill[0] > 0.0 {
            // Its root lies in the head, so that the brow runs out into it.
            let mid =
                |x: f32| 0.55 * along(self.plan.back, x) + 0.45 * along(self.plan.mouth.cleft, x);
            let long = d.bill[0];
            let way = [
                vec3(0.100, mid(0.100) - 0.004, 0.0),
                vec3(0.020, mid(0.020), 0.0),
                vec3(-0.45 * long, mid(0.0) + 0.006 * long, 0.0),
                vec3(-long, mid(0.0) + 0.022 * long, 0.0),
            ];
            all.push(Rod {
                way,
                thick: d.bill[1],
                colour: d.bill_colour,
            });
        }
        for side in [1.0f32, -1.0] {
            // How the skin faces at a place.
            let out = |x: f32, a: f32| {
                let at = |x: f32, a: f32| self.skin(x, a, side, a > self.split(x, true));
                let (dx, da) = (
                    at(x + 0.004, a) - at(x - 0.004, a),
                    at(x, a + 0.01) - at(x, a - 0.01),
                );
                let n = dx.cross(da).normalize_or(Vec3::Z);
                (at(x, a), if n.z * side < 0.0 { -n } else { n })
            };
            for f in d.flaps {
                let (p, _) = out(
                    f.at[0],
                    self.plan.height_at(f.at[0], f.at[1]).clamp(0.03, 0.97),
                );
                let way = (Vec3::from(f.way) * vec3(1.0, 1.0, side)).normalize() * f.long;
                let droop = vec3(0.35, -0.10, 0.0) * f.long;
                let way = [-0.10f32, 0.3, 0.65, 1.0].map(|t| p + way * t + droop * t * t);
                all.push(Rod {
                    way,
                    thick: f.thick,
                    colour: f.colour,
                });
            }
            let Some(k) = d.quills else { continue };
            for i in 0..k.many {
                // Spread evenly, without rows.
                let n = i as f32 + 0.5;
                let x = 0.175 + 0.735 * (n * 0.754_877_7).fract();
                let a = 0.035 + 0.93 * (n * 0.569_840_3).fract();
                let (p, n) = out(x, a);
                let near = |q: Vec2, r: f32| vec2(p.x, p.y).distance(q) < r;
                let arm = self.plan.fins.iter().any(|f| match f.seat {
                    Seat::Breast { at, base, .. } => near(at, 0.75 * base),
                    _ => false,
                });
                if arm || near(self.plan.eye.at, 1.6 * self.plan.eye.open) {
                    continue;
                }
                let own = hash(vec2(i as f32, 3.0));
                let long = k.long * (0.75 + 0.5 * own) * (1.0 - 0.45 * smooth(0.55, 0.92, x));
                let lie = (n * 0.34 + Vec3::X).normalize() * long;
                let way = [-0.12f32, 0.3, 0.65, 1.0].map(|t| p + lie * t + n * 0.10 * long * t * t);
                all.push(Rod {
                    way,
                    thick: k.thick * (0.8 + 0.4 * own),
                    colour: k.colour,
                });
            }
        }
        all
    }

    /// The beak of a parrotfish: `u` from the front to the side, `v` from the
    /// gum to the edge and round it.
    #[must_use]
    pub fn beak(&self, u: f32, v: f32, side: f32, upper: bool) -> Option<Vec3> {
        let Teeth::Beak(high) = self.plan.mouth.teeth else {
            return None;
        };
        let c = self.corner();
        let from = self.front(upper).max(self.front(!upper));
        // Round the front first, but for a slit in the middle, then back.
        let (round, u) = ((u / 0.3).min(1.0), ((u - 0.3) / 0.7).max(0.0));
        let x = from + (0.80 * c.x - from) * u;
        let mut e = self.skin(x, self.split(x, upper), side, upper);
        let f = 0.5 * PI * (0.03 + 0.97 * round);
        e.x -= 0.35 * e.z.abs() * f.cos();
        e.z *= f.sin();
        let down = if upper { -1.0 } else { 1.0 };
        let high = high * (1.0 - 0.72 * u * u);
        // Up the outer face, over the edge, back inside.
        let (h, inward) = if v < 0.75 {
            let t = v / 0.75;
            (-0.8 + 1.8 * t, 0.10 * t * t)
        } else {
            let t = (v - 0.75) / 0.25;
            (1.0 - 0.7 * t * t, 0.10 + 0.35 * t)
        };
        let tooth = 0.025 * ((u + 0.4 * round) * 60.0).sin() * smooth(0.5, 1.0, h);
        // It juts a little before the lips in front.
        let out = 0.30 * high * (1.0 - u).powi(2) * smooth(-0.8, 0.4, h) * (1.0 - inward);
        Some(vec3(
            e.x - out + 0.6 * high * inward,
            e.y + down * high * (h + tooth),
            (e.z.abs() * (1.0 - 0.10 * round) - 0.5 * high * inward).max(0.0) * side,
        ))
    }

    /// Middle, look and radius of the eyes, left and right: the ball that
    /// carries the clear front.
    #[must_use]
    pub fn eyes(&self) -> [(Vec3, Vec3, f32); 2] {
        let eye = &self.plan.eye;
        let r = eye.open * 1.14;
        let flat = self.plan.dress.flat;
        // Both of a flatfish look out of its left side.
        let other = flat.map_or((eye.at, -1.0f32), |f| (f.eye, 1.0));

        [(eye.at, 1.0f32), other].map(|(place, side)| {
            let a = self.plan.height_at(place.x, place.y);
            let at = |dx: f32, da: f32| {
                let q = self.plan.flat(place.x + dx, a + da);
                vec3(place.x + dx, q.x, q.y * side)
            };
            let n = (at(0.01, 0.0) - at(-0.01, 0.0))
                .cross(at(0.0, 0.02) - at(0.0, -0.02))
                .normalize()
                * side;
            // It looks out to its side, and a little less aslant than the
            // skin round it.
            let gaze = if let Some(f) = flat {
                // The way the hill slopes there.
                let e = 0.0015;
                let up = |d: Vec2| f.hill(place + d, 0.0) - f.hill(place - d, 0.0);
                let slope = vec2(up(Vec2::X * e), up(Vec2::Y * e)) / (2.0 * e);
                (n - slope.clamp_length_max(1.3).extend(0.0)).normalize()
            } else {
                (n + Vec3::Z * side * 0.6).normalize()
            };
            let sunk = (r * r - eye.open * eye.open).sqrt() - eye.bulge * eye.open;
            let moved = flat.filter(|_| place != eye.at);
            let sunk = sunk + moved.map_or(0.0, |f| f.sunk * eye.open);
            let hill = flat.map_or(0.0, |f| f.hill(place, 0.0));
            (at(0.0, 0.0) + n * hill - gaze * sunk, gaze, r)
        })
    }

    /// The small fins behind the others.
    #[must_use]
    pub fn finlets(&self) -> Vec<Finlet> {
        let Some(f) = self.plan.finlets else {
            return Vec::new();
        };
        let mut all = Vec::new();
        for ((many, a, b), line, up) in [
            (f.above, self.plan.back, 1.0f32),
            (f.below, self.plan.belly, -1.0),
        ] {
            for i in 0..many {
                let t = i as f32 / (many - 1).max(1) as f32;
                let x = a + (b - a) * t;
                let long = (b - a) / many as f32 * 0.62;
                let high = f.high * (1.0 - 0.45 * t);
                all.push([
                    vec3(x, along(line, x) - 0.003 * up, 0.0),
                    vec3(x + long, along(line, x + long) - 0.003 * up, 0.0),
                    vec3(x + long * 1.25, along(line, x + long) + high * up, 0.0),
                ]);
            }
        }
        all
    }
}

impl Fin {
    /// Is it one of a pair?
    #[must_use]
    pub fn paired(&self) -> bool {
        matches!(self.seat, Seat::Pelvic(..) | Seat::Breast { .. })
    }

    fn frame(&self, plan: &Plan, side: f32) -> Option<(Vec3, Vec3, Vec3)> {
        let Seat::Breast {
            at,
            off,
            hang,
            twist,
            ..
        } = self.seat
        else {
            return None;
        };
        let a = plan.height_at(at.x, at.y);
        let hinge = vec3(
            at.x,
            at.y,
            side * (plan.flat(at.x, a).y * plan.thick(side) - 0.004),
        );
        let along = vec3(
            off.cos() * hang.cos(),
            -hang.sin(),
            side * off.sin() * hang.cos(),
        );
        let up = (Vec3::Y - along * along.y).normalize_or(Vec3::X);
        let up = Quat::from_axis_angle(along, side * twist) * up;
        Some((hinge, along, up))
    }

    /// Which way it is flat.
    #[must_use]
    pub fn out(&self, plan: &Plan, side: f32) -> Vec3 {
        match self.frame(plan, side) {
            Some((_, along, up)) => along.cross(up) * side,
            None => Vec3::Z * if self.paired() { side } else { 1.0 },
        }
    }

    /// A place on it, `u` from the first ray to the last and `v` out to its
    /// rim, and how much of it is ray.
    #[must_use]
    pub fn at(&self, plan: &Plan, u: f32, v: f32, side: f32) -> (Vec3, f32) {
        let k = u * self.rays;
        let spine = smooth(self.spines + 0.4, self.spines - 0.4, k);
        let mut between = (k - k.floor() - 0.5).abs() * 2.0;
        if plan.dress.trap.is_some() {
            // It hangs there in round bays.
            between = 1.0 - (1.0 - between * between) * (0.35 + 1.1 * hash(vec2(k.floor(), 5.0)));
        }
        // Skin hangs between the tips of spines and frays between soft rays.
        let mut frayed = 0.005 + 0.012 * hash(vec2(k.floor(), 7.0));
        if self.seat == Seat::Tail && plan.dress.fleshy > 0.0 {
            // Threads end there, each by itself.
            let thread = (u * self.rays * 5.0).floor();
            frayed = 0.35 * frayed + 0.016 * hash(vec2(thread, 3.0));
        } else if self.seat == Seat::Tail && self.rays >= 1.0 {
            let thread = (u * self.rays * 4.0).floor();
            frayed = 0.7 * frayed + 0.010 * hash(vec2(thread, 3.0));
        }
        // The long fins of a flatfish are combs: each ray stands out on its
        // own, and skin hangs from it back to the next.
        let comb =
            plan.dress.flat.is_some() && matches!(self.seat, Seat::Back(..) | Seat::Belly(..));
        let behind = k - k.floor();
        let grown = smooth(0.02, 0.22, u);
        let hang = 0.13 * grown * smooth(0.20, 1.0, behind) * smooth(1.0, 0.985, behind);
        let v = v * (1.0 - (1.0 - between) * (self.cut * spine + frayed * (1.0 - spine)));
        let v = if comb { v * (1.0 - hang) } else { v };
        let flat = |p: Vec2| vec3(p.x, p.y, 0.0);
        // Its rays stand closest at both ends.
        let u = if comb { spread(u) } else { u };
        let rim = trail(self.rim, u);
        let (root, tip) = match self.seat {
            Seat::Back(a, b) => {
                let x = a + (b - a) * u;
                (vec3(x, along(plan.back, x) - 0.008, 0.0), flat(rim))
            }
            Seat::Belly(a, b) => {
                let x = a + (b - a) * u;
                (vec3(x, along(plan.belly, x) + 0.008, 0.0), flat(rim))
            }
            Seat::Tail => {
                let s = 2.0 * u - 1.0;
                // Rooted along a curve, further back at the middle.
                let x = 1.004 - 0.028 * s * s;
                let (top, low) = (along(plan.back, x), along(plan.belly, x));
                (
                    vec3(x, top + (low - top) * (0.03 + 0.94 * u), 0.0),
                    flat(rim),
                )
            }
            Seat::Pelvic(a, b, spread) => {
                let x = a + (b - a) * u;
                let (low, z) = (along(plan.belly, x), 0.30 * along(plan.wide, a));
                let z = z * (1.0 - 0.4 * u);
                let down = (along(plan.belly, a) - rim.y).max(0.0);
                (
                    vec3(x, low + 0.010, side * z),
                    vec3(rim.x, rim.y, side * (z + spread * down)),
                )
            }
            Seat::Breast { base, .. } => {
                let (hinge, along, up) = self.frame(plan, side).expect("it is a breast fin");
                let put = |p: Vec2| hinge + along * p.x + up * p.y;
                (put(vec2(0.0, -base * u)), put(rim))
            }
        };
        // Rays: round ribs that fork further out, and once more.
        let rib = |k: f32, w: f32| (-((k - k.round()) / w).powi(2)).exp();
        let soft = 1.0 - spine;
        let (one, two) = (smooth(0.34, 0.50, v) * soft, smooth(0.66, 0.80, v) * soft);
        let (one, two) = if comb { (0.0, 0.0) } else { (one, two) };
        let ray = (rib(k, 0.16 - 0.05 * v) * (1.0 - one) + rib(k * 2.0 + 0.5, 0.21) * one)
            * (1.0 - two)
            + rib(k * 4.0 + 0.5, 0.27) * two;
        let long = root.distance(tip);
        let ahead = match self.seat {
            Seat::Tail => vec3(-0.25, 1.0 - 2.0 * u, 0.0),
            Seat::Breast { .. } => {
                let (_, _, up) = self.frame(plan, side).expect("it is a breast fin");
                up * (1.0 - 1.2 * u)
            }
            _ => Vec3::NEG_X * (1.0 - 0.7 * u),
        };
        let mut bend = ahead * (self.bow * long * 4.0 * v * (1.0 - v));
        if comb {
            // Its tips hook back.
            bend.x += 0.022 * grown * v.powi(7);
        }
        if self.seat == Seat::Tail {
            // Its edges hollow out near the body and swell further out.
            bend.y -= (1.0 - 2.0 * u) * plan.dress.fleshy * 0.016 * (v * TAU).sin();
        }
        let sway = self.wave.x * v * v * (u * self.wave.y + 1.6 * v).sin();
        let arm = if matches!(self.seat, Seat::Breast { .. }) {
            plan.dress.arm
        } else {
            0.0
        };
        // Its bones lie deep in the arm.
        let ray = if arm > 0.0 {
            ray * smooth(0.85 * arm, 1.35 * arm, v)
        } else {
            ray
        };
        let plump = if arm > 0.0 {
            0.024 * smooth(1.5 * arm, 0.4 * arm, v) * (PI * u.clamp(0.0, 1.0)).sin().max(0.0).sqrt()
        } else {
            0.0
        };
        let flesh = if self.seat == Seat::Tail {
            plan.dress.fleshy
        } else {
            0.0
        };
        // The rays of a tail come out of the skin little by little.
        let sunk = if self.seat == Seat::Tail && plan.dress.fleshy == 0.0 {
            0.62 * smooth(0.02, 0.38, v)
        } else {
            1.0
        };
        let thick = 0.0045
            * sunk
            * long
            * (1.0 - flesh * smooth(1.05, 0.55, v))
            * ray
            * (1.0 - 0.8 * v)
            * (1.0 + 0.8 * spine);
        let joint = 0.0005 * long * ray * (v * 150.0).sin() * smooth(0.2, 0.5, v) * soft;
        let out = self.out(plan, side);
        (
            root.lerp(tip, v) + bend + out * (sway + thick + joint + plump),
            ray,
        )
    }
}

/// Where along a long fin of a flatfish the ray at a share `u` of them stands.
pub(super) fn spread(u: f32) -> f32 {
    u - 0.5 * (TAU * u).sin() / TAU
}

fn lone(b: usize) -> Held {
    ([b as u8, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
}

/// How finely a body for a game is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Near {
    /// For one close by: some 60,000 triangles.
    Close,
    /// For a school a few metres off: some 6,000.
    School,
    /// For hundreds in the blue: under 1,000.
    Far,
}

impl Plan {
    /// How thick this side is against the other.
    fn thick(&self, side: f32) -> f32 {
        self.dress
            .flat
            .map_or(1.0, |f| if side < 0.0 { f.under } else { 1.0 })
    }

    /// From the plan into the space of a game: ahead is +z, left +x.
    fn set(&self, p: Vec3) -> Vec3 {
        vec3(p.z, p.y, JOINTS[0] - p.x) * self.long
    }

    fn bones(&self) -> Vec<Vec3> {
        let mut all: Vec<Vec3> = JOINTS
            .iter()
            .map(|&x| {
                self.set(vec3(
                    x,
                    0.5 * (along(self.back, x) + along(self.belly, x)),
                    0.0,
                ))
            })
            .collect();
        let at = self.fins.iter().find_map(|f| match f.seat {
            Seat::Breast { at, .. } => Some(at),
            _ => None,
        });
        let at = at.unwrap_or(vec2(0.3, 0.0));
        let z = self.flat(at.x, self.height_at(at.x, at.y)).y;
        all.extend([1.0, -1.0].map(|s| self.set(vec3(at.x, at.y, s * z))));
        if self.dress.trap.is_some() {
            all.extend(self.soft_bones());
        }
        all
    }

    /// Where the bones of its soft parts start, in the order of [`soft`].
    fn soft_bones(&self) -> [Vec3; soft::ALL] {
        let c = self.mouth.cleft[self.mouth.cleft.len() - 1];
        let mut all = [vec3(0.50, -0.20, 0.0); soft::ALL];
        all[soft::JAW] = vec3(c[0], c[1], 0.0);
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            all[soft::GILLS + i] = vec3(0.55, -0.02, 0.15 * side);
        }
        for f in self.fins {
            // Halfway out, in its middle.
            for side in [1.0, -1.0] {
                if let Some(k) = self.tip(f, side) {
                    all[k - JOINTS.len() - 2] = f.at(self, 0.5, 0.45, side).0;
                }
            }
        }
        if let Some(lure) = self.dress.lure {
            all[soft::LURE] = trail(&lure.way, 0.0).extend(0.0);
            all[soft::LURE + 1] = trail(&lure.way, 0.45).extend(0.0);
        }
        all.map(|p| self.set(p))
    }

    /// The bone of the outer half of a fin, if it has one of its own.
    fn tip(&self, f: &Fin, side: f32) -> Option<usize> {
        self.dress.trap?;
        let k = match f.seat {
            Seat::Breast { .. } => soft::FINS + usize::from(side < 0.0),
            Seat::Tail => soft::TAIL,
            Seat::Back(..) => soft::BACK,
            _ => return None,
        };
        Some(JOINTS.len() + 2 + k)
    }

    /// The body of one for a game, in metres. Draw both sides.
    #[must_use]
    pub fn grow(&'static self, near: Near) -> Body {
        let hide = Hide::new(self);
        let mut c = Clay::default();
        let (rows, across) = match near {
            // Folds need a finer net, most of all on the head.
            Near::Close if self.dress.folds.is_some() => (240, 72),
            Near::Close => (170usize, 44usize),
            Near::School => (44, 11),
            Near::Far => (15, 4),
        };
        let gather = if self.dress.folds.is_some() {
            2.0
        } else {
            1.35
        };
        let taps = match near {
            Near::Close => 5usize,
            _ => 7,
        };
        let under = self.dress.flat.map(|_| Hide::under(self));
        for side in [1.0f32, -1.0] {
            let look = under.as_ref().filter(|_| side < 0.0).unwrap_or(&hide);
            for upper in [true, false] {
                let from = hide.front(upper);
                let spot = |k: usize| {
                    let (i, j) = (k % (across + 1), k / (across + 1));
                    let v = (i as f32 / across as f32).powf(1.25);
                    let up = |s: f32| {
                        if upper {
                            s + (1.0 - s) * v
                        } else {
                            s * (1.0 - v)
                        }
                    };
                    let end = hide.ends(up(hide.split(self.end(), upper)));
                    let x = from + (end - from) * (j as f32 / rows as f32).powf(gather);
                    let s = hide.split(x, upper);
                    (x, up(s))
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(across + 1) * (rows + 1))
                    .map(|k| {
                        let (x, a) = spot(k);
                        // A corner takes the mean of the skin about it.
                        let (mut dx, da) = (0.9 / rows as f32, 0.45 / across as f32);
                        if self.dress.folds.is_some() {
                            dx = 1.4 * x.max(0.0004).sqrt() / rows as f32;
                        }
                        let mut colour = Vec3::ZERO;
                        for i in 0..taps * taps {
                            let at = |n: usize| (n as f32 + 0.5) / taps as f32 - 0.5;
                            let t = look.look_as(
                                (x + dx * at(i % taps)).clamp(0.0, self.end()),
                                (a + da * at(i / taps)).clamp(0.0, 1.0),
                                self.dress.folds.is_some(),
                            );
                            colour += t.0.colour;
                        }
                        let p = hide.skin(x, a, side, upper);
                        (self.set(p), colour / (taps * taps) as f32)
                    })
                    .collect();
                let out = |k: usize| {
                    let (x, a) = spot(k);
                    let f = (a - 0.5) * PI;
                    vec3(side * (f.cos() + 0.001), f.sin(), smooth(0.03, 0.0, x)).normalize()
                };
                let shiny = hide.look(0.5, 0.45).0;
                let rough = shiny.rough * (1.0 - 0.3 * shiny.silver);
                c.sheet(across, rows, &grid, out, [rough, 0.0], |k| {
                    let (x, a) = spot(k);
                    hide.held(x, a, side, upper)
                });
                if near == Near::Close {
                    let grid: Vec<(Vec3, Vec3)> = (0..13 * 11)
                        .map(|k| {
                            let (t, q) = ((k % 13) as f32 / 12.0, (k / 13) as f32 / 10.0);
                            let (p, colour) = hide.inner(t, q, side, upper);
                            // No sky reaches in there.
                            (self.set(p), colour * (1.0 - 0.72 * smooth(0.02, 0.45, q)))
                        })
                        .collect();
                    let to = if upper { Vec3::NEG_Y } else { Vec3::Y };
                    c.sheet(
                        12,
                        10,
                        &grid,
                        |_| to,
                        [0.22, 0.0],
                        |k| {
                            if upper || self.dress.trap.is_none() {
                                return lone(0);
                            }
                            // The floor of the mouth goes with the jaw, down to
                            // the throat.
                            let (t, q) = ((k % 13) as f32 / 12.0, (k / 13) as f32 / 10.0);
                            let jaw = 1.0 - smooth(0.4, 1.0, t) * smooth(0.0, 0.2, q);
                            let bone = (JOINTS.len() + 2 + soft::JAW) as u8;
                            ([0, bone, 0, 0], [1.0 - jaw, jaw, 0.0, 0.0])
                        },
                    );
                    let white = vec3(0.70, 0.68, 0.58);
                    if hide.beak(0.0, 0.0, side, upper).is_some() {
                        let grid: Vec<(Vec3, Vec3)> = (0..17 * 9)
                            .filter_map(|k| {
                                let (u, v) = ((k % 17) as f32 / 16.0, (k / 17) as f32 / 8.0);
                                hide.beak(u, v, side, upper).map(|p| (self.set(p), white))
                            })
                            .collect();
                        let to = vec3(side, 0.0, 0.6).normalize();
                        c.sheet(16, 8, &grid, |_| to, [0.25, 0.0], |_| lone(0));
                    }
                }
            }
        }
        if near == Near::Close {
            let start = c.count();
            let pegs = matches!(self.mouth.teeth, Teeth::Pegs(..));
            let many = hide.teeth().len() / 4;
            for (k, (way, thick)) in hide.teeth().into_iter().enumerate() {
                let first = c.count();
                c.tube(
                    &way.map(|p| self.set(p)),
                    |t| {
                        thick
                            * self.long
                            * (1.0
                                - if pegs {
                                    0.42 * t + 0.3 * t * t
                                } else {
                                    0.9 * t
                                })
                    },
                    if self.dress.trap.is_some() {
                        vec3(0.80, 0.78, 0.82)
                    } else if pegs {
                        vec3(0.42, 0.27, 0.15)
                    } else {
                        vec3(0.62, 0.60, 0.52)
                    },
                );
                // By turns those above and those below, on each side.
                let below = self.dress.trap.is_some() && k / many % 2 == 1;
                let jaw = JOINTS.len() + 2 + soft::JAW;
                c.hold(first, |_| lone(if below { jaw } else { 0 }));
            }
            for v in &mut c.body.vertices[start..] {
                v.rough = 0.20;
            }
        }
        for rod in hide.rods() {
            if near == Near::Far && rod.thick < 0.01 {
                continue;
            }
            let start = c.count();
            let thick = |t: f32| rod.thick * self.long * (1.0 - 0.9 * t);
            c.tube(&rod.way.map(|p| self.set(p)), thick, rod.colour);
            c.hold(start, |_| spine_held(&JOINTS, rod.way[0].x));
        }
        if let Some(lure) = self.dress.lure {
            let start = c.count();
            let rows = if near == Near::Close { 28 } else { 6 };
            let way: Vec<Vec3> = (0..=rows)
                .map(|k| trail(&lure.way, k as f32 / rows as f32).extend(0.0))
                .map(|p| self.set(p))
                .collect();
            let tip = way[rows];
            c.tube(&way, |t| lure.round(t) * self.long, Vec3::ONE);
            let bone = (JOINTS.len() + 2 + soft::LURE) as u8;
            c.hold(start, |p| {
                let t = (p - way[0]).length() / tip.distance(way[0]);
                let w = smooth(0.25, 0.80, t);
                ([bone, bone + 1, 0, 0], [1.0 - w, w, 0.0, 0.0])
            });
            for v in &mut c.body.vertices[start..] {
                let far = v.pos.distance(tip) / tip.distance(way[0]);
                v.colour = Lure::colour(far);
            }
        }
        self.grow_fins(&hide, near, &mut c);
        for (at, look, r) in hide.eyes() {
            let n = match near {
                Near::Close => 20usize,
                Near::School => 8,
                Near::Far => 4,
            };
            let look = (self.set(look) - self.set(Vec3::ZERO)).normalize();
            let e = look.cross(Vec3::Y).normalize();
            let up = e.cross(look);
            let ringed = eye_colours(self);
            let ball = |k: usize| {
                let turn = (k % (n + 1)) as f32 / n as f32 * TAU;
                let far = (k / (n + 1)) as f32 / (n / 2) as f32;
                let (rho, deep) = (far * 1.25).sin_cos();
                let d = look * deep + (e * turn.cos() + up * turn.sin()) * rho;
                let open = far * 1.25 / 1.07;
                let colour = if open < 0.50 {
                    Vec3::splat(0.004)
                } else {
                    ringed[usize::from(open > 0.78)]
                };
                (self.set(at) + d * r * self.long, colour)
            };
            let grid: Vec<(Vec3, Vec3)> = (0..(n + 1) * (n / 2 + 1)).map(ball).collect();
            let mid = self.set(at);
            let out = |k: usize| (grid[k].0 - mid).normalize_or(look);
            let first = c.body.indices.len();
            c.sheet(n, n / 2, &grid, out, [0.05, 0.0], |_| lone(0));
            // Whoever draws eyes puts a real one here.
            c.body.eyes.push(Eyeball {
                who: self.eye.kind,
                bone: 0,
                at: mid,
                gaze: look,
                up,
                radius: r * self.long,
                indices: first..c.body.indices.len(),
            });
        }
        c.done(&self.bones())
    }

    fn grow_fins(&'static self, hide: &Hide, near: Near, c: &mut Clay) {
        for f in self.fins {
            let sides: &[f32] = if f.paired() { &[1.0, -1.0] } else { &[1.0] };
            let (nu, nv) = match near {
                // A fatty fin has no rays, but it has a shape.
                Near::Close => (((f.rays * 5.0) as usize).max(8), 12usize),
                Near::School => ((f.rays as usize).clamp(6, 14), 4),
                Near::Far => (3, 1),
            };
            for &side in sides {
                let spot = |k: usize| {
                    (
                        (k % (nu + 1)) as f32 / nu as f32,
                        (k / (nu + 1)) as f32 / nv as f32,
                    )
                };
                let grid: Vec<(Vec3, Vec3)> = (0..(nu + 1) * (nv + 1))
                    .map(|k| {
                        let (u, v) = spot(k);
                        let (p, ray) = f.at(self, u, v, side);
                        (self.set(p), hide.film(f, u, v, ray).colour)
                    })
                    .collect();
                let out = f.out(self, side);
                let out = (self.set(out) - self.set(Vec3::ZERO)).normalize();
                let breast = matches!(f.seat, Seat::Breast { .. });
                c.sheet(
                    nu,
                    nv,
                    &grid,
                    |_| out,
                    [0.38, -1.0],
                    |k| {
                        let (b, w) = if breast {
                            lone(JOINTS.len() + usize::from(side < 0.0))
                        } else {
                            spine_held(&JOINTS, JOINTS[0] - grid[k].0.z / self.long)
                        };
                        let Some(tip) = self.tip(f, side) else {
                            return (b, w);
                        };
                        // Its rays are soft towards their ends.
                        let t = smooth(0.30, 1.0, spot(k).1);
                        let left = 1.0 - t;
                        (
                            [b[0], b[1], tip as u8, 0],
                            [w[0] * left, w[1] * left, t, 0.0],
                        )
                    },
                );
            }
        }
        if near == Near::Far {
            return;
        }
        for [a, b, tip] in hide.finlets() {
            let colour = self.finlets.map_or(Vec3::ONE, |f| f.colour);
            let grid = [a, b, tip, tip].map(|p| (self.set(p), colour));
            c.sheet(
                1,
                1,
                &grid,
                |_| Vec3::X,
                [0.4, -1.0],
                |_| spine_held(&JOINTS, a.x),
            );
        }
    }

    /// One that swims, for a game.
    #[must_use]
    pub fn swimmer(&self, at: Vec3, yaw: f32, time: f32) -> Swimmer {
        let rest = self.bones().into_iter().map(|p| p * 0.001).collect();
        // In lengths from the snout to the end of the tail fin.
        let tip = self.fins.iter().filter(|f| f.seat == Seat::Tail);
        let tip = tip.flat_map(|f| f.rim).map(|p| p[0]).fold(1.0, f32::max);
        let spine = JOINTS.map(|x| x / tip);
        let long = self.long * 0.001 * tip;
        Swimmer::new(self.stroke, rest, at, yaw, time)
            .by(super::ways::of(self), long, &spine)
            .gaping(self.mouth.gape)
    }
}

/// Two rings of colour of the iris, for a body of a game.
fn eye_colours(plan: &Plan) -> [Vec3; 2] {
    let (inner, outer) = plan.eye.kind.rings();
    [inner, outer]
}

#[cfg(test)]
mod tests {
    use super::super::ALL;
    use super::*;

    #[test]
    fn they_are_whole_and_swim() {
        // All at once, each on a thread of its own.
        std::thread::scope(|s| {
            for plan in ALL {
                s.spawn(move || whole_and_swims(plan));
            }
        });
    }

    fn whole_and_swims(plan: &'static Plan) {
        println!("{}", plan.name);
        for near in [Near::Close, Near::School, Near::Far] {
            let body = plan.grow(near);
            let pose = plan.swimmer(Vec3::ZERO, 0.0, 0.0).pose();
            // The thread of a back fin may trail behind the tail.
            let rims = plan.fins.iter().filter(|f| !f.paired()).flat_map(|f| f.rim);
            let end = rims.map(|p| p[0]).fold(1.0, f32::max) + plan.dress.bill[0];
            crate::swim::look_over(&body, &pose, end * plan.long * 0.001);
        }
        let wide = 10.0 * plan.long * 0.001 * (plan.stroke.fast / plan.stroke.turn).max(1.0);
        crate::swim::try_out(plan.swimmer(vec3(1.0, 0.0, 1.0), 2.0, 0.3), wide);
    }

    #[test]
    fn nothing_jerks() {
        for name in ["halibut", "anglerfish"] {
            let plan = super::super::called(name).unwrap();
            let mut one = plan.swimmer(Vec3::ZERO, 0.0, 0.3);
            let long = 0.001 * plan.long;
            crate::swim::no_jerks(name, long, 1.5, |dt, place, hurry| {
                one.step(dt, place, hurry);
                (one.at, one.pose())
            });
        }
    }

    #[test]
    fn their_lips_meet() {
        for plan in ALL {
            let hide = Hide::new(plan);
            let c = plan.mouth.cleft[plan.mouth.cleft.len() - 1];
            for i in 0..=20 {
                // Behind the corner both halves are one skin.
                let x = c[0] + (1.0 - c[0]) * i as f32 / 20.0;
                let [a, b] = [true, false].map(|up| hide.skin(x, hide.split(x, up), 1.0, up));
                assert!(a.distance(b) < 0.002, "{} at {x}: {a} {b}", plan.name);
            }
        }
    }
}
