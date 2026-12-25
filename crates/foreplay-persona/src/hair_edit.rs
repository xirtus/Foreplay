// SPDX-License-Identifier: MPL-2.0
//! What somebody changed about a haircut: dials that turn any cut longer, fuller or
//! curlier, and places on the head that were cut, combed or dyed by hand.
//!
//! Every place is a point of the mean head in centimetres, so an edited cut
//! fits every other head too.

use std::sync::Arc;

use bevy_math::Vec3;

use crate::haircut::{CutPlan, Fade};
use crate::scalp_hair::above_hairline;

fn smooth01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What a hand did at one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Work {
    /// The hair there is this many times as long.
    Length(f32),
    /// It was cut off this many centimetres (of the mean head) from the skin.
    Cut(f32),
    /// It lies this way.
    Comb(Vec3),
    Dye(Dye),
}

/// Colour on a stretch of hair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dye {
    /// Linear.
    pub colour: Vec3,
    /// 0 .. 1.
    pub how: f32,
    /// Where it begins and ends, as centimetres of the mean head straight from the root.
    pub from: f32,
    pub to: f32,
}

impl Dye {
    /// How much of the colour there is `at` centimetres from the root.
    #[must_use]
    pub fn at(&self, at: f32) -> f32 {
        const SOFT: f32 = 1.2;
        self.how * smooth01((at - self.from) / SOFT + 1.0) * smooth01((self.to - at) / SOFT + 1.0)
    }
}

/// One place on the head and what was done to the hair that grows there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Touch {
    pub at: Vec3,
    /// Centimetres to where nothing is changed any more.
    pub reach: f32,
    pub work: Work,
}

impl Touch {
    /// How much of it a root at `q` gets, 0 .. 1.
    fn share(&self, q: Vec3) -> f32 {
        smooth01((1.0 - self.at.distance(q) / self.reach.max(0.1)) * 1.6)
    }
}

/// More places than this are no longer kept apart in one head of hair.
pub const MOST_TOUCHES: usize = 900;

/// Adds one touch to work done by hand. Touches from `stroke` on belong to the
/// same stroke of the mouse: going over a spot twice in one stroke is the same as
/// once. False when there is no room for more.
pub fn touch(all: &mut Vec<Touch>, stroke: usize, new: Touch) -> bool {
    let near = |t: &Touch| t.at.distance(new.at) < 0.4 * new.reach.min(t.reach) && (t.reach / new.reach - 1.0).abs() < 0.3;
    let stroke = stroke.min(all.len());
    for t in all[stroke..].iter_mut().filter(|t| near(t)) {
        t.work = match (t.work, new.work) {
            (Work::Cut(a), Work::Cut(b)) => Work::Cut(a.min(b)),
            (Work::Length(a), Work::Length(_)) => Work::Length(a),
            (Work::Comb(_), Work::Comb(b)) => Work::Comb(b),
            // Going on along the hair makes the stretch longer.
            (Work::Dye(a), Work::Dye(b)) if a.colour == b.colour && b.from <= a.to + 1.0 && a.from <= b.to + 1.0 => {
                Work::Dye(Dye { from: a.from.min(b.from), to: a.to.max(b.to), ..b })
            }
            _ => continue,
        };
        return true;
    }
    // Scissors do nothing where the hair was shorter already.
    if let Work::Cut(b) = new.work
        && all.iter().any(|t| near(t) && matches!(t.work, Work::Cut(a) if a <= b))
        && !all.iter().any(|t| near(t) && matches!(t.work, Work::Length(_)))
    {
        return true;
    }
    // Under full dye, once cut shorter or combed again, what was there before is gone.
    let covers = |t: &Touch| {
        near(t)
            && match (t.work, new.work) {
                (Work::Comb(_), Work::Comb(_)) => true,
                (Work::Cut(a), Work::Cut(b)) => b < a,
                (Work::Dye(a), Work::Dye(b)) => b.how > 0.99 && b.from <= a.from && b.to >= a.to,
                _ => false,
            }
    };
    let mut i = 0;
    all.retain(|t| {
        i += 1;
        i > stroke || !covers(t)
    });
    if all.len() >= MOST_TOUCHES {
        return false;
    }
    all.push(new);
    true
}

/// The same touch on the other side of the head.
#[must_use]
pub fn mirrored(t: Touch) -> Touch {
    let flip = Vec3::new(-1.0, 1.0, 1.0);
    let work = match t.work {
        Work::Comb(way) => Work::Comb(way * flip),
        w => w,
    };
    Touch { at: t.at * flip, work, ..t }
}

impl std::fmt::Display for Touch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (name, v) = match self.work {
            Work::Length(by) => ("grow", vec![by]),
            Work::Cut(at) => ("cut", vec![at]),
            Work::Comb(way) => ("comb", way.to_array().to_vec()),
            Work::Dye(d) => ("dye", vec![d.colour.x, d.colour.y, d.colour.z, d.how, d.from, d.to]),
        };
        f.write_str(name)?;
        for v in [self.at.x, self.at.y, self.at.z, self.reach].into_iter().chain(v) {
            write!(f, "/{}", (v * 1000.0).round() / 1000.0)?;
        }
        Ok(())
    }
}

impl std::str::FromStr for Touch {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, ()> {
        let mut parts = s.split('/');
        let name = parts.next().ok_or(())?;
        let v: Vec<f32> = parts.map(|p| p.parse().ok().filter(|v: &f32| v.is_finite()).ok_or(())).collect::<Result<_, _>>()?;
        let (&[x, y, z, reach], rest) = v.split_first_chunk::<4>().ok_or(())?;
        let work = match (name, rest) {
            ("grow", &[by]) => Work::Length(by.clamp(0.05, 20.0)),
            ("cut", &[at]) => Work::Cut(at.clamp(0.0, 200.0)),
            ("comb", &[x, y, z]) => Work::Comb(Vec3::new(x, y, z).normalize_or(Vec3::NEG_Y)),
            ("dye", &[r, g, b, how, from, to]) => Work::Dye(Dye {
                colour: Vec3::new(r, g, b).clamp(Vec3::ZERO, Vec3::ONE),
                how: how.clamp(0.0, 1.0),
                from: from.clamp(-5.0, 200.0),
                to: to.clamp(-5.0, 200.0),
            }),
            _ => return Err(()),
        };
        Ok(Self { at: Vec3::new(x, y, z), reach: reach.clamp(0.2, 20.0), work })
    }
}

/// Changes to a cut. All dials are -1 .. 1, and 0 leaves the cut as it was drawn.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HairEdit {
    pub length: f32,
    pub fringe: f32,
    pub top: f32,
    pub sides: f32,
    pub back: f32,
    pub volume: f32,
    pub thickness: f32,
    /// Straight .. tight curls.
    pub curl: f32,
    pub curl_size: f32,
    pub mess: f32,
    /// How much hairs hold together in locks.
    pub locks: f32,
    pub frizz: f32,
    pub layers: f32,
    pub part: f32,
    pub fade: f32,
    /// 0 .. 1: how far the hairline has gone back.
    pub hairline: f32,
    /// Lighter ends, or darker ones.
    pub ends: f32,
    /// Work done by hand, the oldest first.
    pub touches: Arc<[Touch]>,
}

/// Twice as long at 1 for `k` = 1, half at -1.
fn times(v: f32, k: f32) -> f32 {
    (v * k).exp2()
}

impl HairEdit {
    #[must_use]
    pub fn is_none(&self) -> bool {
        *self == Self::default()
    }

    /// How many times longer than drawn hair is that grows at `q`.
    #[must_use]
    pub fn longer(&self, q: Vec3) -> f32 {
        let fringe = smooth01((q.z - 6.5) / 3.0) * smooth01((174.5 - q.y) / 3.0) * smooth01((6.0 - q.x.abs()) / 2.5);
        let sides = (1.0 - fringe) * smooth01((q.x.abs() - 4.5) / 2.0) * smooth01((171.5 - q.y) / 3.5);
        let back = (1.0 - fringe) * (1.0 - sides) * smooth01((-3.0 - q.z) / 3.5) * smooth01((174.0 - q.y) / 4.0);
        let top = (1.0 - fringe - sides - back).max(0.0);
        let dials = self.length + 1.4 * (self.fringe * fringe + self.sides * sides + self.back * back + self.top * top);
        self.touches.iter().fold(times(dials, 1.6), |l, t| match t.work {
            Work::Length(by) => l * by.max(0.01).powf(t.share(q)),
            _ => l,
        })
    }

    /// How far from the skin (mean-head cm) scissors cut the hair that grows at
    /// `q`, or endless where they never did.
    #[must_use]
    pub fn cut_at(&self, q: Vec3) -> f32 {
        // Between the places that were cut, the length goes evenly from one to
        // the next, so that a straight cut comes out straight.
        let (mut cut, mut all) = (0.0, 0.0_f32);
        for t in self.touches.iter() {
            let s = t.share(q);
            match t.work {
                Work::Cut(at) if s > 0.0 => {
                    // The nearest place says most.
                    let w = s / (0.3 + t.at.distance_squared(q));
                    cut += w * at.max(0.1);
                    all += w;
                }
                Work::Length(by) => cut *= by.max(0.01).powf(s),
                _ => {}
            }
        }
        if all < 0.03 { f32::MAX } else { cut / all }
    }

    /// The way hair at `q` lies that was drawn lying `way`.
    #[must_use]
    pub fn combed(&self, q: Vec3, way: Vec3) -> Vec3 {
        self.touches.iter().fold(way, |w, t| match t.work {
            Work::Comb(to) => w.lerp(to * w.length().max(0.5), t.share(q)),
            _ => w,
        })
    }

    /// The colour of hair that grows at `q` and would be `colour`, `at` cm
    /// from the root.
    #[must_use]
    pub fn dyed(&self, q: Vec3, at: f32, colour: Vec3) -> Vec3 {
        self.dyes(q).iter().fold(colour, |c, d| c.lerp(d.colour, d.at(at)))
    }

    /// The dye on hair that grows at `q`, the oldest first.
    #[must_use]
    pub fn dyes(&self, q: Vec3) -> Vec<Dye> {
        let on = |t: &Touch| match (t.work, t.share(q)) {
            (Work::Dye(d), s) if s > 0.05 => Some(Dye { how: d.how * s, ..d }),
            _ => None,
        };
        self.touches.iter().filter_map(on).collect()
    }

    /// The share of hairs that still grow at `q` after the hairline went back.
    #[must_use]
    pub fn grows(&self, q: Vec3) -> f32 {
        if self.hairline <= 0.0 {
            return 1.0;
        }
        let (above, front) = above_hairline(q);
        // Furthest at the temples.
        let raise = self.hairline * (1.6 + 1.8 * smooth01((q.x.abs() - 1.5) / 3.0)) * (1.0 - smooth01((q.x.abs() - 5.8) / 1.2));
        1.0 - front + front * smooth01((above - raise) / 0.9 + 0.5)
    }

    /// Lighter or darker at the ends: what the colour is multiplied with there, and how
    /// much of blond is mixed in.
    #[must_use]
    pub(crate) fn ends_of(&self, colour: Vec3) -> Vec3 {
        if self.ends >= 0.0 {
            colour.lerp((colour * 4.0 + Vec3::new(0.24, 0.16, 0.08)).min(Vec3::new(0.62, 0.50, 0.34)).max(colour), self.ends)
        } else {
            colour * times(self.ends, 2.5)
        }
    }

    /// Straight or curly: radius, length of a turn (cm) and how much of a spiral.
    pub(crate) fn curled(&self, [radius, turn, spiral]: [f32; 3]) -> [f32; 3] {
        let [mut r, mut t, mut s] = [radius, turn, spiral];
        if self.curl > 0.0 {
            let from = if radius > 0.0 { turn } else { 9.0 };
            r += (radius.max(0.75) - radius) * self.curl.powf(0.7);
            t = from + (from.min(2.8) - from) * self.curl;
            s += (1.0 - spiral) * self.curl * self.curl;
        } else {
            r *= 1.0 + self.curl;
        }
        let size = times(self.curl_size, 1.0);
        [r * size, t * size, s]
    }
}

/// From `now` to `high` for a dial above 0, to `low` below.
pub(crate) fn between(now: f32, low: f32, high: f32, v: f32) -> f32 {
    now + (if v < 0.0 { low - now } else { high - now }) * v.abs().min(1.0)
}

impl CutPlan {
    /// This cut with somebody's changes; what they did to single places comes in at
    /// [`CutPlan::stroke_at`].
    #[must_use]
    pub fn edited(mut self, e: &HairEdit) -> Self {
        if e.is_none() {
            return self;
        }
        self.volume = between(self.volume, 0.0, self.volume * 2.0 + 0.8, e.volume);
        [self.curl, self.turn, self.spiral] = e.curled([self.curl, self.turn, self.spiral]);
        self.mess = between(self.mess, 0.0, self.mess + 0.5, e.mess);
        self.clump = between(self.clump, 0.0, 0.92, e.locks);
        self.frizz = between(self.frizz, 0.0, self.frizz + 0.30, e.frizz);
        self.uneven = between(self.uneven, 0.0, self.uneven + 0.45, e.layers);
        if e.part != 0.0 && self.gather.is_none() {
            let was = self.part.unwrap_or(0.0);
            let now = (was + 5.0 * e.part).clamp(-4.0, 4.0);
            // What was drawn on either side of the part stays on its side.
            for s in &mut self.strokes {
                let near = 1.0 - smooth01(((s.at.x - was).abs() - 1.0) / 8.0);
                s.at.x += (now - was) * near;
            }
            self.part = Some(now);
        }
        // Hair cut level hangs lower when it is longer.
        self.level = self.level.map(|l| 172.0 - (172.0 - l) * times(e.length, 1.6));
        self.fade = match self.fade {
            Some(f) if e.fade > -0.98 => Some(Fade { from: f.from + 5.0 * e.fade, ..f }),
            Some(_) => None,
            None if e.fade > 0.0 => Some(Fade { from: 155.0 + 11.0 * e.fade, drop: 2.0, shortest: 0.04, over: 4.0 }),
            None => None,
        };
        self.edit = e.clone();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::haircut::Haircut;

    fn dye(colour: Vec3, to: f32) -> Work {
        Work::Dye(Dye { colour, how: 1.0, from: 0.0, to })
    }

    #[test]
    fn nothing_changed_is_the_same_cut() {
        for c in Haircut::ALL {
            assert_eq!(c.plan().edited(&HairEdit::default()), c.plan());
        }
    }

    #[test]
    fn dials_reach_their_own_part_of_the_head() {
        let [fringe, side, back] = [Vec3::new(1.0, 168.5, 12.0), Vec3::new(7.3, 165.0, 1.0), Vec3::new(1.0, 164.0, -8.0)];
        let long = |e: &HairEdit| [fringe, side, back].map(|q| e.longer(q));
        let f = long(&HairEdit { fringe: 1.0, ..Default::default() });
        assert!(f[0] > 1.8 && f[1] < 1.1 && f[2] < 1.1, "{f:?}");
        let s = long(&HairEdit { sides: -1.0, ..Default::default() });
        assert!(s[0] > 0.9 && s[1] < 0.5 && s[2] > 0.8, "{s:?}");
    }

    #[test]
    fn touches_read_back_and_one_stroke_counts_once() {
        let at = Vec3::new(3.0, 174.0, 5.0);
        let mut all = Vec::new();
        for work in [Work::Length(1.25), Work::Cut(4.5), Work::Comb(Vec3::X), dye(Vec3::new(0.5, 0.25, 0.125), 4.0)] {
            let t = Touch { at, reach: 3.0, work };
            assert_eq!(t.to_string().parse(), Ok(t));
            assert_eq!(mirrored(mirrored(t)), t);
            assert!(touch(&mut all, 0, t) && touch(&mut all, 0, t));
        }
        assert_eq!(all.len(), 4);
        // A new stroke grows it again, and dyes it instead of the old dye.
        assert!(touch(&mut all, 4, Touch { at, reach: 3.0, work: Work::Length(1.25) }));
        assert!(touch(&mut all, 5, Touch { at, reach: 3.0, work: dye(Vec3::Z, 6.0) }));
        assert_eq!(all.len(), 5);
        let e = HairEdit { touches: all.into(), ..Default::default() };
        assert!((e.cut_at(at) - 4.5 * 1.25).abs() < 0.01, "{}", e.cut_at(at));
        assert_eq!(e.cut_at(-at), f32::MAX);
        assert_eq!(e.dyed(at, 1.0, Vec3::ONE), Vec3::Z);
        assert_eq!(e.dyed(at, 12.0, Vec3::ONE), Vec3::ONE);
        assert!("cut/1/2".parse::<Touch>().is_err() && "cut/1/2/3/4/NaN".parse::<Touch>().is_err());
    }

    #[test]
    fn a_hand_changes_only_where_it_was() {
        let at = Vec3::new(3.0, 174.0, 5.0);
        let far = Vec3::new(-6.0, 168.0, 0.0);
        let touches = [Work::Length(0.5), Work::Comb(Vec3::X), dye(Vec3::Z, 9.0)].map(|work| Touch { at, reach: 3.0, work });
        let e = HairEdit { touches: touches.into(), ..Default::default() };
        assert!((e.longer(at) - 0.5).abs() < 0.01 && e.longer(far) == 1.0);
        assert!(e.combed(at, Vec3::NEG_Y).x > 0.9 && e.combed(far, Vec3::NEG_Y) == Vec3::NEG_Y);
        assert!(e.dyed(at, 3.0, Vec3::ONE).distance(Vec3::Z) < 0.01 && e.dyed(far, 3.0, Vec3::ONE) == Vec3::ONE);
    }
}
