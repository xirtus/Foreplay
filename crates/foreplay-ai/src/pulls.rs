//! What draws people to things: a field of invisible Gaussian splats.
//!
//! Every [`Thing`] says in plain numbers what it gives (drink, rest, company),
//! what it costs and how many can use it. From that it lays [`Splat`]s: soft
//! bells that are high near the thing, for those who need what it gives, at
//! its hour of the day. A person's pull to a thing is the height of its
//! splats where they stand and as they feel.
//!
//! - Splats **add up**: a bench beside a fountain beside a tree draws more than
//!   the three apart, so places to hang out come by themselves.
//! - Weights may be **negative**: a smell, a quarrel, "not here". Splats without
//!   a thing can be painted on a map ([`Field::paint`]).
//! - A [`Taste`] is what one person has learned: habits, favourite spots, places
//!   to avoid. It is small and starts empty.
//!
//! The field decides nothing. Its numbers go into a [`crate::brain::Brain`] as
//! a fact of each offer, next to hunger, fear and everything else, and
//! [`crate::brain::Look::choose_among`] picks among the strongest.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_ai::pulls::{Field, Taste, Thing};
//! const THIRST: u8 = 0;
//! const REST: u8 = 1;
//! let mut field = Field::default();
//! let fountain = field.add(Thing::new("drinking fountain", Vec3::ZERO).gives(THIRST, 0.8));
//! let bench = field.add(Thing::new("bench", Vec3::X * 9.0).gives(REST, 0.6));
//! let mut out = vec![];
//! field.pulls(Vec3::Z * 4.0, 12.0, 30.0, &[0.9, 0.1], &Taste::default(), &mut out);
//! assert_eq!(out[0].thing, fountain); // the strongest comes first
//! assert!(out.iter().all(|p| p.thing != bench || p.pull < 0.1));
//! ```

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A thing by its place in the [`Field`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ThingId(pub u32);

/// How much a splat cares about one feeling or need.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bell {
    /// Which of the numbers of [`Field::pulls`]'s `state`.
    pub axis: u8,
    pub middle: f32,
    pub width: f32,
}

/// A soft bell over space, needs and the time of day.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Splat {
    #[serde(with = "crate::serde_math::vec3")]
    pub at: Vec3,
    /// Metres at which it has fallen to 0.6 of its height.
    pub reach: f32,
    /// May be negative.
    pub weight: f32,
    pub over: Vec<Bell>,
    /// The hour (0..24) it is strongest, and how many hours wide.
    pub hour: Option<[f32; 2]>,
}

fn bell(x: f32) -> f32 {
    (-0.5 * x * x).exp()
}

impl Splat {
    #[must_use]
    pub fn new(at: Vec3, reach: f32, weight: f32) -> Self {
        Self {
            at,
            reach,
            weight,
            over: Vec::new(),
            hour: None,
        }
    }

    /// Its height for somebody who feels like `state`, before distance.
    fn mood(&self, hour: f32, state: &[f32]) -> f32 {
        let mut v = self.weight;
        for b in &self.over {
            let x = state.get(b.axis as usize).copied().unwrap_or(0.0);
            v *= bell((x - b.middle) / b.width.max(1e-3));
        }
        if let Some([best, wide]) = self.hour {
            let off = (hour - best).rem_euclid(24.0);
            v *= bell(off.min(24.0 - off) / wide.max(1e-3));
        }
        v
    }

    fn space(&self, at: Vec3) -> f32 {
        let d2 = self.at.distance_squared(at) / (self.reach * self.reach).max(1e-6);
        if d2 > FAR * FAR {
            0.0
        } else {
            (-0.5 * d2).exp()
        }
    }

    /// Its height at a place, for somebody who feels like `state`.
    #[must_use]
    pub fn height(&self, at: Vec3, hour: f32, state: &[f32]) -> f32 {
        let s = self.space(at);
        if s == 0.0 {
            0.0
        } else {
            s * self.mood(hour, state)
        }
    }
}

/// Splats end at this many times their reach.
const FAR: f32 = 3.0;
/// Side of a square of the lookup, metres.
const SQUARE: f32 = 24.0;
/// How much of what lies around a thing counts for the thing.
const AROUND: f32 = 0.25;

/// Game-chosen need axis indices for [`Thing::preset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeedAxes {
    pub thirst: u8,
    pub rest: u8,
    pub company: u8,
    pub play: u8,
}

fn normalize_kind(kind: &str) -> String {
    let mut out = String::with_capacity(kind.len());
    let mut last_space = true;
    for ch in kind.chars() {
        let ch = match ch {
            '_' | '-' => ' ',
            'é' | 'É' => 'e',
            c if c.is_whitespace() => ' ',
            c => c.to_ascii_lowercase(),
        };
        if ch == ' ' {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Something that can be used, in plain numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    /// What is done with it. The same name as the knack of
    /// `foreplay_motion::using` that shows how: "drinking fountain".
    pub action: String,
    pub at: Vec3,
    /// Where users stand, one each. Empty: one, at `at`.
    pub spots: Vec<Vec3>,
    /// Which needs it fills and how much of each, 0..1.
    pub gives: Vec<(u8, f32)>,
    /// What it costs, 0 (nothing) to 1 (dear).
    pub costs: f32,
    /// How long one use takes.
    pub seconds: f32,
    /// Metres from which it draws.
    pub reach: f32,
    /// Nobody younger is offered it.
    pub from_age: f32,
    pub hour: Option<[f32; 2]>,
}

impl Thing {
    #[must_use]
    pub fn new(action: &str, at: Vec3) -> Self {
        Self {
            action: action.into(),
            at,
            spots: Vec::new(),
            gives: Vec::new(),
            costs: 0.0,
            seconds: 20.0,
            reach: 15.0,
            from_age: 0.0,
            hour: None,
        }
    }

    #[must_use]
    pub fn gives(mut self, need: u8, much: f32) -> Self {
        self.gives.push((need, much));
        self
    }

    #[must_use]
    pub fn costs(mut self, much: f32) -> Self {
        self.costs = much;
        self
    }

    #[must_use]
    pub fn seconds(mut self, seconds: f32) -> Self {
        self.seconds = seconds;
        self
    }

    #[must_use]
    pub fn reach(mut self, metres: f32) -> Self {
        self.reach = metres;
        self
    }

    #[must_use]
    pub fn spots(mut self, spots: Vec<Vec3>) -> Self {
        self.spots = spots;
        self
    }

    #[must_use]
    pub fn from_age(mut self, years: f32) -> Self {
        self.from_age = years;
        self
    }

    #[must_use]
    pub fn at_hour(mut self, best: f32, wide: f32) -> Self {
        self.hour = Some([best, wide]);
        self
    }

    /// Builds a [`Thing`] from a placed-object preset (`"bench"`, `"chair"`,
    /// `"bar"`, `"fountain"`, `"ashtray"`, `"cafe table"`, `"bed"`, and common
    /// aliases) using the game's [`NeedAxes`].
    #[must_use]
    pub fn preset(kind: &str, at: Vec3, spots: Vec<Vec3>, axes: NeedAxes) -> Option<Thing> {
        let norm = normalize_kind(kind);
        let multi = spots.len() > 1;
        match norm.as_str() {
            "bench" | "plaza bench" | "park bench" | "stone bench" => {
                let t = Thing::new("bench", at).spots(spots).gives(axes.rest, 0.72);
                let t = if multi { t.gives(axes.company, 0.25) } else { t };
                Some(t.at_hour(15.0, 7.0).reach(35.0))
            }
            "chair" | "stool" | "seat" => {
                let t = Thing::new("chair", at).spots(spots).gives(axes.rest, 0.72);
                let t = if multi { t.gives(axes.company, 0.25) } else { t };
                Some(t.at_hour(15.0, 7.0).reach(35.0))
            }
            "bar" | "counter" => Some(
                Thing::new("bar", at)
                    .spots(spots)
                    .gives(axes.company, 0.9)
                    .gives(axes.thirst, 0.3)
                    .costs(0.4)
                    .from_age(21.0)
                    .at_hour(21.0, 6.0)
                    .reach(45.0),
            ),
            "fountain" | "drinking fountain" => Some(
                Thing::new("drinking fountain", at)
                    .spots(spots)
                    .gives(axes.thirst, 0.9)
                    .reach(45.0),
            ),
            "ashtray" | "smoke break" | "ash stand" => Some(
                Thing::new("smoke break", at)
                    .spots(spots)
                    .gives(axes.rest, 0.9)
                    .from_age(21.0)
                    .reach(35.0),
            ),
            "cafe table" | "table" => Some(
                Thing::new("cafe table", at)
                    .spots(spots)
                    .gives(axes.rest, 0.5)
                    .gives(axes.thirst, 0.4)
                    .gives(axes.company, 0.6)
                    .at_hour(13.0, 5.5)
                    .reach(40.0),
            ),
            "bed" => Some(
                Thing::new("bed", at)
                    .spots(spots)
                    .gives(axes.rest, 1.0)
                    .at_hour(23.0, 6.0)
                    .reach(30.0),
            ),
            _ => None,
        }
    }

    /// The bells it lays: one for each need, strongest for who needs it most,
    /// and a dip for what it costs.
    #[must_use]
    pub fn splats(&self) -> Vec<Splat> {
        let mut out: Vec<Splat> = self
            .gives
            .iter()
            .map(|&(axis, much)| Splat {
                over: vec![Bell {
                    axis,
                    middle: 1.0,
                    width: 0.38,
                }],
                hour: self.hour,
                ..Splat::new(self.at, self.reach, much)
            })
            .collect();
        if self.costs != 0.0 {
            out.push(Splat::new(self.at, self.reach, -0.3 * self.costs));
        }
        out
    }
}

/// How much a thing draws somebody.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawn {
    pub thing: ThingId,
    pub pull: f32,
}

/// What one person has learned about things: at most [`Taste::MOST`] of them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Taste {
    /// Thing, liking from -1 to 1, and when it was last used.
    known: Vec<(ThingId, f32, f64)>,
}

impl Taste {
    pub const MOST: usize = 12;
    /// Seconds after which half of a liking is forgotten.
    const HALF: f64 = 6.0 * 86_400.0;

    /// It went well (up to 1) or badly (down to -1).
    pub fn learn(&mut self, thing: ThingId, went: f32, now: f64) {
        let was = self.liking(thing, now);
        let like = was + 0.3 * (went.clamp(-1.0, 1.0) - was);
        match self.known.iter_mut().find(|k| k.0 == thing) {
            Some(k) => (k.1, k.2) = (like, now),
            None => {
                if self.known.len() >= Self::MOST {
                    // The one it cares least about makes room.
                    let least = (0..self.known.len()).min_by(|a, b| {
                        let f = |i: usize| self.faded(&self.known[i], now).abs();
                        f(*a).total_cmp(&f(*b))
                    });
                    self.known.swap_remove(least.unwrap_or(0));
                }
                self.known.push((thing, like, now));
            }
        }
    }

    fn faded(&self, k: &(ThingId, f32, f64), now: f64) -> f32 {
        k.1 * 0.5f64.powf((now - k.2).max(0.0) / Self::HALF) as f32
    }

    /// From -1 (never again) to 1 (the favourite).
    #[must_use]
    pub fn liking(&self, thing: ThingId, now: f64) -> f32 {
        self.known
            .iter()
            .find(|k| k.0 == thing)
            .map_or(0.0, |k| self.faded(k, now))
    }

    /// Favourites draw more, and what was bad draws less or not at all.
    fn on(&self, thing: ThingId, pull: f32) -> f32 {
        // Read without fading: a field asks far more often than it changes.
        match self.known.iter().find(|k| k.0 == thing) {
            Some(k) if k.1 < 0.0 => pull * (1.0 + 1.6 * k.1).max(0.0),
            Some(k) => pull * (1.0 + 0.5 * k.1),
            None => pull,
        }
    }
}

/// All things of a map and what is painted on it.
#[derive(Clone, Debug, Default)]
pub struct Field {
    things: Vec<Thing>,
    /// Who is at each spot.
    taken: Vec<Vec<Option<u32>>>,
    gone: Vec<bool>,
    splats: Vec<(Option<ThingId>, Splat)>,
    /// Splats that reach into a square.
    squares: HashMap<(i32, i32), Vec<u32>>,
}

fn square(at: Vec3) -> (i32, i32) {
    (
        (at.x / SQUARE).floor() as i32,
        (at.z / SQUARE).floor() as i32,
    )
}

impl Field {
    pub fn add(&mut self, thing: Thing) -> ThingId {
        let id = ThingId(self.things.len() as u32);
        for s in thing.splats() {
            self.lay(Some(id), s);
        }
        self.taken.push(vec![None; thing.spots.len().max(1)]);
        self.gone.push(false);
        self.things.push(thing);
        id
    }

    /// Takes a thing away. Ids of the others stay.
    pub fn remove(&mut self, id: ThingId) {
        self.gone[id.0 as usize] = true;
        for (_, s) in self.splats.iter_mut().filter(|s| s.0 == Some(id)) {
            s.weight = 0.0;
        }
    }

    /// A splat of no thing in particular: "people like it here", or do not.
    pub fn paint(&mut self, splat: Splat) {
        self.lay(None, splat);
    }

    fn lay(&mut self, of: Option<ThingId>, s: Splat) {
        let n = self.splats.len() as u32;
        let r = Vec3::new(s.reach, 0.0, s.reach) * FAR;
        let (lo, hi) = (square(s.at - r), square(s.at + r));
        for x in lo.0..=hi.0 {
            for z in lo.1..=hi.1 {
                self.squares.entry((x, z)).or_default().push(n);
            }
        }
        self.splats.push((of, s));
    }

    #[must_use]
    pub fn thing(&self, id: ThingId) -> &Thing {
        &self.things[id.0 as usize]
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.things.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.things.is_empty()
    }

    /// Who currently holds each spot of a thing. Empty if `id` is out of range.
    #[must_use]
    pub fn occupants(&self, id: ThingId) -> &[Option<u32>] {
        self.taken.get(id.0 as usize).map_or(&[], Vec::as_slice)
    }

    /// The nearest free spot, and where it is.
    #[must_use]
    pub fn free(&self, id: ThingId, who: u32, from: Vec3) -> Option<(usize, Vec3)> {
        let t = &self.things[id.0 as usize];
        let taken = &self.taken[id.0 as usize];
        // Their own, if they have one.
        let mine = taken.iter().position(|w| *w == Some(who));
        let spot = |i: usize| t.spots.get(i).copied().unwrap_or(t.at);
        mine.or_else(|| {
            (0..taken.len())
                .filter(|&i| taken[i].is_none())
                .min_by(|a, b| {
                    let far = |i: usize| spot(i).distance_squared(from);
                    far(*a).total_cmp(&far(*b))
                })
        })
        .map(|i| (i, spot(i)))
    }

    /// Keeps a spot for somebody, who gives up any other. `false` when all are
    /// taken.
    pub fn take(&mut self, id: ThingId, who: u32, from: Vec3) -> Option<(usize, Vec3)> {
        let got = self.free(id, who, from)?;
        self.taken[id.0 as usize][got.0] = Some(who);
        Some(got)
    }

    pub fn leave(&mut self, id: ThingId, who: u32) {
        for w in &mut self.taken[id.0 as usize] {
            if *w == Some(who) {
                *w = None;
            }
        }
    }

    /// Everything that draws somebody of `age` years at `at`, strongest first.
    /// `state` is how they feel, 0..1 each, in an order that is the game's.
    pub fn pulls(
        &self,
        at: Vec3,
        hour: f32,
        age: f32,
        state: &[f32],
        taste: &Taste,
        out: &mut Vec<Drawn>,
    ) {
        out.clear();
        let Some(near) = self.squares.get(&square(at)) else {
            return;
        };
        // What each thing has for them, wherever they stand.
        let mut from = 0;
        for &i in near {
            let (Some(thing), s) = &self.splats[i as usize] else {
                continue;
            };
            let min_age = self.things[thing.0 as usize].from_age;
            if self.gone[thing.0 as usize] || (min_age > 0.0 && !(age >= min_age)) {
                continue;
            }
            let v = s.height(at, hour, state);
            // The splats of a thing lie next to each other.
            match out[from..].last_mut() {
                Some(d) if d.thing == *thing => d.pull += v,
                _ if v == 0.0 => {}
                _ => out.push(Drawn {
                    thing: *thing,
                    pull: v,
                }),
            }
            from = out.len().saturating_sub(1);
        }
        // Too faint to be a wish.
        out.retain(|d| d.pull > 0.05);
        for d in out.iter_mut() {
            // What else is there for them, and what is painted there.
            let place = self.things[d.thing.0 as usize].at;
            let close = bell(place.distance(at) / self.things[d.thing.0 as usize].reach.max(1e-3));
            let around = near
                .iter()
                .map(|&i| &self.splats[i as usize])
                .filter(|s| s.0 != Some(d.thing));
            let sum: f32 = around
                .map(|(of, s)| {
                    // A thing makes its own corner better, not the whole street.
                    let near = if of.is_some() {
                        bell(s.at.distance(place) / 5.0)
                    } else {
                        s.space(place)
                    };
                    if near < 0.02 {
                        0.0
                    } else {
                        near * s.mood(hour, state)
                    }
                })
                .sum();
            d.pull = taste.on(d.thing, d.pull + AROUND * sum * close);
        }
        // Too faint to be a wish.
        out.retain(|d| d.pull > 0.05);
        out.sort_unstable_by(|a, b| b.pull.total_cmp(&a.pull).then(a.thing.cmp(&b.thing)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const THIRST: u8 = 0;
    const REST: u8 = 1;
    const COMPANY: u8 = 2;

    fn park() -> (Field, [ThingId; 3]) {
        let mut f = Field::default();
        let fountain = f.add(
            Thing::new("drinking fountain", Vec3::ZERO)
                .gives(THIRST, 0.8)
                .seconds(9.0),
        );
        let bench = f.add(Thing::new("bench", Vec3::X * 12.0).gives(REST, 0.7));
        let bar = f.add(
            Thing::new("bar", Vec3::Z * 16.0)
                .gives(THIRST, 0.5)
                .gives(REST, 0.4)
                .gives(COMPANY, 0.7)
                .costs(0.4)
                .from_age(21.0)
                .at_hour(21.0, 3.5),
        );
        (f, [fountain, bench, bar])
    }

    fn first(f: &Field, at: Vec3, hour: f32, age: f32, state: [f32; 3]) -> Option<ThingId> {
        let mut out = vec![];
        f.pulls(at, hour, age, &state, &Taste::default(), &mut out);
        out.first().map(|d| d.thing)
    }

    #[test]
    fn need_place_and_hour_decide() {
        let (f, [fountain, bench, bar]) = park();
        let here = Vec3::new(4.0, 0.0, 6.0);
        assert_eq!(first(&f, here, 12.0, 30.0, [0.9, 0.1, 0.1]), Some(fountain));
        assert_eq!(first(&f, here, 12.0, 30.0, [0.1, 0.9, 0.1]), Some(bench));
        assert_eq!(first(&f, here, 21.0, 30.0, [0.6, 0.6, 0.9]), Some(bar));
        assert_ne!(
            first(&f, here, 9.0, 30.0, [0.6, 0.6, 0.9]),
            Some(bar),
            "no bar for breakfast"
        );
        assert_ne!(
            first(&f, here, 21.0, 15.0, [0.6, 0.6, 0.9]),
            Some(bar),
            "no bar for children"
        );
        assert_eq!(
            first(&f, here, 12.0, 30.0, [0.0; 3]),
            None,
            "nobody needs anything"
        );
        assert_eq!(
            first(&f, Vec3::X * 500.0, 12.0, 30.0, [1.0; 3]),
            None,
            "too far away"
        );
    }

    #[test]
    fn things_together_draw_more() {
        let mut f = Field::default();
        let alone = f.add(Thing::new("bench", Vec3::X * -14.0).gives(REST, 0.6));
        let shared = f.add(Thing::new("bench", Vec3::X * 14.0).gives(REST, 0.6));
        f.add(Thing::new("drinking fountain", Vec3::X * 16.0).gives(THIRST, 0.6));
        let mut out = vec![];
        let pull = |f: &Field, out: &mut Vec<Drawn>, id| {
            f.pulls(Vec3::ZERO, 12.0, 30.0, &[0.8, 0.8], &Taste::default(), out);
            out.iter().find(|d| d.thing == id).unwrap().pull
        };
        assert!(pull(&f, &mut out, shared) > 1.1 * pull(&f, &mut out, alone));
        // Somebody paints "not here".
        let before = pull(&f, &mut out, shared);
        f.paint(Splat::new(Vec3::X * 14.0, 6.0, -0.6));
        assert!(pull(&f, &mut out, shared) < 0.8 * before);
    }

    #[test]
    fn people_learn_what_they_like() {
        let mut f = Field::default();
        let a = f.add(Thing::new("bench", Vec3::X * 8.0).gives(REST, 0.6));
        let b = f.add(Thing::new("bench", Vec3::X * -9.0).gives(REST, 0.6));
        let mut taste = Taste::default();
        let mut out = vec![];
        let mut best = |t: &Taste| {
            f.pulls(Vec3::ZERO, 12.0, 30.0, &[0.0, 1.0], t, &mut out);
            out[0].thing
        };
        assert_eq!(best(&taste), a);
        for day in 0..4 {
            taste.learn(b, 1.0, f64::from(day) * 86_400.0);
        }
        assert_eq!(best(&taste), b, "a habit beats a metre");
        taste.learn(b, -1.0, 4.0 * 86_400.0);
        taste.learn(b, -1.0, 4.0 * 86_400.0);
        taste.learn(b, -1.0, 4.0 * 86_400.0);
        assert_eq!(best(&taste), a, "and a bad time ends it");
        for i in 0..40 {
            taste.learn(ThingId(100 + i), 0.5, 0.0);
        }
        assert!(taste.known.len() <= Taste::MOST);
    }

    #[test]
    fn a_spot_is_for_one() {
        let mut f = Field::default();
        let bar = f.add(Thing::new("bar", Vec3::ZERO).spots(vec![Vec3::X, Vec3::X * 2.0]));
        assert_eq!(f.take(bar, 1, Vec3::ZERO), Some((0, Vec3::X)));
        assert_eq!(f.take(bar, 2, Vec3::ZERO), Some((1, Vec3::X * 2.0)));
        assert_eq!(f.take(bar, 3, Vec3::ZERO), None);
        assert_eq!(
            f.take(bar, 1, Vec3::X * 2.0),
            Some((0, Vec3::X)),
            "keeps their own"
        );
        f.leave(bar, 1);
        assert_eq!(f.take(bar, 3, Vec3::ZERO), Some((0, Vec3::X)));
    }

    /// A town of 4,000 things: asking takes a few microseconds, and does not
    /// grow with the town.
    #[test]
    fn a_crowd_can_ask() {
        let mut f = Field::default();
        for i in 0..4000 {
            let at = Vec3::new((i % 80) as f32 * 25.0, 0.0, (i / 80) as f32 * 25.0);
            f.add(Thing::new("bench", at).gives((i % 3) as u8, 0.7));
        }
        let mut out = vec![];
        let start = std::time::Instant::now();
        let mut seen = 0;
        for i in 0..10_000u32 {
            let at = Vec3::new((i * 37 % 2000) as f32, 0.0, (i * 91 % 1250) as f32);
            f.pulls(
                at,
                12.0,
                30.0,
                &[0.9, 0.5, 0.2],
                &Taste::default(),
                &mut out,
            );
            seen += out.len();
        }
        let each = start.elapsed().as_secs_f64() / 1e4 * 1e6;
        println!("{each:.1} µs each, {:.1} things", seen as f64 / 1e4);
        assert!(seen > 0 && seen < 10_000 * 40);
    }

    #[test]
    fn presets_enforce_adult_age_and_emit_expected_pulls() {
        let axes = NeedAxes {
            thirst: THIRST,
            rest: REST,
            company: COMPANY,
            play: 3,
        };
        let mut f = Field::default();
        let bar = f.add(
            Thing::preset("bar", Vec3::new(0.0, 0.0, 6.0), vec![Vec3::new(0.0, 0.0, 5.4)], axes)
                .unwrap(),
        );
        let ashtray = f.add(
            Thing::preset("ashtray", Vec3::new(6.0, 0.0, 0.0), vec![Vec3::new(5.5, 0.0, 0.0)], axes)
                .unwrap(),
        );
        let bench = f.add(
            Thing::preset(
                "plaza bench",
                Vec3::new(-8.0, 0.0, 0.0),
                vec![Vec3::new(-8.4, 0.0, 0.5), Vec3::new(-7.6, 0.0, 0.5)],
                axes,
            )
            .unwrap(),
        );
        let chair = f.add(
            Thing::preset("chair", Vec3::new(-12.0, 0.0, 0.0), vec![Vec3::new(-12.0, 0.0, 0.4)], axes)
                .unwrap(),
        );
        assert!(Thing::preset("unknown gizmo", Vec3::ZERO, vec![], axes).is_none());
        assert_eq!(f.thing(bar).from_age, 21.0);
        assert_eq!(f.thing(ashtray).from_age, 21.0);
        assert!(f.thing(bench).gives.contains(&(COMPANY, 0.25)));
        assert!(!f.thing(chair).gives.contains(&(COMPANY, 0.25)));

        // Minor is blocked from bar and ashtray even at peak hour and high need.
        let mut out = vec![];
        f.pulls(Vec3::ZERO, 21.0, 17.0, &[0.5, 1.0, 1.0, 0.0], &Taste::default(), &mut out);
        assert!(out.iter().all(|d| d.thing != bar && d.thing != ashtray), "{out:?}");
        assert!(out.iter().any(|d| d.thing == bench), "{out:?}");
        assert!(out.iter().any(|d| d.thing == chair), "{out:?}");

        // Adult sees bar and ashtray pulls.
        f.pulls(Vec3::ZERO, 21.0, 25.0, &[0.5, 1.0, 1.0, 0.0], &Taste::default(), &mut out);
        assert!(out.iter().any(|d| d.thing == bar), "{out:?}");
        assert!(out.iter().any(|d| d.thing == ashtray), "{out:?}");
    }

    #[test]
    fn occupants_tracks_seated_spots_and_handles_out_of_range() {
        let axes = NeedAxes {
            thirst: THIRST,
            rest: REST,
            company: COMPANY,
            play: 3,
        };
        let mut f = Field::default();
        let bench = f.add(
            Thing::preset("bench", Vec3::ZERO, vec![Vec3::X * -0.5, Vec3::X * 0.5], axes).unwrap(),
        );
        assert_eq!(f.occupants(bench), &[None, None]);
        assert_eq!(f.occupants(ThingId(99)), &[]);

        f.take(bench, 7, Vec3::X * -1.0);
        assert_eq!(f.occupants(bench), &[Some(7), None]);
        f.take(bench, 12, Vec3::X * 1.0);
        assert_eq!(f.occupants(bench), &[Some(7), Some(12)]);
        f.leave(bench, 7);
        assert_eq!(f.occupants(bench), &[None, Some(12)]);
    }
}
