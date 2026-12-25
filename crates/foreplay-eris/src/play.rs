//! Curiosity and play, for anybody: a dolphin, a dog, a child, a guard.
//!
//! Two qualities, from 0 to 1, are all it takes ([`Spirit`]). A curious being
//! comes to look at what it does not know, goes round it, and looks at it from
//! close by. A playful one pushes loose things about, chases its friends and
//! lets them chase it, keeps up with whoever goes by, and rolls and leaps for
//! no reason at all.
//!
//! Nothing holds it for ever. What it has looked at grows dull and is worth a
//! look again after some minutes; what answers, by looking back or by moving,
//! stays interesting longer. Play uses up its [`Play::vigour`], and rest brings
//! it back.
//!
//! The game says what is near ([`Sight`]) and gets a [`Wish`]: what it wants to
//! do and where to go for it. How that looks is up to the body.
//!
//! ```
//! use bevy_math::Vec3;
//! use foreplay_eris::play::{Act, Around, Play, Sight, Sort, Spirit};
//!
//! let mut dolphin = Play::new(Spirit::DOLPHIN.one(7), 2.6, 7);
//! let diver = Sight::new(1, Sort::Other, Vec3::X * 12.0, 0.9);
//! let around = Around { deep: true, roof: Some(4.0), ..Around::default() };
//! let wish = dolphin.step(0.0, Vec3::ZERO, Vec3::Z, &around, &[diver]);
//! assert_eq!((wish.act, wish.to), (Act::Come, Some(1)));
//! ```

use crate::brain::{Brain, Choice, Curve, End, FactId, Mind, Task, TaskId};
use bevy_math::Vec3;
use std::sync::{Arc, OnceLock};

/// How much of it somebody has in them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spirit {
    /// Wants to know what things are.
    pub curious: f32,
    /// Does things for the fun of it.
    pub playful: f32,
    /// How near it dares to go to what it does not know yet.
    pub bold: f32,
}

impl Spirit {
    pub const DOLPHIN: Self = Self::new(0.9, 0.9, 0.7);
    pub const DOG: Self = Self::new(0.7, 0.8, 0.6);
    pub const CAT: Self = Self::new(0.8, 0.5, 0.3);
    pub const DEER: Self = Self::new(0.4, 0.2, 0.1);
    pub const CHILD: Self = Self::new(0.9, 0.9, 0.5);
    pub const GROWN: Self = Self::new(0.4, 0.2, 0.5);

    pub const fn new(curious: f32, playful: f32, bold: f32) -> Self {
        Self {
            curious,
            playful,
            bold,
        }
    }

    /// One of this kind: the same number is always the same one, and no two
    /// are quite alike.
    #[must_use]
    pub fn one(self, luck: u32) -> Self {
        let vary = |x: f32, k: u32| (x + 0.36 * (dice(luck, k) - 0.5)).clamp(0.0, 1.0);
        Self::new(
            vary(self.curious, 1),
            vary(self.playful, 2),
            vary(self.bold, 3),
        )
    }
}

/// From 0 to 1, always the same for the same two numbers.
fn dice(a: u32, b: u32) -> f32 {
    let mut x = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
    x = (x ^ (x >> 12)).wrapping_mul(0x297A_2D39);
    (x ^ (x >> 15)) as f32 / u32::MAX as f32
}

/// What it is that is seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sort {
    /// Somebody it plays with.
    Friend,
    /// Anybody else.
    Other,
    /// Loose: it can be pushed about.
    Toy,
    /// Fixed, or not to be touched.
    Thing,
}

/// Something it can see now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sight {
    /// The same for the same thing as long as it is there.
    pub id: u32,
    pub sort: Sort,
    pub at: Vec3,
    pub vel: Vec3,
    /// From its middle to its edge.
    pub size: f32,
    /// How much it minds the one who looks, from 0 to 1: somebody looks back,
    /// or a friend is after it.
    pub heeds: f32,
    /// How many are at it already.
    pub taken: u8,
}

impl Sight {
    #[must_use]
    pub fn new(id: u32, sort: Sort, at: Vec3, size: f32) -> Self {
        Self {
            id,
            sort,
            at,
            vel: Vec3::ZERO,
            size,
            heeds: 0.0,
            taken: 0,
        }
    }

    #[must_use]
    pub fn moving(mut self, vel: Vec3) -> Self {
        self.vel = vel;
        self
    }

    #[must_use]
    pub fn heeding(mut self, much: f32) -> Self {
        self.heeds = much;
        self
    }

    #[must_use]
    pub fn taken(mut self, by: u8) -> Self {
        self.taken = by;
        self
    }
}

/// How things stand where it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Around {
    /// It swims or flies: up and down count too.
    pub deep: bool,
    /// The height of the water's surface, for those who leap through it.
    pub roof: Option<f32>,
    /// How fast it goes already, from 0 to 1. Leaps come easily to the fast.
    pub pace: f32,
    /// From 0 to 1. The frightened do not play.
    pub fear: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Act {
    /// Nothing in particular: what it does otherwise.
    Roam,
    /// Comes to see what that is.
    Come,
    /// Goes round it.
    Circle,
    /// Stays before it and looks closely.
    Inspect,
    /// Pushes it, and goes after it.
    Nudge,
    /// After a friend.
    Chase,
    /// Away from a friend who is after it.
    Lead,
    /// Goes along with somebody.
    Beside,
    /// Rolls over as it goes.
    Roll,
    /// Down, and up through the surface.
    Leap,
}

/// What it wants now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Wish {
    pub act: Act,
    /// The [`Sight::id`] it is about.
    pub to: Option<u32>,
    /// Where to go. Empty when it roams.
    pub go: Option<Vec3>,
    /// What it looks at.
    pub face: Option<Vec3>,
    pub hurry: bool,
    /// How far a swimmer lies over to its left, to see with one eye (radians).
    pub lean: f32,
    /// It began just now.
    pub starts: bool,
    /// It touches the toy, which goes on at this speed (m/s).
    pub push: Option<Vec3>,
}

impl Default for Wish {
    fn default() -> Self {
        ROAM
    }
}

const ROAM: Wish = Wish {
    act: Act::Roam,
    to: None,
    go: None,
    face: None,
    hurry: false,
    lean: 0.0,
    starts: false,
    push: None,
};

#[derive(Clone, Copy, Debug, PartialEq)]
struct Known {
    id: u32,
    /// 0 is new, 1 has nothing left to find out.
    dull: f32,
    when: f64,
}

/// One being's curiosity and play.
#[derive(Clone, Debug)]
pub struct Play {
    pub spirit: Spirit,
    /// Snout to tail, or how tall (m).
    pub long: f32,
    /// How much play is left in it, from 0 to 1.
    pub vigour: f32,
    known: Vec<Known>,
    brain: Brain,
    luck: u32,
    /// Goes round things to its left (1) or its right (-1).
    side: f32,
    until: f64,
    last: Option<f64>,
    next: f64,
    starts: bool,
}

/// It can keep so many things apart.
const MOST: usize = 12;
/// Seconds in which half of what it knew is worth a look again.
const HALF: f64 = 150.0;
/// How far it takes notice (m).
const SEES: f32 = 28.0;

impl Play {
    /// `luck` makes it one of its own.
    #[must_use]
    pub fn new(spirit: Spirit, long: f32, luck: u32) -> Self {
        Self {
            spirit,
            long,
            vigour: 0.5 + 0.5 * dice(luck, 4),
            known: Vec::new(),
            brain: Brain::new(Arc::clone(&mind().mind), luck),
            luck,
            side: if dice(luck, 5) < 0.5 { 1.0 } else { -1.0 },
            until: 0.0,
            last: None,
            next: 0.0,
            starts: false,
        }
    }

    /// What it is doing.
    #[must_use]
    pub fn act(&self) -> Act {
        self.brain
            .doing()
            .map_or(Act::Roam, |d| ACTS[d.task.0 as usize])
    }

    /// Whom or what it is busy with.
    #[must_use]
    pub fn at_it(&self) -> Option<u32> {
        let d = self.brain.doing()?;
        aims(ACTS[d.task.0 as usize]).then_some(d.target)
    }

    /// What it did is over before its time: it landed, or could not do it.
    pub fn done(&mut self, now: f64) {
        self.until = now;
    }

    /// How dull something has become to it: 0 is new, 1 is boring.
    #[must_use]
    pub fn dull(&self, id: u32, now: f64) -> f32 {
        self.known.iter().find(|k| k.id == id).map_or(0.0, |k| {
            k.dull * 0.5f64.powf((now - k.when).max(0.0) / HALF) as f32
        })
    }

    fn looked(&mut self, id: u32, more: f32, now: f64) {
        let dull = (self.dull(id, now) + more).min(1.0);
        let new = Known {
            id,
            dull,
            when: now,
        };
        if let Some(k) = self.known.iter_mut().find(|k| k.id == id) {
            *k = new;
            return;
        }
        if self.known.len() >= MOST {
            // What it has nearly forgotten makes room.
            let faint = (0..MOST).min_by(|a, b| {
                let of = |i: usize| self.dull(self.known[i].id, now);
                of(*a).total_cmp(&of(*b))
            });
            self.known.swap_remove(faint.unwrap_or(0));
        }
        self.known.push(new);
    }

    /// On to `now` (seconds). It is `at` a place and goes along `ahead`.
    pub fn step(
        &mut self,
        now: f64,
        at: Vec3,
        ahead: Vec3,
        around: &Around,
        sights: &[Sight],
    ) -> Wish {
        let dt = self.last.replace(now).map_or(0.0, |l| now - l) as f32;
        let dt = dt.clamp(0.0, 1.0);
        let act = self.act();
        let tires = match act {
            Act::Chase | Act::Lead | Act::Leap => -0.045,
            Act::Nudge | Act::Roll | Act::Beside => -0.02,
            _ => 0.012 + 0.012 * self.spirit.playful,
        };
        self.vigour = (self.vigour + tires * dt).clamp(0.0, 1.0);
        let find = |id: Option<u32>| id.and_then(|id| sights.iter().find(|s| s.id == id));
        if let Some(s) = find(self.at_it()).filter(|s| self.gap(at, s) < 5.0 + self.long) {
            // What answers stays interesting.
            let answers = s.heeds.max((s.vel.length() / 2.0).min(1.0));
            let quick = (0.065 - 0.035 * self.spirit.curious) * (1.0 - 0.6 * answers);
            self.looked(s.id, quick * dt, now);
        }
        // Over, gone, or no time for it.
        let gone = self.at_it().is_some() && find(self.at_it()).is_none()
            || act == Act::Leap && around.roof.is_none();
        if gone || around.fear > 0.4 && act != Act::Roam {
            self.brain.end(End::Failed, now);
            self.next = now;
        } else if now >= self.until && self.brain.doing().is_some() {
            self.brain.end(End::Done, now);
            self.next = now;
        }
        if now >= self.next {
            self.next = now + 0.25;
            self.choose(now, at, around, sights);
        }
        let to = find(self.at_it()).copied();
        self.wish(now, at, ahead, around, to)
    }

    fn gap(&self, at: Vec3, s: &Sight) -> f32 {
        (s.at.distance(at) - s.size - 0.5 * self.long).max(0.0)
    }

    fn choose(&mut self, now: f64, at: Vec3, around: &Around, sights: &[Sight]) {
        let m = mind();
        let f = &m.facts;
        let offers: Vec<(Sight, [(FactId, f32); 5])> = sights
            .iter()
            .filter(|s| self.gap(at, s) < SEES)
            .map(|s| {
                let mine = u8::from(self.at_it() == Some(s.id));
                let dull = self.dull(s.id, now);
                let facts = [
                    (f.new, 1.0 - dull),
                    (f.near, self.gap(at, s)),
                    (f.heeds, s.heeds),
                    // It dares more as it gets to know it.
                    (f.trust, (self.spirit.bold + 4.0 * dull).min(1.0)),
                    (f.crowd, f32::from(s.taken.saturating_sub(mine))),
                ];
                (*s, facts)
            })
            .collect();
        let b = &mut self.brain;
        b.set(f.curious, self.spirit.curious);
        b.set(f.playful, self.spirit.playful);
        b.set(f.vigour, self.vigour);
        b.set(f.fear, around.fear);
        b.set(f.pace, around.pace.clamp(0.0, 1.0));
        let mut look = b.look(now);
        let mut offer = |act: Act, id: u32, with: &[(FactId, f32)]| {
            look.offer(TaskId(act as u16), id, with);
        };
        offer(Act::Roam, 0, &[]);
        offer(Act::Roll, 0, &[]);
        if around.roof.is_some() {
            offer(Act::Leap, 0, &[]);
        }
        for (s, with) in &offers {
            let goes = s.vel.length() > 0.6;
            match s.sort {
                Sort::Friend => {
                    offer(Act::Chase, s.id, with);
                    offer(Act::Lead, s.id, with);
                    continue;
                }
                Sort::Toy => offer(Act::Nudge, s.id, with),
                Sort::Other if goes => offer(Act::Beside, s.id, with),
                _ => {}
            }
            if self.spirit.curious > 0.0 {
                offer(Act::Come, s.id, with);
                offer(Act::Circle, s.id, with);
                offer(Act::Inspect, s.id, with);
            }
        }
        let when = (now * 4.0) as u32;
        if let Choice::Start(d) = look.choose_among(0.12, when) {
            let long = 0.7 + 0.6 * dice(self.luck ^ when, 6);
            let lasts = match ACTS[d.task.0 as usize] {
                Act::Roam => 3.0,
                Act::Come => 14.0,
                Act::Circle => 9.0,
                Act::Inspect => 6.0,
                Act::Nudge => 12.0,
                Act::Chase | Act::Lead => 8.0,
                Act::Beside => 10.0,
                Act::Roll => 1.8,
                Act::Leap => 6.0,
            };
            self.until = now + f64::from(lasts * long);
            self.starts = true;
            if dice(self.luck ^ when, 7) < 0.3 {
                self.side = -self.side;
            }
        }
    }

    fn wish(
        &mut self,
        now: f64,
        at: Vec3,
        ahead: Vec3,
        around: &Around,
        to: Option<Sight>,
    ) -> Wish {
        let act = self.act();
        let wish = Wish {
            act,
            to: to.map(|s| s.id),
            starts: std::mem::take(&mut self.starts),
            ..ROAM
        };
        let flat = |v: Vec3| if around.deep { v } else { v.with_y(0.0) };
        let ahead = flat(ahead).normalize_or(Vec3::Z);
        // Slow waves of its own, so that nobody goes along a ruler.
        let wave = |beat: f64| (now * beat + f64::from(self.luck % 97)).sin() as f32;
        let left = |v: Vec3| Vec3::Y.cross(v).normalize_or(Vec3::X);
        let (long, side) = (self.long, self.side);
        let Some(s) = to else {
            return match act {
                Act::Roll => Wish {
                    go: Some(at + ahead * (3.0 + 3.0 * long)),
                    ..wish
                },
                Act::Leap => {
                    let roof = around.roof.unwrap_or(at.y);
                    // A run-up from below, then out.
                    let up = self.until - now < 1.6;
                    let y = if up { roof + long } else { roof - 1.4 * long };
                    let on = at + ahead.with_y(0.0).normalize_or(Vec3::Z) * 1.6 * long;
                    Wish {
                        go: Some(on.with_y(y)),
                        hurry: true,
                        ..wish
                    }
                }
                _ => wish,
            };
        };
        let off = flat(s.at - at);
        let way = off.normalize_or(ahead);
        // Clear of it, with room for its own body.
        let clear = s.size + 0.5 * long;
        let wary = 1.0 - self.spirit.bold;
        match act {
            Act::Come => {
                let short = clear + 1.0 + 0.5 * long + 1.5 * wary;
                let bow = left(way) * side * 0.3 * off.length().min(12.0);
                if off.length() < short + 0.5 * long {
                    // There it is.
                    self.until = now;
                }
                Wish {
                    go: Some(s.at - way * short + bow),
                    hurry: off.length() > short + 20.0,
                    ..wish
                }
            }
            Act::Circle => {
                let far = clear + 0.6 + 0.4 * long + 1.5 * wary + 0.4 * wave(0.5);
                let out = -way.with_y(0.0).normalize_or(Vec3::X);
                let on = out + left(out) * side * 0.8;
                let lift = if around.deep { 0.5 * wave(0.37) } else { 0.0 };
                Wish {
                    go: Some(s.at + on.normalize_or(out) * far + Vec3::Y * lift * long),
                    face: Some(s.at),
                    lean: 0.45 * side,
                    ..wish
                }
            }
            Act::Inspect => Wish {
                go: Some(s.at - way * (clear + 0.25 + 0.7 * wary) + left(way) * 0.12 * wave(0.7)),
                face: Some(s.at),
                lean: side * (0.5 + 0.5 * wave(0.9)),
                ..wish
            },
            Act::Nudge => {
                let push = (self.gap(at, &s) < 0.12 && way.dot(ahead) > 0.3).then(|| {
                    let up = if around.deep { 0.35 } else { 0.0 };
                    (way + Vec3::Y * up) * (1.0 + 1.2 * self.spirit.playful)
                });
                if push.is_some() {
                    self.looked(s.id, 0.05, now);
                }
                Wish {
                    go: Some(s.at + s.vel * 0.3 + way * 0.5 * long),
                    face: Some(s.at),
                    hurry: off.length() > clear + 10.0,
                    push,
                    ..wish
                }
            }
            Act::Chase => {
                if self.gap(at, &s) < 0.15 * long {
                    // Got it. Now the other way round.
                    self.until = now;
                }
                Wish {
                    go: Some(s.at + s.vel * 0.4 - way * 0.4 * clear),
                    hurry: true,
                    ..wish
                }
            }
            Act::Lead => {
                let weave = left(way) * 0.8 * wave(1.9);
                let lift = if around.deep { 0.35 * wave(1.3) } else { 0.0 };
                Wish {
                    go: Some(at + (weave + Vec3::Y * lift - way) * 3.0 * long),
                    hurry: true,
                    ..wish
                }
            }
            _ => {
                let on = flat(s.vel).normalize_or(ahead);
                let gap = left(on) * side * (clear + 0.5 + 0.8 * wary);
                Wish {
                    go: Some(s.at + s.vel * 1.2 + gap),
                    face: Some(s.at),
                    hurry: off.length() > clear + 12.0,
                    lean: 0.25 * side,
                    ..wish
                }
            }
        }
    }
}

/// In the order of [`Act`], which is that of the tasks.
const ACTS: [Act; 10] = [
    Act::Roam,
    Act::Come,
    Act::Circle,
    Act::Inspect,
    Act::Nudge,
    Act::Chase,
    Act::Lead,
    Act::Beside,
    Act::Roll,
    Act::Leap,
];

fn aims(act: Act) -> bool {
    !matches!(act, Act::Roam | Act::Roll | Act::Leap)
}

struct Facts {
    curious: FactId,
    playful: FactId,
    vigour: FactId,
    fear: FactId,
    new: FactId,
    near: FactId,
    heeds: FactId,
    trust: FactId,
    crowd: FactId,
    pace: FactId,
}

struct PlayMind {
    mind: Arc<Mind>,
    facts: Facts,
}

fn mind() -> &'static PlayMind {
    static ONE: OnceLock<PlayMind> = OnceLock::new();
    ONE.get_or_init(|| {
        let mut m = Mind::new("curious and playful");
        let f = Facts {
            curious: m.fact("curious"),
            playful: m.fact("playful"),
            vigour: m.fact("vigour"),
            fear: m.fact("afraid"),
            new: m.fact("new to it"),
            near: m.scaled("near", SEES, 0.0),
            heeds: m.fact("minds it"),
            trust: m.fact("trusts it"),
            crowd: m.scaled("others at it", 0.0, 4.0),
            pace: m.fact("goes fast"),
        };
        let line = || Curve::LINE;
        let less = || Curve::LESS;
        let rise = |from, to| Curve::Rise { from, to };
        let fall = |from, to| Curve::Drawn(vec![(from, 1.0), (to, 0.0)]);
        let calm = |t: Task| t.gate(f.fear, fall(0.0, 0.4));
        // Something to find out about.
        let wonder = |name: &str| {
            calm(Task::new(name))
                .gate(f.curious, line())
                .gate(f.new, rise(0.1, 0.6))
                .gate(f.crowd, less())
        };
        let fun = |name: &str| {
            calm(Task::new(name))
                .gate(f.playful, line())
                .gate(f.vigour, rise(0.1, 0.5))
        };
        // In 9 m from its edge, and in 5.
        let (by, close) = (|| rise(0.60, 0.76), || rise(0.76, 0.86));
        let tasks = [
            Task::new("roam").base(0.2),
            wonder("come")
                .base(0.45)
                .pull(0.25, f.near, line())
                .pull(0.15, f.heeds, line())
                .gate(f.near, fall(0.74, 0.86))
                .holds(0.1),
            wonder("circle")
                .base(0.6)
                .pull(0.2, f.trust, less())
                .gate(f.near, by())
                .tiring(0.3, 0, 25.0)
                .holds(0.15),
            wonder("inspect")
                .base(0.6)
                .pull(0.2, f.heeds, line())
                .gate(f.trust, rise(0.2, 0.7))
                .gate(f.near, close())
                .tiring(0.35, 0, 20.0)
                .holds(0.15),
            fun("nudge")
                .base(0.75)
                .gate(f.trust, rise(0.2, 0.7))
                .gate(f.new, rise(0.0, 0.3))
                .gate(f.near, by())
                .gate(f.crowd, less())
                .tiring(0.3, 0, 25.0)
                .holds(0.15),
            fun("chase")
                .base(0.5)
                .gate(f.near, by())
                .gate(
                    f.crowd,
                    Curve::Step {
                        at: 0.2,
                        low: 1.0,
                        high: 0.0,
                    },
                )
                .gate(f.heeds, less())
                .tiring(0.3, 3, 30.0)
                .holds(0.2),
            fun("lead on")
                .base(0.95)
                .gate(f.near, by())
                .gate(f.heeds, rise(0.3, 0.8))
                .tiring(0.2, 0, 25.0)
                .holds(0.2),
            fun("beside")
                .base(0.55)
                .pull(0.15, f.heeds, line())
                .gate(f.near, by())
                .gate(f.trust, rise(0.2, 0.7))
                .gate(f.crowd, less())
                .tiring(0.3, 0, 30.0)
                .holds(0.15),
            fun("roll").base(0.42).tiring(0.3, 2, 14.0).to_the_end(),
            fun("leap")
                .base(0.42)
                .pull(0.2, f.pace, rise(0.3, 0.9))
                .tiring(0.6, 0, 90.0)
                .to_the_end(),
        ];
        for t in tasks {
            m.task(t);
        }
        debug_assert!(m.faults().is_empty(), "{:?}", m.faults());
        PlayMind {
            mind: Arc::new(m),
            facts: f,
        }
    })
}
