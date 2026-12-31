//! The engine's decision maker: one shared [`Mind`], and one small [`Brain`]
//! for each being.
//!
//! A [`Mind`] is data. It lists the facts a being can know, the tasks it can
//! do, and how strongly every fact speaks for or against every task. All
//! deer share one mind and all townspeople share another. A [`Brain`] holds
//! what one being knows now, what it is doing, what it is weary of and what
//! just went wrong.
//!
//! What it does:
//!
//! - **Facts** are scaled to `0..=1` once, when they are set.
//! - **Tasks** add up *pulls* (reasons that can stand in for each other: hungry,
//!   or bored) and multiply by *gates* (things without which nothing helps: no
//!   daylight). Gates are evened out so that a task with many is not worth less.
//! - **Offers**: one task may have many targets (three diners, five meadows).
//!   Each is offered with facts of its own (near, feared, full of grass).
//! - **Staying power**: a task holds on until something is clearly better, and
//!   some tasks cannot be broken off at all.
//! - **Weariness**: doing the same thing again and again gets less attractive,
//!   and recovers with time.
//! - **Setbacks**: a task that failed is left alone for a while, or until
//!   something else has worked.
//! - **Steps**: a task can be a row of steps, each ended by time or by the game.
//! - **Watches** wake up while a set of conditions holds, and may ask the being
//!   to think again.
//! - **Change of mind**: a being can be given another mind (a clerk becomes a
//!   guard), now or when its task is done, and keeps every fact the two share.
//! - **Reasons**: [`Brain::explain`] says which fact gave how much.
//!
//! No timers and no global chance: everything follows from the times passed
//! in, so a world replays exactly. Nothing is allocated while choosing.
//!
//! ```
//! use foreplay_ai::brain::{Brain, Choice, Curve, Mind, Task};
//! use std::sync::Arc;
//!
//! let mut mind = Mind::new("rabbit");
//! let hunger = mind.fact("hunger");
//! let fear = mind.fact("fear");
//! let rest = mind.task(Task::new("rest").base(0.2));
//! let graze = mind.task(Task::new("graze").pull(1.0, hunger, Curve::LINE).pull(-0.8, fear, Curve::LINE));
//! let mut rabbit = Brain::new(Arc::new(mind), 7);
//!
//! rabbit.set(hunger, 0.9);
//! let mut look = rabbit.look(0.0);
//! look.offer(rest, 0, &[]);
//! look.offer(graze, 1, &[(fear, 0.9)]);
//! look.offer(graze, 2, &[(fear, 0.1)]);
//! let Choice::Start(best) = look.choose() else { panic!() };
//! assert_eq!((best.task, best.target), (graze, 2));
//! ```

use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// A fact by its place in the [`Mind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FactId(pub u16);

/// A task by its place in the [`Mind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TaskId(pub u16);

/// Something a being can know, and the raw values that count as 0 and as 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fact {
    pub name: String,
    pub low: f32,
    pub high: f32,
}

impl Fact {
    /// Puts a raw value on the scale. `low` may be above `high`.
    #[inline]
    pub fn scaled(&self, raw: f32) -> f32 {
        if !raw.is_finite() {
            return 0.0;
        }
        if self.low.to_bits() == 0 && self.high == 1.0 {
            return raw.clamp(0.0, 1.0);
        }
        let span = self.high - self.low;
        if span == 0.0 {
            return 0.0;
        }
        ((raw - self.low) / span).clamp(0.0, 1.0)
    }
}

/// How a fact turns into an opinion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Curve {
    /// A straight line through `at0` and `at1`.
    Line { at0: f32, at1: f32 },
    /// `x` to a power: above 1 it wakes up late, below 1 early.
    Power(f32),
    /// Gentle at first, hard at the end, half way at `middle`.
    Press { middle: f32, steep: f32 },
    /// 0 up to `from`, 1 after `to`, slow at both ends.
    Rise { from: f32, to: f32 },
    /// 0 up to the start, then as much as it is above it.
    Above(f32),
    /// `low` before `at`, `high` from there on.
    Step { at: f32, low: f32, high: f32 },
    /// Drawn by hand: points by rising x, joined by lines.
    Drawn(Vec<(f32, f32)>),
}

impl Curve {
    pub const LINE: Self = Self::Line { at0: 0.0, at1: 1.0 };
    pub const LESS: Self = Self::Line { at0: 1.0, at1: 0.0 };

    pub fn at(&self, x: f32) -> f32 {
        match self {
            Self::Line { at0, at1 } => at0 + (at1 - at0) * x,
            Self::Power(p) => x.powf(*p),
            Self::Press { middle, steep } => 1.0 / (1.0 + (-steep * (x - middle)).exp()),
            Self::Rise { from, to } => {
                let t = ((x - from) / (to - from).max(1e-6)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            }
            Self::Above(from) => (x - from).max(0.0),
            Self::Step { at, low, high } => {
                if x >= *at {
                    *high
                } else {
                    *low
                }
            }
            Self::Drawn(points) => {
                let i = points.partition_point(|p| p.0 <= x);
                match (i.checked_sub(1).and_then(|i| points.get(i)), points.get(i)) {
                    (Some(a), Some(b)) => a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0).max(1e-6),
                    (Some(p), None) | (None, Some(p)) => p.1,
                    (None, None) => 0.0,
                }
            }
        }
    }
}

const PRESS_CACHE_SLOTS: usize = 16;
const OVERLAY_CAP: usize = 8;

#[derive(Clone, Copy, Debug, Default)]
struct PressEntry {
    x_bits: u32,
    mid_bits: u32,
    steep_bits: u32,
    val: f32,
}

#[derive(Clone, Copy, Debug)]
struct PressCache {
    valid: u16,
    entries: [PressEntry; PRESS_CACHE_SLOTS],
}

impl PressCache {
    #[inline]
    fn new() -> Self {
        Self {
            valid: 0,
            entries: [PressEntry::default(); PRESS_CACHE_SLOTS],
        }
    }

    #[inline]
    fn get_or_eval(&mut self, fact: FactId, x: f32, middle: f32, steep: f32) -> f32 {
        let slot = (fact.0 as usize) & (PRESS_CACHE_SLOTS - 1);
        let bit = 1u16 << slot;
        let x_bits = x.to_bits();
        let mid_bits = middle.to_bits();
        let steep_bits = steep.to_bits();
        let e = &mut self.entries[slot];
        if (self.valid & bit) != 0
            && e.x_bits == x_bits
            && e.mid_bits == mid_bits
            && e.steep_bits == steep_bits
        {
            return e.val;
        }
        let val = 1.0 / (1.0 + (-steep * (x - middle)).exp());
        *e = PressEntry {
            x_bits,
            mid_bits,
            steep_bits,
            val,
        };
        self.valid |= bit;
        val
    }
}

#[inline]
fn eval_curve(curve: &Curve, fact: FactId, x: f32, press: &mut PressCache) -> f32 {
    match curve {
        Curve::Press { middle, steep } => press.get_or_eval(fact, x, *middle, *steep),
        _ => curve.at(x),
    }
}

/// A reason that adds up with the others.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pull {
    pub weight: f32,
    pub fact: FactId,
    pub curve: Curve,
    /// Facts that make this one reason stronger or weaker.
    pub times: Vec<(FactId, Curve)>,
}

/// One part of a longer task.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub name: String,
    /// Seconds, or until the game says so.
    pub lasts: Option<f32>,
}

/// How doing something wears off.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tiring {
    /// Share of the score lost each time it is done.
    pub each: f32,
    /// After this many times in a row it is out of the question. 0 is never.
    pub most: u8,
    /// Seconds of doing other things that make up for one time.
    pub recovers: f32,
}

/// Something a being can decide to do.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub name: String,
    pub weight: f32,
    /// What it is worth before any pull.
    pub base: f32,
    pub pulls: Vec<Pull>,
    pub gates: Vec<(FactId, Curve)>,
    /// Between equals the higher one wins.
    pub priority: i16,
    /// How much better something else has to be to take over.
    pub holds: f32,
    /// Can be broken off for something better.
    pub yields: bool,
    /// Seconds it is left alone after it failed.
    pub setback: f32,
    pub tiring: Option<Tiring>,
    pub steps: Vec<Step>,
}

impl Task {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            weight: 1.0,
            base: 0.0,
            pulls: Vec::new(),
            gates: Vec::new(),
            priority: 0,
            holds: 0.05,
            yields: true,
            setback: 0.0,
            tiring: None,
            steps: Vec::new(),
        }
    }

    pub fn weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    pub fn base(mut self, base: f32) -> Self {
        self.base = base;
        self
    }

    pub fn pull(mut self, weight: f32, fact: FactId, curve: Curve) -> Self {
        self.pulls.push(Pull {
            weight,
            fact,
            curve,
            times: Vec::new(),
        });
        self
    }

    /// Makes the last pull depend on one more fact.
    pub fn times(mut self, fact: FactId, curve: Curve) -> Self {
        debug_assert!(!self.pulls.is_empty(), "times follows a pull");
        if let Some(p) = self.pulls.last_mut() {
            p.times.push((fact, curve));
        }
        self
    }

    pub fn gate(mut self, fact: FactId, curve: Curve) -> Self {
        self.gates.push((fact, curve));
        self
    }

    pub fn priority(mut self, priority: i16) -> Self {
        self.priority = priority;
        self
    }

    pub fn holds(mut self, by: f32) -> Self {
        self.holds = by;
        self
    }

    /// Cannot be broken off by thinking again. The game still can.
    pub fn to_the_end(mut self) -> Self {
        self.yields = false;
        self
    }

    pub fn setback(mut self, seconds: f32) -> Self {
        self.setback = seconds;
        self
    }

    pub fn tiring(mut self, each: f32, most: u8, recovers: f32) -> Self {
        self.tiring = Some(Tiring {
            each,
            most,
            recovers,
        });
        self
    }

    pub fn step(mut self, name: &str, lasts: Option<f32>) -> Self {
        self.steps.push(Step {
            name: name.into(),
            lasts,
        });
        self
    }

    fn score(&self, known: &impl Fn(FactId) -> f32) -> f32 {
        let mut open = 1.0;
        for (f, c) in &self.gates {
            open *= c.at(known(*f)).max(0.0);
            if open <= 0.0 {
                return 0.0;
            }
        }
        let pulls: f32 = self.pulls.iter().map(|p| p.gives(known)).sum();
        // With no pull and no base the gates alone decide.
        let sum = if self.pulls.is_empty() && self.base == 0.0 {
            1.0
        } else {
            self.base + pulls
        };
        (self.weight * evened(open, self.gates.len()) * sum).max(0.0)
    }

    #[inline]
    fn score_known(&self, known: &[f32], press: &mut PressCache) -> f32 {
        let mut open = 1.0;
        for (f, c) in &self.gates {
            let x = known[f.0 as usize];
            open *= eval_curve(c, *f, x, press).max(0.0);
            if open <= 0.0 {
                return 0.0;
            }
        }
        let mut pulls = 0.0f32;
        for p in &self.pulls {
            pulls += p.gives_known(known, press);
        }
        // With no pull and no base the gates alone decide.
        let sum = if self.pulls.is_empty() && self.base == 0.0 {
            1.0
        } else {
            self.base + pulls
        };
        (self.weight * evened(open, self.gates.len()) * sum).max(0.0)
    }
}

/// A product of many shares is small even when every share is good. This gives
/// back the part lost only to their number (after Dave Mark).
fn evened(product: f32, count: usize) -> f32 {
    if count < 2 || product >= 1.0 {
        return product;
    }
    product + (1.0 - product) * (1.0 - 1.0 / count as f32) * product
}

impl Pull {
    fn gives(&self, known: &impl Fn(FactId) -> f32) -> f32 {
        self.times.iter().fold(
            self.weight * self.curve.at(known(self.fact)),
            |v, (f, c)| v * c.at(known(*f)),
        )
    }

    #[inline]
    fn gives_known(&self, known: &[f32], press: &mut PressCache) -> f32 {
        let x = known[self.fact.0 as usize];
        let mut v = self.weight * eval_curve(&self.curve, self.fact, x, press);
        for (f, c) in &self.times {
            let tx = known[f.0 as usize];
            v *= eval_curve(c, *f, tx, press);
        }
        v
    }
}

/// How a fact is compared in a [`Watch`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Is {
    Above(f32),
    AtLeast(f32),
    Below(f32),
    AtMost(f32),
}

impl Is {
    pub fn holds(self, x: f32) -> bool {
        match self {
            Self::Above(v) => x > v,
            Self::AtLeast(v) => x >= v,
            Self::Below(v) => x < v,
            Self::AtMost(v) => x <= v,
        }
    }
}

/// Something that goes on for as long as all its conditions hold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Watch {
    pub name: String,
    pub when: Vec<(FactId, Is)>,
    /// Seconds between calls while it holds. `None` calls only at start and end.
    pub every: Option<f32>,
    /// The being should think again when it starts.
    pub rethink: bool,
}

/// What happened to a watch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Call {
    Starts,
    Again,
    Stops,
}

/// What a kind of being knows and can do. Shared by all of that kind.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mind {
    pub name: String,
    pub facts: Vec<Fact>,
    pub tasks: Vec<Task>,
    pub watches: Vec<Watch>,
}

impl Mind {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            ..Self::default()
        }
    }

    /// Adds a fact that already runs from 0 to 1.
    pub fn fact(&mut self, name: &str) -> FactId {
        self.scaled(name, 0.0, 1.0)
    }

    pub fn scaled(&mut self, name: &str, low: f32, high: f32) -> FactId {
        self.facts.push(Fact {
            name: name.into(),
            low,
            high,
        });
        FactId(self.facts.len() as u16 - 1)
    }

    pub fn task(&mut self, task: Task) -> TaskId {
        self.tasks.push(task);
        TaskId(self.tasks.len() as u16 - 1)
    }

    pub fn watch(&mut self, watch: Watch) -> usize {
        self.watches.push(watch);
        self.watches.len() - 1
    }

    pub fn fact_named(&self, name: &str) -> Option<FactId> {
        self.facts
            .iter()
            .position(|f| f.name == name)
            .map(|i| FactId(i as u16))
    }

    pub fn task_named(&self, name: &str) -> Option<TaskId> {
        self.tasks
            .iter()
            .position(|t| t.name == name)
            .map(|i| TaskId(i as u16))
    }

    /// What is wrong with a mind that was loaded from a file.
    pub fn faults(&self) -> Vec<String> {
        let mut out = Vec::new();
        let known = |f: &FactId| (f.0 as usize) < self.facts.len();
        for (i, f) in self.facts.iter().enumerate() {
            if self.facts[..i].iter().any(|o| o.name == f.name) {
                out.push(format!("two facts are called {}", f.name));
            }
            if f.low == f.high || !f.low.is_finite() || !f.high.is_finite() {
                out.push(format!("fact {} has no range", f.name));
            }
        }
        for (i, t) in self.tasks.iter().enumerate() {
            if self.tasks[..i].iter().any(|o| o.name == t.name) {
                out.push(format!("two tasks are called {}", t.name));
            }
            let used = t.gates.iter().map(|g| &g.0).chain(
                t.pulls
                    .iter()
                    .flat_map(|p| std::iter::once(&p.fact).chain(p.times.iter().map(|x| &x.0))),
            );
            if used.into_iter().any(|f| !known(f)) {
                out.push(format!("task {} uses a fact that does not exist", t.name));
            }
        }
        if self.watches.len() > 64 {
            out.push("more than 64 watches".into());
        }
        for w in self
            .watches
            .iter()
            .filter(|w| w.when.iter().any(|c| !known(&c.0)))
        {
            out.push(format!("watch {} uses a fact that does not exist", w.name));
        }
        out
    }
}

/// How a task ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum End {
    /// It worked. Setbacks are forgotten, and it wears a little.
    Done,
    /// It could not be done. Left alone for a while.
    Failed,
    /// Something better came up.
    Replaced,
}

/// What a being is doing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Doing {
    pub task: TaskId,
    /// What to do it with or where: any number the game chooses.
    pub target: u32,
    pub score: f32,
    pub since: f64,
    pub step: u16,
    pub step_since: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
struct Past {
    /// Times done in a row, less what has recovered.
    worn: u8,
    worn_at: f64,
    /// Left alone until then.
    shut_until: f64,
}

/// What a brain has to remember, and nothing it can work out again: for saving, and
/// for keeping many beings in little memory.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Kept {
    pub doing: Option<Doing>,
    /// Tasks it is weary of, how much, and since when.
    pub worn: Vec<(TaskId, u8, f64)>,
    /// Tasks it leaves alone, and until when.
    pub shut: Vec<(TaskId, f64)>,
    pub awake: u64,
    /// Watches that have called, and when.
    pub called: Vec<(u8, f64)>,
}

/// One being's own part. See the [module](self).
#[derive(Clone, Debug, PartialEq)]
pub struct Brain {
    mind: Arc<Mind>,
    next: Option<Arc<Mind>>,
    known: Box<[f32]>,
    past: Box<[Past]>,
    /// Canonical mask of tasks (up to 64) where `past[i].shut_until > 0.0`.
    shut_mask: u64,
    doing: Option<Doing>,
    /// Watches that hold now, one bit each, and when they last called.
    awake: u64,
    called: Box<[f64]>,
    seed: u32,
}

/// The outcome of a [`Look`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Choice {
    /// Go on with what it is doing.
    Keep,
    /// Begin this. Whatever was going on has been ended as [`End::Replaced`].
    Start(Doing),
    /// Nothing on offer is worth doing.
    Nothing,
}

/// One line of an explanation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Reason {
    pub fact: String,
    pub value: f32,
    /// Added to the score by a pull, or multiplied into it by a gate.
    pub gives: f32,
    pub gate: bool,
}

impl Brain {
    pub fn new(mind: Arc<Mind>, seed: u32) -> Self {
        let (f, t, w) = (mind.facts.len(), mind.tasks.len(), mind.watches.len());
        Self {
            mind,
            next: None,
            known: vec![0.0; f].into(),
            past: vec![Past::default(); t].into(),
            shut_mask: 0,
            doing: None,
            awake: 0,
            called: vec![0.0; w].into(),
            seed,
        }
    }

    /// What has to be kept of it. Facts are not: set them again before the next look.
    pub fn kept(&self, now: f64) -> Kept {
        let past = || (0..self.past.len()).map(|i| (TaskId(i as u16), self.past[i]));
        let shut = if self.past.len() <= 64 && now >= 0.0 {
            let mut v = Vec::new();
            let mut m = self.shut_mask;
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let until = self.past[i].shut_until;
                if until > now {
                    v.push((TaskId(i as u16), until));
                }
            }
            v
        } else {
            past()
                .filter(|(_, p)| p.shut_until > now)
                .map(|(t, p)| (t, p.shut_until))
                .collect()
        };
        Kept {
            doing: self.doing,
            worn: past()
                .filter(|&(t, _)| self.worn(t, now) > 0)
                .map(|(t, p)| (t, p.worn, p.worn_at))
                .collect(),
            shut,
            awake: self.awake,
            called: (0..self.called.len())
                .filter(|&i| self.called[i] > 0.0)
                .map(|i| (i as u8, self.called[i]))
                .collect(),
        }
    }

    /// Puts back into a new brain what [`Brain::kept`] gave of an old one with the same mind.
    pub fn recall(&mut self, k: &Kept) {
        self.doing = k.doing;
        for &(t, worn, at) in &k.worn {
            let p = &mut self.past[t.0 as usize];
            (p.worn, p.worn_at) = (worn, at);
        }
        for &(t, until) in &k.shut {
            let i = t.0 as usize;
            self.past[i].shut_until = until;
            if i < 64 {
                if until > 0.0 {
                    self.shut_mask |= 1u64 << i;
                } else {
                    self.shut_mask &= !(1u64 << i);
                }
            }
        }
        self.awake = k.awake;
        for &(i, at) in &k.called {
            self.called[i as usize] = at;
        }
    }

    pub fn mind(&self) -> &Arc<Mind> {
        &self.mind
    }

    /// Sets a fact from its raw value.
    pub fn set(&mut self, fact: FactId, raw: f32) {
        self.known[fact.0 as usize] = self.mind.facts[fact.0 as usize].scaled(raw);
    }

    /// A fact on its scale from 0 to 1.
    pub fn get(&self, fact: FactId) -> f32 {
        self.known[fact.0 as usize]
    }

    pub fn doing(&self) -> Option<&Doing> {
        self.doing.as_ref()
    }

    /// Weighs what can be done now.
    pub fn look(&mut self, now: f64) -> Look<'_> {
        let doing = self.doing.map(|d| (d.task, d.target));
        Look {
            brain: self,
            now,
            doing,
            offer_count: 0,
            best: None,
            others: [None; OTHERS],
            keep_others: true,
            current: None,
            press: PressCache::new(),
        }
    }

    /// Weighs what can be done now when choosing only the single best offer
    /// (skips maintaining the runner-up array used by [`Look::choose_among`]).
    pub fn look_best(&mut self, now: f64) -> Look<'_> {
        let doing = self.doing.map(|d| (d.task, d.target));
        Look {
            brain: self,
            now,
            doing,
            offer_count: 0,
            best: None,
            others: [None; OTHERS],
            keep_others: false,
            current: None,
            press: PressCache::new(),
        }
    }

    #[inline]
    fn is_shut(&self, task: usize, now: f64) -> bool {
        if self.past.len() <= 64 && now >= 0.0 {
            (self.shut_mask & (1u64 << task)) != 0 && self.past[task].shut_until > now
        } else {
            self.past[task].shut_until > now
        }
    }

    #[inline]
    fn worn_of(&self, task: usize, tiring: Tiring, now: f64) -> u8 {
        let p = &self.past[task];
        if p.worn == 0 {
            return 0;
        }
        if tiring.recovers > 0.0 {
            let rested = ((now - p.worn_at).max(0.0) / f64::from(tiring.recovers)) as u64;
            p.worn.saturating_sub(rested.min(255) as u8)
        } else {
            p.worn
        }
    }

    fn worn(&self, task: TaskId, now: f64) -> u8 {
        let task_idx = task.0 as usize;
        match self.mind.tasks[task_idx].tiring {
            Some(t) => self.worn_of(task_idx, t, now),
            None => 0,
        }
    }

    /// What a task is worth now, with the facts of one target.
    pub fn score(&self, task: TaskId, with: &[(FactId, f32)], now: f64) -> f32 {
        let task_idx = task.0 as usize;
        if self.is_shut(task_idx, now) {
            return 0.0;
        }
        let t = &self.mind.tasks[task_idx];
        let fresh = match t.tiring {
            Some(tiring) => {
                let worn = self.worn_of(task_idx, tiring, now);
                if tiring.most > 0 && worn >= tiring.most {
                    return 0.0;
                }
                (1.0 - tiring.each * f32::from(worn)).max(0.0)
            }
            None => 1.0,
        };
        t.score(&|f| self.knows(f, with)) * fresh
    }

    fn score_with_cache(
        &mut self,
        task: TaskId,
        with: &[(FactId, f32)],
        now: f64,
        press: &mut PressCache,
    ) -> f32 {
        let task_idx = task.0 as usize;
        if self.is_shut(task_idx, now) {
            return 0.0;
        }
        let fresh = match self.mind.tasks[task_idx].tiring {
            Some(tiring) => {
                let worn = self.worn_of(task_idx, tiring, now);
                if tiring.most > 0 && worn >= tiring.most {
                    return 0.0;
                }
                (1.0 - tiring.each * f32::from(worn)).max(0.0)
            }
            None => 1.0,
        };
        if with.is_empty() {
            let t = &self.mind.tasks[task_idx];
            return t.score_known(&self.known, press) * fresh;
        }
        if with.len() <= OVERLAY_CAP && self.known.len() <= 64 {
            let mut saved = [(0usize, 0.0f32); OVERLAY_CAP];
            let mut saved_len = 0usize;
            let mut seen = 0u64;
            for &(fact, raw) in with {
                let idx = fact.0 as usize;
                if idx < self.known.len() {
                    let bit = 1u64 << idx;
                    if (seen & bit) == 0 {
                        seen |= bit;
                        saved[saved_len] = (idx, self.known[idx]);
                        saved_len += 1;
                        self.known[idx] = self.mind.facts[idx].scaled(raw);
                    }
                }
            }
            let s = self.mind.tasks[task_idx].score_known(&self.known, press);
            for &(idx, old) in &saved[..saved_len] {
                self.known[idx] = old;
            }
            return s * fresh;
        }
        self.mind.tasks[task_idx].score(&|f| self.knows(f, with)) * fresh
    }

    #[inline]
    fn knows(&self, fact: FactId, with: &[(FactId, f32)]) -> f32 {
        if with.is_empty() {
            return self.known[fact.0 as usize];
        }
        with.iter()
            .find(|w| w.0 == fact)
            .map_or(self.known[fact.0 as usize], |w| {
                self.mind.facts[fact.0 as usize].scaled(w.1)
            })
    }

    /// Why a task is worth what it is, strongest first.
    pub fn explain(&self, task: TaskId, with: &[(FactId, f32)]) -> Vec<Reason> {
        let known = |f: FactId| self.knows(f, with);
        let t = &self.mind.tasks[task.0 as usize];
        let name = |f: FactId| self.mind.facts[f.0 as usize].name.clone();
        let mut out: Vec<Reason> = t
            .pulls
            .iter()
            .map(|p| Reason {
                fact: name(p.fact),
                value: known(p.fact),
                gives: p.gives(&known),
                gate: false,
            })
            .collect();
        out.extend(t.gates.iter().map(|(f, c)| Reason {
            fact: name(*f),
            value: known(*f),
            gives: c.at(known(*f)).max(0.0),
            gate: true,
        }));
        // A gate matters by how far it is from leaving things as they are.
        let force = |r: &Reason| {
            if r.gate {
                (1.0 - r.gives).abs()
            } else {
                r.gives.abs()
            }
        };
        out.sort_by(|a, b| force(b).total_cmp(&force(a)));
        out
    }

    /// Starts something the game decided, whatever the scores say.
    pub fn force(&mut self, task: TaskId, target: u32, now: f64) {
        self.end(End::Replaced, now);
        self.doing = Some(Doing {
            task,
            target,
            score: 0.0,
            since: now,
            step: 0,
            step_since: now,
        });
    }

    /// The task is over. Says which it was.
    pub fn end(&mut self, how: End, now: f64) -> Option<TaskId> {
        let was = self.doing.take().map(|d| d.task);
        if let Some(task) = was {
            let task_idx = task.0 as usize;
            match how {
                End::Done => {
                    let worn = self.worn(task, now);
                    let p = &mut self.past[task_idx];
                    p.worn = worn.saturating_add(1);
                    p.worn_at = now;
                    // Something worked, so what failed may be worth another try.
                    if self.past.len() <= 64 && now >= 0.0 {
                        let mut m = self.shut_mask & !(1u64 << task_idx);
                        while m != 0 {
                            let i = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let p = &mut self.past[i];
                            if p.shut_until > now {
                                p.shut_until = now;
                                if now <= 0.0 {
                                    self.shut_mask &= !(1u64 << i);
                                }
                            }
                        }
                    } else {
                        for (i, p) in self.past.iter_mut().enumerate() {
                            if i != task_idx {
                                p.shut_until = p.shut_until.min(now);
                                if i < 64 && p.shut_until <= 0.0 {
                                    self.shut_mask &= !(1u64 << i);
                                }
                            }
                        }
                    }
                }
                End::Failed => {
                    let setback = f64::from(self.mind.tasks[task_idx].setback);
                    let until = now + setback;
                    self.past[task_idx].shut_until = until;
                    if task_idx < 64 {
                        if until > 0.0 {
                            self.shut_mask |= 1u64 << task_idx;
                        } else {
                            self.shut_mask &= !(1u64 << task_idx);
                        }
                    }
                }
                End::Replaced => {}
            }
        }
        if let Some(next) = self.next.take() {
            self.adopt(next);
        }
        was
    }

    // ---- steps ----

    /// The step it is at, for a task that has steps.
    pub fn step(&self) -> Option<&Step> {
        let d = self.doing.as_ref()?;
        self.mind.tasks[d.task.0 as usize]
            .steps
            .get(d.step as usize)
    }

    /// Goes on to the next step. After the last one the task is done, and this
    /// says `false`.
    pub fn next_step(&mut self, now: f64) -> bool {
        let Some(d) = self.doing.as_mut() else {
            return false;
        };
        d.step += 1;
        d.step_since = now;
        if (d.step as usize) < self.mind.tasks[d.task.0 as usize].steps.len() {
            return true;
        }
        self.end(End::Done, now);
        false
    }

    /// Walks through all steps whose time is up. True when anything changed.
    pub fn pass_steps(&mut self, now: f64) -> bool {
        let mut moved = false;
        while let (
            Some(d),
            Some(Step {
                lasts: Some(lasts), ..
            }),
        ) = (self.doing, self.step())
        {
            let up = d.step_since + f64::from(lasts.max(0.0));
            if up > now {
                break;
            }
            moved = true;
            if !self.next_step(up) {
                break;
            }
        }
        moved
    }

    // ---- watches ----

    /// Calls `hear` for every watch that starts, stops or is due again. Says
    /// whether the being should think again.
    pub fn watch(&mut self, now: f64, mut hear: impl FnMut(usize, Call)) -> bool {
        let mind = Arc::clone(&self.mind);
        let mut rethink = false;
        for (i, w) in mind.watches.iter().enumerate().take(64) {
            let holds = w
                .when
                .iter()
                .all(|(f, is)| is.holds(self.known[f.0 as usize]));
            let was = self.awake >> i & 1 == 1;
            if holds && !was {
                self.awake |= 1 << i;
                self.called[i] = now;
                rethink |= w.rethink;
                hear(i, Call::Starts);
            } else if !holds && was {
                self.awake &= !(1 << i);
                hear(i, Call::Stops);
            } else if let (true, Some(every)) = (holds, w.every)
                && now - self.called[i] >= f64::from(every)
            {
                self.called[i] = now;
                hear(i, Call::Again);
            }
        }
        rethink
    }

    // ---- another mind ----

    /// Takes on another mind at once. What both know is kept, and so is the
    /// task when both have it.
    pub fn change_mind(&mut self, mind: Arc<Mind>) {
        self.next = None;
        self.adopt(mind);
    }

    /// Takes on another mind when the task at hand is over.
    pub fn change_mind_after(&mut self, mind: Arc<Mind>) {
        if self.doing.is_some() {
            self.next = Some(mind);
        } else {
            self.adopt(mind);
        }
    }

    fn adopt(&mut self, mind: Arc<Mind>) {
        let old = std::mem::replace(self, Self::new(mind, self.seed));
        for (i, f) in old.mind.facts.iter().enumerate() {
            if let Some(to) = self.mind.fact_named(&f.name) {
                // The new mind may use another scale.
                self.set(to, f.low + (f.high - f.low) * old.known[i]);
            }
        }
        for (i, t) in old.mind.tasks.iter().enumerate() {
            if let Some(to) = self.mind.task_named(&t.name) {
                let to_idx = to.0 as usize;
                self.past[to_idx] = old.past[i];
                if to_idx < 64 && old.past[i].shut_until > 0.0 {
                    self.shut_mask |= 1u64 << to_idx;
                }
                if let Some(d) = old.doing.filter(|d| d.task.0 as usize == i) {
                    let last = self.mind.tasks[to_idx].steps.len().saturating_sub(1) as u16;
                    self.doing = Some(Doing {
                        task: to,
                        step: d.step.min(last),
                        ..d
                    });
                }
            }
        }
    }

    /// Between equals: always the same answer for the same being and target.
    fn whim(&self, task: TaskId, target: u32) -> u32 {
        let x = (self.seed
            ^ target.wrapping_mul(0x9E37_79B1)
            ^ u32::from(task.0).wrapping_mul(0x85EB_CA6B))
        .wrapping_mul(0xC2B2_AE35);
        x ^ (x >> 15)
    }
}

/// How many offers besides the best can be picked in [`Look::choose_among`].
const OTHERS: usize = 5;

#[derive(Clone, Copy, Debug)]
struct OfferRef {
    score: f32,
    task: TaskId,
    target: u32,
    idx: u32,
}

/// One round of weighing. Offer everything that is possible, then choose.
#[derive(Debug)]
pub struct Look<'a> {
    brain: &'a mut Brain,
    now: f64,
    doing: Option<(TaskId, u32)>,
    offer_count: u32,
    best: Option<OfferRef>,
    /// The strongest offers below the best, for [`Look::choose_among`].
    others: [Option<OfferRef>; OTHERS],
    keep_others: bool,
    /// What the task at hand is worth now, if it is still on offer.
    current: Option<f32>,
    press: PressCache,
}

impl Look<'_> {
    /// Weighs one task for one target and says what it is worth.
    pub fn offer(&mut self, task: TaskId, target: u32, with: &[(FactId, f32)]) -> f32 {
        let idx = self.offer_count;
        self.offer_count = idx + 1;
        let score = self
            .brain
            .score_with_cache(task, with, self.now, &mut self.press);
        if self.doing == Some((task, target)) {
            self.current = Some(score);
        }
        if score > 0.0 {
            let offer = OfferRef {
                score,
                task,
                target,
                idx,
            };
            let replaces_best = match self.best {
                None => true,
                Some(b) if score > b.score => true,
                Some(b) if score != b.score => false,
                Some(b) => self.beats(offer, b),
            };
            if replaces_best {
                let was = self.best.replace(offer);
                if self.keep_others {
                    self.runner_up(was);
                }
            } else if self.keep_others {
                self.runner_up(Some(offer));
            }
        }
        score
    }

    /// The offer index (0-based order of [`Look::offer`] calls) of the current best offer.
    #[inline]
    pub fn best_index(&self) -> Option<usize> {
        self.best.map(|b| b.idx as usize)
    }

    fn runner_up(&mut self, mut offer: Option<OfferRef>) {
        for i in 0..OTHERS {
            let Some(o) = offer else { return };
            if self.others[i].is_none_or(|b| self.beats(o, b)) {
                offer = self.others[i].replace(o);
            }
        }
    }

    /// One of the offers within `near` of the best.
    fn loosely(&self, near: f32, dice: u32) -> Option<OfferRef> {
        let best = self.best?;
        let rank = |t: TaskId| self.brain.mind.tasks[t.0 as usize].priority;
        let doing = self.doing;
        let share = |o: &OfferRef| {
            // Straight down to nothing at the edge.
            if rank(o.task) == rank(best.task) && Some((o.task, o.target)) != doing {
                (1.0 - (best.score - o.score) / near).max(0.0)
            } else {
                0.0
            }
        };
        let all = || std::iter::once(best).chain(self.others.iter().flatten().copied());
        let sum: f32 = all().map(|o| share(&o)).sum();
        let mut x = (dice ^ self.brain.seed).wrapping_mul(0x9E37_79B1);
        x = (x ^ (x >> 15)).wrapping_mul(0x85EB_CA6B);
        x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
        let mut left = (x ^ (x >> 16)) as f32 / u32::MAX as f32 * sum;
        for o in all() {
            left -= share(&o);
            if left < 0.0 {
                return Some(o);
            }
        }
        Some(best)
    }

    #[inline]
    fn beats(&self, a: OfferRef, b: OfferRef) -> bool {
        if a.score > b.score {
            return true;
        }
        if a.score != b.score {
            return false;
        }
        let pa = self.brain.mind.tasks[a.task.0 as usize].priority;
        let pb = self.brain.mind.tasks[b.task.0 as usize].priority;
        pa > pb
            || (pa == pb && self.brain.whim(a.task, a.target) > self.brain.whim(b.task, b.target))
    }

    pub fn choose(self) -> Choice {
        self.choose_among(0.0, 0)
    }

    /// Like [`Look::choose`], but also returns the winning offer index when
    /// returning [`Choice::Start`].
    pub fn choose_index(self) -> (Choice, Option<usize>) {
        self.choose_among_index(0.0, 0)
    }

    /// Like [`Look::choose`], but what is up to `near` worse than the best has
    /// a chance too, the better the likelier: people do not all walk to the
    /// same bench. Only offers of the best one's priority count, and what the
    /// being is doing holds on as ever. `dice` stands for who and when; the
    /// same dice give the same choice.
    pub fn choose_among(self, near: f32, dice: u32) -> Choice {
        self.choose_among_index(near, dice).0
    }

    /// Like [`Look::choose_among`], but also returns the winning offer index
    /// when returning [`Choice::Start`].
    pub fn choose_among_index(mut self, near: f32, dice: u32) -> (Choice, Option<usize>) {
        let tasks = &self.brain.mind.tasks;
        if let Some(d) = self.brain.doing {
            let t = &tasks[d.task.0 as usize];
            if !t.yields {
                return (Choice::Keep, None);
            }
            // No longer on offer: anything will do.
            if let Some(worth) = self.current {
                let better = self.best.is_some_and(|b| {
                    (b.task, b.target) != (d.task, d.target) && b.score > worth + t.holds
                });
                if !better {
                    self.brain.doing = Some(Doing { score: worth, ..d });
                    return (Choice::Keep, None);
                }
            }
        }
        if near > 0.0 {
            self.best = self.loosely(near, dice);
        }
        self.brain.end(End::Replaced, self.now);
        let Some(best) = self.best else {
            return (Choice::Nothing, None);
        };
        // The end of the old task may have brought another mind with it.
        let doing = Doing {
            task: best.task,
            target: best.target,
            score: best.score,
            since: self.now,
            step: 0,
            step_since: self.now,
        };
        self.brain.doing = Some(doing);
        (Choice::Start(doing), Some(best.idx as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_equals_share_and_the_rest_do_not() {
        let mut m = Mind::new("walker");
        let near = m.fact("near");
        let sit = m.task(Task::new("sit").pull(1.0, near, Curve::LINE).holds(0.2));
        let run = m.task(Task::new("run").pull(1.0, near, Curve::LINE).priority(3));
        let m = Arc::new(m);
        let mut times = [0; 4];
        for who in 0..1000 {
            let mut b = Brain::new(Arc::clone(&m), who);
            let offer = |b: &mut Brain, dice| {
                let mut look = b.look(0.0);
                for (i, v) in [0.80, 0.75, 0.40].into_iter().enumerate() {
                    look.offer(sit, i as u32, &[(near, v)]);
                }
                look.offer(run, 3, &[(near, 0.78)]);
                look.choose_among(0.1, dice)
            };
            let Choice::Start(d) = offer(&mut b, 5) else {
                panic!()
            };
            times[d.target as usize] += 1;
            assert_eq!(
                offer(&mut b, 6),
                Choice::Keep,
                "it holds on to what it has begun"
            );
        }
        assert!(times[0] > 550 && times[1] > 250, "{times:?}");
        assert_eq!(
            [times[2], times[3]],
            [0, 0],
            "worse, or of another priority"
        );
    }

    fn pick(b: &mut Brain, now: f64, offers: &[(TaskId, u32)]) -> Choice {
        let mut look = b.look(now);
        for (task, target) in offers {
            look.offer(*task, *target, &[]);
        }
        look.choose()
    }

    #[test]
    fn it_stays_with_a_thing_until_something_is_clearly_better() {
        let mut m = Mind::new("t");
        let (x, y) = (m.fact("x"), m.fact("y"));
        let a = m.task(Task::new("a").pull(1.0, x, Curve::LINE).holds(0.2));
        let b = m.task(Task::new("b").pull(1.0, y, Curve::LINE).holds(0.2));
        let mut brain = Brain::new(Arc::new(m), 1);
        brain.set(x, 0.5);
        brain.set(y, 0.4);
        let both = [(a, 0), (b, 0)];
        assert!(matches!(pick(&mut brain, 0.0, &both), Choice::Start(d) if d.task == a));
        brain.set(y, 0.65);
        assert!(matches!(pick(&mut brain, 1.0, &both), Choice::Keep));
        brain.set(y, 0.8);
        assert!(matches!(pick(&mut brain, 2.0, &both), Choice::Start(d) if d.task == b));
    }

    #[test]
    fn what_failed_is_left_alone_for_a_while() {
        let mut m = Mind::new("t");
        let door = m.task(Task::new("door").base(0.9).setback(60.0));
        let wait = m.task(Task::new("wait").base(0.1));
        let mut brain = Brain::new(Arc::new(m), 1);
        let both = [(door, 0), (wait, 0)];
        assert!(matches!(pick(&mut brain, 0.0, &both), Choice::Start(d) if d.task == door));
        brain.end(End::Failed, 1.0);
        assert!(matches!(pick(&mut brain, 2.0, &both), Choice::Start(d) if d.task == wait));
        assert_eq!(brain.score(door, &[], 30.0), 0.0);
        assert!(brain.score(door, &[], 62.0) > 0.8);
    }

    #[test]
    fn some_things_are_not_broken_off() {
        let mut m = Mind::new("t");
        let x = m.fact("x");
        let sleep = m.task(Task::new("sleep").base(0.3).to_the_end());
        let run = m.task(Task::new("run").pull(1.0, x, Curve::LINE));
        let mut brain = Brain::new(Arc::new(m), 1);
        assert!(
            matches!(pick(&mut brain, 0.0, &[(sleep, 0), (run, 0)]), Choice::Start(d) if d.task == sleep)
        );
        brain.set(x, 1.0);
        assert!(matches!(
            pick(&mut brain, 1.0, &[(sleep, 0), (run, 0)]),
            Choice::Keep
        ));
    }

    #[test]
    fn it_can_say_why() {
        let mut m = Mind::new("t");
        let (hunger, fear) = (m.fact("hunger"), m.fact("fear"));
        let eat = m.task(Task::new("eat").pull(1.0, hunger, Curve::LINE).pull(
            -0.2,
            fear,
            Curve::LINE,
        ));
        let mut brain = Brain::new(Arc::new(m), 1);
        brain.set(hunger, 0.9);
        let why = brain.explain(eat, &[(fear, 0.5)]);
        assert_eq!(
            (why[0].fact.as_str(), why[1].fact.as_str()),
            ("hunger", "fear")
        );
        assert!((brain.score(eat, &[(fear, 0.5)], 0.0) - 0.8).abs() < 1e-5);
    }

    #[test]
    fn shut_mask_matches_unmasked_scan_at_boundary_sizes_and_nonpositive_now() {
        let check_invariants = |b: &Brain, now: f64| {
            let expected_mask = (0..b.past.len().min(64)).fold(0u64, |acc, i| {
                if b.past[i].shut_until > 0.0 {
                    acc | (1u64 << i)
                } else {
                    acc
                }
            });
            assert_eq!(
                b.shut_mask, expected_mask,
                "shut_mask mismatch (len={}, now={now})",
                b.past.len()
            );

            let expected_shut: Vec<(TaskId, f64)> = (0..b.past.len())
                .filter(|&i| b.past[i].shut_until > now)
                .map(|i| (TaskId(i as u16), b.past[i].shut_until))
                .collect();
            let got_kept = b.kept(now);
            assert_eq!(
                got_kept.shut, expected_shut,
                "kept().shut mismatch (len={}, now={now})",
                b.past.len()
            );

            for i in 0..b.past.len() {
                let tid = TaskId(i as u16);
                let unmasked_shut = b.past[i].shut_until > now;
                let s = b.score(tid, &[], now);
                if unmasked_shut {
                    assert_eq!(s, 0.0, "shut task {i} scored {s} (now={now})");
                } else {
                    assert!(s > 0.0, "open task {i} scored {s} (now={now})");
                }
            }
        };

        for num_tasks in [64usize, 72usize] {
            let mut m = Mind::new("many_tasks");
            for i in 0..num_tasks {
                let setback = match i % 4 {
                    0 => 0.0,
                    1 => 5.0,
                    2 => 20.0,
                    _ => 100.0,
                };
                m.task(Task::new(&format!("t{i}")).base(0.5).setback(setback));
            }
            let m = Arc::new(m);
            let mut b = Brain::new(Arc::clone(&m), 7);

            // Fail tasks across negative, zero, and positive timestamps (including bit 63 and >= 64).
            let fail_cases: &[(usize, f64)] = &[
                (0, -10.0),  // until = -10.0 (<= 0.0)
                (1, -5.0),   // until = 0.0 (== 0.0)
                (2, -10.0),  // until = 10.0 (> 0.0)
                (3, -5.0),   // until = 95.0 (> 0.0)
                (63, 0.0),   // boundary bit 63, until = 100.0
                (62, -20.0), // until = 0.0
            ];
            for &(idx, at) in fail_cases {
                b.force(TaskId(idx as u16), 0, at);
                b.end(End::Failed, at);
            }
            if num_tasks > 64 {
                b.force(TaskId(65), 0, -5.0);
                b.end(End::Failed, -5.0); // until = 0.0
                b.force(TaskId(71), 0, 0.0);
                b.end(End::Failed, 0.0); // until = 100.0
            }

            for now in [-20.0, -10.0, -0.0, 0.0, 5.0, 10.0, 95.0, 150.0] {
                check_invariants(&b, now);
            }

            // Round-trip through kept/recall at now = -20.0 and now = 0.0.
            for snap_now in [-20.0, 0.0, 5.0] {
                let kept = b.kept(snap_now);
                let mut rebuilt = Brain::new(Arc::clone(&m), 7);
                rebuilt.recall(&kept);
                for check_now in [-20.0, 0.0, 10.0, 150.0] {
                    let expected_mask = (0..rebuilt.past.len().min(64)).fold(0u64, |acc, i| {
                        if rebuilt.past[i].shut_until > 0.0 {
                            acc | (1u64 << i)
                        } else {
                            acc
                        }
                    });
                    assert_eq!(rebuilt.shut_mask, expected_mask);
                    assert_eq!(
                        rebuilt.kept(check_now).shut,
                        (0..rebuilt.past.len())
                            .filter(|&i| rebuilt.past[i].shut_until > check_now)
                            .map(|i| (TaskId(i as u16), rebuilt.past[i].shut_until))
                            .collect::<Vec<_>>()
                    );
                }
            }

            // Completing a task at now == 0.0 must clamp all other shut_until down to 0.0 and clear mask bits.
            b.force(TaskId(4), 0, 0.0);
            b.end(End::Done, 0.0);
            check_invariants(&b, -10.0);
            check_invariants(&b, 0.0);
            check_invariants(&b, 1.0);

            // Re-fail task 63 and task 10 with positive until, then adopt a reordered mind.
            b.force(TaskId(10), 0, 0.0);
            b.end(End::Failed, 0.0); // until = 20.0
            b.force(TaskId(63), 0, 0.0);
            b.end(End::Failed, 0.0); // until = 100.0
            let mut m2 = Mind::new("many_tasks_v2");
            for i in (0..num_tasks).rev() {
                m2.task(Task::new(&format!("t{i}")).base(0.5).setback(20.0));
            }
            b.change_mind(Arc::new(m2));
            for now in [-5.0, 0.0, 10.0, 50.0, 150.0] {
                check_invariants(&b, now);
            }
        }
    }
}
