//! What somebody carries inside: memories, hearsay, strain and habits.
//!
//! These parts know nothing of a town or a map, so any character of any game
//! can have them. Numbers for events and places are the game's own.
//!
//! - [`Memories`] keep what was felt strongly and let the rest go, but for a
//!   few [`Mark`]s that stay for life.
//! - [`Hearsay`] is what somebody knows of what others did: seen, or told by
//!   somebody, and sometimes told wrong. What truly happened stays in the
//!   game's own record, so a whole town can believe something false.
//! - [`Strain`] builds up in bad weeks and goes down slowly in good ones.
//! - [`Habits`] are routines nobody wrote: what did somebody good at this hour,
//!   at this place, is tried again, and friends pick it up from each other.
//!
//! The first three follow Damn Beavers (Andreas Xirtus, MIT), its `Memory`,
//! `Rumors`, `Knowledge` and `Stress`.

/// Something that happened and how it felt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Memory {
    pub event: u32,
    /// From -1 (terrible) to 1 (wonderful).
    pub feel: f32,
    /// As it was at `when`.
    pub strength: f32,
    pub when: f64,
}

/// Days until a memory has lost about two thirds of its strength.
const FADES: f64 = 21.0;
const DAY: f64 = 86_400.0;

impl Memory {
    pub fn now(&self, now: f64) -> f32 {
        self.strength * (-(now - self.when).max(0.0) / (FADES * DAY)).exp() as f32
    }
}

/// One of the few memories that never go away.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    pub event: u32,
    pub feel: f32,
    pub when: f64,
    /// When it last came back.
    pub back: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Memories {
    pub list: Vec<Memory>,
    pub marks: Vec<Mark>,
}

impl Memories {
    pub const MOST: usize = 12;
    /// A life has room for so many that never fade.
    pub const MARKS: usize = 6;

    /// Strong feelings are remembered longer. When full, the faintest goes.
    pub fn keep(&mut self, event: u32, feel: f32, now: f64) {
        let new = Memory {
            event,
            feel: feel.clamp(-1.0, 1.0),
            strength: (0.3 + 0.7 * feel.abs()).min(1.0),
            when: now,
        };
        self.list.retain(|m| m.now(now) > 0.02);
        if self.list.len() < Self::MOST {
            self.list.push(new);
        } else if let Some(m) = self
            .list
            .iter_mut()
            .min_by(|a, b| a.now(now).total_cmp(&b.now(now)))
            && m.now(now) < new.strength
        {
            *m = new;
        }
    }

    /// Keeps something for good. A stronger one takes the place of the
    /// weakest. Says whether it stayed.
    pub fn mark(&mut self, event: u32, feel: f32, now: f64) -> bool {
        let new = Mark {
            event,
            feel: feel.clamp(-1.0, 1.0),
            when: now,
            back: now,
        };
        if self.marks.len() < Self::MARKS {
            self.marks.push(new);
            return true;
        }
        let weakest = self
            .marks
            .iter_mut()
            .min_by(|a, b| a.feel.abs().total_cmp(&b.feel.abs()));
        match weakest {
            Some(m) if m.feel.abs() < new.feel.abs() => {
                *m = new;
                true
            }
            _ => false,
        }
    }

    /// How life has felt lately, from -1 to 1. One vivid memory outweighs many
    /// faint ones, and what is never forgotten always weighs a little.
    pub fn mood(&self, now: f64) -> f32 {
        let marks = self.marks.iter().map(|m| (m.feel, 0.1));
        let list = self.list.iter().map(|m| (m.feel, m.now(now)));
        let (sum, all) = list
            .chain(marks)
            .fold((0.0, 0.0), |(s, a), (feel, w)| (s + feel * w, a + w));
        // Half a memory is not yet a mood.
        sum / (all + 0.5)
    }
}

/// How somebody came to know a thing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Saw,
    /// Told by this one.
    Told(u32),
}

/// What somebody believes that somebody did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Word {
    pub event: u32,
    /// Who is believed to have done it.
    pub about: u32,
    /// How good (1) or bad (-1) it is believed to be.
    pub worth: f32,
    pub source: Source,
    /// Mouths it went through.
    pub passed: u8,
    pub when: f64,
}

/// What went wrong in a retelling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Twist {
    None,
    /// It got bigger or smaller.
    Size,
    /// The wrong one gets the blame, or the praise.
    Blame,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Hearsay {
    pub list: Vec<Word>,
}

impl Hearsay {
    pub const MOST: usize = 9;

    pub fn knows(&self, event: u32) -> Option<&Word> {
        self.list.iter().find(|w| w.event == event)
    }

    /// Takes in something new. The first version sticks, unless this one was
    /// seen with own eyes. Says whether it was news.
    pub fn learn(&mut self, word: Word) -> bool {
        if let Some(w) = self.list.iter_mut().find(|w| w.event == word.event) {
            if word.source == Source::Saw && w.source != Source::Saw {
                *w = word;
                return true;
            }
            return false;
        }
        if self.list.len() >= Self::MOST {
            // What is old and small is no longer worth telling.
            let least = |w: &Word| f64::from(w.worth.abs()) - (word.when - w.when) / (30.0 * DAY);
            let mut best_i = 0usize;
            let mut best_v = least(&self.list[0]);
            for i in 1..self.list.len() {
                let v = least(&self.list[i]);
                if v.total_cmp(&best_v).is_lt() {
                    best_v = v;
                    best_i = i;
                }
            }
            if best_v >= least(&word) {
                return false;
            }
            self.list.swap_remove(best_i);
        }
        self.list.push(word);
        true
    }

    /// The best story to tell this listener: striking, fresh, and about
    /// neither of the two.
    pub fn worth_telling(&self, me: u32, to: u32, now: f64, known: &Self) -> Option<Word> {
        let len = self.list.len();
        if len == 0 {
            return None;
        }
        // Build a 64-bit Bloom signature of `known` once instead of scanning
        // `known.list` up to 9 times.
        let mut k_mask = 0u64;
        let k_nonempty = !known.list.is_empty();
        if k_nonempty {
            for kw in &known.list {
                k_mask |= 1u64 << (kw.event.wrapping_mul(0x9e37_79b1) >> 26);
            }
        }
        let tau = 10.0 * DAY;
        let inv_tau = 1.0 / tau;
        if len <= Self::MOST {
            // Pass 1 (zero `exp()` calls): filter eligible words and pick the
            // most promising seed via the upper bound `1 / (1 + x + x^2/2)`.
            let mut elig = [0u8; Self::MOST];
            let mut elig_n = 0usize;
            let mut seed_slot = 0usize;
            let mut seed_hi = 0.0f64;
            for (i, w) in self.list.iter().enumerate() {
                if w.about == to || w.about == me || w.source == Source::Told(to) {
                    continue;
                }
                let aw = f64::from(w.worth.abs());
                if now >= w.when && aw <= 0.08 {
                    continue;
                }
                if k_nonempty
                    && (k_mask & (1u64 << (w.event.wrapping_mul(0x9e37_79b1) >> 26))) != 0
                    && known.knows(w.event).is_some()
                {
                    continue;
                }
                elig[elig_n] = i as u8;
                let x = (now - w.when) * inv_tau;
                let hi = if x >= 0.0 {
                    aw / (1.0 + x + 0.5 * x * x)
                } else {
                    f64::INFINITY
                };
                if hi > seed_hi {
                    seed_hi = hi;
                    seed_slot = elig_n;
                }
                elig_n += 1;
            }
            if elig_n == 0 {
                return None;
            }
            // Pass 2: evaluate the best seed with exact `exp()` first, then
            // skip every other word whose provable Taylor bound cannot beat it.
            let mut best: Option<(f64, Word)> = None;
            let eval = |w: &Word, best: &mut Option<(f64, Word)>| {
                let f = f64::from(w.worth.abs()) * (-(now - w.when) / tau).exp();
                if f <= 0.08 {
                    return;
                }
                if best.is_none_or(|(bf, bw)| f.total_cmp(&bf).then(bw.event.cmp(&w.event)).is_ge())
                {
                    *best = Some((f, *w));
                }
            };
            eval(&self.list[elig[seed_slot] as usize], &mut best);
            for (slot, &idx) in elig[..elig_n].iter().enumerate() {
                if slot == seed_slot {
                    continue;
                }
                let w = &self.list[idx as usize];
                let x = (now - w.when) * inv_tau;
                if x >= 0.0 {
                    let thresh = best.map_or(0.08, |(bf, _)| bf);
                    let aw = f64::from(w.worth.abs());
                    let ex_lo = 1.0 + x + 0.5 * x * x + x * x * x * (1.0 / 6.0);
                    if aw < thresh * ex_lo * 0.999_999 {
                        continue;
                    }
                }
                eval(w, &mut best);
            }
            return best.map(|(_, w)| w);
        }
        let mut best: Option<(f64, Word)> = None;
        for w in &self.list {
            if w.about == to
                || w.about == me
                || w.source == Source::Told(to)
                || (now >= w.when && f64::from(w.worth.abs()) <= 0.08)
                || (k_nonempty
                    && (k_mask & (1u64 << (w.event.wrapping_mul(0x9e37_79b1) >> 26))) != 0
                    && known.knows(w.event).is_some())
            {
                continue;
            }
            let f = f64::from(w.worth.abs()) * (-(now - w.when) / tau).exp();
            if f <= 0.08 {
                continue;
            }
            if best.is_none_or(|(bf, bw)| f.total_cmp(&bf).then(bw.event.cmp(&w.event)).is_ge()) {
                best = Some((f, *w));
            }
        }
        best.map(|(_, w)| w)
    }
}

impl Word {
    /// The same story from the mouth of `teller`. `luck` and `how` are chances
    /// from 0 to 1, `loose` is how careless the teller is with the truth, and
    /// `other` somebody else who was there.
    pub fn retold(
        mut self,
        teller: u32,
        luck: f32,
        how: f32,
        loose: f32,
        other: Option<u32>,
    ) -> (Self, Twist) {
        self.source = Source::Told(teller);
        self.passed = self.passed.saturating_add(1);
        if luck >= 0.03 + 0.17 * loose {
            return (self, Twist::None);
        }
        match other.filter(|o| *o != self.about && how < 0.4) {
            Some(o) => {
                self.about = o;
                (self, Twist::Blame)
            }
            None => {
                self.worth = (self.worth * (0.6 + 1.2 * how)).clamp(-1.0, 1.0);
                (self, Twist::Size)
            }
        }
    }
}

/// How worn down somebody is, from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strain(pub f32);

impl Strain {
    /// `load` is how bad things are now, from 0 to 1. Goes up in days and down
    /// in weeks; the tough take half of it.
    pub fn live(&mut self, load: f32, tough: f32, hours: f32) {
        let step = if load > 0.3 {
            load * (1.0 - 0.5 * tough) / 90.0
        } else {
            -(0.3 - load) / 60.0
        };
        self.0 = (self.0 + step * hours).clamp(0.0, 1.0);
    }
}

/// One thing somebody does at some hour, at some place, because it was good.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Habit {
    /// Part of the day, see [`Habits::part`].
    pub part: u8,
    pub task: u16,
    pub place: u32,
    /// How much good it did, from 0 to 1.
    pub worth: f32,
    pub times: u16,
}

/// Routines that grow by themselves.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Habits {
    pub list: Vec<Habit>,
}

impl Habits {
    pub const MOST: usize = 18;

    /// Three hours of the day are one part.
    pub fn part(hour: f32) -> u8 {
        (hour / 3.0) as u8 % 8
    }

    fn find(&self, part: u8, task: u16, place: u32) -> Option<usize> {
        self.list
            .iter()
            .position(|h| (h.part, h.task, h.place) == (part, task, place))
    }

    /// How strong the pull of habit is, from 0 to 1. It takes a few times.
    pub fn pull(&self, part: u8, task: u16, place: u32) -> f32 {
        self.find(part, task, place).map_or(0.0, |i| {
            let h = &self.list[i];
            h.worth * f32::from(h.times) / (f32::from(h.times) + 3.0)
        })
    }

    /// It was done, and did this much good, from 0 to 1.
    pub fn learn(&mut self, part: u8, task: u16, place: u32, good: f32) {
        match self.find(part, task, place) {
            Some(i) => {
                let h = &mut self.list[i];
                h.times = h.times.saturating_add(1);
                // Learns fast at first and hardly ever changes late.
                h.worth += (good - h.worth) * (1.0 / f32::from(h.times)).max(0.12);
            }
            None => self.put(Habit {
                part,
                task,
                place,
                worth: good,
                times: 1,
            }),
        }
    }

    fn put(&mut self, new: Habit) {
        if self.list.len() < Self::MOST {
            self.list.push(new);
            return;
        }
        let strong = |h: &Habit| h.worth * f32::from(h.times);
        if let Some(h) = self
            .list
            .iter_mut()
            .min_by(|a, b| strong(a).total_cmp(&strong(b)))
        {
            *h = new;
        }
    }

    /// The one it would recommend to a friend.
    pub fn best(&self) -> Option<&Habit> {
        let mut best: Option<(f32, &Habit)> = None;
        for h in &self.list {
            if h.times < 3 {
                continue;
            }
            let s = h.worth * f32::from(h.times).sqrt();
            if best.is_none_or(|(bs, _)| s.total_cmp(&bs).is_ge()) {
                best = Some((s, h));
            }
        }
        best.map(|(_, h)| h)
    }

    /// Hears of a friend's habit, and may try it. Says whether it was new.
    pub fn pick_up(&mut self, of: &Habit) -> bool {
        if self.find(of.part, of.task, of.place).is_some() {
            return false;
        }
        self.put(Habit {
            times: 2,
            worth: of.worth * 0.8,
            ..*of
        });
        true
    }
}

/// What shows on a face, each from 0 to 1. All 0 is calm.
///
/// It is worked out when somebody looks, from what is remembered anyway, and is
/// only for looking at: nothing that anybody does may depend on it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Feels {
    pub happy: f32,
    pub sad: f32,
    pub angry: f32,
    pub afraid: f32,
    pub disgusted: f32,
    pub surprised: f32,
    /// It hurts, now.
    pub pain: f32,
}

impl Feels {
    pub const CALM: Self = Self {
        happy: 0.0,
        sad: 0.0,
        angry: 0.0,
        afraid: 0.0,
        disgusted: 0.0,
        surprised: 0.0,
        pain: 0.0,
    };

    /// The stronger of these and `other`, feeling by feeling, in the order of
    /// the fields.
    #[must_use]
    pub fn over(self, other: [f32; 7]) -> Self {
        let mut f = self.all();
        f.iter_mut().zip(other).for_each(|(a, b)| *a = a.max(b));
        let [happy, sad, angry, afraid, disgusted, surprised, pain] = f;
        Self { happy, sad, angry, afraid, disgusted, surprised, pain }
    }

    /// In the order of the fields.
    pub fn all(self) -> [f32; 7] {
        [
            self.happy,
            self.sad,
            self.angry,
            self.afraid,
            self.disgusted,
            self.surprised,
            self.pain,
        ]
    }

    pub fn from_all([happy, sad, angry, afraid, disgusted, surprised, pain]: [f32; 7]) -> Self {
        Self {
            happy,
            sad,
            angry,
            afraid,
            disgusted,
            surprised,
            pain,
        }
    }

    /// So much of `other` on top. Never past 1.
    pub fn and(self, other: Self, much: f32) -> Self {
        let (a, b) = (self.all(), other.all());
        Self::from_all(std::array::from_fn(|i| {
            1.0 - (1.0 - a[i]) * (1.0 - (b[i] * much).clamp(0.0, 1.0))
        }))
    }

    pub fn is_calm(self) -> bool {
        self.all().iter().all(|f| *f < 0.02)
    }
}
