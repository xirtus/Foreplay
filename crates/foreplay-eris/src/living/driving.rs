//! Why people drive the way they do.
//!
//! Nobody is a "fast driver" or a "slow driver" by a dice roll. Somebody rushes
//! because one more missed shift costs the job, crawls because work is where
//! the people are who can't stand them, or looks for a car to brake in front
//! of because the rent is due and the insurer pays.

use crate::living::land::PlaceId;
use crate::living::life::*;
use crate::living::story::{EventId, What};
use crate::living::street::Driver;
use crate::living::world::{Purse, World};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    Late,
    /// Has missed shifts before, and needs this job.
    FearsForTheJob,
    HatesTheJob,
    LikesTheJob,
    /// Off to see somebody dear.
    LooksForwardToIt,
    Starving,
    Hurt,
    /// Cannot pay for a repair.
    CannotAffordACrash,
    Drunk,
    Sleepy,
    Upset,
    /// Has a crash to remember.
    BeenInACrash,
    /// Wants to be hit, for the money.
    WantsToBeHit,
}

impl Reason {
    pub fn words(self) -> &'static str {
        match self {
            Self::Late => "late",
            Self::FearsForTheJob => "afraid to lose the job",
            Self::HatesTheJob => "in no hurry to get to a job they hate",
            Self::LikesTheJob => "likes the job",
            Self::LooksForwardToIt => "looking forward to it",
            Self::Starving => "too hungry to be patient",
            Self::Hurt => "hurt and wants a doctor",
            Self::CannotAffordACrash => "cannot afford a scratch on the car",
            Self::Drunk => "drunk",
            Self::Sleepy => "fighting sleep",
            Self::Upset => "upset, and it shows",
            Self::BeenInACrash => "careful since the crash",
            Self::WantsToBeHit => "broke, and looking for a car to brake in front of",
        }
    }

    /// Added to the share of the speed limit and the seconds of distance; times
    /// patience, and how often the mind is not on the road.
    fn effect(self) -> (f32, f32, f32, f32) {
        match self {
            Self::Late => (0.18, -0.2, 0.7, 1.6),
            Self::FearsForTheJob => (0.12, -0.25, 0.6, 1.5),
            Self::HatesTheJob => (-0.2, 0.4, 1.8, 2.5),
            Self::LikesTheJob => (0.04, 0.0, 1.0, 0.9),
            Self::LooksForwardToIt => (0.07, 0.0, 1.0, 1.4),
            Self::Starving => (0.08, -0.15, 0.7, 1.8),
            Self::Hurt => (0.15, 0.0, 0.7, 2.0),
            Self::CannotAffordACrash => (-0.08, 0.4, 1.3, 0.7),
            Self::Drunk => (0.05, -0.1, 1.0, 1.0),
            Self::Sleepy => (-0.05, 0.0, 1.0, 1.0),
            Self::Upset => (0.09, -0.3, 0.5, 3.0),
            Self::BeenInACrash => (-0.1, 0.5, 1.4, 0.5),
            Self::WantsToBeHit => (-0.2, 0.0, 3.0, 0.2),
        }
    }
}

impl World {
    /// How somebody feels about their work, from -1 to 1: the people there,
    /// and how worn down they are.
    pub fn job_feel(&self, id: Id) -> f32 {
        let p = self.who(id);
        let Some(job) = p.job else { return 0.0 };
        let place = self.jobs[job as usize].place;
        let there = |t: &&Tie| {
            let j = self.who(t.who).job;
            j.is_some_and(|j| self.jobs[j as usize].place == place)
        };
        let (sum, n) = p
            .ties
            .iter()
            .filter(there)
            .fold((0.0, 0.0), |(s, n), t| (s + t.like, n + 1.0));
        // Enemies weigh more than friends make up for.
        let worst = p
            .ties
            .iter()
            .filter(there)
            .fold(0.0f32, |w, t| w.min(t.like));
        (sum / (n + 1.0) + 0.6 * worst + 0.35 * p.nature.diligent - 0.9 * p.strain.0 - 0.33)
            .clamp(-1.0, 1.0)
    }

    /// Everything that shapes how this person drives on the present trip.
    pub fn driving_reasons(&self, id: Id) -> Vec<Reason> {
        let b = &self.beings[id as usize];
        let p = self.who(id);
        let mut out = Vec::new();
        let act = b.trip.as_ref().map(|t| t.plan.act);
        if self.wants_to_be_hit(id) {
            out.push(Reason::WantsToBeHit);
        }
        if b.trip.as_ref().is_some_and(|t| t.late) {
            out.push(Reason::Late);
            if p.missed > 0 && p.poor() > 0.4 {
                out.push(Reason::FearsForTheJob);
            }
        } else if act == Some(Act::Work) {
            match self.job_feel(id) {
                f if f < -0.15 => out.push(Reason::HatesTheJob),
                f if f > 0.22 => out.push(Reason::LikesTheJob),
                _ => {}
            }
        }
        if matches!(act, Some(Act::Visit(w)) if p.likes(w) > 0.5) {
            out.push(Reason::LooksForwardToIt);
        }
        if b.hunger > 0.9 {
            out.push(Reason::Starving);
        }
        if b.health < 0.6 {
            out.push(Reason::Hurt);
        }
        if p.drunk > 0.25 {
            out.push(Reason::Drunk);
        }
        if b.tired > 0.85 {
            out.push(Reason::Sleepy);
        }
        let now = f64::from(self.now);
        if p.strain.0 + p.nature.hot * 0.4 - p.memories.mood(now) * 0.6 > 0.75 {
            out.push(Reason::Upset);
        }
        let crash = |m: &crate::inner::Memory| {
            let what = self.book.events[m.event as usize].what;
            matches!(what, What::Crashed | What::CrashedAlone) && m.now(now) > 0.2
        };
        if p.nature.hot < 0.7 && p.memories.list.iter().any(crash) {
            out.push(Reason::BeenInACrash);
        }
        if p.poor() > 0.7 && out.is_empty() {
            out.push(Reason::CannotAffordACrash);
        }
        out
    }

    /// Broke, dishonest, cold enough, and sober enough to time it.
    pub(crate) fn wants_to_be_hit(&self, id: Id) -> bool {
        let p = self.who(id);
        let n = p.nature;
        p.poor() > 0.6
            && n.honest < 0.5
            && n.kind < 0.65
            && n.bold > 0.3
            && p.drunk < 0.3
            && p.car.is_some()
            && !p.car_broken
            && (p.staged == 0 || self.now - p.staged > 40 * DAY)
    }

    /// How this person drives today.
    pub fn driver(&self, id: Id) -> Driver {
        let p = self.who(id);
        let n = p.nature;
        let sleepy = (self.beings[id as usize].tired - 0.7).max(0.0) * 2.5;
        let (mut haste, mut distance, mut patience, mut away) = (0.0, 0.0, 1.0, 1.0);
        let reasons = self.driving_reasons(id);
        for r in &reasons {
            let (h, d, w, a) = r.effect();
            haste += h;
            distance += d;
            patience *= w;
            away *= a;
        }
        Driver {
            haste: (0.86 + 0.32 * n.bold + 0.14 * n.hot - 0.12 * (1.0 - p.at_the_wheel()) + haste)
                .clamp(0.55, 1.6),
            distance: (1.9 - 0.9 * n.hot - 0.3 * n.bold + distance).max(0.5),
            pull: 1.3 + 1.4 * n.bold,
            brake: 2.0 + 1.0 * p.at_the_wheel(),
            look_every: 0.25 + 0.3 * (1.0 - p.at_the_wheel()) + 0.9 * p.drunk + 0.4 * sleepy,
            drift_off: (0.004 + 0.012 * (1.0 - n.diligent) + 0.09 * p.drunk + 0.05 * sleepy)
                * away.min(5.0)
                * self.rules.mishaps,
            patience: (5.0 + 22.0 * (1.0 - n.hot)) * patience,
            wants_a_bump: reasons.contains(&Reason::WantsToBeHit),
        }
    }

    /// `id` braked on purpose and was hit by `by`. The insurer pays, and may
    /// begin to wonder.
    pub(crate) fn staged_crash(&mut self, id: Id, by: Id, near: PlaceId, crash: EventId) {
        self.who_mut(id).staged = self.now;
        let paid = self.rng.range(120_000.0, 260_000.0) as i64 / 100 * 100;
        self.pay(Purse::Outside, Purse::Person(id), paid);
        let e = self.note(What::Staged, id, Some(by), Some(near), crash, paid);
        if self.rng.chance(0.4) {
            self.report(by, e, near, id, false, 6.0, paid);
        }
    }
}
