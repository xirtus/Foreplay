//! Who wears makeup, which look, and what for.
//!
//! [`World::made_up`] says what is on somebody's face now. It follows from their
//! age, work, money, temper, what they are getting ready for and what they have
//! been through, and from a habit that is theirs for good. The names are those
//! of the styles in `foreplay-persona`.
//!
//! How many wear it follows what people told pollsters. Of American women 26%
//! never do (16% under 30, 22% to 44, 36% to 64, 26% above) and about 19% do
//! every day (YouGov, 2023). More do for an evening out (84%) or a date (73%)
//! than for work, and few at home (YouGov UK, 2017). Of men fewer than one in a
//! hundred ever do: see [`MEN`].

use crate::living::circles::{CircleKind, Pastime, Value};
use crate::living::land::PlaceKind;
use crate::living::life::*;
use crate::living::nature::Season;
use crate::living::rng::Rng;
use crate::living::story::What;
use crate::living::ways::Party;
use crate::living::world::World;

/// The share of men who ever wear any.
pub const MEN: f32 = 0.008;

/// Every look this can answer with, as `foreplay_persona::makeup` names them.
pub const LOOKS: [&str; 20] = [
    "Barely there",
    "Everyday",
    "Office",
    "Dewy",
    "Sun kissed",
    "Classic red",
    "Soft glam",
    "Smoky",
    "Pin-up",
    "Sixties",
    "Disco",
    "Goth",
    "Grunge",
    "Kohl",
    "Bride",
    "Same as always",
    "Glitter",
    "Tidied",
    "Rock kohl",
    "Stage",
];

/// What somebody wears it for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum For {
    /// She feels more like herself with it.
    Herself,
    /// Has always put it on in the morning.
    Habit,
    /// To look the part, or to look awake.
    Work,
    /// Out with this person.
    Date(Id),
    /// At the home of this person.
    Party(Id),
    Wedding,
    NightOut,
    /// Meets the others of this circle.
    Circle(u32),
    /// Sings before people.
    Stage,
    /// To look rested after bad nights.
    Tired,
    /// To hide what the years did.
    Age,
    /// It says who they are.
    Statement,
    Sun,
    /// A little, to say goodbye to somebody.
    Mourning,
}

/// What is on somebody's face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MadeUp {
    /// A style of `foreplay_persona::makeup`, by name.
    pub style: &'static str,
    /// How much of it, about 1.
    pub strength: f32,
    /// 0 just put on, 1 at the end of a long day, or after tears.
    pub worn: f32,
    pub why: For,
}

/// Of a hundred women who wear it at all, how many do for this.
fn share(why: For) -> f32 {
    match why {
        For::Wedding => 0.96,
        For::Party(_) => 0.88,
        For::NightOut | For::Stage => 0.84,
        For::Date(_) => 0.80,
        For::Work => 0.50,
        For::Circle(_) => 0.48,
        For::Mourning => 0.40,
        _ => 0.27,
    }
}

/// Of a hundred women this old, how many never do.
fn never(age: u32) -> f32 {
    match age {
        0..=29 => 0.16,
        30..=44 => 0.22,
        45..=64 => 0.36,
        _ => 0.26,
    }
}

impl World {
    /// The makeup somebody has on now, or `None` for a bare face. The world does
    /// not know who is a man: the game does, by the body it gave them.
    ///
    /// For whoever draws them. Nothing here may decide by it.
    pub fn made_up(&self, id: Id, man: bool) -> Option<MadeUp> {
        let b = &self.beings[id as usize];
        if !b.alive || !self.is_person(id) || self.who(id).age < 18 {
            return None;
        }
        if matches!(b.act, Act::Sleep | Act::Wash | Act::Heal | Act::Jail) {
            return None;
        }
        let p = self.who(id);
        let mut own = Rng::new(self.seed ^ 0xfa5e ^ (u64::from(id) << 32));
        let (keen, taste, hand) = (own.unit(), own.unit(), own.unit());
        if man && keen >= MEN {
            return None;
        }
        let (why, since) = self.occasion(id)?;
        let tired = 0.5 * p.strain.0 + 0.5 * b.tired;
        if !man {
            let bare = never(p.age);
            if keen < bare {
                return None;
            }
            // No two mornings are the same: some days there is no time for it.
            let day =
                Rng::new(self.seed ^ (u64::from(id) << 32) ^ u64::from(since / DAY)).bell() - 0.5;
            let moved = 0.10 * day + 0.10 * (p.nature.social - 0.5) - 0.12 * p.poor() * (1.0 - p.nature.diligent)
                // Whoever has given up on the day leaves her face as it is.
                - 0.25 * (p.strain.0 - 0.6).max(0.0);
            if (keen - bare) / (1.0 - bare) < 1.0 - share(why) - moved {
                return None;
            }
        }
        let plain = matches!(why, For::Habit | For::Work | For::Circle(_));
        let style = if man {
            self.his(id, taste, why)
        } else {
            self.hers(id, taste, why)
        };
        let why = match why {
            // Worn to be noticed, whatever the day.
            _ if plain && matches!(style, "Goth" | "Grunge" | "Pin-up" | "Rock kohl") => {
                For::Statement
            }
            For::Habit if style == "Sun kissed" => For::Sun,
            For::Habit | For::Work if tired > 0.6 => For::Tired,
            // What pollsters hear most from those over 45, after habit.
            For::Habit if p.age >= 45 && taste * 7.0 % 1.0 < 0.36 => For::Age,
            For::Habit if taste * 7.0 % 1.0 > 0.5 => For::Herself,
            w => w,
        };
        let hours = self.now.saturating_sub(since) as f32 / HOUR as f32;
        let tears = (self.feels(id).sad - 0.6).max(0.0) * 1.5;
        let strength = 0.82 + 0.3 * hand + 0.08 * p.nature.bold - 0.18 * p.poor();
        Some(MadeUp {
            style,
            strength,
            worn: (hours / 15.0 + 0.2 * p.grime + tears).clamp(0.0, 1.0),
            why,
        })
    }

    /// What they would put it on for, and when they did.
    fn occasion(&self, id: Id) -> Option<(For, Time)> {
        let (now, b, p) = (self.now, &self.beings[id as usize], self.who(id));
        let act = b.trip.as_ref().map_or(b.act, |t| t.plan.act);
        let began = if b.trip.is_some() { now } else { b.since };
        // An hour to get ready.
        let ready = |t: Time| t.saturating_sub(HOUR);
        let during = |at: Time, lasts: Time| (ready(at)..at + lasts).contains(&now);
        if let Act::Mourn(_) = act {
            return Some((For::Mourning, ready(began)));
        }
        if let Act::Date(with) = act {
            return Some((For::Date(with), ready(began)));
        }
        if let Some(d) = p.heart.date.filter(|d| during(d.at, 3 * HOUR)) {
            return Some((For::Date(d.with), ready(d.at)));
        }
        let mine = |x: &&Party| x.host == id || x.guests.contains(&id);
        if let Some(x) = self
            .parties
            .iter()
            .filter(mine)
            .find(|x| during(x.at, 3 * HOUR))
        {
            let couple = x.host == id || self.partner(id) == Some(x.host);
            let e = self.book.events[x.because as usize];
            let why = if couple && e.what == What::Married {
                For::Wedding
            } else {
                For::Party(x.host)
            };
            return Some((why, ready(x.at)));
        }
        let club = |c: u32, of| self.circles[c as usize].kind == CircleKind::Club(of);
        let out = match act {
            // It runs before they do.
            Act::Circle(c) if club(c, Pastime::Running) => return None,
            Act::Party(host) => Some(For::Party(host)),
            Act::Bar | Act::Cards if dark(now) > 0.3 => Some(For::NightOut),
            Act::Circle(c) if club(c, Pastime::Singing) => Some(For::Stage),
            Act::Circle(c) => Some(For::Circle(c)),
            // On the way home from the bar it is still on.
            _ if b.trip.is_some() && self.kind(b.at) == PlaceKind::Bar && dark(now) > 0.3 => {
                Some(For::NightOut)
            }
            _ => None,
        };
        if let Some(why) = out {
            return Some((why, ready(began)));
        }
        if let Some(j) = p.job.map(|j| &self.jobs[j as usize]) {
            let (start, end) = j.shift(now);
            if start != Time::MAX && now >= ready(start) && now < end {
                return Some((For::Work, ready(start)));
            }
            // Home from work it stays on until bed.
            if let Some((start, _)) = j.last_shift(now).filter(|s| now < s.1 + 4 * HOUR) {
                return Some((For::Work, ready(start)));
            }
        }
        // On a day of one's own it goes on after breakfast and off before bed.
        let morning = now / DAY * DAY + 9 * HOUR;
        (morning..morning + 13 * HOUR)
            .contains(&now)
            .then_some((For::Habit, morning))
    }

    fn hers(&self, id: Id, taste: f32, why: For) -> &'static str {
        let p = self.who(id);
        let (n, free) = (p.nature, p.values.of(Value::Freedom));
        let young = 1.0 - rise(p.age as f32, 24.0, 42.0);
        match why {
            For::Wedding => return "Bride",
            For::Mourning => return "Barely there",
            _ => {}
        }
        // Some have one look and wear it to everything.
        let odd = 0.05 * (0.4 + free.max(0.0)) * (0.35 + 1.3 * young);
        if taste < odd {
            return if n.social < 0.45 { "Goth" } else { "Grunge" };
        }
        if taste < odd + 0.02 * (0.5 + n.bold) {
            return "Pin-up";
        }
        if p.age >= 60 && taste < 0.60 {
            return "Same as always";
        }
        // The same taste again, for what is left of it.
        let t = taste * 13.0 % 1.0;
        let evening = |bold: f32| {
            let dear = p.poor() < 0.7;
            match bold {
                x if x > 0.80 && young > 0.6 => "Glitter",
                x if x > 0.70 => "Disco",
                x if x > 0.55 => "Smoky",
                x if x > 0.52 => "Sixties",
                x if x > 0.33 && dear => "Soft glam",
                x if x > 0.22 => "Classic red",
                x if x > 0.12 => "Kohl",
                _ => "Everyday",
            }
        };
        let summer = self.season() == Season::Summer;
        match why {
            // Two people at a table are close: less glitter than at a party.
            For::Date(_) => evening((0.55 * t + 0.35 * n.bold).min(0.69)),
            For::Party(_) => evening(0.65 * t + 0.45 * n.bold),
            For::NightOut | For::Stage => evening((0.6 * t + 0.35 * n.bold).min(0.78)),
            For::Work => {
                let trade = p.job.map(|j| self.jobs[j as usize].trade);
                match trade {
                    // Heat, oil and gloves leave little of it.
                    Some(
                        Trade::Cook | Trade::Mechanic | Trade::Hand | Trade::Mill | Trade::Nurse,
                    ) => {
                        if t < 0.7 {
                            "Barely there"
                        } else {
                            "Everyday"
                        }
                    }
                    Some(Trade::Barkeep) => evening((0.5 * t + 0.35 * n.bold).min(0.6)),
                    _ if n.diligent > 0.45 => "Office",
                    _ => "Everyday",
                }
            }
            _ if summer && t < 0.45 => "Sun kissed",
            _ if young > 0.5 && t > 0.62 => "Dewy",
            _ if t > 0.30 + 0.25 * p.poor() => "Everyday",
            _ if t > 0.24 => "Kohl",
            _ => "Barely there",
        }
    }

    fn his(&self, id: Id, taste: f32, why: For) -> &'static str {
        let p = self.who(id);
        let loud = 0.5 * p.nature.bold + 0.5 * p.values.of(Value::Freedom).max(0.0);
        match why {
            For::Stage => "Stage",
            _ if p.age < 50 && loud + 0.5 * taste > 0.55 => "Rock kohl",
            _ => "Tidied",
        }
    }

    /// Why it is on, in words.
    pub fn made_up_for(&self, m: &MadeUp) -> String {
        let name = |x: Id| self.beings[x as usize].name.as_str();
        match m.why {
            For::Herself => "feels surer of herself with it".into(),
            For::Habit => "puts it on every time she goes out".into(),
            For::Work => "wants to look right at work".into(),
            For::Date(x) => format!("is out with {}", name(x)),
            For::Party(x) => format!("a party at {}'s", name(x)),
            For::Wedding => "it is her wedding".into(),
            For::NightOut => "a night out".into(),
            For::Circle(c) => format!("meets {}", self.circles[c as usize].name),
            For::Stage => "sings before people".into(),
            For::Tired => "wants to look as if she had slept".into(),
            For::Age => "would rather not look her age".into(),
            For::Statement => "it says who they are".into(),
            For::Sun => "it is summer".into(),
            For::Mourning => "a little, to say goodbye".into(),
        }
    }
}
