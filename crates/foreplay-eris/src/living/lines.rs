//! What people say to the player, in words for a voice.
//!
//! A line is put together from what is true for the speaker right now: whether they know the
//! player and for what, who told them, what is on their mind, and what kind of person they are.
//! Nothing here decides anything; [`crate::living::encounter`] has already done that.

use crate::inner::Source;
use crate::living::encounter::{Cue, Does};
use crate::living::life::*;
use crate::living::rng::Rng;
use crate::living::story::{EventId, What};
use crate::living::world::World;

/// Every sentence people can say to the player that names nobody: what a voice has to have ready.
/// What they say is put together from these, one after the other.
pub fn sentences() -> Vec<String> {
    let mut all = std::collections::BTreeSet::new();
    // They are read off this file, up to its tests, so that no line can be forgotten.
    let here = include_str!("lines.rs");
    let here = here.rsplit_once("\n#[cfg(test)]\n").map_or(here, |h| h.0);
    let from = here.find("\n    pub(crate) fn words(").unwrap_or(0);
    for line in here[from..].lines().filter(|l| !l.trim_start().starts_with("//")) {
        // Between the quotation marks.
        for said in line.split('"').skip(1).step_by(2) {
            let said = said.replace("{whom}'s", "my").replace("{whom}", "me");
            all.extend(in_sentences(&said).filter(|s| !s.contains('{')).map(String::from));
        }
    }
    all.into_iter().collect()
}

/// The sentences of what somebody says.
pub fn in_sentences(said: &str) -> impl Iterator<Item = &str> {
    said.split_inclusive(['.', '!', '?'])
        .map(str::trim)
        .filter(|s| s.len() > 1 && s.ends_with(['.', '!', '?']))
}

impl World {
    /// What `who` says to the player as they do this. Empty when nothing.
    pub(crate) fn words(&self, who: Id, cue: Cue, does: Does, because: EventId) -> String {
        let mut dice = Rng::new(
            self.seed ^ (u64::from(who) << 32) ^ u64::from(self.now) ^ ((cue as u64) << 57),
        );
        let mut one_of = |all: &[&str]| dice.pick(all).map_or(String::new(), |s| (*s).into());
        let n = self.who(who).nature;
        let rough = n.hot > 0.55 || self.who(who).drunk > 0.4;
        match (cue, does) {
            (Cue::Greeted, _) if self.player.is_some_and(|p| self.stranger_at_home(p, who)) => {
                match does {
                    Does::Warns => one_of(&[
                        "What are you doing in my home?",
                        "Who let you in?",
                        "Wrong door. Out.",
                    ]),
                    Does::TellsPolice => one_of(&["I'm calling the police!", "Somebody help!"]),
                    _ => one_of(&["Who are you? Get out!", "Please don't hurt me."]),
                }
            }
            (Cue::Greeted, Does::Greets) => {
                let hello = self.hello(who, &mut one_of);
                match self.on_their_mind(who) {
                    Some(more) => format!("{hello} {more}"),
                    None => hello,
                }
            }
            (Cue::Greeted, Does::Brushes) => self
                .on_their_mind(who)
                .unwrap_or_else(|| one_of(&["Not now.", "Do I know you?", "Yeah. Bye."])),
            (Cue::Greeted, Does::Warns | Does::Swears | Does::Flees) => {
                if let Some(why) = self.reproach(who, because) {
                    let end = match does {
                        Does::Warns => one_of(&["Keep your distance.", "Don't come any closer."]),
                        Does::Swears => one_of(&["Go to hell.", "You've got some nerve."]),
                        _ => one_of(&["Leave me alone!", "Please, just go!"]),
                    };
                    format!("{why} {end}")
                } else if self.guise().gun {
                    one_of(&[
                        "Put that away. Now.",
                        "Easy with that gun.",
                        "Oh God, a gun!",
                    ])
                } else if self.guise().mask {
                    one_of(&[
                        "Take that thing off your face first.",
                        "What's with the mask?",
                    ])
                } else {
                    one_of(&["You again. No.", "We're done talking."])
                }
            }
            (Cue::Insulted, Does::Laughs) => one_of(&[
                "Ha! Look who's talking.",
                "Love you too.",
                "That all you've got?",
            ]),
            (Cue::Insulted, Does::Swears) if rough => {
                one_of(&["Screw you!", "Say that again. Go on.", "Shut your mouth!"])
            }
            (Cue::Insulted, Does::Swears) => one_of(&[
                "Who raised you?",
                "What a charming person you are.",
                "Same to you.",
            ]),
            (Cue::Insulted, Does::Warns) => {
                one_of(&["I'm not in the mood.", "Walk away.", "That's enough."])
            }
            (Cue::Insulted, Does::Fights) => one_of(&["That's it!", "I warned you!", "Come here!"]),
            (Cue::Insulted, Does::Flees) => one_of(&["What did I do?", "Leave me alone."]),
            (Cue::Calmed, Does::Settles) => one_of(&[
                "Fine. Forget it.",
                "All right. All right.",
                "Just watch your mouth.",
            ]),
            (Cue::Calmed, Does::Swears) => one_of(&["Don't tell me to calm down!", "Too late!"]),
            (Cue::Calmed, _) => one_of(&["Then back off.", "Say sorry and mean it."]),
            (Cue::Struck, Does::Fights) => {
                one_of(&["You'll be sorry for that!", "Big mistake!", "Come here!"])
            }
            (Cue::Struck, Does::Shoots) => one_of(&["Your last mistake!", "Get back!"]),
            (Cue::Struck, Does::Freezes) => one_of(&["Help me...", "Please, no more."]),
            (Cue::Struck, _) => one_of(&["Stop! Please!", "Somebody help me!", "Get off me!"]),
            (Cue::Threatened, Does::Fights) => one_of(&["Try it!", "Wrong person, friend."]),
            (Cue::Threatened, Does::Warns) => {
                one_of(&["You don't scare me.", "Think about what you do next."])
            }
            (Cue::Threatened, Does::Shoots) => one_of(&["Get back!", "I said back!"]),
            (Cue::Threatened, _) => one_of(&["Okay, okay!", "I don't want trouble!", "Help!"]),
            (Cue::GunOut, Does::Stops) => "Police! Drop the gun!".into(),
            (Cue::GunOut, Does::Warns) => one_of(&[
                "You're not the only one with a gun.",
                "Put it down. I've got one too.",
            ]),
            (Cue::GunOut, Does::Flees) => {
                one_of(&["They've got a gun!", "Run!", "Get out, get out!"])
            }
            (Cue::GunOut, Does::Freezes) => {
                one_of(&["Don't shoot. Please.", "I'm not moving. See?", ""])
            }
            (Cue::GunOut, _) => one_of(&["I'm calling the police!", "Somebody call the police!"]),
            (Cue::HeldUp, Does::Complies) if self.who(who).poor() > 0.5 => {
                "Take it. They don't pay me enough for this.".into()
            }
            (Cue::HeldUp, Does::Complies) => one_of(&[
                "Take it. It isn't my money.",
                "Here. Just go.",
                "Okay. It's open.",
            ]),
            (Cue::HeldUp, Does::Alarms) => one_of(&[
                "Okay. Slowly. The drawer sticks.",
                "Sure. Give me a second.",
            ]),
            (Cue::HeldUp, Does::Refuses) => {
                one_of(&["No.", "With what? Get out of here.", "You must be joking."])
            }
            (Cue::HeldUp, Does::Fights | Does::Shoots) => {
                one_of(&["Not in my shop!", "Not today!", "Wrong shop!"])
            }
            (Cue::HeldUp, _) => one_of(&["Take it all! I'm going!", "Please don't hurt me!"]),
            (Cue::CarTaken, Does::Fights | Does::Shoots) => {
                one_of(&["Get out of my car!", "Oh no you don't!", "That's MY car!"])
            }
            (Cue::CarTaken, Does::TellsPolice) => {
                one_of(&["Hey! Police!", "I know my plates, you know!"])
            }
            (Cue::CarTaken, Does::Flees) => one_of(&["Take it! Take it!", "Okay! Keys are in!"]),
            (Cue::Followed, Does::Greets) => one_of(&[
                "You again! Are we going the same way?",
                "We keep running into each other.",
            ]),
            (Cue::Followed, Does::Warns | Does::Fights) => {
                let why = self.reproach(who, because).unwrap_or_default();
                let ask = one_of(&[
                    "Why are you following me?",
                    "That's the third time I've seen you today.",
                    "Can I help you with something?",
                ]);
                format!("{why} {ask}").trim_start().into()
            }
            (Cue::Followed, Does::TellsPolice) => one_of(&[
                "I'm going to the police.",
                "Let's see what the police say about you.",
            ]),
            (Cue::Followed, _) => one_of(&["Leave me alone!", ""]),
            (Cue::Found, Does::Stops) => one_of(&[
                "Police! Stop right there!",
                "You there! Hands where I can see them!",
            ]),
            _ => String::new(),
        }
    }

    fn hello(&self, who: Id, one_of: &mut impl FnMut(&[&str]) -> String) -> String {
        let player = self.player.filter(|&p| !self.hidden(p));
        let like = player.map_or(0.0, |p| self.who(who).likes(p));
        let h = hour(self.now);
        if like > 0.45 {
            let name = player.map_or("", |p| self.beings[p as usize].name.as_str());
            let first = name.split(' ').next().unwrap_or("you");
            return format!(
                "{first}! {}",
                one_of(&["Good to see you.", "There you are."])
            );
        }
        match h {
            h if (4.0..11.0).contains(&h) => one_of(&["Morning.", "Good morning."]),
            h if (17.0..22.0).contains(&h) => one_of(&["Evening.", "Good evening."]),
            _ => one_of(&["Hi.", "Hello.", "Hey."]),
        }
    }

    /// Why they are where they are, or what weighs on them, as they would tell a stranger.
    fn on_their_mind(&self, who: Id) -> Option<String> {
        let p = self.who(who);
        let b = &self.beings[who as usize];
        let has = |w: Why| b.why.contains(&w);
        let line = if b.health < 0.55 {
            "Sorry, I'm not well."
        } else if has(Why::Grieves) {
            "I've just buried a friend."
        } else if has(Why::ShiftStarts) && b.act != Act::Work {
            "Can't stop, my shift starts soon."
        } else if p.strain.0 > 0.7 {
            "It's been one of those weeks."
        } else if p.job.is_none()
            && !p.pension
            && p.student.is_none()
            && p.can_work()
            && p.poor() > 0.4
        {
            "You don't know anybody who's hiring?"
        } else if has(Why::Hungry) {
            "I'm starving, I need to eat something."
        } else if has(Why::InLove) {
            "I'm meeting somebody. Do I look all right?"
        } else if has(Why::Tired) || b.tired > 0.8 {
            "I need my bed."
        } else if has(Why::Strikes) {
            "We're not going back in until they pay us properly."
        } else if matches!(b.act, Act::Work) {
            match self.rng_peek(who, 5) {
                0 => "Busy day here.",
                1 => "I'm working. Make it quick.",
                2 if hour(self.now) > 14.0 => "Nearly done for today.",
                _ => return None,
            }
        } else if has(Why::Lonely) {
            "Nice to talk to somebody."
        } else {
            return None;
        };
        Some(line.into())
    }

    /// What they hold against the player, if this event is about the player.
    fn reproach(&self, who: Id, because: EventId) -> Option<String> {
        let player = self.player?;
        if because == 0 {
            return None;
        }
        let e = self.book.events[because as usize];
        let told = self
            .who(who)
            .hearsay
            .knows(because)
            .and_then(|w| (w.about == player).then_some(w.source));
        if e.who != player && e.other != Some(player) && told.is_none() {
            return None;
        }
        let me = e.other == Some(who) || e.who == who;
        let name = |i: Id| {
            let n = &self.beings[i as usize].name;
            n.split(' ').next().unwrap_or(n).to_string()
        };
        // Somebody may have the wrong one. Then they say what they believe.
        let whom = if me {
            "me".to_string()
        } else {
            let victim = if e.who == player {
                e.other
            } else {
                Some(e.who)
            };
            victim.map_or("somebody".into(), name)
        };
        let the = e
            .place
            .map_or(String::new(), |p| self.land.places[p as usize].name.clone());
        let did = match e.what {
            What::Mugged | What::FoughtOffMugger => format!("You robbed {whom}."),
            What::HeldUp if me => "You held me up.".into(),
            What::HeldUp => format!("You held up {the}."),
            What::TookCar if me => "You took my car.".into(),
            What::TookCar => format!("You took {whom}'s car."),
            What::Fought => format!("You beat {whom} up."),
            What::Threatened => format!("You threatened {whom}."),
            What::Insulted if me => "I remember what you called me.".into(),
            What::DrewGun => "You're the one who pulled a gun.".into(),
            What::Followed if me => "You're the one who followed me.".into(),
            What::Stole | What::StoleLetGo => format!("You steal from {the}."),
            What::Burgled | What::CaughtBurglar if me => "You broke into my home.".into(),
            What::Burgled | What::CaughtBurglar => "You break into people's homes.".into(),
            _ => return None,
        };
        Some(match told {
            Some(Source::Told(by)) if by != player => {
                format!("{} told me about you. {did}", name(by))
            }
            _ => did,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_is_there_and_is_one_sentence() {
        let all = sentences();
        for s in ["Good morning.", "Get out!", "You held me up.", "You robbed me.", "You took my car.", "Help me."] {
            assert!(all.iter().any(|a| a == s), "{s}");
        }
        assert!(all.len() > 100 && all.iter().all(|s| in_sentences(s).count() == 1), "{all:?}");
        assert!(all.iter().all(|s| s.starts_with(|c: char| c.is_uppercase())), "{all:?}");
    }
}
