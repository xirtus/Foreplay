//! What an animal feels, in its face: every kind has its own list of face muscles,
//! and a table of which of them each feeling draws, how far and how often. A
//! [`Mien`] mixes the feelings and moves the muscles as fast as that kind can.
//!
//! Its voice goes on top: [`Mien::utter`] shapes the mouth for a howl, a hiss or a
//! whinny, and [`Mien::loud`] opens it with the sound.
//!
//! It gives numbers only, 0 at rest to 1 drawn all the way, left and right apart.
//! A body turns them into its own bones. Blinks and looks have clocks of their own
//! ([`crate::Glance`], [`crate::wink`]) and are laid on top.
//!
//! The lists follow the coding systems made for each kind from its anatomy:
//! DogFACS, CatFACS and EquiFACS. They count 16, 21 and 17 movements, against 27
//! for people (Wathan and others 2015, 10.1371/journal.pone.0131738, whose table
//! names the muscles of the horse).
//!
//! Measured:
//! - Wolves and dogs, share of events in which it was seen (Hobkirk and Twiss 2024,
//!   10.1038/s41598-024-61110-6). Anger: nose wrinkled and upper lip up 80 % and
//!   34 %, ears forward 30 and 12, jaw down 29 and 7, tongue out 29 and 5. Interest:
//!   sniffing 46 and 17. Curiosity: ears drawn together 31 and 12. Fear: jaw down 11
//!   and 2. Wolves show anger more plainly than dogs do.
//! - Dogs that hope for food draw their ears together; those that wait in vain lay
//!   them flat, part the lips, drop the jaw and lick the nose more (Bremhorst and
//!   others 2019, PMC6917793).
//! - 92 % of the fibres in two muscles of dogs' mouths are fast ones, in wolves 33 %:
//!   a dog's face is quick, a wolf's holds what it shows (Burrows and others 2025,
//!   PMC11967504).
//! - Cats: vexed ones hiss, wrinkle the nose, lift the upper and drop the lower lip,
//!   open and stretch the mouth, show the tongue and lay the ears flat. Frightened
//!   ones turn the ears back and half shut the eyes. Those at ease have the ears
//!   forward and together and the whiskers back (Bennett and others 2017,
//!   PubMed 28341145).
//! - Horses under stress widen the nostrils, lift the upper lid, show the white of
//!   the eye, lift the inner brow and flick their ears (Lundblad and others 2021,
//!   PMC8177539).
//!
//! - Cats purr with the mouth shut, growl with it a little open, hiss with it open
//!   and the teeth bare, and shut an open mouth slowly as they mew (review of 2020,
//!   PMC7000907).
//!
//! Guessed: how the others call (wolves and dogs, and the horse: a whinny with the
//! mouth open, a nicker with it shut), how far each muscle goes, the seconds, every share that is not named
//! above, and what sleep, play, pain and courting look like, which follows what
//! handbooks of behaviour say. That a cat shows little from day to day is a choice:
//! its muscles could do more.

pub mod apes;

/// What an animal can feel. A [`Mood`] mixes them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Feeling {
    Calm,
    Alert,
    Fright,
    Threat,
    Courting,
    Sleepy,
    Play,
    Pain,
    Eating,
}

const FEELINGS: usize = 9;

impl Feeling {
    pub const ALL: [Self; FEELINGS] = [
        Self::Calm,
        Self::Alert,
        Self::Fright,
        Self::Threat,
        Self::Courting,
        Self::Sleepy,
        Self::Play,
        Self::Pain,
        Self::Eating,
    ];
}

/// How strongly it feels each, 0 to 1. What is left up to 1 is calm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mood([f32; FEELINGS]);

impl Mood {
    #[must_use]
    pub fn of(feeling: Feeling, strength: f32) -> Self {
        Self::default().and(feeling, strength)
    }

    /// The same with one more feeling in it.
    #[must_use]
    pub fn and(mut self, feeling: Feeling, strength: f32) -> Self {
        self.0[feeling as usize] = if strength.is_finite() { strength.clamp(0.0, 1.0) } else { 0.0 };
        self
    }

    /// The share of each, which add up to 1 at most.
    fn shares(&self) -> [f32; FEELINGS] {
        let mut all = self.0;
        all[0] = 0.0;
        let sum: f32 = all.iter().sum();
        if sum > 1.0 {
            all = all.map(|w| w / sum);
        }
        all[0] = (1.0 - sum).max(0.0);
        all
    }
}

/// A muscle, or several that always work together.
#[derive(Clone, Copy, Debug)]
pub struct Mover {
    pub name: &'static str,
    /// Its number in the coding system of the kind.
    pub code: &'static str,
    /// Seconds in which it does two thirds of its way, drawn and let go.
    pub takes: [f32; 2],
    /// Whether there is one on each side.
    pub pair: bool,
}

const fn both(name: &'static str, code: &'static str, takes: [f32; 2]) -> Mover {
    Mover { name, code, takes, pair: true }
}

const fn one(name: &'static str, code: &'static str, takes: [f32; 2]) -> Mover {
    Mover { name, code, takes, pair: false }
}

/// What one feeling does with one muscle.
#[derive(Clone, Copy, Debug)]
pub struct Show {
    pub name: &'static str,
    /// How far it is drawn.
    pub far: f32,
    /// In which share of the times it is felt.
    pub often: f32,
    /// In which share of those on one side alone.
    pub alone: f32,
    /// Those with the same number, but 0, come together or not at all.
    pub with: u8,
}

const fn show(name: &'static str, far: f32, often: f32) -> Show {
    Show { name, far, often, alone: 0.0, with: 0 }
}

impl Show {
    const fn alone(self, alone: f32) -> Self {
        Self { alone, ..self }
    }

    const fn with(self, with: u8) -> Self {
        Self { with, ..self }
    }
}

/// The face of a kind.
#[derive(Debug)]
pub struct Visage {
    pub name: &'static str,
    pub movers: &'static [Mover],
    /// What each feeling shows, in the order of [`Feeling::ALL`].
    pub shows: [&'static [Show]; FEELINGS],
    /// Seconds after which it may show the same feeling another way.
    pub holds: f32,
    /// The sounds it can make.
    pub calls: &'static [Call],
}

/// The shape of a face that makes a sound.
#[derive(Debug)]
pub struct Call {
    pub name: &'static str,
    pub draws: &'static [Draw],
}

/// What a sound does with one muscle, whatever the animal feels.
#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub name: &'static str,
    /// How far it is drawn for as long as the call goes on, and how much further
    /// where it is loudest.
    pub held: f32,
    pub loud: f32,
}

const fn draw(name: &'static str, held: f32, loud: f32) -> Draw {
    Draw { name, held, loud }
}

pub const HOWL: &str = "howl";
pub const BARK: &str = "bark";
pub const GROWL: &str = "growl";
pub const WHINE: &str = "whine";
pub const MEOW: &str = "meow";
pub const HISS: &str = "hiss";
pub const PURR: &str = "purr";
pub const WHINNY: &str = "whinny";
pub const NICKER: &str = "nicker";
pub const SNORT: &str = "snort";

const DOG_CALLS: &[Call] = &[
    // The lips make a funnel over the teeth.
    Call {
        name: HOWL,
        draws: &[
            draw(PUCKER, 0.7, 0.3),
            draw(LIPS_PART, 0.4, 0.4),
            draw(JAW, 0.15, 0.30),
            draw(SNARL, 0.0, 0.0),
            draw(LIP_CORNER, 0.0, 0.0),
            draw(TONGUE, 0.0, 0.0),
            draw(EARS_BACK, 0.6, 0.2),
            draw(EYE_SHUT, 0.25, 0.25),
        ],
    },
    Call { name: BARK, draws: &[draw(LIPS_PART, 0.2, 0.7), draw(JAW, 0.0, 0.75), draw(PUCKER, 0.2, 0.3), draw(TONGUE, 0.0, 0.0)] },
    Call { name: GROWL, draws: &[draw(LIPS_PART, 0.3, 0.2), draw(JAW, 0.05, 0.10), draw(TONGUE, 0.0, 0.0)] },
    Call { name: WHINE, draws: &[draw(LIPS_PART, 0.05, 0.15), draw(JAW, 0.0, 0.05), draw(BROW, 0.4, 0.3), draw(TONGUE, 0.0, 0.0)] },
];

const CAT_CALLS: &[Call] = &[
    Call { name: MEOW, draws: &[draw(LIPS_PART, 0.1, 0.8), draw(JAW, 0.0, 0.60), draw(LIP_CORNER, 0.0, 0.3), draw(TONGUE, 0.0, 0.0)] },
    Call {
        name: HISS,
        draws: &[
            draw(LIPS_PART, 0.9, 0.1),
            draw(JAW, 0.6, 0.3),
            draw(UPPER_LIP, 0.8, 0.2),
            draw(NOSE, 0.8, 0.2),
            draw(LOWER_LIP, 0.6, 0.2),
        ],
    },
    Call { name: GROWL, draws: &[draw(LIPS_PART, 0.15, 0.2), draw(JAW, 0.05, 0.10), draw(TONGUE, 0.0, 0.0)] },
    Call { name: PURR, draws: &[draw(LIPS_PART, 0.0, 0.0), draw(JAW, 0.0, 0.0), draw(TONGUE, 0.0, 0.0)] },
];

const HORSE_CALLS: &[Call] = &[
    Call {
        name: WHINNY,
        draws: &[
            draw(LIPS_PART, 0.5, 0.4),
            draw(JAW, 0.15, 0.40),
            draw(NOSTRIL, 0.7, 0.3),
            draw(LOWER_LIP_HANGS, 0.0, 0.0),
            draw(TONGUE, 0.0, 0.0),
        ],
    },
    Call { name: NICKER, draws: &[draw(LIPS_PART, 0.0, 0.0), draw(JAW, 0.0, 0.0), draw(NOSTRIL, 0.3, 0.5), draw(PUCKER, 0.2, 0.2)] },
    Call { name: SNORT, draws: &[draw(LIPS_PART, 0.0, 0.0), draw(JAW, 0.0, 0.0), draw(NOSTRIL, 0.4, 0.6)] },
];

// Names that all kinds share, so that a body can ask for them.
pub const BROW: &str = "inner brow up";
pub const LID: &str = "upper lid up";
pub const EYE_SHUT: &str = "eye shut";
pub const EYE_WHITE: &str = "eye white";
pub const SNARL: &str = "nose wrinkled, upper lip up";
pub const NOSE: &str = "nose wrinkled";
pub const UPPER_LIP: &str = "upper lip up";
pub const LIP_CORNER: &str = "lip corner back";
pub const LOWER_LIP: &str = "lower lip down";
pub const PUCKER: &str = "lips forward";
pub const LIPS_PART: &str = "lips apart";
pub const JAW: &str = "jaw down";
pub const STRETCH: &str = "mouth stretched";
pub const TONGUE: &str = "tongue out";
pub const LICK: &str = "nose licked";
pub const PANT: &str = "panting";
pub const SNIFF: &str = "sniffing";
pub const NOSTRIL: &str = "nostril wide";
pub const EARS_FORWARD: &str = "ears forward";
pub const EARS_IN: &str = "ears together";
pub const EARS_FLAT: &str = "ears flat";
pub const EARS_BACK: &str = "ears turned back";
pub const EARS_DOWN: &str = "ears down";
pub const WHISKERS_FORWARD: &str = "whiskers forward";
pub const WHISKERS_BACK: &str = "whiskers back";
pub const SHARP_LIP: &str = "upper lip pulled up sharply";
pub const CHIN: &str = "chin up";
pub const LIP_CURL: &str = "upper lip curled";
pub const LIP_PRESS: &str = "lips pressed";
pub const LOWER_LIP_HANGS: &str = "lower lip hangs";
pub const JAW_SIDEWAYS: &str = "jaw sideways";

/// The dog's face, whose mouth has 9 fast fibres in 10.
const DOG_MOVERS: &[Mover] = &[
    both(BROW, "AU101", [0.12, 0.25]),
    both(EYE_SHUT, "AU143", [0.10, 0.20]),
    both(SNARL, "AU109+110", [0.09, 0.18]),
    both(LIP_CORNER, "AU12", [0.10, 0.20]),
    both(LOWER_LIP, "AU116", [0.09, 0.18]),
    one(PUCKER, "AU118", [0.09, 0.18]),
    one(LIPS_PART, "AU25", [0.08, 0.16]),
    one(JAW, "AU26", [0.09, 0.14]),
    one(STRETCH, "AU27", [0.12, 0.20]),
    one(TONGUE, "AD19", [0.12, 0.16]),
    one(PANT, "AD126", [0.30, 0.60]),
    one(LICK, "AD137", [0.10, 0.12]),
    one(SNIFF, "AD40", [0.10, 0.15]),
    both(EARS_FORWARD, "EAD101", [0.10, 0.22]),
    both(EARS_IN, "EAD102", [0.10, 0.22]),
    both(EARS_FLAT, "EAD103", [0.10, 0.25]),
    both(EARS_BACK, "EAD104", [0.10, 0.22]),
    both(EARS_DOWN, "EAD105", [0.14, 0.28]),
];

/// The wolf's: the same muscles but slower ones that hold on longer, and hardly any
/// for the inner brow.
const WOLF_MOVERS: &[Mover] = &[
    both(BROW, "AU101", [0.18, 0.35]),
    both(EYE_SHUT, "AU143", [0.12, 0.24]),
    both(SNARL, "AU109+110", [0.15, 0.40]),
    both(LIP_CORNER, "AU12", [0.18, 0.45]),
    both(LOWER_LIP, "AU116", [0.15, 0.38]),
    one(PUCKER, "AU118", [0.16, 0.45]),
    one(LIPS_PART, "AU25", [0.13, 0.32]),
    one(JAW, "AU26", [0.11, 0.18]),
    one(STRETCH, "AU27", [0.15, 0.26]),
    one(TONGUE, "AD19", [0.13, 0.20]),
    one(PANT, "AD126", [0.30, 0.60]),
    one(LICK, "AD137", [0.10, 0.12]),
    one(SNIFF, "AD40", [0.10, 0.15]),
    both(EARS_FORWARD, "EAD101", [0.10, 0.24]),
    both(EARS_IN, "EAD102", [0.10, 0.24]),
    both(EARS_FLAT, "EAD103", [0.10, 0.28]),
    both(EARS_BACK, "EAD104", [0.10, 0.24]),
    both(EARS_DOWN, "EAD105", [0.14, 0.30]),
];

/// The grey wolf: it shows more, more often and for longer than any dog.
pub static WOLF: Visage = Visage {
    name: "wolf",
    movers: WOLF_MOVERS,
    shows: [
        &[show(EARS_FORWARD, 0.25, 0.6), show(EARS_BACK, 0.35, 0.4).alone(0.6), show(LIPS_PART, 0.15, 0.3)],
        &[
            show(EARS_FORWARD, 0.95, 0.9),
            show(EARS_IN, 0.80, 0.31),
            show(SNIFF, 0.70, 0.46),
            show(BROW, 0.25, 0.2).alone(0.4),
        ],
        &[
            show(EARS_FLAT, 1.0, 0.85),
            show(EARS_DOWN, 0.6, 0.4),
            show(LIP_CORNER, 0.85, 0.7),
            show(BROW, 0.35, 0.3),
            show(JAW, 0.35, 0.11).with(1),
            show(LIPS_PART, 0.6, 0.11).with(1),
            show(LICK, 1.0, 0.2),
        ],
        // The snarl: the lip up over the teeth, its corners forward.
        &[
            show(SNARL, 1.0, 0.80).with(1).alone(0.15),
            show(LIPS_PART, 0.9, 0.80).with(1),
            show(LOWER_LIP, 0.65, 0.80).with(1),
            show(PUCKER, 0.7, 0.55),
            show(JAW, 0.45, 0.29).with(2),
            show(TONGUE, 0.35, 0.29).with(2),
            show(EARS_FORWARD, 0.9, 0.30),
            show(EARS_BACK, 0.7, 0.45),
        ],
        &[show(EARS_FORWARD, 0.7, 0.7), show(SNIFF, 0.9, 0.7), show(LICK, 1.0, 0.4), show(LIP_CORNER, 0.4, 0.4)],
        &[show(EYE_SHUT, 0.85, 1.0), show(EARS_BACK, 0.45, 0.6).alone(0.3), show(EARS_DOWN, 0.35, 0.6)],
        // The open face of play.
        &[
            show(LIPS_PART, 0.9, 0.9).with(1),
            show(JAW, 0.70, 0.9).with(1),
            show(LIP_CORNER, 0.75, 0.9).with(1),
            show(TONGUE, 0.55, 0.5),
            show(EARS_FORWARD, 0.6, 0.5),
            show(EARS_BACK, 0.6, 0.5).alone(0.3),
        ],
        &[
            show(EYE_SHUT, 0.45, 0.8),
            show(EARS_BACK, 0.8, 0.8).alone(0.2),
            show(LIP_CORNER, 0.6, 0.6),
            show(BROW, 0.3, 0.3),
            show(PANT, 0.7, 0.4),
        ],
        &[show(LICK, 1.0, 0.4), show(SNARL, 0.35, 0.5).alone(0.6), show(EARS_BACK, 0.5, 0.5), show(LIP_CORNER, 0.4, 0.4)],
    ],
    holds: 3.5,
    calls: DOG_CALLS,
};

/// Dogs: quick, with a brow that begs, and a milder snarl.
pub static DOG: Visage = Visage {
    name: "dog",
    movers: DOG_MOVERS,
    shows: [
        &[show(EARS_BACK, 0.25, 0.3).alone(0.5), show(BROW, 0.4, 0.3).alone(0.4), show(LIPS_PART, 0.25, 0.4)],
        &[
            show(EARS_FORWARD, 0.8, 0.8),
            show(EARS_IN, 0.80, 0.12),
            show(SNIFF, 0.6, 0.17),
            show(BROW, 0.9, 0.6).alone(0.3),
        ],
        &[
            show(EARS_FLAT, 0.9, 0.8),
            show(LIP_CORNER, 0.6, 0.5),
            show(BROW, 0.8, 0.5),
            show(JAW, 0.3, 0.02).with(1),
            show(PANT, 0.7, 0.4),
            show(LICK, 1.0, 0.4),
        ],
        &[
            show(SNARL, 0.8, 0.34).with(1).alone(0.15),
            show(LIPS_PART, 0.8, 0.34).with(1),
            show(LOWER_LIP, 0.5, 0.34).with(1),
            show(PUCKER, 0.5, 0.3),
            show(JAW, 0.4, 0.07).with(2),
            show(TONGUE, 0.3, 0.05).with(2),
            show(EARS_FORWARD, 0.8, 0.12),
            show(EARS_BACK, 0.6, 0.5),
        ],
        &[show(EARS_FORWARD, 0.6, 0.6), show(SNIFF, 0.8, 0.7), show(LICK, 1.0, 0.5), show(PANT, 0.5, 0.4)],
        &[show(EYE_SHUT, 0.9, 1.0), show(EARS_DOWN, 0.4, 0.6)],
        &[
            show(LIPS_PART, 0.9, 0.95).with(1),
            show(JAW, 0.75, 0.95).with(1),
            show(LIP_CORNER, 0.8, 0.95).with(1),
            show(TONGUE, 0.7, 0.7),
            show(PANT, 0.8, 0.5),
            show(EARS_BACK, 0.5, 0.5),
        ],
        &[show(EYE_SHUT, 0.45, 0.8), show(EARS_BACK, 0.7, 0.8), show(BROW, 0.7, 0.6), show(PANT, 0.7, 0.5)],
        &[show(LICK, 1.0, 0.6), show(EARS_BACK, 0.5, 0.5), show(EARS_IN, 0.5, 0.5), show(BROW, 0.5, 0.4)],
    ],
    holds: 2.2,
    calls: DOG_CALLS,
};

const CAT_MOVERS: &[Mover] = &[
    both(LID, "AU105", [0.06, 0.20]),
    both(EYE_SHUT, "AU143", [0.12, 0.35]),
    both(NOSE, "AU109", [0.07, 0.25]),
    both(UPPER_LIP, "AU110", [0.07, 0.25]),
    both(LIP_CORNER, "AU12", [0.09, 0.28]),
    both(LOWER_LIP, "AU116", [0.07, 0.24]),
    one(PUCKER, "AU118", [0.10, 0.25]),
    one(LIPS_PART, "AU125", [0.06, 0.20]),
    one(JAW, "AU126", [0.07, 0.18]),
    one(STRETCH, "AU27", [0.08, 0.20]),
    one(TONGUE, "AD19", [0.08, 0.15]),
    one(LICK, "AD137", [0.09, 0.12]),
    both(WHISKERS_FORWARD, "whiskers", [0.10, 0.30]),
    both(WHISKERS_BACK, "whiskers", [0.10, 0.30]),
    both(EARS_FORWARD, "EAD101", [0.08, 0.22]),
    both(EARS_IN, "EAD102", [0.08, 0.22]),
    both(EARS_FLAT, "EAD103", [0.09, 0.40]),
    both(EARS_BACK, "EAD104", [0.08, 0.24]),
];

/// Cats, small and big: composed from day to day, until they are not.
pub static CAT: Visage = Visage {
    name: "cat",
    movers: CAT_MOVERS,
    shows: [
        &[
            show(EARS_FORWARD, 0.12, 0.6),
            show(EARS_IN, 0.10, 0.4),
            show(EARS_BACK, 0.25, 0.3).alone(0.8),
            show(WHISKERS_BACK, 0.10, 0.4),
            show(EYE_SHUT, 0.08, 0.3),
        ],
        &[
            show(EARS_FORWARD, 0.8, 0.95),
            show(EARS_IN, 0.4, 0.6),
            show(WHISKERS_FORWARD, 0.7, 0.8),
            show(LID, 0.35, 0.6),
        ],
        &[
            show(EARS_BACK, 0.9, 0.85),
            show(EARS_FLAT, 0.6, 0.6),
            show(LID, 0.8, 0.5).with(1),
            show(WHISKERS_BACK, 0.8, 0.8),
            show(LICK, 1.0, 0.2),
        ],
        // The hiss: all of it at once.
        &[
            show(NOSE, 1.0, 0.9).with(1),
            show(UPPER_LIP, 1.0, 0.9).with(1),
            show(LOWER_LIP, 0.8, 0.9).with(1),
            show(LIPS_PART, 1.0, 0.9).with(1),
            show(JAW, 0.8, 0.9).with(1),
            show(STRETCH, 0.7, 0.9).with(1),
            show(LIP_CORNER, 0.7, 0.9).with(1),
            show(TONGUE, 0.4, 0.5),
            show(EARS_FLAT, 1.0, 0.95),
            show(EARS_BACK, 0.9, 0.95),
            show(WHISKERS_FORWARD, 0.6, 0.6),
        ],
        &[show(EARS_BACK, 0.4, 0.5), show(EYE_SHUT, 0.35, 0.6), show(LIPS_PART, 0.4, 0.4), show(NOSE, 0.2, 0.3)],
        &[show(EYE_SHUT, 0.9, 1.0), show(EARS_BACK, 0.25, 0.5).alone(0.4), show(WHISKERS_BACK, 0.2, 0.6)],
        &[
            show(EARS_FORWARD, 0.9, 0.7),
            show(WHISKERS_FORWARD, 0.9, 0.9),
            show(LIPS_PART, 0.4, 0.5).with(1),
            show(JAW, 0.25, 0.5).with(1),
            show(LID, 0.5, 0.7),
        ],
        &[show(EYE_SHUT, 0.45, 0.8), show(EARS_BACK, 0.6, 0.8), show(WHISKERS_BACK, 0.5, 0.6), show(PUCKER, 0.4, 0.5)],
        &[show(EARS_BACK, 0.35, 0.5), show(WHISKERS_BACK, 0.6, 0.8), show(EYE_SHUT, 0.25, 0.5), show(LICK, 1.0, 0.4)],
    ],
    holds: 4.0,
    calls: CAT_CALLS,
};

const HORSE_MOVERS: &[Mover] = &[
    both(BROW, "AU101", [0.16, 0.35]),
    both(LID, "AU5", [0.08, 0.25]),
    both(EYE_SHUT, "AU143", [0.16, 0.32]),
    both(EYE_WHITE, "AD1", [0.08, 0.25]),
    both(UPPER_LIP, "AU10", [0.12, 0.28]),
    both(LIP_CORNER, "AU12", [0.14, 0.30]),
    both(SHARP_LIP, "AU113", [0.12, 0.28]),
    one(LOWER_LIP, "AU16", [0.13, 0.28]),
    one(CHIN, "AU17", [0.15, 0.35]),
    one(PUCKER, "AU18", [0.14, 0.28]),
    one(LIP_CURL, "AU122", [0.35, 0.50]),
    one(LIP_PRESS, "AU24", [0.14, 0.30]),
    one(LIPS_PART, "AU25", [0.10, 0.22]),
    one(JAW, "AU26", [0.13, 0.22]),
    one(STRETCH, "AU27", [0.16, 0.28]),
    one(LOWER_LIP_HANGS, "AD160", [1.50, 0.40]),
    one(TONGUE, "AD19", [0.15, 0.20]),
    one(JAW_SIDEWAYS, "AD30", [0.18, 0.25]),
    both(NOSTRIL, "AD38", [0.10, 0.35]),
    both(EARS_FORWARD, "EAD101", [0.10, 0.25]),
    both(EARS_IN, "EAD102", [0.10, 0.25]),
    both(EARS_FLAT, "EAD103", [0.12, 0.35]),
    both(EARS_BACK, "EAD104", [0.10, 0.25]),
];

/// Horses, donkeys and zebras: ears that go each their own way, and clever lips.
pub static HORSE: Visage = Visage {
    name: "horse",
    movers: HORSE_MOVERS,
    shows: [
        &[
            show(EARS_FORWARD, 0.45, 0.5).alone(0.5),
            show(EARS_BACK, 0.45, 0.5).alone(0.6),
            show(LOWER_LIP_HANGS, 0.2, 0.3),
        ],
        &[
            show(EARS_FORWARD, 1.0, 0.95).alone(0.1),
            show(EARS_IN, 0.7, 0.7),
            show(NOSTRIL, 0.5, 0.6),
            show(LID, 0.3, 0.4),
        ],
        &[
            show(NOSTRIL, 1.0, 0.95),
            show(EYE_WHITE, 0.9, 0.8),
            show(LID, 0.9, 0.8),
            show(BROW, 0.6, 0.6),
            show(EARS_FORWARD, 0.9, 0.5),
            show(EARS_BACK, 0.8, 0.4).alone(0.4),
            show(LIPS_PART, 0.3, 0.3).with(1),
            show(TONGUE, 0.3, 0.1).with(1),
        ],
        &[
            show(EARS_FLAT, 1.0, 1.0),
            show(EARS_BACK, 0.9, 1.0),
            show(NOSTRIL, 0.7, 0.7),
            show(UPPER_LIP, 0.7, 0.5).with(1),
            show(LIPS_PART, 0.8, 0.5).with(1),
            show(JAW, 0.5, 0.5).with(1),
            show(LIP_PRESS, 0.6, 0.4),
            show(EYE_WHITE, 0.6, 0.5),
        ],
        // The upper lip curled up over the nose.
        &[
            show(LIP_CURL, 1.0, 0.7).with(1),
            show(LIPS_PART, 0.8, 0.7).with(1),
            show(NOSTRIL, 0.6, 0.6),
            show(EARS_BACK, 0.6, 0.5),
        ],
        &[
            show(EYE_SHUT, 0.75, 1.0),
            show(LOWER_LIP_HANGS, 0.9, 0.9),
            show(EARS_BACK, 0.6, 0.8).alone(0.3),
        ],
        &[
            show(EARS_BACK, 0.6, 0.6).alone(0.4),
            show(PUCKER, 0.6, 0.5),
            show(LIPS_PART, 0.6, 0.5).with(1),
            show(JAW, 0.35, 0.5).with(1),
            show(NOSTRIL, 0.4, 0.5),
        ],
        &[
            show(EARS_BACK, 0.8, 0.9).alone(0.5),
            show(BROW, 0.7, 0.7),
            show(EYE_SHUT, 0.30, 0.6),
            show(NOSTRIL, 0.7, 0.7),
            show(CHIN, 0.7, 0.6),
            show(LIP_PRESS, 0.5, 0.5),
        ],
        &[show(PUCKER, 0.7, 0.7), show(UPPER_LIP, 0.4, 0.5).alone(0.4), show(EARS_BACK, 0.5, 0.6).alone(0.6)],
    ],
    holds: 3.0,
    calls: HORSE_CALLS,
};

/// The most muscles a kind may have.
const MOST: usize = 32;

/// The face of one animal as it moves.
#[derive(Clone, Copy, Debug)]
pub struct Mien {
    pub visage: &'static Visage,
    /// Its own number: the same one shows the same.
    pub seed: u64,
    /// How loud its call is right now, 0 to 1: set it from the sound that plays.
    pub loud: f32,
    call: Option<&'static Call>,
    now: [[f32; 2]; MOST],
    /// How often each feeling came or was shown another way, and seconds until the
    /// next time.
    turns: [(u32, f32); FEELINGS],
}

/// From 0 to 1, the same for the same numbers.
fn throw(seed: u64, what: [u32; 3]) -> f32 {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for k in what {
        x = (x ^ u64::from(k)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
    }
    (x >> 40) as f32 / (1u64 << 24) as f32
}

impl Mien {
    #[must_use]
    pub fn new(visage: &'static Visage, seed: u64) -> Self {
        Self { visage, seed, loud: 0.0, call: None, now: [[0.0; 2]; MOST], turns: [(0, 0.0); FEELINGS] }
    }

    /// Shapes its face for that sound, or for none. Says whether this kind can
    /// make it.
    pub fn utter(&mut self, call: Option<&str>) -> bool {
        self.call = call.and_then(|name| self.visage.calls.iter().find(|c| c.name == name));
        self.loud = 0.0;
        self.call.is_some()
    }

    /// The sound it makes.
    #[must_use]
    pub fn utters(&self) -> Option<&'static str> {
        self.call.map(|c| c.name)
    }

    /// Where the muscles go for such a mood, left and right.
    fn wants(&self, shares: &[f32; FEELINGS]) -> [[f32; 2]; MOST] {
        let mut all = [[0.0f32; 2]; MOST];
        for (f, (&share, shows)) in shares.iter().zip(self.visage.shows).enumerate() {
            if share <= 0.0 {
                continue;
            }
            let turn = self.turns[f].0;
            for show in shows {
                let Some(k) = self.find(show.name) else { continue };
                let what = if show.with > 0 { 100 + u32::from(show.with) } else { k as u32 };
                let dice = |n: u32| throw(self.seed, [f as u32 + 10 * n, turn, what]);
                if dice(0) >= show.often {
                    continue;
                }
                // No two times alike.
                let far = show.far * (0.8 + 0.2 * dice(1)) * share;
                let side = dice(3) < 0.5;
                let lone = self.visage.movers[k].pair && dice(2) < show.alone;
                for (i, to) in all[k].iter_mut().enumerate() {
                    if !lone || side == (i == 0) {
                        *to = (*to + far).min(1.0);
                    }
                }
            }
        }
        all
    }

    /// On by `dt` seconds in this mood.
    pub fn step(&mut self, dt: f32, mood: &Mood) {
        let shares = mood.shares();
        for (f, &share) in shares.iter().enumerate() {
            let (turn, left) = self.turns[f];
            if share <= 0.0 {
                // The next time it is felt anew.
                self.turns[f].1 = 0.0;
            } else if left <= 0.0 {
                let own = 0.6 + 0.8 * throw(self.seed, [900 + f as u32, turn, 0]);
                self.turns[f] = (turn + 1, self.visage.holds * own);
            } else {
                self.turns[f].1 = left - dt;
            }
        }
        let mut wants = self.wants(&shares);
        // A sound has its own say over the muscles that make it.
        let loud = if self.loud.is_finite() { self.loud.clamp(0.0, 1.0) } else { 0.0 };
        for d in self.call.map_or(&[][..], |c| c.draws) {
            if let Some(k) = self.find(d.name) {
                wants[k] = [d.held + d.loud * loud; 2];
            }
        }
        for ((now, to), mover) in self.now.iter_mut().zip(wants).zip(self.visage.movers) {
            for (now, to) in now.iter_mut().zip(to) {
                let takes = mover.takes[usize::from(to < *now)];
                *now += (to - *now) * (1.0 - (-dt / takes).exp());
            }
        }
    }

    fn find(&self, name: &str) -> Option<usize> {
        self.visage.movers.iter().position(|m| m.name == name)
    }

    /// How far a muscle is drawn, left and right: 0 for one that this kind lacks.
    #[must_use]
    pub fn get(&self, name: &str) -> [f32; 2] {
        self.find(name).map_or([0.0; 2], |k| self.now[k])
    }

    /// All its muscles with how far they are drawn.
    pub fn all(&self) -> impl Iterator<Item = (&'static Mover, [f32; 2])> {
        self.visage.movers.iter().zip(self.now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KINDS: [&Visage; 8] = [&WOLF, &DOG, &CAT, &HORSE, &apes::CHIMPANZEE, &apes::ORANGUTAN, &apes::GORILLA, &apes::MACAQUE];

    fn after(kind: &'static Visage, seed: u64, mood: Mood, seconds: f32) -> Mien {
        let mut own = Mien::new(kind, seed);
        for _ in 0..(seconds * 60.0) as usize {
            own.step(1.0 / 60.0, &mood);
        }
        own
    }

    /// In which share of many times a muscle is seen.
    fn seen(kind: &'static Visage, feeling: Feeling, name: &str) -> f32 {
        let all = 2000;
        let up = (0..all).filter(|&s| after(kind, s, Mood::of(feeling, 1.0), 1.0).get(name).iter().any(|&n| n > 0.1)).count();
        up as f32 / all as f32
    }

    fn drawn(m: &Mien) -> f32 {
        m.all().map(|(_, [l, r])| 0.5 * (l + r)).sum()
    }

    #[test]
    fn every_name_is_a_muscle_of_that_kind() {
        for kind in KINDS {
            assert!(kind.movers.len() <= MOST);
            for (i, m) in kind.movers.iter().enumerate() {
                assert!(kind.movers[..i].iter().all(|o| o.name != m.name), "{} twice: {}", kind.name, m.name);
            }
            for s in kind.shows.iter().copied().flatten() {
                assert!(kind.movers.iter().any(|m| m.name == s.name), "{} has no {}", kind.name, s.name);
            }
        }
    }

    #[test]
    fn wolves_and_dogs_show_what_was_counted() {
        for (kind, feeling, name, share) in [
            (&WOLF, Feeling::Threat, SNARL, 0.80),
            (&DOG, Feeling::Threat, SNARL, 0.34),
            (&WOLF, Feeling::Threat, JAW, 0.29),
            (&DOG, Feeling::Threat, JAW, 0.07),
            (&WOLF, Feeling::Alert, SNIFF, 0.46),
            (&WOLF, Feeling::Fright, JAW, 0.11),
        ] {
            let got = seen(kind, feeling, name);
            assert!((got - share).abs() < 0.04, "{} {name}: {got} for {share}", kind.name);
        }
    }

    #[test]
    fn apes_laugh_as_was_counted() {
        for (kind, name, share) in [
            (&apes::ORANGUTAN, UPPER_LIP, 0.6545),
            (&apes::CHIMPANZEE, UPPER_LIP, 0.2578),
            (&apes::ORANGUTAN, STRETCH, 0.7417),
            (&apes::CHIMPANZEE, STRETCH, 0.4472),
            (&apes::ORANGUTAN, LOWER_LIP, 0.6433),
            (&apes::CHIMPANZEE, LOWER_LIP, 0.7547),
            (&apes::GORILLA, UPPER_LIP, 831.0 / 1148.0),
            (&apes::GORILLA, JAW, 1.0),
        ] {
            let got = seen(kind, Feeling::Play, name);
            assert!((got - share).abs() < 0.04, "{} {name}: {got} for {share}", kind.name);
        }
        assert!(apes::face("gorilla").is_some() && apes::face("gibbon").is_none());
    }

    #[test]
    fn a_macaque_smacks_its_lips() {
        // Five times a second, about what was measured.
        let mut m = Mien::new(&apes::MACAQUE, 3);
        assert!(m.utter(Some(apes::LIP_SMACK)));
        let (mut wide, mut shut) = (0.0f32, 1.0f32);
        for i in 0..120 {
            m.loud = if i % 12 < 6 { 1.0 } else { 0.0 };
            m.step(1.0 / 60.0, &Mood::default());
            if i >= 60 {
                (wide, shut) = (wide.max(m.get(JAW)[0]), shut.min(m.get(JAW)[0]));
            }
        }
        assert!(wide > 0.15 && shut < 0.08, "{wide} {shut}");
    }

    #[test]
    fn a_cat_is_composed_until_it_threatens() {
        let mean = |kind, feeling| (0..200).map(|s| drawn(&after(kind, s, Mood::of(feeling, 1.0), 1.0))).sum::<f32>() / 200.0;
        assert!(mean(&CAT, Feeling::Threat) > 8.0 * mean(&CAT, Feeling::Calm));
        assert!(mean(&CAT, Feeling::Threat) > mean(&WOLF, Feeling::Threat));
        assert!(mean(&CAT, Feeling::Calm) < 0.8 * mean(&WOLF, Feeling::Calm));
    }

    #[test]
    fn a_wolfs_face_holds_on_and_a_dogs_lets_go() {
        let left = |kind: &'static Visage| {
            let seed = (0..).find(|&s| after(kind, s, Mood::of(Feeling::Threat, 1.0), 1.0).get(SNARL)[0] > 0.6).unwrap();
            let mut own = after(kind, seed, Mood::of(Feeling::Threat, 1.0), 1.0);
            let was = own.get(SNARL)[0];
            for _ in 0..15 {
                own.step(1.0 / 60.0, &Mood::default());
            }
            own.get(SNARL)[0] / was
        };
        assert!(left(&WOLF) > 0.45 && left(&DOG) < 0.35, "{} {}", left(&WOLF), left(&DOG));
    }

    #[test]
    fn nothing_jumps_and_all_stays_between_0_and_1() {
        for kind in KINDS {
            let mut own = Mien::new(kind, 7);
            for k in 0..60 * 120 {
                let t = k as f32 / 60.0;
                let feeling = Feeling::ALL[(t / 4.0) as usize % FEELINGS];
                let was = own;
                own.step(1.0 / 60.0, &Mood::of(feeling, 1.0).and(Feeling::Alert, (t * 0.7).sin()));
                for ((m, now), (_, old)) in own.all().zip(was.all()) {
                    for (n, o) in now.into_iter().zip(old) {
                        assert!((0.0..=1.0).contains(&n), "{}: {} is {n}", kind.name, m.name);
                        assert!((n - o).abs() < 0.27, "{}: {} jumps", kind.name, m.name);
                    }
                }
            }
        }
    }

    #[test]
    fn the_ears_of_a_horse_go_their_own_ways() {
        let apart = (0..200)
            .filter(|&s| {
                let [l, r] = after(&HORSE, s, Mood::default(), 1.0).get(EARS_BACK);
                (l - r).abs() > 0.2
            })
            .count();
        assert!((40..90).contains(&apart), "{apart}");
    }

    #[test]
    fn feelings_mix() {
        // Half of it threatens: the ears are half as flat.
        let all = after(&HORSE, 3, Mood::of(Feeling::Threat, 1.0), 1.0).get(EARS_FLAT)[0];
        let half = after(&HORSE, 3, Mood::of(Feeling::Threat, 0.5), 1.0).get(EARS_FLAT)[0];
        assert!((half / all - 0.5).abs() < 0.02);
        let both = Mood::of(Feeling::Threat, 1.0).and(Feeling::Fright, 1.0);
        assert!((both.shares().iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_sound_shapes_the_mouth_whatever_it_feels() {
        for kind in KINDS {
            for call in kind.calls {
                for d in call.draws {
                    assert!(kind.movers.iter().any(|m| m.name == d.name), "{} {} {}", kind.name, call.name, d.name);
                    assert!(d.held + d.loud <= 1.0, "{} {} {}", kind.name, call.name, d.name);
                }
            }
        }
        let play = Mood::of(Feeling::Play, 1.0);
        let mouth = |kind, call, loud| {
            let mut m = Mien::new(kind, 5);
            assert!(m.utter(Some(call)));
            m.loud = loud;
            for _ in 0..240 {
                m.step(1.0 / 60.0, &play);
            }
            m.get(JAW)[0]
        };
        assert!(mouth(&DOG, BARK, 1.0) > 0.7);
        assert!(mouth(&DOG, BARK, 0.0) < 0.05);
        assert!(mouth(&CAT, PURR, 1.0) < 0.01);
        assert!(mouth(&CAT, HISS, 0.5) > 0.6);
        assert!(!Mien::new(&HORSE, 1).utter(Some(MEOW)));
        // Barks do not run into one another: open and shut four times in 1.2 seconds.
        let mut m = Mien::new(&DOG, 5);
        m.utter(Some(BARK));
        let (mut wide, mut shut) = (0.0f32, 1.0f32);
        for i in 0..72 {
            m.loud = if i % 18 < 8 { 1.0 } else { 0.0 };
            m.step(1.0 / 60.0, &Mood::default());
            if i >= 36 {
                (wide, shut) = (wide.max(m.get(JAW)[0]), shut.min(m.get(JAW)[0]));
            }
        }
        assert!(wide > 0.5 && shut < 0.3, "{wide} {shut}");
    }
}
