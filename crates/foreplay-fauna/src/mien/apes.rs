//! The faces of apes and macaques. Their muscles are the ones people have, so the numbers
//! are those of FACS, as ChimpFACS, OrangFACS, GorillaFACS and MaqFACS use them.
//!
//! Counted:
//! - Laughing at play, share of 302 faces of orangutans and 322 of chimpanzees (Crepaldi and
//!   others 2024, 10.1038/s41598-024-74089-x): upper lip up 65 and 26 %, lower lip down 64 and
//!   75 %, corners back 7 and 13 %, mouth stretched 74 and 45 %, lips apart and jaw down always.
//! - Gorillas at play: 317 play faces (corners back, lower lip down, lips apart, jaw down) and
//!   831 full ones, with cheeks, nose and upper lip up and the mouth stretched as well (Cordoni
//!   and others 2025, 10.1002/ajpa.70061).
//! - Macaques smack their lips five times a second (Ghazanfar and others 2012,
//!   10.1016/j.cub.2012.04.055).
//! - Which muscles a gorilla has: Correia-Caeiro and others 2025, 10.1371/journal.pone.0308790.
//!   It lifts and lowers its brow; its ears do not speak.
//!
//! Told, but not how often:
//! - Chimpanzees bare their teeth with 10+12+16+25, scream with 27 on top, hoot with 22+25+26,
//!   pout with 22+25, whimper with 12+22+25, bulge their shut lips with 17+24 and are alert with
//!   16+25, 25+26 or 25+160. Frightened orangutans show 10+12+25 (Domínguez-Oliva and others
//!   2024, 10.3390/ani14233414, after Parr and others 2007, 10.1037/1528-3542.7.1.172).
//! - Macaques smack their lips with 1+2, 25+26+18, the ears laid back, and coo with 25+26+18
//!   (10.1523/ENEURO.0117-21.2021). They pucker the outer lips to threaten, and raise the brow
//!   more than they do anything else (Julle-Danière and others 2015, 10.7717/peerj.1248).
//!
//! Guessed: every share where no count stands above, how far each muscle goes, the seconds,
//! the gorilla's fright, the threats of gorilla and orangutan (lips pressed under a low brow;
//! lips pushed out for the kiss-squeak) and the macaque's bared teeth, which follow handbooks,
//! and that half-shut eyes are sleep. Where a list is empty, nothing was found and nothing
//! shows. Gibbons, mandrills and capuchins have no table yet.

use super::*;

pub const BROW_DOWN: &str = "brow down";
pub const CHEEK: &str = "cheek raised";
pub const FUNNEL: &str = "lips in a funnel";

pub const HOOT: &str = "hoot";
pub const SCREAM: &str = "scream";
pub const WHIMPER: &str = "whimper";
pub const COO: &str = "coo";
/// Without a voice: the jaw goes with `loud`.
pub const LIP_SMACK: &str = "lip smack";

const APE_MOVERS: &[Mover] = &[
    both(BROW, "AU1+2", [0.12, 0.28]),
    both(BROW_DOWN, "AU4", [0.12, 0.28]),
    both(CHEEK, "AU6", [0.12, 0.28]),
    both(EYE_SHUT, "AU43", [0.12, 0.28]),
    both(NOSE, "AU9", [0.10, 0.25]),
    both(UPPER_LIP, "AU10", [0.10, 0.25]),
    both(LIP_CORNER, "AU12", [0.12, 0.28]),
    both(LOWER_LIP, "AU16", [0.10, 0.25]),
    one(LOWER_LIP_HANGS, "AU160", [0.80, 0.35]),
    one(CHIN, "AU17", [0.12, 0.28]),
    one(PUCKER, "AU18", [0.12, 0.28]),
    one(FUNNEL, "AU22", [0.14, 0.28]),
    one(LIP_PRESS, "AU24", [0.12, 0.28]),
    one(LIPS_PART, "AU25", [0.08, 0.20]),
    one(JAW, "AU26", [0.10, 0.18]),
    one(STRETCH, "AU27", [0.13, 0.24]),
    one(TONGUE, "AD19", [0.12, 0.18]),
];

const MACAQUE_MOVERS: &[Mover] = &[
    both(BROW, "AU1+2", [0.08, 0.20]),
    both(BROW_DOWN, "AU41", [0.10, 0.24]),
    both(CHEEK, "AU6", [0.10, 0.24]),
    both(EYE_SHUT, "AU43", [0.10, 0.24]),
    both(NOSE, "AU9", [0.09, 0.22]),
    both(UPPER_LIP, "AU10", [0.09, 0.22]),
    both(LIP_CORNER, "AU12", [0.10, 0.24]),
    both(LOWER_LIP, "AU16", [0.09, 0.22]),
    one(CHIN, "AU17", [0.10, 0.24]),
    one(PUCKER, "AU18", [0.08, 0.18]),
    one(LIPS_PART, "AU25", [0.06, 0.14]),
    // Fast enough for lips that smack.
    one(JAW, "AU26", [0.05, 0.06]),
    one(STRETCH, "AU27", [0.10, 0.20]),
    both(EARS_FORWARD, "EAU1", [0.08, 0.20]),
    both(EARS_FLAT, "EAU3", [0.08, 0.24]),
];

const HOOTS: Call = Call {
    name: HOOT,
    draws: &[
        draw(FUNNEL, 0.7, 0.3),
        draw(LIPS_PART, 0.6, 0.4),
        draw(JAW, 0.15, 0.45),
        draw(LIP_CORNER, 0.0, 0.0),
        draw(UPPER_LIP, 0.0, 0.0),
        draw(LOWER_LIP, 0.0, 0.0),
        draw(LIP_PRESS, 0.0, 0.0),
        draw(STRETCH, 0.0, 0.0),
    ],
};

const SCREAMS: Call = Call {
    name: SCREAM,
    draws: &[
        draw(UPPER_LIP, 0.7, 0.3),
        draw(LIP_CORNER, 0.7, 0.3),
        draw(LOWER_LIP, 0.7, 0.3),
        draw(LIPS_PART, 0.8, 0.2),
        draw(JAW, 0.5, 0.5),
        draw(STRETCH, 0.2, 0.6),
    ],
};

const APE_CALLS: &[Call] = &[
    HOOTS,
    SCREAMS,
    Call {
        name: WHIMPER,
        draws: &[
            draw(LIP_CORNER, 0.4, 0.2),
            draw(FUNNEL, 0.5, 0.3),
            draw(LIPS_PART, 0.3, 0.4),
            draw(JAW, 0.0, 0.10),
            draw(STRETCH, 0.0, 0.0),
        ],
    },
];

const MACAQUE_CALLS: &[Call] = &[
    SCREAMS,
    Call { name: COO, draws: &[draw(PUCKER, 0.6, 0.3), draw(LIPS_PART, 0.3, 0.5), draw(JAW, 0.05, 0.25), draw(STRETCH, 0.0, 0.0)] },
    Call {
        name: LIP_SMACK,
        draws: &[
            draw(BROW, 0.7, 0.0),
            draw(EARS_FLAT, 0.8, 0.0),
            draw(PUCKER, 0.5, 0.0),
            draw(LIPS_PART, 0.0, 0.5),
            draw(JAW, 0.0, 0.25),
            draw(STRETCH, 0.0, 0.0),
        ],
    },
];

const SLEEPS: &[Show] = &[show(EYE_SHUT, 0.9, 1.0)];

/// Any three of what an alert chimpanzee shows, each a third of the time.
pub static CHIMPANZEE: Visage = Visage {
    name: "chimpanzee",
    movers: APE_MOVERS,
    shows: [
        &[],
        &[
            show(LIPS_PART, 0.4, 1.0),
            show(LOWER_LIP, 0.4, 0.33),
            show(JAW, 0.3, 0.33),
            show(LOWER_LIP_HANGS, 0.7, 0.33),
        ],
        // Teeth bared, and now and then the mouth wide open with it.
        &[
            show(UPPER_LIP, 0.9, 0.8).with(1),
            show(LIP_CORNER, 0.9, 0.8).with(1),
            show(LOWER_LIP, 0.9, 0.8).with(1),
            show(LIPS_PART, 0.9, 0.8).with(1),
            show(JAW, 0.6, 0.2).with(2),
            show(STRETCH, 0.6, 0.2).with(2),
        ],
        &[show(CHIN, 0.8, 0.8).with(1), show(LIP_PRESS, 0.9, 0.8).with(1)],
        &[],
        SLEEPS,
        &[
            show(LIPS_PART, 0.9, 1.0),
            show(JAW, 0.9, 1.0),
            show(STRETCH, 0.6, 0.447),
            show(LOWER_LIP, 0.7, 0.755),
            show(UPPER_LIP, 0.6, 0.258),
            show(LIP_CORNER, 0.6, 0.134),
            show(CHEEK, 0.6, 0.016),
        ],
        &[show(LIP_CORNER, 0.4, 0.6).with(1), show(FUNNEL, 0.6, 0.6).with(1), show(LIPS_PART, 0.4, 0.6).with(1)],
        &[],
    ],
    holds: 3.0,
    calls: APE_CALLS,
};

pub static ORANGUTAN: Visage = Visage {
    name: "orangutan",
    movers: APE_MOVERS,
    shows: [
        &[],
        &[show(LIPS_PART, 0.3, 0.4)],
        &[show(UPPER_LIP, 0.9, 0.8).with(1), show(LIP_CORNER, 0.9, 0.8).with(1), show(LIPS_PART, 0.9, 0.8).with(1)],
        &[show(PUCKER, 0.9, 0.7)],
        &[],
        SLEEPS,
        &[
            show(LIPS_PART, 0.9, 1.0),
            show(JAW, 0.9, 1.0),
            show(STRETCH, 0.6, 0.742),
            show(UPPER_LIP, 0.7, 0.655),
            show(LOWER_LIP, 0.7, 0.643),
            show(LIP_CORNER, 0.6, 0.070),
            show(TONGUE, 0.5, 0.053),
            show(CHEEK, 0.6, 0.017),
            show(NOSE, 0.5, 0.010),
        ],
        &[],
        &[],
    ],
    holds: 3.0,
    calls: APE_CALLS,
};

pub static GORILLA: Visage = Visage {
    name: "gorilla",
    movers: APE_MOVERS,
    shows: [
        &[],
        &[show(BROW, 0.5, 0.4)],
        &[
            show(UPPER_LIP, 0.8, 0.7).with(1),
            show(LIP_CORNER, 0.8, 0.7).with(1),
            show(LOWER_LIP, 0.8, 0.7).with(1),
            show(LIPS_PART, 0.8, 0.7).with(1),
        ],
        &[show(LIP_PRESS, 0.9, 0.8), show(BROW_DOWN, 0.9, 0.8)],
        &[],
        SLEEPS,
        // 831 of 1148 are full play faces.
        &[
            show(LIPS_PART, 0.9, 1.0),
            show(JAW, 0.9, 1.0),
            show(LIP_CORNER, 0.6, 1.0),
            show(LOWER_LIP, 0.7, 1.0),
            show(UPPER_LIP, 0.8, 0.724).with(1),
            show(NOSE, 0.5, 0.724).with(1),
            show(CHEEK, 0.6, 0.724).with(1),
            show(STRETCH, 0.6, 0.724).with(1),
        ],
        &[],
        &[],
    ],
    holds: 3.0,
    calls: APE_CALLS,
};

/// Macaques speak with brow and ears as well.
pub static MACAQUE: Visage = Visage {
    name: "macaque",
    movers: MACAQUE_MOVERS,
    shows: [
        &[show(BROW, 0.3, 0.2)],
        &[show(BROW, 0.6, 0.6), show(EARS_FORWARD, 0.7, 0.6)],
        &[
            show(UPPER_LIP, 0.9, 0.8).with(1),
            show(LIP_CORNER, 0.9, 0.8).with(1),
            show(LOWER_LIP, 0.9, 0.8).with(1),
            show(LIPS_PART, 0.9, 0.8).with(1),
            show(EARS_FLAT, 0.9, 0.8),
        ],
        // The stare with an open mouth, no teeth.
        &[
            show(BROW, 0.9, 0.8),
            show(LIPS_PART, 0.7, 0.8).with(1),
            show(JAW, 0.6, 0.8).with(1),
            show(PUCKER, 0.5, 0.8).with(1),
            show(EARS_FLAT, 0.7, 0.6),
        ],
        &[show(BROW, 0.7, 0.8), show(PUCKER, 0.7, 0.8), show(EARS_FLAT, 0.8, 0.8)],
        SLEEPS,
        &[show(LIPS_PART, 0.8, 0.95).with(1), show(JAW, 0.8, 0.95).with(1)],
        &[],
        &[],
    ],
    holds: 2.0,
    calls: MACAQUE_CALLS,
};

/// The face of a kind of [`crate::primate`], by its name. `None`: nobody has counted it for us.
#[must_use]
pub fn face(kind: &str) -> Option<&'static Visage> {
    [&CHIMPANZEE, &ORANGUTAN, &GORILLA, &MACAQUE].into_iter().find(|v| v.name == kind)
}
