// SPDX-License-Identifier: GPL-3.0-only
//! The people that "Surprise me" and "Like them" make have full heads of hair.

use std::collections::HashSet;

use foreplay_face_studio::chance::like;
use foreplay_persona::bald::{TOO_BARE, bare_scalp};
use foreplay_persona::face_cast::GENNY;
use foreplay_persona::face_studio::FaceStudio;
use foreplay_persona::person_draft::PersonDraft;

#[test]
fn nobody_by_chance() {
    let mut studio = FaceStudio::new(None);
    let mut bald = Vec::new();
    for seed in 0..12 {
        let own = GENNY[seed as usize * 7 % GENNY.len()].name;
        let who = like(&PersonDraft::of(own).expect("cast"), seed, 1.0, &HashSet::new());
        for (side, share) in bare_scalp(&mut studio, &who.face).expect("draws") {
            if share > TOO_BARE {
                bald.push(format!("like {own}, {seed}: {:.0} % from {side}", share * 100.0));
            }
        }
    }
    assert!(bald.is_empty(), "bald spots:\n{}", bald.join("\n"));
}
