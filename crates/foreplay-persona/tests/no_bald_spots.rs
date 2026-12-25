// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Nobody looks as if they were going bald unless they are meant to.
//! Run it in release: `cargo test --release -p foreplay-persona --test no_bald_spots`.

use foreplay_persona::bald::{TOO_BARE, bare_scalp};
use foreplay_persona::face_cast::{CHARACTERS, CastMember, GENNY, cast_member, cast_person};
use foreplay_persona::face_studio::{FaceDraft, FaceStudio};
use foreplay_persona::person_looks::hair_styles;
use foreplay_persona::people_bridge::{people_hair_styled, people_scalp_styled};
use foreplay_persona::skin_near::skin_near;
use foreplay_people::{PoseSpec, Region};
use foreplay_people::basis::Basis;
use bevy_math::Vec3;

fn check(who: &[(String, FaceDraft)]) {
    let mut studio = FaceStudio::new(None);
    let mut bald = Vec::new();
    for (name, draft) in who {
        for (side, share) in bare_scalp(&mut studio, draft).expect("draws") {
            if share > TOO_BARE {
                bald.push(format!("{name}: {:.0} % of the scalp shows from {side}", share * 100.0));
            }
        }
    }
    assert!(bald.is_empty(), "bald spots:\n{}", bald.join("\n"));
}

fn cast(who: &[CastMember]) -> Vec<(String, FaceDraft)> {
    who.iter().map(|c| (c.name.to_string(), FaceDraft::of(c.name).expect("cast"))).collect()
}

#[test]
fn nobody_regular_a() {
    check(&cast(&GENNY[..41]));
}

#[test]
fn nobody_regular_b() {
    check(&cast(&GENNY[41..]));
}

#[test]
fn no_character_a() {
    check(&cast(&CHARACTERS[..41]));
}

#[test]
fn no_character_b() {
    check(&cast(&CHARACTERS[41..]));
}

#[test]
fn nobody_mixed() {
    let mut who = Vec::new();
    // The first eighteen, and every fourth of the others.
    let some = GENNY.iter().enumerate().filter(|(i, _)| *i < 18 || i % 4 == 0);
    for (i, own) in some {
        let mut draft = FaceDraft::of(own.name).expect("cast");
        let (a, b) = (GENNY[(i + 5) % GENNY.len()].name, CHARACTERS[i * 4 % CHARACTERS.len()].name);
        draft.mix.people = vec![(a, 0.6), (b, 0.25)];
        who.push((format!("{} mixed with {a} and {b}", own.name), draft));
    }
    check(&who);
}

#[test]
fn no_cut_on_anyone() {
    let mut who = Vec::new();
    for (i, hair) in hair_styles().enumerate() {
        let own = cast_member(GENNY[i % GENNY.len()].name).expect("cast");
        let mut draft = FaceDraft::of(own.name).expect("cast");
        draft.looks.hair = Some(hair);
        who.push((format!("{} with {hair:?}", own.name), draft));
    }
    check(&who);
}

/// Games colour the corners of the mesh instead of drawing the skin.
#[test]
fn nobody_in_a_game() {
    let base = &Basis::builtin().base;
    for own in &GENNY {
        let looks = own.params();
        let person = cast_person(own).expect("cast");
        let skin = person.pose(&PoseSpec::rest()).expect("stands");
        // Their hair grows, and is what the paint below belongs to.
        assert!(!people_hair_styled(&person, &skin, 2_000, &looks).is_empty(), "{}", own.name);
        let mesh = person.mesh(&skin);
        let (colours, _) = skin_near(&person, &looks, &mesh).expect("skin");
        let paint = people_scalp_styled(&person, &looks);
        for (c, &v) in colours.iter().zip(&mesh.source) {
            let q = Vec3::from(base[v as usize]) * 100.0;
            let (hair, hidden) = paint.at(q, 0.5);
            if person.regions()[v as usize] == Region::Hair && hidden > 0.9 {
                assert!(Vec3::from(*c).distance(hair) < 0.1, "{}: bare at {q}", own.name);
            }
        }
    }
}
