// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Using the "genny" people and the "characters" as presets: what each is like, mixing any number
//! of them, and changing one size of a face while the others stay.
//!
//! ```
//! use foreplay_people::face_mix::FacePart;
//! use foreplay_persona::face_cast::cast_member;
//! use foreplay_persona::face_presets::{mix_cast, preset_words, resize};
//! let who = |n| cast_member(n).unwrap();
//! assert!(preset_words(who("Barnaby")).contains(&"very heavy"));
//! // Selene with the jaw of Mateo, a third of the way to Zuri, nose 2 mm wider.
//! let face = mix_cast(who("Selene"), &[(FacePart::Jaw, who("Mateo"), 1.0)], &[(who("Zuri"), 0.33)]);
//! let face = resize(&face, 2, 2.0);
//! ```

use foreplay_people::face_mix::{FacePart, mix_faces};

use crate::face_cast::{CastMember, Shape, measured_cast};
use crate::face_form::FormMix;
use crate::face_ideal;
use crate::face_ideal_cast::WORDS;
use crate::face_sculpt::SCULPT_CONTROLS;

/// A few words about a preset for lists and filters: where their looks are
/// from, their build, then what stands out in the face. Empty for people of
/// earlier sets.
#[must_use]
pub fn preset_words(member: &CastMember) -> &'static [&'static str] {
    measured_cast().position(|c| c.name == member.name).map_or(&[], |k| WORDS[k])
}

/// Whether this person can be mixed: their head comes from scan numbers.
#[must_use]
pub fn can_mix(member: &CastMember) -> bool {
    matches!(member.shape, Shape::Scan(_))
}

/// `base`, blended with whole faces and then given parts of others.
///
/// `blend` has how much of each other face to take, and `base` keeps what is
/// left of 1; above 1 in all, they are shared out evenly and nothing is left
/// of `base`. In `parts`, 1 takes the part over and 0 leaves it. People who
/// cannot be mixed ([`can_mix`]) are left out; as `base` they come back as
/// they are.
#[must_use]
pub fn mix_cast(base: &CastMember, parts: &[(FacePart, &CastMember, f32)], blend: &[(&CastMember, f32)]) -> FormMix {
    let mut mix = base.face();
    let Some(start) = mix.scan.clone() else { return mix };
    let sum: f32 = blend.iter().filter(|(c, w)| can_mix(c) && *w > 0.0).map(|b| b.1).sum();
    let start_sculpt = mix.sculpt;
    let mut scan = start.clone();
    for (other, w) in blend.iter().filter(|(c, w)| can_mix(c) && *w > 0.0) {
        let (other, w) = (other.face(), w / sum.max(1.0));
        let numbers = other.scan.expect("a scanned face");
        for k in 0..scan.len() {
            scan[k] += w * (numbers[k] - start[k]);
        }
        for name in SCULPT_CONTROLS {
            let at = |s: &crate::face_sculpt::FaceSculpt| s.get(name).unwrap_or(0.0);
            mix.add(name, w * (at(&other.sculpt) - at(&start_sculpt)));
        }
    }
    let given: Vec<(FacePart, FormMix, f32)> =
        parts.iter().filter(|(_, c, _)| can_mix(c)).map(|(p, c, w)| (*p, c.face(), *w)).collect();
    if !given.is_empty() {
        let wishes: Vec<(FacePart, &[f32], f32)> =
            given.iter().map(|(p, f, w)| (*p, &f.scan.as_ref().expect("a scanned face")[..], *w)).collect();
        let mixed = mix_faces(&scan[..], &wishes);
        scan.copy_from_slice(&mixed);
        let blended = mix.sculpt;
        for name in SCULPT_CONTROLS {
            let now = blended.get(name).unwrap_or(0.0);
            for (_, f, w) in given.iter().filter(|(p, ..)| part_of(name) == Some(*p)) {
                mix.add(name, w * (f.sculpt.get(name).unwrap_or(0.0) - now));
            }
        }
    }
    mix.scan = Some(scan);
    mix
}

/// `face` with one of its sizes ([`face_ideal::SIZE_NAMES`]) changed by `more`
/// millimetres while the others stay. A face without scan numbers comes back
/// as it is.
///
/// # Panics
/// If there is no size number `size`.
#[must_use]
pub fn resize(face: &FormMix, size: usize, more: f32) -> FormMix {
    let mut new = face.clone();
    if let Some(scan) = &mut new.scan {
        **scan = face_ideal::resize(&scan[..], size, more);
    }
    new
}

/// The part of the face a slider belongs to; none for the neck.
#[must_use]
pub fn part_of(slider: &str) -> Option<FacePart> {
    let starts = |list: &[&str]| list.iter().any(|p| slider.starts_with(p));
    Some(if starts(&["neck", "throat"]) {
        return None;
    } else if starts(&["ear"]) {
        FacePart::Ears
    } else if starts(&["brow", "glabella"]) {
        FacePart::Brows
    } else if starts(&["eye", "lid", "socket"]) {
        FacePart::Eyes
    } else if starts(&["nos", "columella"]) {
        FacePart::Nose
    } else if starts(&["cheek", "smile"]) {
        FacePart::Cheeks
    } else if starts(&["lip", "lower_lip", "upper_lip", "mouth", "cupid", "philtrum"]) {
        FacePart::Mouth
    } else if starts(&["chin"]) {
        FacePart::Chin
    } else if starts(&["jaw", "jowl"]) {
        FacePart::Jaw
    } else {
        FacePart::Skull
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_cast::cast_member;
    use crate::face_ideal::sizes_of;

    fn who(n: &str) -> &'static CastMember {
        cast_member(n).expect("cast member")
    }

    fn scan(f: &FormMix) -> &[f32] {
        &f.scan.as_ref().expect("scan")[..]
    }

    #[test]
    fn everyone_has_words_and_can_be_mixed() {
        for c in measured_cast() {
            assert!(can_mix(c) && preset_words(c).len() >= 2, "{}", c.name);
        }
    }

    #[test]
    fn mixing_starts_at_the_base_and_ends_at_the_other() {
        let (a, b) = (who("Selene"), who("Barnaby"));
        assert_eq!(mix_cast(a, &[], &[]), a.face());
        let end = mix_cast(a, &[], &[(b, 1.0)]);
        for (x, y) in scan(&end).iter().zip(scan(&b.face())) {
            assert!((x - y).abs() < 1e-4);
        }
        assert!((end.sculpt.get("jowl").unwrap() - b.face().sculpt.get("jowl").unwrap()).abs() < 1e-5);
        // Shares above 1 are shared out.
        let half = mix_cast(a, &[], &[(b, 2.0), (who("Zuri"), 2.0)]);
        let want = 0.5 * (scan(&b.face())[0] + scan(&who("Zuri").face())[0]);
        assert!((scan(&half)[0] - want).abs() < 1e-4);
    }

    #[test]
    fn a_borrowed_nose_is_the_others_nose() {
        let (a, b) = (who("Selene"), who("Zoltan"));
        let mix = mix_cast(a, &[(FacePart::Nose, b, 1.0)], &[]);
        let (was, got, want) = (sizes_of(scan(&a.face())), sizes_of(scan(&mix)), sizes_of(scan(&b.face())));
        let length = 7;
        assert!((got.0[length] - want.0[length]).abs() < 0.35 * (was.0[length] - want.0[length]).abs());
        assert_eq!(mix.sculpt.get("nose_projection"), b.face().sculpt.get("nose_projection"));
        assert_eq!(mix.sculpt.get("ear_size"), a.face().sculpt.get("ear_size"));
    }

    #[test]
    fn mixing_keeps_up_with_a_drag() {
        let _ = mix_cast(who("Selene"), &[(FacePart::Jaw, who("Mateo"), 1.0)], &[]);
        let _ = resize(&who("Selene").face(), 2, 1.0);
        let t = std::time::Instant::now();
        let mix = mix_cast(who("Selene"), &[(FacePart::Jaw, who("Mateo"), 1.0), (FacePart::Nose, who("Zuri"), 0.7)], &[(who("Hana"), 0.4)]);
        let mixed = t.elapsed();
        let _ = resize(&mix, 2, 2.0);
        println!("mix {mixed:?}, resize {:?}", t.elapsed() - mixed);
        assert!(cfg!(debug_assertions) || t.elapsed().as_millis() < 500);
    }
}
