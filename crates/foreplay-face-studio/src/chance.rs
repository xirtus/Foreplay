// SPDX-License-Identifier: GPL-3.0-only
//! New people like the one there is.

use std::collections::HashSet;

use foreplay_people::FaceMuscles;
use foreplay_people::closet::{DYES, NEON};
use foreplay_people::face_mix::FacePart;
use foreplay_people::tailored::{Outfit, Own};
use foreplay_persona::aging::AGE_PRESETS;
use foreplay_persona::face_cast::latest_cast;
use foreplay_persona::person_draft::{PersonDraft, can_mix};
use foreplay_persona::person_looks::{EYE_COLOURS, LookArea};

use crate::clothes::Ensemble;
use crate::knobs::{Area, Knob, Page, Reading, every_knob};

/// Small and steady random numbers.
struct Dice(u64);

impl Dice {
    /// 0 to 1.
    fn roll(&mut self) -> f32 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// About 0, mostly within 1, a bell.
    fn bell(&mut self) -> f32 {
        (self.roll() + self.roll() + self.roll() - 1.5) * 1.2
    }

    fn pick<'a, T>(&mut self, from: &'a [T]) -> Option<&'a T> {
        from.get((self.roll() * from.len() as f32) as usize)
    }
}

/// Someone like `p`: at `far` 0 a sibling, at 1 anybody. Areas in `keep` stay
/// as they are.
#[must_use]
pub fn like(p: &PersonDraft, seed: u64, far: f32, keep: &HashSet<Area>) -> PersonDraft {
    let mut dice = Dice(seed.wrapping_mul(0x5851_F42D_4C95_7F2D) ^ 0x1405_7B7E_F767_814F);
    let far = far.clamp(0.0, 1.0);
    let mut out = p.clone();
    let man = p.face.member().man;
    // Mixed with their own kind; far away anybody will do.
    let others: Vec<&'static str> = latest_cast()
        .iter()
        .filter(|c| c.name != p.face.cast && can_mix(c) && (c.man == man))
        .map(|c| c.name)
        .collect();
    let free = |a: Area| !keep.contains(&a);
    if can_mix(p.face.member()) {
        if free(Area::Face) && free(Area::Eyes) && free(Area::Mouth) {
            let share = (0.12 + 0.6 * far) * (0.6 + 0.4 * dice.roll());
            let (Some(a), Some(b)) = (dice.pick(&others), dice.pick(&others)) else {
                return out;
            };
            let t = dice.roll();
            out.face.mix.people = if a == b {
                vec![(a, share)]
            } else {
                vec![(a, share * t), (b, share * (1.0 - t))]
            };
        }
        for part in [
            FacePart::Nose,
            FacePart::Mouth,
            FacePart::Eyes,
            FacePart::Chin,
            FacePart::Brows,
            FacePart::Cheeks,
        ] {
            let area = match part {
                FacePart::Mouth => Area::Mouth,
                FacePart::Eyes => Area::Eyes,
                _ => Area::Face,
            };
            if free(area)
                && dice.roll() < 0.12 + 0.3 * far
                && let Some(who) = dice.pick(&others)
            {
                out.face.mix.set_part(
                    part,
                    Some((who, (0.3 + 0.7 * dice.roll()) * (0.4 + 0.6 * far))),
                );
            }
        }
    }
    let read = Reading::of(&out);
    let mut still = FaceMuscles::default();
    // Growing an iris is most of the wait for a picture, so not everyone has a
    // new one.
    let new_eyes = dice.roll() < 0.5 * far;
    for k in every_knob() {
        let area = Page::of(&k).area();
        if !free(area) {
            continue;
        }
        let much = match &k {
            // The bigger the change, the fewer sliders take part.
            Knob::Face(_) if dice.roll() < 0.3 => 0.1 + 0.16 * far,
            Knob::Look(d) if matches!(d.area, LookArea::Skin) && d.name != "stubble" => {
                0.05 + 0.1 * far
            }
            Knob::Look(d)
                if d.area == LookArea::Teeth || (d.area == LookArea::Iris && new_eyes) =>
            {
                0.12 + 0.2 * far
            }
            _ => continue,
        };
        let [lo, hi] = k.range();
        let by = much * dice.bell() * (hi - lo) * 0.5;
        let [l, r] = k.get(&out, &read, &still);
        k.set(&mut out, &mut still, Some(0), l + by);
        k.set(
            &mut out,
            &mut still,
            Some(1),
            if k.sides() { r + by } else { l + by },
        );
    }
    if free(Area::Eyes) && new_eyes {
        let c = dice.pick(&EYE_COLOURS);
        out.face.looks.eyes = [c, c];
    }
    if free(Area::Hair)
        && dice.roll() < far
        && let Some(c) = dice.pick(latest_cast()).filter(|c| c.man == man)
    {
        out.face.looks.hair = Some(c.hair);
        out.face.looks.hair_colour = Some(c.hair_colour);
        out.face.looks.touches.clear();
    }
    if free(Area::Age) && far > 0.4 {
        let b = &mut out.face.build;
        b.age_years = (b.age_years + 14.0 * far * dice.bell()).clamp(20.0, 80.0);
        out.face.aged = dice.pick(&AGE_PRESETS).map(|p| p.0);
    }
    out
}

/// One of the outfits, often in other colours, sometimes in bright ones.
#[must_use]
pub fn clothes(from: &[&Ensemble], seed: u64) -> Outfit {
    let mut dice = Dice(seed.wrapping_mul(0x2545_F491_4F6C_DD1D));
    let Some(o) = dice.pick(from) else {
        return Outfit::default();
    };
    let mut wear = o.wear.clone();
    let how = dice.roll();
    let names: Vec<&str> = wear.pieces().iter().map(Own::name).collect();
    let mut last = usize::MAX;
    for n in names {
        let Some(p) = wear.get_mut(n) else {
            continue;
        };
        if how < 0.35 {
            // Bright, no two alike beside each other.
            let mut k = (dice.roll() * 7.99) as usize;
            if k == last {
                k = (k + 3) % NEON.len();
            }
            last = k;
            p.dye[0] = Some(NEON[k].1);
        } else if how < 0.8 && dice.roll() < 0.6 && !n.contains("denim") && !n.contains("jeans") {
            p.dye[0] = dice.pick(&DYES).copied();
        }
        let dials: Vec<_> = p.dials().collect();
        if let Some(d) = dice.pick(&dials) {
            p.set(d.name, 0.6 * dice.bell().clamp(-1.0, 1.0));
        }
    }
    wear
}

/// Moves the areas in `keep` from one person to another.
#[must_use]
pub fn carried(from: &PersonDraft, to: &PersonDraft, keep: &HashSet<Area>) -> PersonDraft {
    let mut out = to.clone();
    let mut still = FaceMuscles::default();
    let read = Reading::of(from);
    for area in keep {
        for page in area.pages() {
            for part in page.parts() {
                let taken = from.face.mix.part(*part);
                let theirs = (from.face.cast != to.face.cast && can_mix(from.face.member()))
                    .then_some((from.face.cast, 1.0));
                out.face.mix.set_part(*part, taken.or(theirs));
            }
        }
        if *area == Area::Body {
            out.body = from.body.clone();
        }
        if *area == Area::Clothes {
            out.wear = from.wear.clone();
        }
        if *area == Area::Hair {
            let own = from.face.without_looks().params;
            out.face.looks.hair = from.face.looks.hair.or(Some(own.hair));
            out.face.looks.hair_colour = from
                .face
                .looks
                .hair_colour
                .or(Some(own.hair_colour.to_array()));
            out.face.looks.touches = from.face.looks.touches.clone();
        }
        if *area == Area::Eyes {
            out.face.looks.eyes = from.face.looks.eyes;
            out.face.looks.eye_shape = from.face.looks.eye_shape;
        }
        if *area == Area::Age {
            out.face.aged = from.face.aged;
        }
        if *area == Area::Mouth {
            out.face.looks.teeth_seed = from.face.looks.teeth_seed;
        }
    }
    for k in every_knob().filter(|k| keep.contains(&Page::of(k).area())) {
        // Skin and age are theirs whether or not a dial was moved.
        if matches!(k, Knob::Body(_) | Knob::Pull(_))
            || (matches!(k, Knob::Face(_) | Knob::Age(_)) && !k.moved(from, &still))
        {
            continue;
        }
        if matches!(k, Knob::Whole(_)) && Page::of(&k) == Page::Build && !k.moved(from, &still) {
            continue;
        }
        let [l, r] = k.get(from, &read, &still);
        k.set(&mut out, &mut still, Some(0), l);
        k.set(&mut out, &mut still, Some(1), if k.sides() { r } else { l });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_makes_the_same_person_and_kept_areas_stay() {
        let p = PersonDraft::of("Selene").unwrap();
        let none = HashSet::new();
        assert_eq!(like(&p, 3, 0.5, &none), like(&p, 3, 0.5, &none));
        assert_ne!(like(&p, 3, 0.5, &none), like(&p, 4, 0.5, &none));
        let all: HashSet<Area> = Area::ALL.into_iter().collect();
        assert_eq!(like(&p, 3, 1.0, &all), p);
        for seed in 0..40 {
            assert!(like(&p, seed, 1.0, &none).face.build.age_years >= 18.0);
        }
    }

    #[test]
    fn a_kept_nose_goes_to_the_next_person() {
        let mut p = PersonDraft::of("Selene").unwrap();
        p.face.controls.set("nose_length", 0.4);
        let to = PersonDraft::of("Noor").unwrap();
        let out = carried(&p, &to, &HashSet::from([Area::Face]));
        assert_eq!(out.face.cast, "Noor");
        assert_eq!(out.face.mix.part(FacePart::Nose), Some(("Selene", 1.0)));
        assert_eq!(out.face.controls.get("nose_length"), [0.4; 2]);
        assert_eq!(carried(&p, &to, &HashSet::new()), to);
    }
}
