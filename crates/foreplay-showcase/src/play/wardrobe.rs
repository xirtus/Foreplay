//! What the people in the game wear: real sewn clothes (`foreplay_people::Attire`), each person
//! their own.
//!
//! Hanging an outfit takes some ten seconds, so that is done once on a worker thread and kept in
//! a file. Until it hangs, people wear the same colours painted on ([`painted`]).

use super::drive::parts::{folder, keep};
use super::people::{Clothed, Fitting};
use foreplay_people::attire::Attire;
use foreplay_people::{tailored, Outfit};

/// Who wears what, and the colours to paint on until it hangs: above, below and shoes.
const WARDROBE: [(&str, &str, [[f32; 3]; 3]); 12] = [
    ("Mateo", "jeans (colour=0.030 0.038 0.060), black t-shirt, skate shoes", [[0.022, 0.022, 0.024], [0.030, 0.038, 0.060], [0.03, 0.03, 0.03]]),
    ("Selene", "capris (colour=0.022 0.023 0.028), tank top (colour=0.010 0.105 0.115), canvas high tops", [[0.010, 0.105, 0.115], [0.022, 0.023, 0.028], [0.014, 0.014, 0.016]]),
    ("Thalia", "sun dress (colour=0.120 0.012 0.030; second=0.120 0.012 0.030; length=0.45), ballet flats", [[0.120, 0.012, 0.030], [0.120, 0.012, 0.030], [0.02, 0.02, 0.02]]),
    ("Imani", "capris (colour=0.035 0.037 0.045), boxy t-shirt (colour=0.62 0.10 0.075), court sneakers", [[0.62, 0.10, 0.075], [0.035, 0.037, 0.045], [0.70, 0.69, 0.66]]),
    ("Leander", "dress pants (colour=0.030 0.032 0.040), dress shirt (colour=0.11 0.17 0.26), loafers", [[0.11, 0.17, 0.26], [0.030, 0.032, 0.040], [0.03, 0.015, 0.01]]),
    ("Vesna", "skater skirt (colour=0.020 0.020 0.024; length=0.3), baby tee (colour=0.20 0.075 0.30), combat boots", [[0.20, 0.075, 0.30], [0.020, 0.020, 0.024], [0.015, 0.015, 0.015]]),
    ("Kenji", "cords (colour=0.040 0.046 0.040; legs=0.4), t-shirt (colour=0.055 0.060 0.070), runners", [[0.055, 0.060, 0.070], [0.040, 0.046, 0.040], [0.05, 0.05, 0.06]]),
    ("Tunde", "cords (colour=0.035 0.030 0.034), hawaiian shirt, canvas high tops", [[0.02, 0.06, 0.09], [0.035, 0.030, 0.034], [0.014, 0.014, 0.016]]),
    ("Signe", "denim shorts, blouse (colour=0.46 0.24 0.045), canvas high tops", [[0.46, 0.24, 0.045], [0.05, 0.08, 0.15], [0.014, 0.014, 0.016]]),
    (FIGHTERS[0], "cords (colour=0.030 0.032 0.030), black t-shirt, combat boots", [[0.022, 0.022, 0.024], [0.030, 0.032, 0.030], [0.015, 0.015, 0.015]]),
    (FIGHTERS[1], "jeans (colour=0.030 0.038 0.060), t-shirt (colour=0.060 0.075 0.050), work boots", [[0.060, 0.075, 0.050], [0.030, 0.038, 0.060], [0.05, 0.03, 0.02]]),
    (FIGHTERS[2], "cords (colour=0.024 0.024 0.028), boxy t-shirt (colour=0.16 0.020 0.025), combat boots", [[0.16, 0.020, 0.025], [0.024, 0.024, 0.028], [0.015, 0.015, 0.015]]),
];

/// What fighters wear, for many of them each.
pub const FIGHTERS: [&str; 3] = ["fighter in black", "fighter in olive", "fighter in red"];

/// How coarse the cloth is cut, metres.
const EDGE: f32 = 0.028;

fn worn(name: &str) -> Option<&'static (&'static str, &'static str, [[f32; 3]; 3])> {
    WARDROBE.iter().find(|w| w.0 == name)
}

/// Paints the colours of their clothes on `o`.
pub fn painted(name: &str, o: &mut Outfit) {
    if let Some((.., [top, bottom, shoes])) = worn(name) {
        (o.top, o.bottom, o.shoes) = (*top, *bottom, *shoes);
    }
}

/// The clothes of `name`, cut for `of`: out of the file, or hung now, for as long as they are
/// `wanted`. `who` names the file: of all that begin so, only the newest is kept.
pub fn clothes(name: &str, who: &str, of: &Fitting, wanted: &dyn Fn() -> bool) -> Option<Clothed> {
    let outfit = tailored::Outfit::parse(worn(name)?.1).ok()?;
    // Tests leave nothing behind.
    let dir = folder().filter(|_| !cfg!(test));
    let kind = format!("clothes-{who}-");
    let file = dir.as_ref().map(|d| d.join(format!("{kind}{:016x}.bin", Attire::key(&of.person, &outfit, EDGE, false))));
    let kept = file.as_ref().and_then(|f| std::fs::read(f).ok()).and_then(|b| Attire::from_bytes(&b, &of.person, &outfit));
    let attire = match kept {
        Some(a) => a,
        None => {
            let a = Attire::new(&of.person, &outfit, EDGE, false, wanted).ok()??;
            if let (Some(d), Some(f)) = (&dir, &file)
                && let Err(e) = keep(d, &kind, f, &a.to_bytes())
            {
                eprintln!("clothes: {who}'s not kept in {}: {e}", f.display());
            }
            a
        }
    };
    of.put_on(attire)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::people::{PLAYER, TOWN};

    #[test]
    fn everyone_has_clothes_of_their_own() {
        let mut seen = std::collections::HashSet::new();
        for name in TOWN.iter().chain([&PLAYER]).chain(&FIGHTERS) {
            let (_, text, _) = worn(name).unwrap_or_else(|| panic!("{name} has nothing to wear"));
            let o = tailored::Outfit::parse(text).unwrap();
            assert_eq!(o.to_string().split(", ").count(), text.split(", ").count(), "{name}: a piece is not in the closet");
            assert!(seen.insert(o.to_string()), "{name} wears what somebody else has on");
        }
    }

    /// Put on in a game: covered skin is no longer drawn, the clothes go where the body goes, and
    /// half way between two places it is half way between two poses.
    #[test]
    fn clothes_go_where_the_body_goes() {
        use bevy_math::{Mat4, Quat, Vec3};
        use foreplay_anatomy::pose::affine_point;
        let mut p = crate::play::people::GamePerson::named_in("Thalia", 50, |o| painted("Thalia", o)).unwrap();
        let pose = Attire::stands(&p.person);
        let bare = p.fitting().person.mesh(&p.person.rest_skin()).indices.len();
        let c = clothes("Thalia", "test", &p.fitting(), &|| true).unwrap();
        p.change_into(c);
        assert!(p.is_clothed());
        let laid = p.lay(&pose, Vec3::Y * 1.5, Quat::IDENTITY).unwrap();
        let there = Mat4::from_rotation_translation(Quat::from_rotation_y(1.1), Vec3::new(4.0, 0.5, -3.0));
        let moved = laid.moved(there);
        let mut half = moved.clone();
        half.come_from(&laid, 0.5);
        for (m, k) in [(&moved, 1.0), (&half, 0.5)] {
            let bones = m.mats.iter().zip(&laid.mats).map(|(m, l)| (affine_point(m, [0.1, 1.2, 0.0]), affine_point(l, [0.1, 1.2, 0.0])));
            for (now, from) in bones.chain(m.skin.iter().copied().zip(laid.skin.iter().copied())) {
                let from = Vec3::from(from);
                assert!(Vec3::from(now).distance(from.lerp(there.transform_point3(from), k)) < 1e-3);
            }
        }
        let here = p.wears(laid, 0.0, Mat4::IDENTITY);
        let gone = p.wears(moved, 0.0, Mat4::IDENTITY);
        let skin = here.len() - 3;
        assert!(skin >= 3 && here[skin].mesh.indices.len() < bare * 9 / 10, "{skin} {bare}");
        for (a, b) in here[..skin].iter().zip(&gone) {
            for (v, w) in a.mesh.vertices.iter().zip(&b.mesh.vertices).step_by(50) {
                let far = there.transform_point3(v.pos.into()).distance(w.pos.into());
                assert!(far < 0.03, "{far} m off");
            }
        }
    }
}
