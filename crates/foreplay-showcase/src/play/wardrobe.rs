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
const WARDROBE: [(&str, &str, [[f32; 3]; 3]); 22] = [
    ("Mateo", "jeans (colour=0.030 0.038 0.060), black t-shirt, skate shoes", [[0.022, 0.022, 0.024], [0.030, 0.038, 0.060], [0.03, 0.03, 0.03]]),
    ("Selene", "capris (colour=0.022 0.023 0.028), tank top (colour=0.010 0.105 0.115), canvas high tops", [[0.010, 0.105, 0.115], [0.022, 0.023, 0.028], [0.014, 0.014, 0.016]]),
    ("Thalia", "sun dress (colour=0.120 0.012 0.030; second=0.120 0.012 0.030; length=0.45), ballet flats", [[0.120, 0.012, 0.030], [0.120, 0.012, 0.030], [0.02, 0.02, 0.02]]),
    ("Imani", "capris (colour=0.035 0.037 0.045), boxy t-shirt (colour=0.62 0.10 0.075), court sneakers", [[0.62, 0.10, 0.075], [0.035, 0.037, 0.045], [0.70, 0.69, 0.66]]),
    ("Leander", "dress pants (colour=0.030 0.032 0.040), dress shirt (colour=0.11 0.17 0.26), loafers", [[0.11, 0.17, 0.26], [0.030, 0.032, 0.040], [0.03, 0.015, 0.01]]),
    ("Vesna", "skater skirt (colour=0.020 0.020 0.024; length=0.3), baby tee (colour=0.20 0.075 0.30), combat boots", [[0.20, 0.075, 0.30], [0.020, 0.020, 0.024], [0.015, 0.015, 0.015]]),
    ("Kenji", "cords (colour=0.040 0.046 0.040; legs=0.4), t-shirt (colour=0.055 0.060 0.070), runners", [[0.055, 0.060, 0.070], [0.040, 0.046, 0.040], [0.05, 0.05, 0.06]]),
    ("Tunde", "cords (colour=0.035 0.030 0.034), hawaiian shirt, canvas high tops", [[0.02, 0.06, 0.09], [0.035, 0.030, 0.034], [0.014, 0.014, 0.016]]),
    ("Signe", "denim shorts, blouse (colour=0.46 0.24 0.045), canvas high tops", [[0.46, 0.24, 0.045], [0.05, 0.08, 0.15], [0.014, 0.014, 0.016]]),
    ("Arjun", "shorts (colour=0.012 0.016 0.035), t-shirt (colour=0.40 0.030 0.028), runners", [[0.40, 0.030, 0.028], [0.012, 0.016, 0.035], [0.10, 0.15, 0.19]]),
    ("Zuri", "shorts (colour=0.016 0.016 0.018), t-shirt (colour=0.030 0.16 0.24), runners", [[0.030, 0.16, 0.24], [0.016, 0.016, 0.018], [0.10, 0.15, 0.19]]),
    ("Lachlan", "shorts (colour=0.030 0.040 0.030), t-shirt (colour=0.50 0.32 0.040), runners", [[0.50, 0.32, 0.040], [0.030, 0.040, 0.030], [0.10, 0.15, 0.19]]),
    ("Noelani", "denim shorts, t-shirt (colour=0.42 0.10 0.16), skate shoes", [[0.42, 0.10, 0.16], [0.05, 0.08, 0.15], [0.03, 0.03, 0.03]]),
    ("Casper", "cords (colour=0.060 0.045 0.028), hoodie (colour=0.055 0.095 0.075), skate shoes", [[0.055, 0.095, 0.075], [0.060, 0.045, 0.028], [0.03, 0.03, 0.03]]),
    ("Haru", "jeans (colour=0.050 0.085 0.165), boxy t-shirt (colour=0.050 0.105 0.115), court sneakers", [[0.050, 0.105, 0.115], [0.050, 0.085, 0.165], [0.70, 0.69, 0.66]]),
    ("Viggo", "cords (colour=0.034 0.036 0.044), fisherman sweater (colour=0.30 0.030 0.028), hockey skates", [[0.30, 0.030, 0.028], [0.034, 0.036, 0.044], [0.020, 0.021, 0.024]]),
    ("Elke", "jeans (colour=0.050 0.085 0.165), nordic sweater, hockey skates", [[0.10, 0.12, 0.18], [0.050, 0.085, 0.165], [0.020, 0.021, 0.024]]),
    ("Tomas", "cords (colour=0.060 0.045 0.028), hoodie (colour=0.018 0.060 0.115), hockey skates", [[0.018, 0.060, 0.115], [0.060, 0.045, 0.028], [0.020, 0.021, 0.024]]),
    (ON_SKATES, "jeans (colour=0.030 0.038 0.060), black t-shirt, hockey skates", [[0.022, 0.022, 0.024], [0.030, 0.038, 0.060], [0.020, 0.021, 0.024]]),
    (FIGHTERS[0], "cords (colour=0.030 0.032 0.030), black t-shirt, combat boots", [[0.022, 0.022, 0.024], [0.030, 0.032, 0.030], [0.015, 0.015, 0.015]]),
    (FIGHTERS[1], "jeans (colour=0.030 0.038 0.060), t-shirt (colour=0.060 0.075 0.050), work boots", [[0.060, 0.075, 0.050], [0.030, 0.038, 0.060], [0.05, 0.03, 0.02]]),
    (FIGHTERS[2], "cords (colour=0.024 0.024 0.028), boxy t-shirt (colour=0.16 0.020 0.025), combat boots", [[0.16, 0.020, 0.025], [0.024, 0.024, 0.028], [0.015, 0.015, 0.015]]),
];

/// The player's own clothes, but skates for shoes.
pub const ON_SKATES: &str = "on skates";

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
    use crate::play::pitch::{FOOTBALLERS, HACKERS, SKATERS};

    #[test]
    fn everyone_has_clothes_of_their_own() {
        let mut seen = std::collections::HashSet::new();
        for name in TOWN.iter().chain([&PLAYER]).chain(&FIGHTERS).chain(&FOOTBALLERS).chain(&HACKERS).chain(&SKATERS).chain([&ON_SKATES]) {
            let (_, text, _) = worn(name).unwrap_or_else(|| panic!("{name} has nothing to wear"));
            let o = tailored::Outfit::parse(text).unwrap();
            assert_eq!(o.to_string().split(", ").count(), text.split(", ").count(), "{name}: a piece is not in the closet");
            assert!(seen.insert(o.to_string()), "{name} wears what somebody else has on");
        }
    }

    /// Nobody's back comes through their clothes in the deep crouch of hockey.
    #[test]
    fn skaters_stay_inside_their_clothes() {
        use bevy_math::{Vec2, Vec3};
        use foreplay_motion::ball::{Ball, Goal, Make};
        use foreplay_motion::hockey::{Rink, Shinny, Skater};
        use foreplay_people::playing::Athlete;
        let all: Vec<_> = std::thread::scope(|s| {
            let one = |name: &'static str| {
                let p = crate::play::people::GamePerson::named_in(name, 50, |o| painted(name, o)).unwrap().fitting().person;
                let o = tailored::Outfit::parse(worn(name).unwrap().1).unwrap();
                let a = Attire::new(&p, &o, EDGE, false, &|| true).unwrap().unwrap();
                (name, Athlete::new(&p).unwrap(), a, p)
            };
            let made: Vec<_> = SKATERS.into_iter().map(|n| s.spawn(move || one(n))).collect();
            made.into_iter().map(|m| m.join().unwrap()).collect()
        });
        let (half, corner) = (Vec2::new(7.0, 12.0), 3.5);
        let goals = vec![Goal::hockey(Vec3::Z * 9.4, std::f32::consts::PI), Goal::hockey(Vec3::NEG_Z * 9.4, 0.0)];
        let players = all.iter().enumerate().map(|(i, a)| Skater::new(a.1.build().clone(), Vec3::new(3.0 * i as f32 - 3.0, 0.0, 0.0), 0.0, 0.8, i as u32)).collect();
        let mut g = Shinny::new(players, Ball::of(Make::PUCK, Vec3::new(0.0, Make::PUCK_HIGH, 2.0)), goals, Rink { middle: Vec3::ZERO, half, corner }, 5);
        for (k, (name, mut me, mut attire, p)) in all.into_iter().enumerate() {
            let rest = p.rest_skin();
            let hidden: std::collections::HashSet<u32> = attire.hidden().iter().copied().collect();
            let floor = rest.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
            let high = rest.iter().map(|p| p[1]).fold(f32::MIN, f32::max) - floor;
            // The trunk between the waist and the armpits.
            let seen: Vec<usize> = (0..rest.len()).filter(|i| !hidden.contains(&(*i as u32)) && (0.60..0.74).contains(&((rest[*i][1] - floor) / high)) && rest[*i][0].abs() < 0.2).collect();
            let (mut most, mut looks) = (0, 0);
            for i in 0..60 * 12 {
                g.step(1.0 / 60.0);
                let mats = p.bone_matrices(&me.pose_on_ice(&g.now[k])).unwrap();
                let mut skin = p.skin(&mats);
                attire.step(&mats, &mut skin, 1.0 / 60.0);
                if i % 45 != 0 {
                    continue;
                }
                let sewn = attire.draws();
                let out = seen.iter().filter(|j| {
                    let s = Vec3::from(skin[**j]);
                    let near = sewn[..2].iter().flat_map(|d| d.at.iter().zip(&d.normals)).map(|(c, n)| (c.distance_squared(s), (s - *c).dot(*n))).min_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
                    near.0 < 0.05 * 0.05 && near.1 > 0.003
                });
                most = most.max(out.count());
                looks += 1;
            }
            println!("{name}: {} points of the trunk are drawn, at most {most} of them come out in {looks} looks", seen.len());
            assert!(most < 12, "{name}: {most}");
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
