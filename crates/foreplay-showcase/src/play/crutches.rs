//! Forearm crutches, for whoever may not put a foot down.
//!
//! A crutch lies in its own axes: the middle of the grip is the origin, Z runs ahead along the
//! grip, Y up along the shaft, and the tip stands straight below at `-long`. The cuff sits above,
//! where the forearm is. The walk itself belongs to `foreplay_motion`.
use super::DynDraw;
use super::skis::tube;
use super::things::{Build, Stuff};
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_anatomy::pose::bone_index;
use foreplay_motion::crutches::Crutch as Held;
use foreplay_people::Person;
use std::f32::consts::{PI, TAU};
use std::sync::Arc;

const fn v(x: f32, y: f32, z: f32) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Brushed aluminium, and the plastic and rubber on it. Linear.
const ALUMINIUM: Vec3 = v(0.62, 0.63, 0.65);
const PLASTIC: Vec3 = v(0.045, 0.048, 0.055);
const RUBBER: Vec3 = v(0.030, 0.029, 0.028);
const HOLE: Vec3 = v(0.004, 0.004, 0.004);

/// Radii of the upper tube and of the one that slides in it, metres. GUESS: common ones.
const UPPER: f32 = 0.0125;
const LOWER: f32 = 0.0110;
/// The shaft stands behind the middle of the grip, metres.
const BEHIND: f32 = 0.070;
/// How far the part above the grip leans back, radians. The forearm leans by
/// [`BEND`](foreplay_motion::crutches::BEND) and gets thicker to the elbow, and the tube stays behind it.
const LEAN: f32 = 0.33;
/// The buttons that set the length sit this far apart: one inch.
const STEP: f32 = 0.0254;

/// How a pair is set for one person, metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crutch {
    /// From the grip down to where the rubber stands.
    pub long: f32,
    /// From the grip up to the middle of the cuff.
    pub cuff: f32,
    /// How thick the grip is, across.
    pub thick: f32,
    /// How thick the forearm is that lies in the cuff, sleeve and all, across.
    pub arm: f32,
}

impl Crutch {
    /// Set as a clinic does it: the grip as high as the wrist of a hanging arm, the cuff a little
    /// below the elbow (docs/design/eris-facts.md). `None` for a body without arms.
    pub fn fit(person: &Person) -> Option<Self> {
        let a = &person.anatomy;
        let at = |n: &str| Some(Vec3::from_slice(&a.bones()[bone_index(a, n)?].head[..3]));
        let [shoulder, elbow, wrist] = [at("humerus.L")?, at("ulna.L")?, at("carpal_proximal.L")?];
        let sole = person.body.rest_positions.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min);
        let forearm = elbow.distance(wrist);
        let high = shoulder.y - shoulder.distance(elbow) - forearm - sole;
        // Buttons only stop every inch.
        let long = (high / STEP).round() * STEP;
        // From the palm to the wrist it is as far as from the wrist to the knuckles. GUESS.
        let palm = 0.35 * forearm;
        // How thick it is where the cuff goes, two and a half inches below the elbow.
        let (along, at) = ((wrist - elbow) / forearm, elbow.lerp(wrist, 0.064 / forearm));
        let fore = ["ulna.L", "radius.L"].map(|n| bone_index(a, n));
        let skin = person.body.rest_positions.iter().zip(&person.body.bones);
        let ring: Vec<Vec3> = skin
            .filter(|(_, b)| fore.contains(&Some(b[0] as usize)))
            .map(|(p, _)| Vec3::from(*p) - at)
            .filter(|p| p.dot(along).abs() < 0.015)
            .map(|p| p.reject_from_normalized(along))
            .collect();
        let mid = ring.iter().sum::<Vec3>() / ring.len().max(1) as f32;
        let arm = 2.0 * ring.iter().map(|p| p.distance(mid)).fold(0.03, f32::max);
        Some(Self { long, cuff: palm + forearm - 0.064, thick: 0.034, arm })
    }

    /// The crutch in its own axes.
    pub fn build(&self, s: &mut impl Build) {
        let alu = Stuff::Metal { rough: 0.35 };
        let plastic = Stuff::Solid { rough: 0.55, coat: 0.3 };
        let rubber = Stuff::Solid { rough: 0.9, coat: 0.05 };
        // The shaft runs from behind the grip to the tip straight below it.
        let lean = Quat::from_rotation_x(-(BEHIND / self.long).atan());
        let shaft = |y: f32| v(0.0, 0.0, -BEHIND) + lean * v(0.0, y, 0.0);
        let straight = |s: &mut _, rows: usize, lo: f32, hi: f32, r: &dyn Fn(f32) -> f32, c: Vec3, stuff: Stuff| {
            tube(s, rows, 32, stuff, |u, a| {
                let r = r(u);
                (shaft(lo + (hi - lo) * u) + lean * v(a.cos() * r, 0.0, a.sin() * r), c)
            });
        };
        let end = |u: f32| (1.0 - (2.0 * u - 1.0).abs().powi(8)).max(0.0).sqrt();
        let foot = -self.long.hypot(BEHIND);

        // The rubber: a wide foot, a bellows, and the sleeve that holds the tube.
        let line = [(0.0, 0.0), (0.0195, 0.0), (0.0215, 0.004), (0.0205, 0.012), (0.0160, 0.017), (0.0175, 0.022), (0.0150, 0.027), (0.0165, 0.032), (0.0142, 0.040), (0.0138, 0.058), (LOWER, 0.060)];
        s.turned(shaft(foot), lean, [1.0, 1.0], &line, 0.0015, RUBBER, rubber);
        let joint = foot + 0.46 * self.long;
        straight(s, 4, foot + 0.05, joint + 0.02, &|_| LOWER, ALUMINIUM, alu);
        // Holes for the button, front and back, and the button itself.
        for k in 1..=9 {
            let y = joint - STEP * k as f32;
            for side in [1.0, -1.0] {
                let face = lean * Quat::from_rotation_x(side * PI * 0.5);
let at = shaft(y) + lean * v(0.0, 0.0, side * (LOWER - 0.0006));
                tube(s, 2, 12, plastic, |u, a| (at + face * v(a.cos() * 0.0034, 0.0010 * u, a.sin() * 0.0034), HOLE));
            }
        }
        straight(s, 4, joint, 0.0, &|_| UPPER, ALUMINIUM, alu);
        straight(s, 20, joint - 0.012, joint + 0.022, &|u| UPPER + 0.0036 * end(u), PLASTIC, plastic);
        let button = lean * Quat::from_rotation_x(PI * 0.5);
        s.turned(shaft(joint + 0.034) + lean * v(0.0, 0.0, UPPER - 0.001), button, [1.0, 1.0], &[(0.0, 0.0), (0.0032, 0.0), (0.0032, 0.0030), (0.0, 0.0044)], 0.0008, ALUMINIUM, alu);

        // Round the hand the shaft bends back to the forearm.
        let bend = |y: f32| {
            let t = (y / 0.05).clamp(0.0, 1.0);
            let back = LEAN * (0.5 * t * t * 0.05 + (y - 0.05).max(0.0));
            shaft(0.0) + v(0.0, y, -back)
        };
        let way: Vec<Vec3> = (0..24).map(|i| bend(self.cuff * i as f32 / 23.0)).collect();
        s.pipe(&way, UPPER, ALUMINIUM, alu);

        // The bracket and the grip: fuller in the middle, a rim at its front end, ribs below.
        let r = 0.5 * self.thick;
        tube(s, 40, 36, plastic, |u, a| {
            let z = -BEHIND - 0.017 + 0.040 * u;
            let e = end(u);
            (v(a.cos() * 0.0175 * e, a.sin() * 0.024 * e, z), PLASTIC)
        });
        tube(s, 90, 40, plastic, |u, a| {
            let z = -0.050 + 0.105 * u;
            let rim = 0.0035 * (-((u - 0.95) / 0.03).powi(2)).exp();
            let ribs = 0.0006 * (z * TAU / 0.0065).sin() * (-a.sin()).max(0.0);
            let e = (1.0 - (2.0 * u - 1.0).abs().powi(14)).max(0.0).sqrt();
            let full = r * (0.90 + 0.10 * (PI * u).sin());
            (v(a.cos() * (full * 0.92 + rim), a.sin() * (full + rim) + ribs, z) * v(e, e, 1.0), PLASTIC)
        });

        // The cuff: three quarters of a ring round the forearm, open ahead, out of 3 mm plastic.
        let tilt = Quat::from_rotation_x(LEAN);
        let mid = bend(self.cuff) + tilt * v(0.0, 0.0, UPPER + 0.5 * self.arm + 0.003);
        let (rows, cols) = (15, 49);
        let wall = |out: f32| {
            move |i: usize, k: usize| {
                let q = 2.0 * i as f32 / (rows - 1) as f32 - 1.0;
                let t = 2.0 * k as f32 / (cols - 1) as f32 - 1.0;
                // Its two ends are round and closed, and its edges turn away from the arm.
                let high = 0.032 * (1.0 - t.abs().powi(6)).max(0.0).sqrt().max(0.02);
                let a = -PI * 0.5 + t * 0.74 * PI;
                let r = 0.5 * self.arm + out * (1.0 - t.powi(20)) + 0.004 * q.powi(4);
                mid + tilt * v(a.cos() * r, q * high, a.sin() * r)
            }
        };
        let (inside, outside) = (wall(0.0), wall(0.003));
        // Over the outside, round the edge, and back along the inside.
        s.sheet(2 * rows + 1, cols, false, PLASTIC, plastic, |i, k| {
            let i = i % (2 * rows);
            if i < rows { outside(i, k) } else { inside(2 * rows - 1 - i, k) }
        });
        // The clip that holds it on the shaft.
        s.block(mid + v(-0.011, -0.016, -0.5 * self.arm - 0.012), mid + v(0.011, 0.016, -0.5 * self.arm + 0.001), 0.003, PLASTIC, plastic);
    }

    /// The same as a model.
    #[must_use]
    pub fn model(&self) -> Mesh {
        let mut m = Mesh::default();
        self.build(&mut m);
        m
    }
}

/// Where a crutch lies that is held at `grip`, points `down` from there to its tip, and whose
/// grip points `ahead`.
#[must_use]
pub fn held(grip: Vec3, down: Vec3, ahead: Vec3) -> Mat4 {
    let up = -down.normalize_or(Vec3::NEG_Y);
    let z = ahead.reject_from_normalized(up).normalize_or(up.any_orthonormal_vector());
    Mat4::from_cols(up.cross(z).extend(0.0), up.extend(0.0), z.extend(0.0), grip.extend(1.0))
}

/// The two crutches of somebody, in their hands or on the floor beside where they sit.
pub struct Pair {
    /// The leg they spare, `true` for the left.
    pub left: bool,
    size: Crutch,
    model: Arc<Mesh>,
    /// Where each is, and since how long it has been on its way between hand and floor.
    at: [(Vec3, Quat); 2],
    from: [(Vec3, Quat); 2],
    down: bool,
    since: f32,
}

/// Seconds from the hand to the floor or back. GUESS.
const LAYS: f32 = 0.9;

impl Pair {
    /// For somebody who spares that leg on crutches of this length ([`foreplay_people::mover::Mover::on_crutches`]).
    pub fn new(person: &Person, left: bool, long: f32) -> Option<Self> {
        let size = Crutch { long, ..Crutch::fit(person)? };
        let none = [(Vec3::ZERO, Quat::IDENTITY); 2];
        Some(Self { left, size, model: Arc::new(size.model()), at: none, from: none, down: false, since: f32::INFINITY })
    }

    /// Flat on the floor at `at`, beside each other, the tips to where `yaw` looks.
    fn floor(&self, at: Vec3, yaw: f32) -> [(Vec3, Quat); 2] {
        // On its side: the handle level, the cuff and the rubber on the ground.
        let (cuff, tip) = (0.5 * self.size.arm + 0.004, 0.0215);
        let sinks = (cuff - tip) / (self.size.long + self.size.cuff);
        let turn = Quat::from_rotation_y(yaw);
        [-1.0, 1.0].map(|k: f32| {
            // One handle to each side, so that they do not lie on each other.
            let shaft = turn * v(0.0, sinks, -1.0).normalize();
            let handle = turn * v(k, 0.0, 0.0);
            let turn = Quat::from_mat3(&bevy_math::Mat3::from_cols(shaft.cross(handle), shaft, handle));
            (at + Quat::from_rotation_y(yaw) * v(0.09 * k, tip + sinks * self.size.long, 0.0), turn)
        })
    }

    /// In the hands as `held` says, or else on the floor at that place.
    pub fn step(&mut self, held: Option<[Held; 2]>, place: (Vec3, f32), dt: f32) {
        let to = held.map_or_else(|| self.floor(place.0, place.1), |h| h.map(|c| (c.grip, c.turn)));
        if self.down != held.is_none() {
            (self.down, self.from) = (held.is_none(), self.at);
            self.since = if self.since == f32::INFINITY && self.at[0].0 == Vec3::ZERO { LAYS } else { 0.0 };
        }
        self.since += dt;
        let t = (self.since / LAYS).clamp(0.0, 1.0);
        let share = t * t * (3.0 - 2.0 * t);
        for ((at, from), to) in self.at.iter_mut().zip(self.from).zip(to) {
            // Not from the other end of the town.
            let share = if from.0.distance(to.0) > 2.5 { 1.0 } else { share };
            *at = (from.0.lerp(to.0, share), from.1.slerp(to.1, share));
        }
    }

    pub fn draws(&self) -> impl Iterator<Item = DynDraw> + use<'_> {
        self.at.iter().map(|(at, turn)| DynDraw { mesh: self.model.clone(), model: Mat4::from_rotation_translation(*turn, *at), skin: None })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_people::PersonRecipe;

    #[test]
    fn a_crutch_fits_whoever_leans_on_it() {
        for (who, tall) in [(PersonRecipe::man(3, 1.86, 96.0), 1.86), (PersonRecipe::woman(5, 1.62, 55.0), 1.62)] {
            let c = Crutch::fit(&Person::new(&who).expect("a person")).expect("arms");
            let m = c.model();
            let (lo, hi) = m.bounds();
            println!("{tall}: {c:?}, {} corners, {lo} to {hi}", m.vertices.len());
            assert!((0.42..0.54).contains(&(c.long / tall)), "as high as the wrist");
            assert!((lo.y + c.long).abs() < 0.006, "it stands where it says: {}", lo.y);
            let tip: Vec<_> = m.vertices.iter().filter(|p| p.pos[1] < lo.y + 0.004).collect();
            let mid = tip.iter().map(|p| Vec3::from(p.pos)).sum::<Vec3>() / tip.len() as f32;
            assert!(mid.x.hypot(mid.z) < 0.006, "straight below the grip: {mid}");
            assert!(hi.y > c.cuff && m.vertices.iter().all(|p| Vec3::from(p.pos).is_finite() && (Vec3::from(p.normal).length() - 1.0).abs() < 0.01));
        }
    }

    /// They lie flat, on the floor and not in it, and come up again without a jump.
    #[test]
    fn crutches_lie_on_the_floor_and_come_back() {
        let person = Person::new(&PersonRecipe::woman(5, 1.68, 62.0)).expect("a person");
        let mut p = Pair::new(&person, true, 0.80).expect("arms");
        let hand = |x: f32| Held { grip: v(x, 0.80, 0.1), turn: Quat::IDENTITY, tip: v(x, 0.0, 0.1), stands: true };
        let held = Some([hand(0.3), hand(-0.3)]);
        let place = (v(0.4, 0.0, 0.0), 0.7);
        p.step(held, place, 0.03);
        assert_eq!(p.at[0].0, v(0.3, 0.80, 0.1), "in the hand at once");
        let mut was = p.at;
        for n in 0..120 {
            p.step(if n < 60 { None } else { held }, place, 0.03);
            for (a, b) in was.iter().zip(&p.at) {
                assert!(a.0.distance(b.0) < 0.08 && a.1.angle_between(b.1) < 0.2, "jumps at {n}");
            }
            was = p.at;
            if n == 59 {
                let low: Vec<f32> = p.draws().flat_map(|d| d.mesh.vertices.iter().map(|q| d.model.transform_point3(q.pos.into()).y).collect::<Vec<_>>()).collect();
                let (lo, hi) = low.iter().fold((9.0f32, -9.0f32), |(a, b), y| (a.min(*y), b.max(*y)));
                assert!(lo.abs() < 0.012 && hi < 0.14, "from {lo} to {hi}");
            }
        }
        assert!(p.at[1].0.distance(v(-0.3, 0.80, 0.1)) < 1e-4);
    }

    /// The forearm of who walks on them lies in the cuff: before the tube, and not through the plastic.
    #[test]
    fn the_cuff_goes_round_the_forearm() {
        use foreplay_motion::reflex::Wits;
        use foreplay_people::mover::{MotionLibrary, Mover};
        let library = MotionLibrary::own(&foreplay_motion::own::Style::relaxed());
        let cast = |name| foreplay_persona::face_cast::cast_person(foreplay_persona::face_cast::cast_member(name).expect("one of the cast")).expect("a person");
        let mut people = [PersonRecipe::man(3, 1.86, 96.0), PersonRecipe::man(4, 1.75, 70.0), PersonRecipe::woman(5, 1.62, 55.0)].map(|who| Person::new(&who).expect("a person")).to_vec();
        people.extend(["Kenji", "Thalia", "Signe", "Tunde"].map(cast));
        for (person, yaw) in people.into_iter().zip([0.0f32, 1.0, 2.0, 2.2, -2.5, -1.0, 3.1]) {
            let mut mover = Mover::new(&library, &person, [0.0; 3], yaw).expect("legs");
            let long = mover.on_crutches(&person, Some(foreplay_people::Side::Left), 0.017).expect("hands");
            let c = Crutch { long, ..Crutch::fit(&person).expect("arms") };
            let fore = ["L", "R"].map(|s| ["ulna", "radius"].map(|b| bone_index(&person.anatomy, &format!("{b}.{s}")).expect("a forearm")));
            let (mut n, mut deep, mut worst, mut ahead) = (0, 0, 0.0f32, 0.0f32);
            for i in 0..260 {
                let way = Vec3::new(yaw.sin(), 0.0, yaw.cos());
                mover.follow_on((way * (i as f32 / 100.0)).to_array(), yaw, (way * 0.6).to_array(), 1.0 / 60.0, Wits::default(), &|_| 0.0);
                if i < 80 || i % 12 != 0 {
                    continue;
                }
                let skin = person.pose(&mover.pose(0.0)).expect("a pose");
                for (k, h) in mover.crutches().expect("crutches").into_iter().enumerate() {
                    let own = Mat4::from_rotation_translation(h.turn, h.grip).inverse();
                    let at = |p: &[f32; 3]| own.transform_point3((*p).into());
                    let ring = skin.iter().zip(&person.body.bones).filter(|(_, b)| fore[k].contains(&(b[0] as usize))).map(|(p, _)| at(p)).filter(|p| (p.y - c.cuff).abs() < 0.03);
                    // It lies back in the cuff, not ahead of it.
                    let (lo, hi) = ring.clone().fold((9.0f32, -9.0f32), |b, p| (b.0.min(p.z), b.1.max(p.z)));
                    let mid = -BEHIND - LEAN * (c.cuff - 0.025) + UPPER + 0.5 * c.arm + 0.003;
                    ahead = ahead.max(0.5 * (lo + hi) - mid);
                    for p in ring {
                        // Out of the middle of the ring.
                        let mid = -BEHIND - LEAN * (p.y - 0.025) + UPPER + 0.5 * c.arm + 0.003;
                        let past = Vec3::new(p.x, 0.0, (p.z - mid).min(0.0)).length() - 0.5 * c.arm;
                        (n, worst) = (n + 1, worst.max(past));
                        deep += usize::from(past > 0.006);
                    }
                }
            }
            println!("{c:?}: {deep} of {n} points, {worst:.3} at worst, {ahead:.3} ahead");
            // Flesh gives way by a few millimetres. GUESS: how far.
            assert!(n > 200 && deep * 50 < n && worst < 0.016, "{deep} of {n} points, {worst:.3} m at worst");
            assert!(ahead < 0.04, "{ahead:.3} m ahead of the cuff");
        }
    }

    #[test]
    fn held_points_where_it_is_told() {
        let m = held(v(1.0, 0.9, 2.0), v(0.1, -1.0, 0.2), Vec3::Z);
        assert!(m.transform_vector3(Vec3::NEG_Y).distance(v(0.1, -1.0, 0.2).normalize()) < 1e-5);
        assert!(m.transform_vector3(Vec3::Z).z > 0.9 && m.determinant() > 0.99);
    }
}
