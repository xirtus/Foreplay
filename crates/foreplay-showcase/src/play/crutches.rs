//! Forearm crutches, for whoever may not put a foot down.
//!
//! A crutch lies in its own axes: the middle of the grip is the origin, Z runs ahead along the
//! grip, Y up along the shaft, and the tip stands straight below at `-long`. The cuff sits above,
//! where the forearm is. The walk itself belongs to `foreplay_motion`.
use super::skis::tube;
use super::things::{Build, Stuff};
use crate::mesh::Mesh;
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_anatomy::pose::bone_index;
use foreplay_people::Person;
use std::f32::consts::{PI, TAU};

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
const BEHIND: f32 = 0.060;
/// How far the part above the grip leans back, radians. GUESS: about 15 degrees.
const LEAN: f32 = 0.26;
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
        Some(Self { long, cuff: palm + forearm - 0.064, thick: 0.034, arm: 0.36 * forearm })
    }

    /// The crutch in its own axes.
    pub fn build(&self, s: &mut impl Build) {
        let alu = Stuff::Metal { rough: 0.35 };
        let plastic = Stuff::Solid { rough: 0.55, coat: 0.3 };
        let rubber = Stuff::Solid { rough: 0.9, coat: 0.05 };
        // Everything on the shaft stands over the tip: it leans until the grip is there too.
        let lean = Quat::from_rotation_x((BEHIND / self.long).atan());
        let shaft = |y: f32| lean * v(0.0, y, -BEHIND);
        let straight = |s: &mut _, rows: usize, lo: f32, hi: f32, r: &dyn Fn(f32) -> f32, c: Vec3, stuff: Stuff| {
            tube(s, rows, 32, stuff, |u, a| {
                let r = r(u);
                (shaft(lo + (hi - lo) * u) + lean * v(a.cos() * r, 0.0, a.sin() * r), c)
            });
        };
        let end = |u: f32| (1.0 - (2.0 * u - 1.0).abs().powi(8)).max(0.0).sqrt();
        let foot = -(self.long * self.long + BEHIND * BEHIND).sqrt() + BEHIND * lean.to_axis_angle().1.sin();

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
                s.turned(shaft(y) + lean * v(0.0, 0.0, side * (LOWER - 0.0004)), face, [1.0, 1.0], &[(0.0, 0.0), (0.0034, 0.0), (0.0034, 0.0006), (0.0, 0.0006)], 0.0002, HOLE, plastic);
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
                // Its two ends are round, and its edges turn away from the arm.
                let high = 0.032 * (1.0 - t.abs().powi(6)).max(0.0).sqrt().max(0.02);
                let a = -PI * 0.5 + t * 0.74 * PI;
                let r = 0.5 * self.arm + out + 0.004 * q.powi(4);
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

    #[test]
    fn held_points_where_it_is_told() {
        let m = held(v(1.0, 0.9, 2.0), v(0.1, -1.0, 0.2), Vec3::Z);
        assert!(m.transform_vector3(Vec3::NEG_Y).distance(v(0.1, -1.0, 0.2).normalize()) < 1e-5);
        assert!(m.transform_vector3(Vec3::Z).z > 0.9 && m.determinant() > 0.99);
    }
}
