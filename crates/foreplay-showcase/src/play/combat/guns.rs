//! The guns and blades of `foreplay-armory`, baked for the island.

use super::meshes::GunGeometry;
use super::weapons::WeaponKind;
use crate::mesh::{mat, Mesh, Paint};
use bevy_math::{Mat3, Mat4, Quat, Vec3};
use foreplay_armory::hands::{right_hand, sleeve, WRIST};
use foreplay_armory::{blade, colour, gun, Blade, BuildingModel, Finish, Marks};
use foreplay_riviera::bake::{bake_with, Care};
use std::sync::{Arc, OnceLock};

/// A gun in the grip frame.
#[derive(Clone, Debug)]
pub struct Made {
    /// For a hand in the world, where +X is the gun's left.
    pub world: Arc<Mesh>,
    /// For the first-person view, whose frame is mirrored: +X is right.
    pub view: Arc<Mesh>,
    /// In the frame of `view`.
    pub geo: GunGeometry,
}

/// The bake's finest steps suit houses, so guns go through it this much larger.
const LARGER: f32 = 10.0;

/// A model of the armory with its light and looks.
pub fn lit(mut model: BuildingModel) -> Mesh {
    for p in &mut model.pieces {
        p.m.iter_mut().flatten().for_each(|v| *v *= LARGER);
        // clear of the ground, which would shade it
        p.m[1][3] += 40.0;
    }
    let baked = bake_with(&model, Care { reach: 0.5, rays: 48, alike: false });
    let mut world = Mesh::new();
    for p in &baked.points {
        let (rgb, finish) = colour(p.stuff, p.tint);
        let paint = |k: f32, m: u32, aux: f32| Paint { color: [rgb[0] * k, rgb[1] * k, rgb[2] * k, p.edge.clamp(0.0, 1.0)], mat: m, aux, wind: 0.0, ao: p.open };
        let q = match finish {
            Finish::Metal => paint(1.0, mat::GUN, 0.0),
            Finish::Matt => paint(1.0, mat::GUN, 1.0),
            Finish::Woven => paint(1.0, mat::FABRIC, 0.0),
            Finish::Lacquer => paint(1.0, mat::GUN, 2.0),
            Finish::Rusted => paint(1.0, mat::GUN, 4.0),
            Finish::Wood => paint(1.0, mat::GUN, 3.0),
            Finish::Cast => paint(1.0, mat::CONCRETE, 0.0),
            Finish::Worn => paint(1.0, mat::GUN, 5.0),
            Finish::Board(along) => paint(1.0, mat::GUN, 10.0 + f32::from(along)),
            Finish::Painted(along) => paint(1.0, mat::GUN, 13.0 + f32::from(along)),
            Finish::Glass => paint(1.0, mat::GLASS_DARK, 0.0),
            Finish::Glows => paint(3.0, mat::EMISSIVE, 0.0),
        };
        world.vertex((p.pos - Vec3::Y * 40.0) / LARGER, p.normal, p.uv / LARGER, &q);
    }
    world.indices = baked.indices;
    world
}

fn make(what: foreplay_armory::Gun) -> Made {
    let (model, marks) = gun(what);
    let world = lit(model);
    let mut view = world.clone();
    for v in &mut view.vertices {
        v.pos[0] = -v.pos[0];
        v.normal[0] = -v.normal[0];
    }
    view.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    let Marks { muzzle, sight, port, fore } = marks;
    let over = |p: bevy_math::DVec3| Vec3::new(-p.x as f32, p.y as f32, p.z as f32);
    Made { world: Arc::new(world), view: Arc::new(view), geo: GunGeometry { muzzle: over(muzzle), sight: over(sight), eject_port: over(port), support_grip: over(fore) } }
}

/// The gun of `kind`, made once. What is no gun gets the carbine.
pub fn made(kind: WeaponKind) -> &'static Made {
    use foreplay_armory::Gun;
    static ALL: [OnceLock<Made>; 5] = [const { OnceLock::new() }; 5];
    let what = match kind {
        WeaponKind::Pistol => Gun::Pistol,
        WeaponKind::Shotgun => Gun::Shotgun,
        WeaponKind::Sniper => Gun::Marksman,
        WeaponKind::Coil => Gun::Coil,
        _ => Gun::Carbine,
    };
    ALL[what as usize].get_or_init(|| make(what))
}

/// A blade or pole, its point along +Z and its edge up. Made once.
pub fn forged(what: Blade) -> Arc<Mesh> {
    static ALL: [OnceLock<Arc<Mesh>>; 7] = [const { OnceLock::new() }; 7];
    ALL[what as usize].get_or_init(|| Arc::new(lit(blade(what)))).clone()
}

/// The hunting drone, and its rotors for both ways of turning. Made once.
pub fn hunter() -> &'static (Arc<Mesh>, [Arc<Mesh>; 2]) {
    use foreplay_armory::drone::{drone, rotor};
    static ALL: OnceLock<(Arc<Mesh>, [Arc<Mesh>; 2])> = OnceLock::new();
    ALL.get_or_init(|| (Arc::new(lit(drone())), [false, true].map(|back| Arc::new(lit(rotor(back))))))
}

/// What a first-person view shows when the hero has no arms of their own to show. All in the
/// mirrored frame of the view.
#[derive(Clone, Debug)]
pub struct ViewArms {
    /// One metre along +Z, to be stretched.
    sleeve: Arc<Mesh>,
    /// A right hand at a trigger, a left one under a fore-end, a left one round the other hand, and
    /// a right one on the grip of a blade.
    hands: [Arc<Mesh>; 4],
    blades: [Arc<Mesh>; 7],
}

/// A mesh that a mirrored frame turns inside out, turned back.
fn turned_over(mut m: Mesh) -> Mesh {
    m.indices.chunks_exact_mut(3).for_each(|t| t.swap(1, 2));
    m
}

impl ViewArms {
    /// Made once.
    pub fn get() -> &'static Self {
        static ALL: OnceLock<ViewArms> = OnceLock::new();
        ALL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let right = |r: f64, trigger: bool| Arc::new(turned_over(lit(right_hand(r, trigger))));
        let left = |r: f64| {
            let mut m = lit(right_hand(r, false));
            for v in &mut m.vertices {
                v.pos[0] = -v.pos[0];
                v.normal[0] = -v.normal[0];
            }
            Arc::new(m)
        };
        Self {
            sleeve: Arc::new(turned_over(lit(sleeve(1.0)))),
            hands: [right(0.019, true), left(0.030), left(0.036), right(0.0175, false)],
            blades: Blade::ALL.map(|b| Arc::new(turned_over((*forged(b)).clone()))),
        }
    }

    fn arm(&self, shoulder: Option<Vec3>, elbow: Vec3, wrist: Vec3, out: &mut Vec<(Arc<Mesh>, Mat4)>) {
        for (a, b) in shoulder.map(|s| (s, elbow)).into_iter().chain([(elbow, wrist)]) {
            let d = b - a;
            let long = d.length();
            if long > 1e-3 {
                out.push((self.sleeve.clone(), Mat4::from_scale_rotation_translation(Vec3::new(1.0, 1.0, long), Quat::from_rotation_arc(Vec3::Z, d / long), a)));
            }
        }
    }

    /// Both arms on a gun whose grip is at `local`; each arm is a shoulder and an elbow.
    pub fn on_gun(&self, local: Mat4, pistol: bool, arms: [(Vec3, Vec3); 2]) -> Vec<(Arc<Mesh>, Mat4)> {
        let mut out = Vec::new();
        let raked = Quat::from_rotation_arc(Vec3::Y, foreplay_armory::RAKE.as_vec3().normalize());
        let over = |mut p: Vec3| {
            p.x = -p.x;
            p
        };
        let right = local * Mat4::from_rotation_translation(raked, foreplay_armory::RAKE.as_vec3() * -0.018);
        let (left, hand) = if pistol {
            (local * Mat4::from_rotation_translation(raked * Quat::from_rotation_y(-0.35), foreplay_armory::RAKE.as_vec3() * -0.030 + Vec3::Z * 0.004), 2)
        } else {
            // the palm below, the thumb forward
            let turn = Quat::from_mat3(&Mat3::from_cols(Vec3::NEG_X, Vec3::Z, Vec3::Y));
            (local * Mat4::from_rotation_translation(turn, foreplay_armory::FORE.0.as_vec3()), 1)
        };
        let wrist = WRIST.as_vec3();
        self.arm(Some(arms[0].0), arms[0].1, right.transform_point3(wrist), &mut out);
        self.arm(Some(arms[1].0), arms[1].1, left.transform_point3(over(wrist)), &mut out);
        out.push((self.hands[0].clone(), right));
        out.push((self.hands[hand].clone(), left));
        out
    }

    /// A blade, or a bare fist without one, held at `local`.
    pub fn on_blade(&self, local: Mat4, what: Option<Blade>) -> Vec<(Arc<Mesh>, Mat4)> {
        let mut out = Vec::new();
        if let Some(b) = what {
            // the edge away from the eyes
            out.push((self.blades[b as usize].clone(), local * Mat4::from_rotation_z(std::f32::consts::PI)));
        }
        let hand = local * Mat4::from_quat(Quat::from_mat3(&Mat3::from_cols(Vec3::X, Vec3::Z, Vec3::NEG_Y)));
        let wrist = hand.transform_point3(WRIST.as_vec3());
        self.arm(None, Vec3::new(wrist.x * 0.7 + 0.12, wrist.y - 0.20, wrist.z - 0.24), wrist, &mut out);
        out.push((self.hands[3].clone(), hand));
        out
    }
}

/// The blade of a weapon that is no gun.
pub fn blade_of(kind: WeaponKind) -> Option<Blade> {
    Some(match kind {
        WeaponKind::Blade => Blade::Machete,
        WeaponKind::Great => Blade::Great,
        WeaponKind::Dual => Blade::Dual,
        WeaponKind::Staff => Blade::Staff,
        WeaponKind::Spear => Blade::Spear,
        WeaponKind::Dagger => Blade::Dagger,
        WeaponKind::Hatchet => Blade::Hatchet,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guns_are_lit_and_the_view_is_mirrored() {
        for kind in [WeaponKind::Rifle, WeaponKind::Pistol, WeaponKind::Shotgun, WeaponKind::Sniper, WeaponKind::Coil] {
            let g = made(kind);
            let tip = g.world.vertices.iter().map(|v| v.pos[2]).fold(f32::MIN, f32::max);
            assert!((tip - g.geo.muzzle.z).abs() < 0.006, "{kind:?} {tip}");
            assert!(g.geo.eject_port.x > 0.0, "{kind:?}: cases leave on the right");
            let open = g.world.vertices.iter().map(|v| v.ao).sum::<f32>() / g.world.vertices.len() as f32;
            assert!((0.35..0.98).contains(&open), "{kind:?} {open}");
            assert!(g.world.vertices.iter().zip(&g.view.vertices).all(|(a, b)| a.pos[0] == -b.pos[0] && a.pos[2] == b.pos[2]));
            println!("{kind:?}: {} triangles, open {open:.2}", g.world.indices.len() / 3);
        }
    }
}
