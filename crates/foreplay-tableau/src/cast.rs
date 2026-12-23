// SPDX-License-Identifier: MPL-2.0
//! Someone in the picture, from the skin to the halo.

use crate::cloth::{Dressed, Garment, Ground, dress};
use crate::figure::{Stance, carried};
use crate::hair::{Cut, comb, lips};
use crate::props::{ball, disc, thorns, tube, with};
use crate::stage::Thing;
use bevy_math::{Mat3, Quat, Vec3, vec2, vec3};
use foreplay_anatomy::pose::bone_index;
use foreplay_people::{FaceMuscles, Person, PersonError, Region, basis::Basis};
use foreplay_persona::people_bridge::people_face;
use foreplay_persona::scalp_hair::scalp_weight;

/// What things are made of; tells the painter how to go about them.
pub mod stuff {
    /// Skin.
    pub const FLESH: u8 = 1;
    /// Hair and beard.
    pub const HAIR: u8 = 2;
    /// Wool and linen.
    pub const CLOTH: u8 = 3;
    /// Iron, brass.
    pub const METAL: u8 = 4;
    /// Wood.
    pub const WOOD: u8 = 5;
    /// Stone and earth.
    pub const STONE: u8 = 6;
    /// Light round a head.
    pub const HALO: u8 = 7;
    /// White glass with silver stain: canopy and base.
    pub const FRAME: u8 = 8;
    /// Leaves and grass.
    pub const LEAF: u8 = 9;
}

/// A part to play.
#[derive(Debug)]
pub struct Part<'a> {
    pub who: Person,
    pub stance: Stance,
    pub face: FaceMuscles,
    /// Garments with the number of the glass they are cut from.
    pub clothes: Vec<(Garment<'a>, u16)>,
    pub hair: Cut,
    /// Glass of skin and hair.
    pub flesh: u16,
    /// Glass of the halo and its radius.
    pub halo: Option<(u16, f32)>,
    pub thorns: bool,
    pub hat: Hat,
    /// Where the eyes look, in the figure's frame.
    pub look: Vec3,
    /// Where the figure stands and which way it is turned, degrees to its left.
    pub at: Vec3,
    pub turn: f32,
    /// Seconds the cloth falls.
    pub fall: f32,
}

/// What someone wears on the head, with the number of its glass.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Hat {
    #[default]
    None,
    /// A soldier's helmet with a crest of another glass.
    Helmet(u16, u16),
    /// A wound cloth.
    Turban(u16),
}

impl Part<'_> {
    /// Someone with nothing on yet, standing in the middle.
    #[must_use]
    pub fn new(who: Person) -> Self {
        Self { who, stance: Stance::default(), face: FaceMuscles::default(), clothes: Vec::new(), hair: Cut::default(), flesh: 32, halo: None, thorns: false, hat: Hat::None, look: vec3(0.0, 1.5, 3.0), at: Vec3::ZERO, turn: 0.0, fall: 2.0 }
    }
}

/// A part, played: things to put on the stage, and the dressed figure in the scene's space.
#[derive(Debug)]
pub struct Played {
    pub things: Vec<Thing>,
    pub joints: crate::figure::Joints,
}

/// Lets someone take their part.
///
/// # Errors
/// If the skeleton lacks a bone or the face cannot be built.
pub fn play(p: &Part, ground: Ground, to_eye: Vec3) -> Result<Played, PersonError> {
    let mut who = p.who.clone();
    who.set_face(&p.face);
    let turn = Quat::from_rotation_y(p.turn.to_radians());
    let floor = |x: f32, z: f32| {
        let q = p.at + turn * vec3(x, 0.0, z);
        ground(q.x, q.z) - p.at.y
    };
    let clothes: Vec<&Garment> = p.clothes.iter().map(|c| &c.0).collect();
    let d = dress(&who, &p.stance, &clothes, &floor, p.fall)?;
    let mut things = body(&who, &d, p);
    let to_eye = turn.inverse() * to_eye;
    let head = head_of(&who, &d);
    if p.thorns {
        let t = thorns(head.0 + head.1 * vec3(0.0, 0.060, -0.002), head.1 * Vec3::Y, head.1 * Vec3::Z, [0.098, 0.122]);
        things.push(Thing { piece: p.flesh, stuff: stuff::WOOD, tint: vec![vec3(0.80, 0.78, 0.62); t.at.len()], ..t });
    }
    things.extend(hat(p.hat, head));
    if let Some((glass, r)) = p.halo {
        let t = disc(head.0 + head.1 * vec3(0.0, 0.03, 0.0) - to_eye.normalize() * 0.13, to_eye, r);
        things.push(Thing { piece: glass, stuff: stuff::HALO, ..t });
    }
    for (c, (_, glass)) in d.clothes.into_iter().zip(&p.clothes) {
        let on = c.cut.iter().map(|q| if q.x.abs() > 0.27 { vec2(q.z.atan2(0.1) * 0.2, q.x) } else { vec2(q.x.atan2(q.z.abs() + 0.12) * 0.32, q.y) }).collect();
        things.push(Thing { on, at: c.at, normals: c.normals, tris: c.tris, piece: *glass, stuff: stuff::CLOTH, both: true, tint: Vec::new() });
    }
    let f = |q: Vec3| p.at + turn * q;
    let things = things.into_iter().map(|t| t.moved(f, |n| turn * n)).collect();
    let mut j = d.joints;
    for q in [&mut j.neck, &mut j.crown, &mut j.chest, &mut j.waist, &mut j.hips].into_iter().chain(j.shoulder.iter_mut()).chain(j.elbow.iter_mut()).chain(j.wrist.iter_mut()).chain(j.hip.iter_mut()).chain(j.knee.iter_mut()).chain(j.ankle.iter_mut())
    {
        *q = f(*q);
    }
    Ok(Played { things, joints: j })
}

fn hat(h: Hat, (at, turn): (Vec3, Mat3)) -> Vec<Thing> {
    let put = |t: Thing, piece, stuff| Thing { piece, stuff, both: true, ..t.moved(|p| at + turn * p, |n| turn * n) };
    match h {
        Hat::None => Vec::new(),
        Hat::Helmet(steel, crest) => {
            let r = vec3(0.109, 0.119, 0.135);
            let c = vec3(0.0, 0.024, -0.004);
            let mut bowl = ball(c, r);
            let at = bowl.at.clone();
            // open under the brow in front, down to the nape behind
            bowl.tris.retain(|t| {
                t.iter().all(|i| {
                    let p = at[*i as usize] - c;
                    p.y > if p.z > 0.02 { 0.012 } else { -0.075 }
                })
            });
            let brow: Vec<Vec3> = (0..=30)
                .map(|i| {
                    let a = (i as f32 / 30.0 - 0.5) * 3.4;
                    c + vec3(a.sin() * 0.113, 0.012 - 0.03 * (1.0 - a.cos()).powi(2), a.cos() * 0.139)
                })
                .collect();
            let mut t = with(bowl, tube(&brow, |_| 0.0075, 8));
            // cheek pieces
            for s in [-1.0f32, 1.0] {
                t = with(t, ball(vec3(0.096 * s, -0.038, 0.030), vec3(0.010, 0.066, 0.038)));
            }
            t = with(t, tube(&[c + vec3(0.0, 0.10, 0.0), c + vec3(0.0, 0.135, 0.0)], |_| 0.010, 8));
            let mut plume = Thing::default();
            for i in 0..34 {
                let a = (i as f32 / 33.0 - 0.36) * 2.6;
                let root = c + vec3(0.0, 0.120 * a.cos(), -0.136 * a.sin());
                let out = vec3(0.0, a.cos(), -a.sin());
                for x in [-0.007f32, 0.0, 0.007] {
                    let lean = vec3(x * 0.8, 0.0, -0.010);
                    plume = with(plume, tube(&[root + Vec3::X * x, root + Vec3::X * x + out * 0.04 + lean * 0.4, root + Vec3::X * x + out * 0.078 + lean], |u| 0.0058 * (1.0 - 0.5 * u), 5));
                }
            }
            vec![put(t, steel, stuff::METAL), put(plume, crest, stuff::HAIR)]
        }
        Hat::Turban(cloth) => {
            let mut t = ball(vec3(0.0, 0.050, -0.004), vec3(0.106, 0.105, 0.126));
            let own = t.at.clone();
            t.tris.retain(|t| t.iter().all(|i| own[*i as usize].y > 0.040));
            for i in 0..7 {
                let f = i as f32;
                let (tilt, roll) = ((f * 1.9).sin() * 0.30, (f * 2.7).cos() * 0.34);
                let y = 0.050 + 0.008 * (f % 3.0);
                let path: Vec<Vec3> = (0..=48)
                    .map(|k| {
                        let a = k as f32 / 48.0 * std::f32::consts::TAU;
                        let (x, z) = (a.sin() * (0.102 + 0.002 * f), a.cos() * (0.122 + 0.002 * f));
                        vec3(x, y + x * roll + z * tilt * 0.6 + 0.012 * (a * 2.0 + f).sin(), z)
                    })
                    .collect();
                t = with(t, tube(&path, |u| 0.021 + 0.004 * (u * 25.0 + f).sin(), 12));
            }
            vec![put(t, cloth, stuff::CLOTH)]
        }
    }
}

/// Middle of the head and how it is turned.
pub(crate) fn head_of(who: &Person, d: &Dressed) -> (Vec3, Mat3) {
    let m = &d.bones[bone_index(&who.anatomy, "skull").unwrap_or(0)];
    let r = Mat3::from_cols(vec3(m[0][0], m[1][0], m[2][0]), vec3(m[0][1], m[1][1], m[2][1]), vec3(m[0][2], m[1][2], m[2][2]));
    // the skull's middle lies a hand's breadth under the crown, over the ears
    let ear = who.rest_height() - 0.115 * who.height_m / 1.75;
    let z = who.anatomy.bones()[bone_index(&who.anatomy, "skull").unwrap_or(0)].head[2];
    (carried(m, vec3(0.0, ear, z + 0.012)), r)
}

fn body(who: &Person, d: &Dressed, p: &Part) -> Vec<Thing> {
    let skin: Vec<[f32; 3]> = d.skin.at.iter().map(|p| p.to_array()).collect();
    let base = &Basis::builtin().base;
    let mean = Vec3::from(who.skin_albedo());
    let tint: Vec<Vec3> = who
        .vertex_colors()
        .iter()
        .zip(who.regions())
        .zip(base)
        .map(|((c, r), b)| {
            let own = (Vec3::from(*c) / mean).clamp(Vec3::splat(0.25), Vec3::splat(1.25));
            let own = if *r == Region::Hair || b[1] < 1.51 { Vec3::ONE } else { own };
            let w = if p.hair.long > -0.5 { scalp_weight(Vec3::from(*b) * 100.0) } else { 0.0 };
            // painters warm the lips and cheeks
            let q = Vec3::from(*b) * 100.0;
            let cheek = 0.55 * (1.0 - vec3((q.x.abs() - 4.6) / 2.6, (q.y - 158.6) / 2.2, 0.0).length()).max(0.0) * if q.z > 6.0 { 1.0 } else { 0.0 };
            let own = own.lerp(own * vec3(1.0, 0.72, 0.64), cheek).lerp(vec3(0.72, 0.34, 0.30), 0.85 * lips(q));
            own.lerp(p.hair.colour * 0.6, w)
        })
        .collect();
    let mut out = Vec::new();
    let mut tris = d.skin.tris.clone();
    if let Ok(face) = people_face(who, &skin, p.look.to_array()) {
        tris = face.skin_triangles;
        for e in &face.eyes {
            let tint = e
                .positions
                .iter()
                .map(|q| {
                    let a = ((*q - e.centre) / e.radius - e.gaze).length() * e.radius;
                    Vec3::splat(if a < e.pupil_radius * 1.4 {
                        0.02
                    } else if a < e.iris_radius * 0.85 {
                        0.17
                    } else if a < e.iris_radius * 1.08 {
                        0.03
                    } else {
                        1.0
                    })
                })
                .collect();
            let normals = e.positions.iter().map(|q| (*q - e.centre).normalize_or(e.gaze)).collect();
            out.push(Thing { at: e.positions.clone(), normals, tint, tris: e.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect(), piece: p.flesh, stuff: stuff::FLESH, both: true, on: Vec::new() });
        }
        let mut hairs = Thing { both: true, ..Thing::default() };
        for (i, h) in face.hairs.iter().enumerate().filter(|(i, h)| h.points.len() > 1 && (*i < face.lash_count || i % 2 == 0)) {
            let w = if i < face.lash_count { 0.0009 } else { 0.0008 };
            let t = tube(&h.points, |t| w * (1.0 - 0.7 * t), 3);
            let n = t.at.len();
            let c = if i < face.lash_count { Vec3::splat(0.05) } else { p.hair.colour * 0.45 };
            hairs = with(hairs, Thing { tint: vec![c; n], ..t });
        }
        out.push(Thing { piece: p.flesh, stuff: stuff::HAIR, ..hairs });
    }
    out.push(Thing { at: d.skin.at.clone(), normals: d.skin.normals.clone(), tint, tris, piece: p.flesh, stuff: stuff::FLESH, both: false, on: Vec::new() });
    out.push(Thing { piece: p.flesh, stuff: stuff::HAIR, ..comb(who, d, &p.hair) });
    out
}
