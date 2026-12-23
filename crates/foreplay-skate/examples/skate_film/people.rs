// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A Genny person from Persona's cast, dressed to skate: skin, a head with real
//! eyes, brows and hair, and loose clothes.

use bevy_math::{Quat, Vec3};
use foreplay_people::basis::Basis;
use foreplay_people::{LooseGarment, Outfit, Person, Piece, PoseSpec, Region, Sleeves};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_detail::iris_colour;
use foreplay_persona::face_space::{EyeGlobe, FaceParams, vertex_normals};
use foreplay_persona::people_bridge::{face_rig, hair_shadow, people_face, people_hair};
use foreplay_persona::scalp_hair::brow_colour;
use std::collections::{HashMap, HashSet};

/// What a surface is, for shading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stuff {
    Ground,
    Block,
    Steel,
    Skin,
    Cloth,
    Rubber,
    Eye,
    Hair,
    Grip,
    Wood,
    Paint,
    Bark,
    Leaf,
    Grass,
}

/// Something drawn.
#[derive(Clone, Default)]
pub struct Drawn {
    pub at: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    pub colour: Vec<Vec3>,
    /// Light from the sky and the surroundings, per point.
    pub ambient: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
    pub stuff: Option<Stuff>,
    /// Points past the first few lie between two of those.
    pub between: Vec<[u32; 2]>,
}

impl Drawn {
    pub fn new(
        stuff: Stuff,
        at: Vec<Vec3>,
        normal: Vec<Vec3>,
        colour: Vec<Vec3>,
        tris: Vec<[u32; 3]>,
    ) -> Self {
        Self {
            ambient: vec![Vec3::ZERO; at.len()],
            at,
            normal,
            colour,
            tris,
            stuff: Some(stuff),
            between: vec![],
        }
    }
}

/// Colours of the clothes (linear).
#[derive(Clone, Copy)]
pub struct Colours {
    pub shirt: Vec3,
    pub trousers: Vec3,
    pub shoes: Vec3,
}

pub struct Skater {
    pub person: Person,
    clothes: Vec<LooseGarment>,
    colours: Colours,
    skin_colour: Vec<Vec3>,
    skin_tris: Vec<[u32; 3]>,
    /// Rides on the skull: eyes, then hair.
    pub head: [Drawn; 2],
    skull: Vec3,
}

fn blank() -> Drawn {
    Drawn::default()
}

impl Skater {
    pub fn new(name: &str, colours: Colours, strands: usize) -> Option<Self> {
        let c = cast_member(name)?;
        let mut person = cast_person(c).ok()?;
        person.set_outfit(Outfit {
            top: colours.shirt.to_array(),
            bottom: colours.trousers.to_array(),
            shoes: colours.shoes.to_array(),
            sleeves: Sleeves::Short,
            legs: foreplay_people::Legs::Long,
            ..person.outfit
        });
        let looks: FaceParams = c.params();
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let skull = (0..person.anatomy.bones().len())
            .find(|i| person.anatomy.bone_name(*i) == Some("skull"))?;
        let h = person.anatomy.bones()[skull].head;
        let face = people_face(&person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let rest = person.mesh(&skin);
        let bits = |p: &[f32; 3]| p.map(f32::to_bits);
        let base = &Basis::builtin().base;
        let albedo = person.skin_albedo();
        let mut skin_colour: Vec<Vec3> = rest.colors.iter().map(|c| Vec3::from(*c)).collect();
        let shadow = hair_shadow(&person);
        let scalp: HashMap<[u32; 3], Vec3> = skin
            .iter()
            .zip(person.regions())
            .zip(base)
            .filter(|((_, r), _)| **r == Region::Hair)
            .map(|((p, _), b)| {
                let w = 0.85 * shadow(Vec3::from(*b) * 100.0);
                (
                    bits(p),
                    Vec3::from(albedo) * (1.0 - w) + Vec3::from(person.outfit.hair_color) * w,
                )
            })
            .collect();
        for (c, p) in skin_colour.iter_mut().zip(&rest.positions) {
            if let Some(s) = scalp.get(&bits(p)) {
                *c = *s;
            }
        }
        let place = |t: [usize; 3]| t.map(|i| bits(&skin[i]));
        let shown: HashSet<_> = face
            .skin_triangles
            .iter()
            .map(|t| place(t.map(|i| i as usize)))
            .collect();
        let closed: HashSet<_> = person
            .triangles()
            .iter()
            .map(|t| place(t.map(|i| i as usize)))
            .filter(|t| !shown.contains(t))
            .collect();
        let clothes = LooseGarment::outfit(&person);
        let covered: HashSet<_> = clothes
            .iter()
            .flat_map(LooseGarment::covers)
            .map(|i| bits(&skin[i as usize]))
            .collect();
        let skin_tris = rest
            .indices
            .chunks_exact(3)
            .filter(|t| !closed.contains(&[0, 1, 2].map(|k| bits(&rest.positions[t[k] as usize]))))
            .filter(|t| {
                !t.iter()
                    .all(|k| covered.contains(&bits(&rest.positions[*k as usize])))
            })
            .map(|t| [t[0], t[1], t[2]])
            .collect();

        let (mut eyes, mut hair) = (blank(), blank());
        eyes.stuff = Some(Stuff::Eye);
        hair.stuff = Some(Stuff::Hair);
        for g in &face.eyes {
            let first = eyes.at.len() as u32;
            for v in &g.positions {
                let out = (*v - g.centre).normalize_or(g.gaze);
                eyes.at.push(*v - out * 0.0007);
                eyes.normal.push(out);
                eyes.colour.push(eye_colour(out, g, &looks));
            }
            eyes.tris.extend(
                g.indices
                    .chunks_exact(3)
                    .map(|t| [t[0] + first, t[1] + first, t[2] + first]),
            );
        }
        let centre = (face.eyes[0].centre + face.eyes[1].centre) * 0.5 - Vec3::Z * 0.06;
        for l in &face.hairs[..face.lash_count] {
            ribbon(
                &mut hair,
                &l.points,
                l.root_width * 1.5,
                l.tip_width,
                Vec3::new(0.012, 0.009, 0.007),
                centre,
            );
        }
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let normals = vertex_normals(&pos, person.triangles());
        for l in face_rig().ok()?.brows(&pos, &normals, &looks, &face.eyes) {
            ribbon(
                &mut hair,
                &l.points,
                l.root_width * 1.5,
                l.tip_width,
                brow_colour(looks.hair_colour),
                centre,
            );
        }
        let wide = (6_000.0 / strands.max(1) as f32).sqrt();
        for s in people_hair(&person, &skin, strands) {
            ribbon(
                &mut hair,
                &s.strand.points,
                0.0024 * wide,
                0.0009 * wide,
                s.colour,
                centre,
            );
        }
        for d in [&mut eyes, &mut hair] {
            d.ambient = vec![Vec3::ZERO; d.at.len()];
        }
        Some(Self {
            clothes,
            colours,
            skin_colour,
            skin_tris,
            head: [eyes, hair],
            skull: Vec3::new(h[0], h[1], h[2]),
            person,
        })
    }

    /// The colours of the clothes.
    pub fn colours(&self) -> Colours {
        self.colours
    }

    /// For every point of the shoes, millimetres above the edge of the sole.
    pub fn soles(&self) -> Vec<f32> {
        let k = self.person.height_m / 1.75;
        let shoes = self.clothes.iter().find(|c| c.piece == Piece::Shoes);
        shoes.map_or(vec![], |c| c.rest.iter().map(|p| (p.y - 0.026 * k) * 1000.0).collect())
    }

    /// Moves the clothes on to this pose.
    pub fn wear(&mut self, spec: &PoseSpec, dt: f32) -> Vec<[f32; 3]> {
        let skin = self.person.pose(spec).expect("a pose of known bones");
        for c in &mut self.clothes {
            c.step(&skin, dt);
        }
        skin
    }

    /// Skin and clothes as they are now.
    pub fn draw(&self, skin: &[[f32; 3]]) -> Vec<Drawn> {
        let m = self.person.mesh(skin);
        let v = |a: &[[f32; 3]]| a.iter().map(|p| Vec3::from(*p)).collect::<Vec<_>>();
        let mut out = vec![Drawn::new(
            Stuff::Skin,
            v(&m.positions),
            v(&m.normals),
            self.skin_colour.clone(),
            self.skin_tris.clone(),
        )];
        for c in &self.clothes {
            let (at, normal) = c.mesh();
            let k = self.person.height_m / 1.75;
            let colour = c
                .rest
                .iter()
                .map(|p| match c.piece {
                    // A wide band across the chest.
                    Piece::Shirt if (p.y / k - 1.245).abs() < 0.030 && p.x.abs() < 0.20 * k => {
                        self.colours.trousers
                    }
                    Piece::Shirt => self.colours.shirt,
                    Piece::Trousers => self.colours.trousers,
                    // White rubber soles.
                    Piece::Shoes if p.y < 0.026 * k => Vec3::splat(0.72),
                    Piece::Shoes => self.colours.shoes,
                })
                .collect();
            let stuff = if c.piece == Piece::Shoes {
                Stuff::Rubber
            } else {
                Stuff::Cloth
            };
            out.push(Drawn {
                between: c.parents.clone(),
                ..Drawn::new(stuff, at, normal, colour, c.triangles.clone())
            });
        }
        out
    }

    /// Where the head's parts go for a skull at `at`, turned by `turn` from rest.
    pub fn head_at(&self, at: Vec3, turn: Quat) -> (Vec3, Quat) {
        (at - turn * self.skull, turn)
    }
}

fn eye_colour(out: Vec3, g: &EyeGlobe, looks: &FaceParams) -> Vec3 {
    let s = g.radius * out.dot(g.gaze).clamp(-1.0, 1.0).acos();
    if s < g.pupil_radius {
        return Vec3::splat(0.01);
    }
    if s < g.iris_radius {
        let rho = (s - g.pupil_radius) / (g.iris_radius - g.pupil_radius);
        return iris_colour(rho, out.y.atan2(out.x), looks.iris, looks.seed);
    }
    let corner = ((s - g.iris_radius) / (g.radius * 0.9)).clamp(0.0, 1.0);
    Vec3::new(0.40, 0.37, 0.35) * (1.0 - 0.45 * corner) * (1.0 - 0.35 * out.y.max(0.0))
}

fn ribbon(m: &mut Drawn, points: &[Vec3], root: f32, tip: f32, colour: Vec3, centre: Vec3) {
    let first = m.at.len() as u32;
    let last = points.len().saturating_sub(1).max(1);
    for (i, &p) in points.iter().enumerate() {
        let t = i as f32 / last as f32;
        let along = points[(i + 1).min(last)] - points[i.saturating_sub(1)];
        let out = (p - centre).normalize_or(Vec3::Y);
        let side = along.cross(out).normalize_or(Vec3::X) * 0.5 * (root + (tip - root) * t);
        for s in [-1.0, 1.0] {
            m.at.push(p + side * s);
            m.normal.push(out);
            m.colour.push(colour * (0.75 + 0.35 * t));
        }
        if i > 0 {
            let a = first + 2 * i as u32 - 2;
            m.tris.extend([[a, a + 1, a + 2], [a + 2, a + 1, a + 3]]);
        }
    }
}
