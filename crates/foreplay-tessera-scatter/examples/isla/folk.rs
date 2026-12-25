// SPDX-License-Identifier: MPL-2.0
//! Our finished people in the island's picture: the skin, eyes, brows and hair that the game
//! gives them, in loose clothes that swing with every step.

use std::collections::HashSet;

use bevy_math::{Affine3A, Vec3};
use foreplay_people::astride::AstrideBody;
use foreplay_people::loose::{LooseGarment, Piece};
use foreplay_people::{Motion, Person};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_eris::living::makeup::LOOKS;
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::finished::{FULL_HAIR, Finished, Shape};
use foreplay_persona::makeup::Style;
use foreplay_motion::riding::Perch;
use foreplay_tessera_scatter::{ScatterPrototype, ScatterVertex};

use crate::fine::{Cloth, FINISHED, Fine, Of, cloth, part};
use crate::gait::{affine, gait, skull};
use crate::render::Res;
use crate::house::Scene;

/// The looks that Eris gives the few men who wear any.
const MENS: [&str; 3] = ["Tidied", "Rock kohl", "Stage"];

/// Somebody undressed to the skin, with the clothes that go over it.
pub struct Folk {
    person: Person,
    looks: Finished,
    params: FaceParams,
    pub man: bool,
    /// The same head with fewer, wider hairs, for further off.
    far: [Shape; 2],
    clothes: Vec<LooseGarment>,
    /// Skin triangles that the clothes leave bare.
    bare: Vec<u32>,
    skull: usize,
    index: usize,
}

/// One picture of somebody.
struct Pose {
    skin: Vec<[f32; 3]>,
    worn: Vec<(Vec<Vec3>, Vec<Vec3>)>,
}

/// Where somebody of the cast is among the shapes.
pub struct Figure {
    /// Body and clothes, a shape for every picture of the step.
    pub walk: u32,
    pub stand: u32,
    /// Face and hair.
    pub head: u32,
    pub heads: Vec<Affine3A>,
    pub still: Vec<Affine3A>,
    /// How high the eyes are at rest (m).
    pub eyes: f32,
    /// Makeup to lay over the face, by the name of its style.
    pub makeup: Vec<(&'static str, u32)>,
    pub man: bool,
    /// How far the steps carry (m).
    pub stride: f32,
}

impl Folk {
    /// `index` varies the gait and the sleeves.
    pub fn new(name: &str, index: usize) -> Res<Self> {
        let member = cast_member(name).ok_or("no such person")?;
        let mut person = cast_person(member)?;
        person.outfit.legs = foreplay_people::Legs::Long;
        person.outfit.sleeves = if index % 2 == 0 { foreplay_people::Sleeves::Long } else { foreplay_people::Sleeves::Short };
        let fit = person.outfit;
        person.set_outfit(fit);
        let clothes = LooseGarment::outfit(&person);
        person.set_outfit(fit.base_body());
        let params = member.params();
        let looks = Finished::new(&person, &params, FULL_HAIR).ok_or("no face")?;
        let hair = |n: usize| Finished::new(&person, &params, n).map(|f| f.hair).ok_or("no hair");
        let far = [hair(1_100)?, hair(260)?];
        let under: HashSet<u32> = clothes.iter().flat_map(LooseGarment::covers).collect();
        let source = person.mesh(&person.rest_skin()).source;
        let bare = looks.triangles.chunks_exact(3).filter(|t| !t.iter().all(|&i| under.contains(&source[i as usize]))).flatten().copied().collect();
        let skull = skull(&person)?;
        Ok(Self { person, looks, params, man: member.man, far, clothes, bare, skull, index })
    }

    /// The clothes after `dt` seconds on that skin.
    fn wear(&mut self, skin: &[[f32; 3]], dt: f32) -> Vec<(Vec<Vec3>, Vec<Vec3>)> {
        self.clothes
            .iter_mut()
            .map(|g| {
                g.step(skin, dt);
                g.mesh()
            })
            .collect()
    }

    /// Body and clothes as they are drawn close by.
    fn body(&self, p: &Pose) -> Fine {
        let mesh = self.person.mesh(&p.skin);
        let mut kept = vec![u32::MAX; mesh.positions.len()];
        let mut skin = Fine::default();
        for &i in &self.bare {
            let k = i as usize;
            if kept[k] == u32::MAX {
                kept[k] = skin.vertices.len() as u32;
                skin.vertices.push(part(mesh.positions[k].into(), mesh.normals[k].into(), self.looks.colours[k], Of::Skin));
            }
            skin.indices.push(kept[k]);
        }
        for (g, (at, normals)) in self.clothes.iter().zip(&p.worn) {
            let of = match g.piece {
                Piece::Shirt => Cloth::Shirt,
                Piece::Trousers => Cloth::Trousers,
                Piece::Shoes => Cloth::Shoes,
            };
            skin.join(at.iter().zip(normals).map(|(&q, &n)| cloth(q, n, of)), g.triangles.iter().flatten().copied());
        }
        skin
    }

    fn prototype(near: Fine) -> ScatterPrototype {
        let lods = vec![near.thinned(0.012).lod(80.0), near.thinned(0.045).lod(0.0)];
        ScatterPrototype { lods: std::iter::once(near.lod(420.0)).chain(lods).collect(), material: FINISHED, two_sided: true }
    }

    /// Face and hair at rest: they ride on the skull.
    fn head(&self) -> [Fine; 3] {
        let strands = |f: &mut Fine, s: &Shape, from: usize| {
            let colour = |i: usize| if i < from { Of::Eye } else { Of::Hair };
            f.join((0..s.positions.len()).map(|i| part(s.positions[i], s.normals[i], s.colours[i].to_array(), colour(i))), s.triangles.iter().copied());
        };
        let mut all: [Fine; 3] = Default::default();
        for (k, f) in all.iter_mut().enumerate() {
            if k < 2 {
                strands(f, &self.looks.face, self.looks.eye_points);
            }
            strands(f, if k == 0 { &self.looks.hair } else { &self.far[k - 1] }, 0);
        }
        all
    }

    /// Everything the street needs of them.
    pub fn figure(&mut self, s: &mut Scene, name: &str) -> Res<Figure> {
        let g = gait(&self.person, name, self.index)?;
        // twice round the loop, so that the cloth swings the same at its end as at its start
        for skin in &g.steps {
            self.wear(skin, 1.0 / 24.0);
        }
        let walk = s.protos.len() as u32;
        for skin in g.steps {
            let worn = self.wear(&skin, 1.0 / 24.0);
            s.protos.push(Self::prototype(self.body(&Pose { skin, worn })));
        }
        let stand = s.protos.len() as u32;
        let mut still = Vec::new();
        for k in 0..4 {
            let pose = Motion::Idle.pose(&self.person.anatomy, Motion::Idle.period() * k as f32 / 4.0);
            let bones = self.person.bone_matrices(&pose)?;
            let mut skin = self.person.skin(&bones);
            let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
            skin.iter_mut().for_each(|v| v[1] -= low);
            let head = Affine3A::from_translation(Vec3::Y * -low) * affine(&bones[self.skull]);
            for _ in 0..12 {
                self.wear(&skin, 1.0 / 24.0);
            }
            let worn = self.wear(&skin, 1.0 / 24.0);
            s.protos.push(Self::prototype(self.body(&Pose { skin, worn })));
            still.push(head);
        }
        let [near, mid, far] = self.head();
        // the head is a seventh of the body, so these are the body's distances
        s.protos.push(ScatterPrototype { lods: vec![near.lod(70.0), mid.lod(16.0), far.lod(0.0)], material: FINISHED, two_sided: true });
        let head = s.protos.len() as u32 - 1;
        let makeup = self.makeup(s)?;
        Ok(Figure { walk, stand, head, makeup, eyes: self.looks.globes[0].centre.y, man: self.man, heads: g.heads, still, stride: g.stride })
    }

    /// Every look that Eris may give them, each a thin layer over the face.
    fn makeup(&self, s: &mut Scene) -> Res<Vec<(&'static str, u32)>> {
        let mut all = Vec::new();
        for name in LOOKS.iter().filter(|n| MENS.contains(n) == self.man) {
            let mut on = Style::named(name).ok_or("no such style")?.on(self.params.melanin);
            // Half a day old.
            on.worn = 0.3;
            let layer = self.looks.layer(&self.person, &self.params, on).ok_or("no face")?;
            let fine = |skin_off: f32, lashes: bool| {
                let mut f = Fine::default();
                for (s, of, off) in [(&layer.skin, Of::Skin, skin_off), (&layer.lashes, Of::Hair, 0.0)].into_iter().take(1 + usize::from(lashes)) {
                    f.join((0..s.positions.len()).map(|i| part(s.positions[i] + s.normals[i] * off, s.normals[i], s.colours[i].to_array(), of)), s.triangles.iter().copied());
                }
                f
            };
            // Further off the body is coarser, and the layer lies clear of it.
            let (near, mid) = (fine(0.0004, true), fine(0.003, false));
            s.protos.push(ScatterPrototype { lods: vec![near.lod(64.0), mid.lod(14.0), Fine::default().lod(0.0)], material: FINISHED, two_sided: true });
            all.push((*name, s.protos.len() as u32 - 1));
        }
        Ok(all)
    }

    /// At the wheel of a car, in the car's own place, `move_by` further on. `roof` says how high
    /// the car is inside above a place.
    pub fn at_the_wheel(&mut self, mut perch: Perch, roof: impl Fn(Vec3) -> f32, move_by: Vec3) -> Res<Fine> {
        let mut body = AstrideBody::new(&self.person).ok_or("no bones to sit with")?;
        let rest = self.person.rest_skin();
        let mut tries = 0;
        let (bones, skin) = loop {
            let bones = self.person.bone_matrices(&body.pose(&perch).0)?;
            let skin = self.person.skin(&bones);
            let top = skin.iter().map(|p| Vec3::from(*p)).fold(Vec3::MIN, |a, b| if a.y > b.y { a } else { b });
            // with room for the hair; the seat goes down, and back where it cannot go lower
            let over = top.y + 0.045 - roof(top);
            tries += 1;
            if over <= 0.0 || tries > 6 {
                break (bones, skin);
            }
            perch.seat += Vec3::new(0.0, -0.75 * over, -0.6 * over);
        };
        // sitting down slowly keeps the clothes on
        for k in 1..=60 {
            let f = (k as f32 / 40.0).min(1.0);
            let between: Vec<[f32; 3]> = rest.iter().zip(&skin).map(|(a, b)| [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * f)).collect();
            self.wear(&between, 1.0 / 24.0);
        }
        let worn = self.wear(&skin, 1.0 / 24.0);
        let head = affine(&bones[self.skull]);
        let mut all = self.body(&Pose { skin, worn });
        let [_, face, _] = self.head();
        all.join(face.vertices.iter().map(|v| placed(v, head)), face.indices);
        Ok(all.change(|v| v.pos = (Vec3::from(v.pos) + move_by).to_array()))
    }
}

fn placed(v: &ScatterVertex, by: Affine3A) -> ScatterVertex {
    ScatterVertex { pos: by.transform_point3(v.pos.into()).to_array(), normal: by.transform_vector3(v.normal.into()).normalize_or(Vec3::Y).to_array(), ..*v }
}
