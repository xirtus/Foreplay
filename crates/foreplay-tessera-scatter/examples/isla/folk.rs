// SPDX-License-Identifier: MPL-2.0
//! Our finished people in the island's picture: the skin, eyes, brows and hair that the game
//! gives them, in loose clothes that swing with every step.

use std::collections::HashSet;

use bevy_math::{Affine3A, Vec3};
use foreplay_people::astride::AstrideBody;
use foreplay_people::loose::{LooseGarment, Piece};
use foreplay_people::{FaceMuscles, Motion, Person};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_eris::living::makeup::LOOKS;
use foreplay_persona::face_space::FaceParams;
use foreplay_persona::finished::{FULL_HAIR, Finished, LiveFace, Shape};
use foreplay_persona::makeup::Style;
use foreplay_motion::riding::Perch;
use foreplay_tessera_scatter::{ScatterPrototype, ScatterVertex};

use crate::faces;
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
    /// Skin triangles that the clothes leave bare, without the head's.
    bare: Vec<u32>,
    /// The head's own, which ride on the skull and have a shape for every face.
    front: Vec<u32>,
    /// Points of the mesh where the two meet; every shape has them at the same place.
    edge: Vec<u32>,
    /// Which points of the skin the skull carries along whole.
    rigid: Vec<bool>,
    rest: Vec<[f32; 3]>,
    eyes: LiveFace,
    /// Points of lashes and brows, and their triangles.
    brows: (Vec<u32>, Vec<u32>),
    skull: usize,
    index: usize,
}

/// One picture of somebody.
struct Pose {
    head: Affine3A,
    skin: Vec<[f32; 3]>,
    worn: Vec<(Vec<Vec3>, Vec<Vec3>)>,
}

/// Where somebody of the cast is among the shapes.
pub struct Figure {
    /// Body and clothes, a shape for every picture of the step.
    pub walk: u32,
    pub stand: u32,
    /// The calm face, then the others of [`faces::all`].
    pub face: u32,
    /// With the eyes.
    pub hair: u32,
    pub heads: Vec<Affine3A>,
    pub still: Vec<Affine3A>,
    /// Between the eyes, at rest.
    pub eyes: Vec3,
    /// Makeup to lay over the calm face, by the name of its style; the others follow as at `face`.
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
        let mut bare: Vec<u32> = looks.triangles.chunks_exact(3).filter(|t| !t.iter().all(|&i| under.contains(&source[i as usize]))).flatten().copied().collect();
        let skull = skull(&person)?;
        let rest = person.rest_skin();
        let rigid = carried(&person, skull, &rest);
        let of_head = |t: &[u32]| t.iter().all(|&i| rigid[source[i as usize] as usize]);
        let front: Vec<u32> = bare.chunks_exact(3).filter(|t| of_head(t)).flatten().copied().collect();
        bare = bare.chunks_exact(3).filter(|t| !of_head(t)).flatten().copied().collect();
        let points = |t: &[u32]| t.iter().map(|&i| source[i as usize]).collect::<HashSet<_>>();
        let (a, b) = (points(&front), points(&bare));
        let edge = (0..source.len() as u32).filter(|&i| a.contains(&source[i as usize]) && b.contains(&source[i as usize])).collect();
        let eyes = looks.live_face(&person, &params);
        let brows = looks.face.plainer(looks.eye_points, 0.0003);
        Ok(Self { person, looks, far, clothes, bare, front, edge, rigid, rest, eyes, brows, params, man: member.man, skull, index })
    }

    /// Some of the skin's triangles, the edge first.
    fn part(&self, skin: &[[f32; 3]], of: &[u32], edge: impl Fn(u32) -> (Vec3, Vec3)) -> Fine {
        let mesh = self.person.mesh(skin);
        let mut kept = vec![u32::MAX; mesh.positions.len()];
        let mut f = Fine::default();
        for (n, &i) in self.edge.iter().enumerate() {
            kept[i as usize] = n as u32;
            let (at, normal) = edge(i);
            f.vertices.push(part(at, normal, self.looks.colours[i as usize], Of::Skin));
        }
        for &i in of {
            let k = i as usize;
            if kept[k] == u32::MAX {
                kept[k] = f.vertices.len() as u32;
                f.vertices.push(part(mesh.positions[k].into(), mesh.normals[k].into(), self.looks.colours[k], Of::Skin));
            }
            f.indices.push(kept[k]);
        }
        f
    }

    /// Where the edge is at rest, for [`Self::part`].
    fn edge(&self) -> impl Fn(u32) -> (Vec3, Vec3) + use<> {
        let mesh = self.person.mesh(&self.rest);
        move |i| (mesh.positions[i as usize].into(), mesh.normals[i as usize].into())
    }

    /// The head's skin with lashes and brows, making the face `m`.
    fn face(&mut self, m: &FaceMuscles) -> Fine {
        self.person.set_face(m);
        let now = self.person.rest_skin();
        self.person.set_face(&self.person.resting.still());
        let mut f = self.part(&now, &self.front, self.edge());
        let n = &self.looks.face.normals;
        let moved = self.eyes.with(&now, m);
        let (points, triangles) = &self.brows;
        f.join(points.iter().map(|&i| i as usize).map(|i| {
            let (place, colour) = moved(i);
            part(place, n[i], colour.to_array(), Of::Hair)
        }), triangles.iter().copied());
        f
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

    /// Body and clothes as they are drawn close by, without the head.
    fn body(&self, p: &Pose) -> Fine {
        let mut skin = p.skin.clone();
        for ((q, r), _) in skin.iter_mut().zip(&self.rest).zip(&self.rigid).filter(|(_, r)| **r) {
            *q = p.head.transform_point3((*r).into()).to_array();
        }
        let edge = self.edge();
        let mut skin = self.part(&skin, &self.bare, |i| {
            let (at, n) = edge(i);
            (p.head.transform_point3(at), p.head.transform_vector3(n).normalize_or(Vec3::Y))
        });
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

    fn prototype(&self, near: Fine) -> ScatterPrototype {
        let keep = self.edge.len();
        let lods = [near.thinned_but(keep, 0.012).lod(80.0), near.thinned_but(keep, 0.045).lod(0.0)];
        ScatterPrototype { lods: std::iter::once(near.lod(420.0)).chain(lods).collect(), material: FINISHED, two_sided: true }
    }

    /// Hair and eyes at rest: they ride on the skull.
    fn hair(&self) -> [Fine; 3] {
        let mut all = [(&self.looks.hair, 0.003), (&self.far[0], 0.006), (&self.far[1], 0.012)].map(|(s, off)| {
            let (points, triangles) = s.plainer(0, off);
            let mut f = Fine::default();
            f.join(points.iter().map(|&i| i as usize).map(|i| part(s.positions[i], s.normals[i], s.colours[i].to_array(), Of::Hair)), triangles);
            f
        });
        let (s, eyes) = (&self.looks.face, self.looks.eye_points);
        let mut globes = Fine::default();
        globes.join((0..eyes).map(|i| part(s.positions[i], s.normals[i], s.colours[i].to_array(), Of::Eye)), s.triangles.iter().copied().filter(|&i| (i as usize) < eyes));
        for (f, cell) in all.iter_mut().zip([0.0012, 0.004]) {
            let g = globes.thinned(cell);
            f.join(g.vertices, g.indices);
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
        for (skin, &head) in g.steps.into_iter().zip(&g.heads) {
            let worn = self.wear(&skin, 1.0 / 24.0);
            s.protos.push(self.prototype(self.body(&Pose { head, skin, worn })));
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
            s.protos.push(self.prototype(self.body(&Pose { head, skin, worn })));
            still.push(head);
        }
        // the head is a seventh of the body, so these are the body's distances
        let mut put = |lods: [Fine; 3]| {
            let lods = lods.into_iter().zip([70.0, 16.0, 0.0]).map(|(f, px)| f.lod(px)).collect();
            s.protos.push(ScatterPrototype { lods, material: FINISHED, two_sided: true });
            s.protos.len() as u32 - 1
        };
        let hair = put(self.hair());
        let keep = self.edge.len();
        let calm = self.person.resting.still();
        let shapes = std::iter::once(calm).chain(faces::all(self.person.recipe.seed).map(|m| self.person.resting.under(&m, 0.0))).collect::<Vec<_>>();
        for m in &shapes {
            let near = self.face(m);
            let (mid, far) = (near.thinned_but(keep, 0.006), near.thinned_but(keep, 0.03));
            put([near, mid, far]);
        }
        let makeup = self.makeup(s, &shapes)?;
        Ok(Figure { walk, stand, face: hair + 1, hair, makeup, man: self.man, eyes: self.looks.globes[0].centre.midpoint(self.looks.globes[1].centre), heads: g.heads, still, stride: g.stride })
    }

    /// Every look that Eris may give them, each a thin layer over every one of their faces.
    fn makeup(&mut self, s: &mut Scene, faces: &[FaceMuscles]) -> Res<Vec<(&'static str, u32)>> {
        let mut layers = Vec::new();
        for name in LOOKS.iter().filter(|n| MENS.contains(n) == self.man) {
            let mut on = Style::named(name).ok_or("no such style")?.on(self.params.melanin);
            // Half a day old.
            on.worn = 0.3;
            layers.push((*name, self.looks.layer(&self.person, &self.params, on).ok_or("no face")?));
        }
        let moved: Vec<_> = faces::made_up()
            .map(|i| {
                self.person.set_face(&faces[i]);
                let skin = self.person.rest_skin();
                (self.person.mesh(&skin), skin)
            })
            .collect();
        self.person.set_face(&self.person.resting.still());
        let mut all = Vec::new();
        for (name, layer) in &layers {
            all.push((*name, s.protos.len() as u32));
            let l = &layer.lashes;
            let (points, triangles) = l.plainer(0, 0.0003);
            for (k, (mesh, skin)) in moved.iter().enumerate() {
                let fine = |off: f32, lashes: bool| {
                    let mut f = Fine::default();
                    let on = layer.on.iter().zip(&layer.skin.colours).map(|(&i, c)| {
                        let n = Vec3::from(mesh.normals[i as usize]);
                        part(Vec3::from(mesh.positions[i as usize]) + n * off, n, c.to_array(), Of::Skin)
                    });
                    f.join(on, layer.skin.triangles.iter().copied());
                    if lashes {
                        let hairs = points.iter().map(|&i| i as usize).map(|i| {
                            let r = layer.roots[i] as usize;
                            let by = Vec3::from(skin[r]) - Vec3::from(self.rest[r]);
                            part(l.positions[i] + by, l.normals[i], l.colours[i].to_array(), Of::Hair)
                        });
                        f.join(hairs, triangles.iter().copied());
                    }
                    f
                };
                // Further off the body is coarser, and the layer lies clear of it.
                let near = fine(0.0004, true);
                // From there on nobody sees them smile.
                let mid = if k == 0 { fine(0.003, false) } else { Fine::default() };
                s.protos.push(ScatterPrototype { lods: vec![near.lod(64.0), mid.lod(14.0), Fine::default().lod(0.0)], material: FINISHED, two_sided: true });
            }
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
        let mut all = self.body(&Pose { head, skin, worn });
        let [_, hair, _] = self.hair();
        for f in [self.face(&self.person.resting.still()), hair] {
            all.join(f.vertices.iter().map(|v| placed(v, head)), f.indices);
        }
        Ok(all.change(|v| v.pos = (Vec3::from(v.pos) + move_by).to_array()))
    }
}

/// The skin that moves with the skull, and with nothing else.
fn carried(p: &Person, skull: usize, rest: &[[f32; 3]]) -> Vec<bool> {
    let bones = p.anatomy.bones();
    let [x, y, z, _] = bones[skull].head;
    let joint = Vec3::new(x, y, z);
    let nod = Affine3A::from_translation(joint) * Affine3A::from_rotation_x(0.6) * Affine3A::from_rotation_y(0.6) * Affine3A::from_translation(-joint);
    let on_it = |mut b: usize| {
        for _ in 0..bones.len() {
            if b == skull {
                return true;
            }
            match bones.get(bones[b].parent as usize) {
                Some(_) if bones[b].parent as usize != b => b = bones[b].parent as usize,
                _ => return false,
            }
        }
        false
    };
    let rows = |a: Affine3A| [0, 1, 2].map(|r| [a.matrix3.x_axis[r], a.matrix3.y_axis[r], a.matrix3.z_axis[r], a.translation[r]]);
    let turned: Vec<_> = (0..bones.len()).map(|b| rows(if on_it(b) { nod } else { Affine3A::IDENTITY })).collect();
    let far = |a: &[f32; 3], b: &[f32; 3]| Vec3::from(*b).distance(nod.transform_point3((*a).into()));
    p.skin(&turned).iter().zip(rest).map(|(now, was)| far(was, now) < 3e-4 && Vec3::from(*now).distance((*was).into()) > 1e-3).collect()
}

fn placed(v: &ScatterVertex, by: Affine3A) -> ScatterVertex {
    ScatterVertex { pos: by.transform_point3(v.pos.into()).to_array(), normal: by.transform_vector3(v.normal.into()).normalize_or(Vec3::Y).to_array(), ..*v }
}
