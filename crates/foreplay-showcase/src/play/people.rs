//! Genny people (`foreplay-people`, faces from `foreplay-persona`) drawn in
//! the island: skin and clothes posed every frame, and a head with real eyes,
//! lashes, brows and hair strands that rides on the skull.

use super::skin::{GameSkin, SkinCoat};
use super::DynDraw;
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_people::basis::Basis;
use foreplay_people::{FaceMuscles, LooseGarment, Outfit, Person, Piece, PoseSpec, Region};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::face_detail::{iris_colour, skin_albedo, RegionSample, SkinLook};
use foreplay_persona::face_space::{vertex_normals, EyeGlobe, FaceParams};
use foreplay_persona::people_bridge::{face_rig, hair_shadow, people_face, people_hair, people_params};
use foreplay_persona::scalp_hair::brow_colour;
use std::collections::HashSet;
use std::sync::Arc;

/// Who the player is, by name in Persona's cast.
pub const PLAYER: &str = "Dorian";

/// The people in town, by name; walkers beyond these are random people.
pub const TOWN: [&str; 8] = ["Alma", "Ellis", "Wren", "Kofi", "Iris", "Theo", "Naomi", "Jun"];

/// Hair strands on the player's head. Each is drawn wider than a real hair, so
/// that a few thousand cover the scalp.
pub const HAIR: usize = 6_000;
/// Fewer and wider, for people seen from further away.
pub const FAR_HAIR: usize = 1_800;

/// One person, ready to draw.
pub struct GamePerson {
    pub person: Person,
    /// Hair at rest.
    hair: Arc<Mesh>,
    /// Eyes, lashes and brows as they are now.
    face: Arc<Mesh>,
    parts: FaceParts,
    /// The living skin; without one it lies still.
    pub skin: Option<GameSkin>,
    coat: SkinCoat,
    /// Skin triangles, without the ones that close the eyes.
    indices: Vec<u32>,
    /// The skull's joint at rest.
    skull: Vec3,
    /// Between the eyes at rest.
    eyes: Vec3,
    /// Loose clothes over the bare base body, with their colours; empty for
    /// people whose clothes are painted on.
    clothes: Vec<(LooseGarment, Vec3)>,
}

impl GamePerson {
    /// Someone from the cast, by name, with so many hair strands.
    pub fn named(name: &str, strands: usize) -> Option<Self> {
        Self::named_in(name, strands, |_| {})
    }

    /// [`Self::named`] after `change` to their outfit.
    pub fn named_in(name: &str, strands: usize, change: impl FnOnce(&mut Outfit)) -> Option<Self> {
        let (person, looks) = Self::cast(name, change)?;
        Self::dressed(person, &looks, strands)
    }

    /// [`Self::named`] in a shirt, trousers and shoes that hang and swing,
    /// over plain skin.
    pub fn named_in_clothes(name: &str, strands: usize) -> Option<Self> {
        let (mut person, looks) = Self::cast(name, |_| {})?;
        let o = person.outfit;
        let clothes: Vec<_> = LooseGarment::outfit(&person)
            .into_iter()
            .map(|g| {
                let dye = match g.piece {
                    Piece::Shirt => o.top,
                    Piece::Trousers => o.bottom,
                    // Light shoes under trousers of the same colour.
                    Piece::Shoes if Vec3::from(o.shoes).distance(o.bottom.into()) < 0.3 => [0.80, 0.82, 0.86],
                    Piece::Shoes => o.shoes,
                };
                (g, Vec3::from(dye))
            })
            .collect();
        person.set_outfit(o.base_body());
        let mut one = Self::dressed(person, &looks, strands)?;
        // Skin that is never seen would only poke through.
        let under: HashSet<u32> = clothes.iter().flat_map(|(g, _)| g.covers()).collect();
        let source = one.person.mesh(&one.person.pose(&PoseSpec::rest()).ok()?).source;
        one.indices = one.indices.chunks_exact(3).filter(|t| !t.iter().all(|i| under.contains(&source[*i as usize]))).flatten().copied().collect();
        one.clothes = clothes;
        Some(one)
    }

    fn cast(name: &str, change: impl FnOnce(&mut Outfit)) -> Option<(Person, FaceParams)> {
        let c = cast_member(name)?;
        let mut person = cast_person(c).ok()?;
        // Everyone their own trousers and shoes, in bright colours.
        let seed = name.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b.into()));
        let bright = |c: [f32; 3]| c.iter().copied().fold(0.0, f32::max) - c.iter().copied().fold(1.0, f32::min) > 0.4;
        let own = (0..32).map(|k| Outfit::random(seed + k, person.recipe.sex)).find(|o| bright(o.bottom) && bright(o.shoes) && o.bottom != person.outfit.top)?;
        let mut outfit = Outfit { bottom: own.bottom, shoes: own.shoes, sleeves: own.sleeves, legs: own.legs, ..person.outfit };
        change(&mut outfit);
        person.set_outfit(outfit);
        Some((person, c.params()))
    }

    /// Any other person.
    pub fn new(person: Person, strands: usize) -> Option<Self> {
        let looks = people_params(&person);
        Self::dressed(person, &looks, strands)
    }

    /// Puts eyes, brows and hair on `person` (tens of milliseconds: use a
    /// worker thread).
    fn dressed(person: Person, looks: &FaceParams, strands: usize) -> Option<Self> {
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let skull = (0..person.anatomy.bones().len()).find(|i| person.anatomy.bone_name(*i) == Some("skull"))?;
        let h = person.anatomy.bones()[skull].head;
        let face = people_face(&person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let rest = person.mesh(&skin);

        // Lips, lids, cheeks and moles; skin shows under the hair, tinted by
        // the roots.
        let mut colors = rest.colors;
        let f = &face_rig().ok()?.regions;
        let tone = SkinLook { age_years: looks.age_years, sex_spectrum: looks.sex_spectrum, melanin: looks.melanin, seed: looks.seed, lip_colour: looks.lip_colour, bare: looks.bare, eye_shade: looks.eye_shade, ..SkinLook::default() };
        let base = &Basis::builtin().base;
        let plain = person.skin_albedo();
        // As light as the recipe asks: measured on the plain skin of the body.
        let light = |c: [f32; 3]| 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2];
        let k = light(plain) / light(skin_albedo(Vec3::new(0.0, 120.0, 10.0), &RegionSample::default(), &tone).to_array());
        let shadow = hair_shadow(&person);
        for (c, &v) in colors.iter_mut().zip(&rest.source) {
            let v = v as usize;
            let part = person.regions()[v];
            let at = Vec3::from(base[v]) * 100.0;
            let r = RegionSample { lips: f.lips[v], lids: f.lids[v], nose: f.nose[v], cheeks: f.cheeks[v], forehead: f.forehead[v], beard: f.beard[v], ears: f.ears[v], face: f.face[v] };
            let a = (skin_albedo(at, &r, &tone) * k).to_array();
            *c = if part == Region::Hair {
                let w = 0.85 * shadow(at);
                [0, 1, 2].map(|k| a[k] * (1.0 - w) + person.outfit.hair_color[k] * w)
            } else if part == Region::Skin {
                // Nails keep their tint.
                [0, 1, 2].map(|k| c[k] / plain[k] * a[k])
            } else {
                a
            };
        }

        let bits = |p: &[f32; 3]| p.map(f32::to_bits);
        // The scan's flat triangles across the eye openings go.
        let place = |t: [usize; 3]| t.map(|i| bits(&skin[i]));
        let shown: HashSet<_> = face.skin_triangles.iter().map(|t| place(t.map(|i| i as usize))).collect();
        let closed: HashSet<_> = person.triangles().iter().map(|t| place(t.map(|i| i as usize))).filter(|t| !shown.contains(t)).collect();
        let indices = rest
            .indices
            .chunks_exact(3)
            .filter(|t| !closed.contains(&[0, 1, 2].map(|k| bits(&rest.positions[t[k] as usize]))))
            .flatten()
            .copied()
            .collect();

        let mut front = Mesh::default();
        for g in &face.eyes {
            let first = front.vertices.len() as u32;
            for v in &g.positions {
                let out = (*v - g.centre).normalize_or(g.gaze);
                // Just inside the lid margin, so that the lids overlap it.
                front.vertices.push(vertex(*v - out * 0.0007, out, eye_colour(out, g, looks), mat::GLOSS_PAINT));
            }
            front.indices.extend(g.indices.iter().map(|i| i + first));
        }
        // Each hair of lash and brow follows the skin at its root.
        let near: Vec<u32> = (0..skin.len() as u32).filter(|&v| Vec3::from(skin[v as usize]).distance(face.eyes[0].centre.midpoint(face.eyes[1].centre)) < 0.09).collect();
        let mut roots = Vec::new();
        let mut follow = |m: &Mesh, root: Vec3| {
            let at = near.iter().copied().min_by(|&a, &b| root.distance_squared(skin[a as usize].into()).total_cmp(&root.distance_squared(skin[b as usize].into())));
            roots.resize(m.vertices.len(), at.unwrap_or(0));
        };
        let eye_vertices = front.vertices.len();
        follow(&front, Vec3::ZERO);
        let centre = (face.eyes[0].centre + face.eyes[1].centre) * 0.5 - Vec3::Z * 0.06;
        for l in &face.hairs[..face.lash_count] {
            ribbon(&mut front, &l.points, l.root_width * 1.5, l.tip_width, Vec3::new(0.012, 0.009, 0.007), centre);
            follow(&front, l.points[0]);
        }
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let normals = vertex_normals(&pos, person.triangles());
        for l in face_rig().ok()?.brows(&pos, &normals, looks, &face.eyes) {
            ribbon(&mut front, &l.points, l.root_width * 1.5, l.tip_width, brow_colour(looks.hair_colour), centre);
            follow(&front, l.points[0]);
        }
        roots.drain(..eye_vertices);
        let mut hair = Mesh::default();
        let wide = (HAIR as f32 / strands.max(1) as f32).sqrt();
        for s in people_hair(&person, &skin, strands) {
            ribbon(&mut hair, &s.strand.points, 0.0024 * wide, 0.0009 * wide, s.colour, centre);
        }
        let coat = SkinCoat::new(&person, &colors, looks.melanin);
        let eyes = (face.eyes[0].centre + face.eyes[1].centre) * 0.5;
        let parts = FaceParts { still: front.clone(), roots, skin: person.rest_skin(), globes: face.eyes, looks: looks.clone() };
        Some(Self { clothes: Vec::new(), skin: None, coat, hair: Arc::new(hair), face: Arc::new(front), parts, indices, skull: Vec3::new(h[0], h[1], h[2]), eyes, person })
    }

    /// The face at game time `t`, before [`Person::pose`]: `meant` on top of
    /// their own resting face, which blinks, looks around and breathes.
    pub fn live(&mut self, meant: &FaceMuscles, t: f32) {
        let m = self.person.live_face(meant, t);
        let now = self.person.rest_skin();
        let (parts, face) = (&self.parts, Arc::make_mut(&mut self.face));
        let mut at = 0;
        for (k, g) in parts.globes.iter().enumerate() {
            // As the portrait renderer turns them.
            let turn = Quat::from_rotation_y((m.look_side[k] * 33.0).to_radians()) * Quat::from_rotation_x((-m.look_up[k] * 24.0).to_radians());
            let g = EyeGlobe { gaze: turn * g.gaze, ..g.clone() };
            for v in &mut face.vertices[at..at + g.positions.len()] {
                let c = eye_colour(v.normal.into(), &g, &parts.looks);
                v.color = [c.x, c.y, c.z, 1.0];
            }
            at += g.positions.len();
        }
        for ((v, still), &root) in face.vertices[at..].iter_mut().zip(&parts.still.vertices[at..]).zip(&parts.roots) {
            let (a, b) = (parts.skin[root as usize], now[root as usize]);
            v.pos = [0, 1, 2].map(|k| still.pos[k] + b[k] - a[k]);
        }
    }

    /// Draws the person with `skin` from [`Person::pose`], the skull's joint at
    /// `skull` turned by `turn` from rest; everything placed by `model`.
    pub fn draws(&self, skin: &[[f32; 3]], skull: Vec3, turn: Quat, model: Mat4) -> [DynDraw; 3] {
        let m = self.person.mesh(skin);
        let (vertices, indices) = self.coat.dress(&m, &self.indices, self.skin.as_ref());
        let head = Mat4::from_rotation_translation(turn, skull) * Mat4::from_translation(-self.skull);
        let head = |m: &Arc<Mesh>| DynDraw { mesh: m.clone(), model: model * head };
        [DynDraw { mesh: Arc::new(Mesh { vertices, indices }), model }, head(&self.face), head(&self.hair)]
    }

    /// The loose clothes `dt` seconds later on a body with `skin`, as in
    /// [`Self::draws`].
    pub fn clothes(&mut self, skin: &[[f32; 3]], dt: f32, model: Mat4) -> Vec<DynDraw> {
        self.clothes
            .iter_mut()
            .map(|(g, dye)| {
                g.step(skin, dt.min(0.05));
                let (at, normals) = g.mesh();
                let vertices = at.iter().zip(&normals).map(|(p, n)| vertex(*p, *n, *dye, mat::FABRIC)).collect();
                DynDraw { mesh: Arc::new(Mesh { vertices, indices: g.triangles.iter().flatten().copied().collect() }), model }
            })
            .collect()
    }

    /// Between the eyes, for a skull as in [`Self::draws`].
    pub fn eyes(&self, skull: Vec3, turn: Quat) -> Vec3 {
        skull + turn * (self.eyes - self.skull)
    }
}

/// What [`GamePerson::live`] moves.
struct FaceParts {
    /// Both eyes, then lashes and brows, on the face at rest.
    still: Mesh,
    /// The skin vertex each vertex of lashes and brows moves with.
    roots: Vec<u32>,
    /// The skin they were made on.
    skin: Vec<[f32; 3]>,
    globes: [EyeGlobe; 2],
    looks: FaceParams,
}

fn vertex(pos: Vec3, normal: Vec3, c: Vec3, mat: u32) -> Vertex {
    Vertex { pos: pos.into(), normal: normal.into(), uv: [0.0; 2], color: [c.x, c.y, c.z, 1.0], mat, aux: 0.0, wind: 0.0, ao: 1.0 }
}

/// Pupil, iris, then the white, darker toward the corners and under the upper
/// lid; `out` points from the middle of the eyeball.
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

/// A hair as a flat strip facing away from `centre`.
fn ribbon(m: &mut Mesh, points: &[Vec3], root: f32, tip: f32, colour: Vec3, centre: Vec3) {
    let first = m.vertices.len() as u32;
    let last = points.len().saturating_sub(1).max(1);
    for (i, &p) in points.iter().enumerate() {
        let t = i as f32 / last as f32;
        let along = points[(i + 1).min(last)] - points[i.saturating_sub(1)];
        let out = (p - centre).normalize_or(Vec3::Y);
        let side = along.cross(out).normalize_or(Vec3::X) * 0.5 * (root + (tip - root) * t);
        for s in [-1.0, 1.0] {
            m.vertices.push(vertex(p + side * s, out, colour * (0.75 + 0.35 * t), mat::FABRIC));
        }
        if i > 0 {
            let a = first + 2 * i as u32 - 2;
            m.indices.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
}
