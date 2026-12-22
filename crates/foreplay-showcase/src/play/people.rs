//! Genny people (`foreplay-people`, faces from `foreplay-persona`) drawn in
//! the island: skin and clothes posed every frame, and a head with real eyes,
//! lashes, brows and hair strands that rides on the skull.

use super::DynDraw;
use crate::mesh::{mat, Mesh, Vertex};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_people::basis::Basis;
use foreplay_people::{Person, PoseSpec, Region};
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::people_bridge::{people_face, people_hair};
use foreplay_persona::scalp_hair::{brow_colour, scalp_weight};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Who the player is, by name in Persona's cast.
pub const PLAYER: &str = "Marco";

/// The people in town, by name; more walkers than names repeat with random
/// people.
pub const TOWN: [&str; 7] = ["Iris", "Theo", "Naomi", "Kofi", "Freya", "Jun", "Mei"];

/// Hair strands per head. Each is drawn wider than a real hair, so that a few
/// thousand cover the scalp.
const STRANDS: usize = 6_000;

/// One person, ready to draw.
pub struct GamePerson {
    pub person: Person,
    /// Eyes, lashes, brows and hair at rest.
    head: Arc<Mesh>,
    /// Colour of each skin vertex.
    colors: Vec<[f32; 3]>,
    /// Skin triangles, without the ones that close the eyes.
    indices: Vec<u32>,
    /// The skull's joint at rest.
    skull: Vec3,
    /// Between the eyes at rest.
    eyes: Vec3,
}

impl GamePerson {
    /// Someone from the cast, by name.
    pub fn named(name: &str) -> Option<Self> {
        Self::new(cast_person(cast_member(name)?).ok()?)
    }

    /// Dresses the head of `person` (tens of milliseconds: use a worker).
    pub fn new(person: Person) -> Option<Self> {
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let skull = (0..person.anatomy.bones().len()).find(|i| person.anatomy.bone_name(*i) == Some("skull"))?;
        let h = person.anatomy.bones()[skull].head;
        let face = people_face(&person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let rest = person.mesh(&skin);

        // Skin shows under the hair, tinted by the roots.
        let mut colors = rest.colors;
        let bits = |p: &[f32; 3]| p.map(f32::to_bits);
        let base = &Basis::builtin().base;
        let albedo = person.skin_albedo();
        let scalp: HashMap<[u32; 3], [f32; 3]> = skin
            .iter()
            .zip(person.regions())
            .zip(base)
            .filter(|((_, r), _)| **r == Region::Hair)
            .map(|((p, _), b)| {
                let w = 0.85 * scalp_weight(Vec3::from(*b) * 100.0);
                (bits(p), [0, 1, 2].map(|k| albedo[k] * (1.0 - w) + person.outfit.hair_color[k] * w))
            })
            .collect();
        for (c, p) in colors.iter_mut().zip(&rest.positions) {
            if let Some(s) = scalp.get(&bits(p)) {
                *c = *s;
            }
        }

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

        let mut head = Mesh::default();
        for g in &face.eyes {
            let first = head.vertices.len() as u32;
            for v in &g.positions {
                let out = (*v - g.centre).normalize_or(g.gaze);
                // Just inside the lid margin, so that the lids overlap it.
                head.vertices.push(vertex(*v - out * 0.0007, out, eye_colour(g.radius * out.dot(g.gaze).clamp(-1.0, 1.0).acos(), out.y, g, face.iris), mat::GLOSS_PAINT));
            }
            head.indices.extend(g.indices.iter().map(|i| i + first));
        }
        let centre = (face.eyes[0].centre + face.eyes[1].centre) * 0.5 - Vec3::Z * 0.06;
        let brow = brow_colour(Vec3::from(person.outfit.hair_color));
        for (k, s) in face.hairs.iter().enumerate() {
            let colour = if k < face.lash_count { Vec3::new(0.012, 0.009, 0.007) } else { brow };
            ribbon(&mut head, &s.points, s.root_width * 1.5, s.tip_width, colour, centre);
        }
        for s in people_hair(&person, &skin, STRANDS) {
            ribbon(&mut head, &s.strand.points, 0.0024, 0.0009, s.colour, centre);
        }
        Some(Self { head: Arc::new(head), colors, indices, skull: Vec3::new(h[0], h[1], h[2]), eyes: (face.eyes[0].centre + face.eyes[1].centre) * 0.5, person })
    }

    /// Draws the person with `skin` from [`Person::pose`], the skull's joint at
    /// `skull` turned by `turn` from rest; everything placed by `model`.
    pub fn draws(&self, skin: &[[f32; 3]], skull: Vec3, turn: Quat, model: Mat4) -> [DynDraw; 2] {
        let m = self.person.mesh(skin);
        let vertices = (0..m.positions.len())
            .map(|i| Vertex { uv: m.uvs[i], ..vertex(m.positions[i].into(), m.normals[i].into(), self.colors[i].into(), mat::FABRIC) })
            .collect();
        let head = Mat4::from_rotation_translation(turn, skull) * Mat4::from_translation(-self.skull);
        [DynDraw { mesh: Arc::new(Mesh { vertices, indices: self.indices.clone() }), model }, DynDraw { mesh: self.head.clone(), model: model * head }]
    }

    /// Between the eyes, for a skull as in [`Self::draws`].
    pub fn eyes(&self, skull: Vec3, turn: Quat) -> Vec3 {
        skull + turn * (self.eyes - self.skull)
    }
}

fn vertex(pos: Vec3, normal: Vec3, c: Vec3, mat: u32) -> Vertex {
    Vertex { pos: pos.into(), normal: normal.into(), uv: [0.0; 2], color: [c.x, c.y, c.z, 1.0], mat, aux: 0.0, wind: 0.0, ao: 1.0 }
}

/// Pupil, iris with its dark ring, then the white, darker toward the corners
/// and under the upper lid. `s` is the distance from the pupil's middle.
fn eye_colour(s: f32, up: f32, g: &foreplay_persona::face_space::EyeGlobe, iris: [f32; 3]) -> Vec3 {
    if s < g.pupil_radius {
        return Vec3::splat(0.01);
    }
    if s < g.iris_radius {
        let t = (s - g.pupil_radius) / (g.iris_radius - g.pupil_radius);
        return Vec3::from(iris) * if t > 0.85 { 0.45 } else { 1.0 } * (1.3 - 0.5 * t);
    }
    let corner = ((s - g.iris_radius) / (g.radius * 0.9)).clamp(0.0, 1.0);
    Vec3::new(0.40, 0.37, 0.35) * (1.0 - 0.45 * corner) * (1.0 - 0.35 * up.max(0.0))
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
