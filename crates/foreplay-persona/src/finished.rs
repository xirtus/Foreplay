// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A finished person as plain shapes, for any renderer: skin with lips, lids,
//! cheeks and moles, eyes that look, lashes, brows and strands of hair.

use crate::face_detail::{RegionSample, SkinLook, iris_colour, skin_albedo};
use crate::face_space::{EyeGlobe, FaceParams, vertex_normals};
use crate::people_bridge::{face_rig, hair_shadow, people_face, people_hair};
use crate::scalp_hair::brow_colour;
use bevy_math::Vec3;
use foreplay_people::basis::Basis;
use foreplay_people::{Person, PoseSpec, Region};
use std::collections::HashSet;

/// With so many hairs a scalp is covered; fewer are drawn wider.
pub const FULL_HAIR: usize = 6_000;

/// Points with normals and linear colours, and the triangles between them.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colours: Vec<Vec3>,
    pub triangles: Vec<u32>,
}

/// What a [`Person`] needs beside their mesh to be looked at up close. All of
/// it is at rest; face and hair ride on the skull.
#[derive(Clone, Debug)]
pub struct Finished {
    /// Colour of every vertex of [`Person::mesh`].
    pub colours: Vec<[f32; 3]>,
    /// Triangles of [`Person::mesh`], without the ones that close the eyes.
    pub triangles: Vec<u32>,
    /// Both eyeballs, then lashes and brows.
    pub face: Shape,
    /// How many points of `face` are eyeball.
    pub eye_points: usize,
    /// The skin vertex that each point after the eyeballs moves with.
    pub roots: Vec<u32>,
    pub globes: [EyeGlobe; 2],
    pub hair: Shape,
}

impl Finished {
    /// Tens of milliseconds: use a worker thread.
    #[must_use]
    pub fn new(person: &Person, looks: &FaceParams, strands: usize) -> Option<Self> {
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let face = people_face(person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let rest = person.mesh(&skin);

        // Lips, lids, cheeks and moles; skin shows under the hair, tinted by
        // the roots.
        let mut colours = rest.colors;
        let f = &face_rig().ok()?.regions;
        let tone = SkinLook { age_years: looks.age_years, sex_spectrum: looks.sex_spectrum, melanin: looks.melanin, seed: looks.seed, lip_colour: looks.lip_colour, bare: looks.bare, eye_shade: looks.eye_shade, uneven: looks.uneven, ..SkinLook::default() };
        let base = &Basis::builtin().base;
        let plain = person.skin_albedo();
        // As light as the recipe asks: measured on the plain skin of the body.
        let light = |c: [f32; 3]| 0.3 * c[0] + 0.6 * c[1] + 0.1 * c[2];
        let k = light(plain) / light(skin_albedo(Vec3::new(0.0, 120.0, 10.0), &RegionSample::default(), &tone).to_array());
        let shadow = hair_shadow(person);
        for (c, &v) in colours.iter_mut().zip(&rest.source) {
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

        let mut front = Shape::default();
        for g in &face.eyes {
            let first = front.positions.len() as u32;
            for v in &g.positions {
                let out = (*v - g.centre).normalize_or(g.gaze);
                // Just inside the lid margin, so that the lids overlap it.
                front.push(*v - out * 0.0007, out, eye_colour(out, g, looks));
            }
            front.triangles.extend(g.indices.iter().map(|i| i + first));
        }
        // Each hair of lash and brow follows the skin at its root.
        let near: Vec<u32> = (0..skin.len() as u32).filter(|&v| Vec3::from(skin[v as usize]).distance(face.eyes[0].centre.midpoint(face.eyes[1].centre)) < 0.09).collect();
        let mut roots = Vec::new();
        let mut follow = |m: &Shape, root: Vec3| {
            let at = near.iter().copied().min_by(|&a, &b| root.distance_squared(skin[a as usize].into()).total_cmp(&root.distance_squared(skin[b as usize].into())));
            roots.resize(m.positions.len(), at.unwrap_or(0));
        };
        let eye_points = front.positions.len();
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
        roots.drain(..eye_points);
        let mut hair = Shape::default();
        let wide = (FULL_HAIR as f32 / strands.max(1) as f32).sqrt();
        for s in people_hair(person, &skin, strands) {
            ribbon(&mut hair, &s.strand.points, 0.0024 * wide, 0.0009 * wide, s.colour, centre);
        }
        Some(Self { colours, triangles: indices, face: front, eye_points, roots, globes: face.eyes, hair })
    }
}

/// Pupil, iris, then the white, darker toward the corners and under the upper
/// lid; `out` points from the middle of the eyeball.
#[must_use]
pub fn eye_colour(out: Vec3, g: &EyeGlobe, looks: &FaceParams) -> Vec3 {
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

impl Shape {
    fn push(&mut self, position: Vec3, normal: Vec3, colour: Vec3) {
        self.positions.push(position);
        self.normals.push(normal);
        self.colours.push(colour);
    }
}

/// A hair as a flat strip facing away from `centre`.
fn ribbon(m: &mut Shape, points: &[Vec3], root: f32, tip: f32, colour: Vec3, centre: Vec3) {
    let first = m.positions.len() as u32;
    let last = points.len().saturating_sub(1).max(1);
    for (i, &p) in points.iter().enumerate() {
        let t = i as f32 / last as f32;
        let along = points[(i + 1).min(last)] - points[i.saturating_sub(1)];
        let out = (p - centre).normalize_or(Vec3::Y);
        let side = along.cross(out).normalize_or(Vec3::X) * 0.5 * (root + (tip - root) * t);
        for s in [-1.0, 1.0] {
            m.push(p + side * s, out, colour * (0.75 + 0.35 * t));
        }
        if i > 0 {
            let a = first + 2 * i as u32 - 2;
            m.triangles.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
}
