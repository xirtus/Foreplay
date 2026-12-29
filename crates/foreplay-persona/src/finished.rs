// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A finished person as plain shapes, for any renderer: skin with lips, lids,
//! cheeks and moles, eyes that look, lashes, brows and strands of hair.

use crate::aging::CreaseTable;
use crate::face_detail::iris_colour;
use crate::face_space::{EyeGlobe, FaceParams, HairStrand, vertex_normals};
use crate::makeup::Makeup;
use crate::people_bridge::{PeopleFace, face_rig, people_face, people_hair_styled};
use crate::scalp_hair::{GrownStrand, brow_colour};
use crate::skin_near::skin_near;
use bevy_math::{Quat, Vec3};
use foreplay_people::{FaceMuscles, Person, PoseSpec};
use std::collections::HashSet;

/// Hairs of a head seen close by; fewer are drawn wider.
pub const FULL_HAIR: usize = 12_000;

/// WGSL for hair in a game: `hair_sun` and `hair_shine`, for a sun of 1 and without a division by pi.
/// Use them with [`Shape::normals`] as they are, also on the back of a strip.
pub const HAIR_WGSL: &str = include_str!("hair_light.wgsl");

/// WGSL for skin where a game has no living skin of its own: `skin_sun` for a sun of 1, without a
/// division by pi, and `skin_sky` for the light from everywhere else.
pub const SKIN_WGSL: &str = include_str!("skin_light.wgsl");

/// Points with normals and linear colours, and the triangles between them.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub colours: Vec<Vec3>,
    pub triangles: Vec<u32>,
    /// Which way each point's hair runs, toward its tip; empty for a shape without hair.
    /// Of length 1, but half that for cropped hair: its shadow on its own scalp is finer than any
    /// shadow map, so it should cast none.
    pub along: Vec<Vec3>,
}

/// Skin for a change of clothes, without rebuilding the head, hair or wrinkles.
#[derive(Clone, Debug)]
pub struct FinishedSkin {
    /// Colours and triangles as in [`Finished`].
    pub colours: Vec<[f32; 3]>,
    pub triangles: Vec<u32>,
    /// For each drawn vertex, its skin vertex in [`Person::mesh`].
    pub source: Vec<u32>,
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
    /// Their wrinkles, for a shader with [`crate::aging::CREASES_WGSL`]; `None` for people who do not age.
    pub creases: Option<CreaseTable>,
    /// How the hair falls when the head is bent.
    pub fall: HairFall,
}

/// Lets hair hang down whichever way the head is held: strands bend from
/// their roots, and lie on the head instead of going through it.
#[derive(Clone, Debug, Default)]
pub struct HairFall {
    /// The first point of every strand, and one past the last.
    starts: Vec<u32>,
    middle: Vec3,
    /// How far out the skin is, by direction from `middle`.
    skin: Vec<f32>,
}

const ROUND: usize = 48;
const UP: usize = 24;
/// From the root, metres: from here on a strand hangs as it likes.
const LIMP: f32 = 0.11;

impl HairFall {
    fn new(middle: Vec3, skin: &[Vec3]) -> Self {
        let mut far = vec![0.0f32; ROUND * UP];
        for p in skin.iter().filter(|p| p.distance(middle) < 0.22) {
            let cell = Self::cell(*p - middle).0;
            far[cell[1] * ROUND + cell[0]] = far[cell[1] * ROUND + cell[0]].max(p.distance(middle));
        }
        // Where the scan has no point, as far as around it.
        for _ in 0..8 {
            let was = far.clone();
            for (i, r) in far.iter_mut().enumerate().filter(|r| *r.1 == 0.0) {
                let (x, y) = (i % ROUND, i / ROUND);
                let next = [y * ROUND + (x + 1) % ROUND, y * ROUND + (x + ROUND - 1) % ROUND, y.saturating_sub(1) * ROUND + x, (y + 1).min(UP - 1) * ROUND + x];
                *r = next.iter().map(|n| was[*n]).fold(0.0, f32::max);
            }
        }
        Self { starts: Vec::new(), middle, skin: far }
    }

    /// The cell a direction falls in, and how far into it.
    fn cell(d: Vec3) -> ([usize; 2], [f32; 2]) {
        let d = d.normalize_or(Vec3::Y);
        let x = (d.x.atan2(d.z) / std::f32::consts::TAU + 0.5) * ROUND as f32;
        let y = (d.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI * UP as f32).min(UP as f32 - 0.001);
        ([x as usize % ROUND, y as usize], [x.fract(), y.fract()])
    }

    fn radius(&self, d: Vec3) -> f32 {
        let ([x, y], [u, v]) = Self::cell(d);
        // Cells are read between their middles.
        let part = |i: usize, f: f32| if f < 0.5 { (i as isize - 1, f + 0.5) } else { (i as isize, f - 0.5) };
        let ((x, u), (y, v)) = (part(x, u), part(y, v));
        let at = |x: isize, y: isize| self.skin[y.clamp(0, UP as isize - 1) as usize * ROUND + x.rem_euclid(ROUND as isize) as usize];
        let row = |y: isize| at(x, y) * (1.0 - u) + at(x + 1, y) * u;
        row(y) * (1.0 - v) + row(y + 1) * v
    }

    /// The points of `hair` (as in [`Finished::hair`]) with the head turned by
    /// `turn` from upright, still as seen from the head at rest. `None` while
    /// the head is as good as upright.
    #[must_use]
    pub fn hang(&self, hair: &[Vec3], turn: Quat) -> Option<Vec<Vec3>> {
        let down = turn.inverse() * Vec3::NEG_Y;
        let whole = Quat::from_rotation_arc(Vec3::NEG_Y, down);
        if whole.angle_between(Quat::IDENTITY) < 0.10 {
            return None;
        }
        let mut out = hair.to_vec();
        for s in self.starts.windows(2) {
            let (from, n) = (s[0] as usize, (s[1] - s[0]) as usize / 2);
            let mid = |i: usize| hair[from + 2 * i].midpoint(hair[from + 2 * i + 1]);
            if n < 2 {
                continue;
            }
            let (mut at, mut long) = (mid(0), 0.0);
            for i in 1..n {
                let way = mid(i) - mid(i - 1);
                long += way.length();
                let x = (long / LIMP).min(1.0);
                let bend = Quat::IDENTITY.slerp(whole, x * x * (3.0 - 2.0 * x));
                let mut p = at + bend * way;
                // Hair lies on hair: what was further out stays further out.
                let free = |p: Vec3| p.distance(self.middle) - self.radius(p - self.middle);
                let need = (0.35 * free(mid(i))).clamp(0.002, 0.012);
                let short = need - free(p);
                if short > 0.0 {
                    p += (p - self.middle).normalize_or(Vec3::Y) * short;
                    p = at + (p - at).normalize_or(Vec3::Y) * way.length();
                }
                for k in 0..2 {
                    out[from + 2 * i + k] = p + bend * (hair[from + 2 * i + k] - mid(i));
                }
                at = p;
            }
        }
        Some(out)
    }

    /// Hair and what somebody wears, `cloth` by its points and which way out is at each, as seen
    /// from the head like `hair`. A strand that goes in at the collar stays inside to its end, and
    /// one that lies over a shoulder stays on top, until a hood lies over that. Whether that moved
    /// any.
    pub fn tuck(&self, hair: &mut [Vec3], cloth: &[(Vec3, Vec3)]) -> bool {
        // Cloth so near is what a hair is over or under.
        const NEAR: f32 = 0.035;
        const CELL: f32 = 0.0175;
        // How far out a hood lies over what it covers.
        const HOOD: std::ops::RangeInclusive<u32> = 1..=6;
        let Some(low) = hair.iter().copied().reduce(Vec3::min) else { return false };
        let high = hair.iter().copied().fold(low, Vec3::max) + *HOOD.end() as f32 * CELL;
        let low = low - *HOOD.end() as f32 * CELL;
        let size = ((high - low) / CELL).ceil().as_uvec3() + 1;
        let cell = |p: Vec3| ((p - low) / CELL).floor().as_ivec3();
        let place = |c: bevy_math::IVec3| (c.cmpge(bevy_math::IVec3::ZERO).all() && c.cmplt(size.as_ivec3()).all()).then(|| (c.x as u32 + size.x * (c.y as u32 + size.y * c.z as u32)) as usize);
        // For each cell the cloth nearest to its middle.
        let mut nearest = vec![(f32::MAX, u32::MAX); size.element_product() as usize];
        let mut any = false;
        for (k, (p, _)) in cloth.iter().enumerate().filter(|(_, (p, _))| p.cmpge(low - NEAR).all() && p.cmple(high + NEAR).all()) {
            let at = cell(*p);
            for d in (0..125).map(|i| bevy_math::IVec3::new(i % 5, i / 5 % 5, i / 25) - 2) {
                let Some(i) = place(at + d) else { continue };
                let far = p.distance_squared(low + ((at + d).as_vec3() + 0.5) * CELL);
                if far < nearest[i].0 {
                    nearest[i] = (far, k as u32);
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        let mut moved = false;
        for s in self.starts.windows(2) {
            let strand = &mut hair[s[0] as usize..s[1] as usize];
            let (mut over, mut goes_in) = (false, None);
            for pair in strand.chunks_exact_mut(2) {
                let mid = pair[0].midpoint(pair[1]);
                if let Some(end) = goes_in {
                    pair.fill(end);
                    continue;
                }
                let Some((p, out)) = place(cell(mid)).and_then(|i| cloth.get(nearest[i].1 as usize)) else { continue };
                let off = (mid - *p).dot(*out);
                if mid.distance_squared(*p) > NEAR * NEAR {
                    continue;
                }
                // A hood that is folded down turns its inside to the back.
                let covered = || {
                    HOOD.map(|k| mid + *out * (k as f32 * CELL)).any(|q| {
                        let Some((c, o)) = place(cell(q)).and_then(|i| cloth.get(nearest[i].1 as usize)) else { return false };
                        // Its own surface has no point so far out so close beside it, however it folds.
                        let (off, high) = (*c - *p, (*c - *p).dot(*out));
                        c.distance_squared(q) < CELL * CELL && o.dot(*out).abs() > 0.6 && high > 0.7 * CELL && (off - *out * high).length() < CELL.min(high)
                    })
                };
                if off > -0.02 && (over || off >= 0.0) && covered() {
                    goes_in = Some(mid);
                    pair.fill(mid);
                    moved = true;
                } else if off >= 0.0 {
                    over = true;
                } else if over && off > -0.02 {
                    pair.iter_mut().for_each(|h| *h += *out * (0.003 - off));
                    moved = true;
                } else {
                    goes_in = Some(mid);
                    pair.fill(mid);
                    moved = true;
                }
            }
        }
        moved
    }
}

/// Eyes, lashes and brows that go with a face as it moves.
#[derive(Clone, Debug)]
pub struct LiveFace {
    /// As they are on the face at rest.
    still: Shape,
    eye_points: usize,
    roots: Vec<u32>,
    /// The skin they were made on.
    skin: Vec<[f32; 3]>,
    globes: [EyeGlobe; 2],
    pub looks: FaceParams,
}

impl LiveFace {
    /// Place and colour of point `i` of [`Finished::face`], on the skin `now`
    /// ([`Person::rest_skin`]) that the muscles `m` give.
    pub fn with<'a>(&'a self, now: &'a [[f32; 3]], m: &FaceMuscles) -> impl Fn(usize) -> (Vec3, Vec3) + Sync + 'a {
        let s = &self.still;
        let each = self.globes[0].positions.len();
        // As the portrait renderer turns them.
        let turned = [0, 1].map(|k| {
            let turn = Quat::from_rotation_y((m.look_side[k] * 33.0).to_radians()) * Quat::from_rotation_x((-m.look_up[k] * 24.0).to_radians());
            EyeGlobe { gaze: turn * self.globes[k].gaze, ..self.globes[k].clone() }
        });
        move |i| {
            if i < self.eye_points {
                return (s.positions[i], eye_colour(s.normals[i], &turned[usize::from(i >= each)], &self.looks));
            }
            let root = self.roots[i - self.eye_points] as usize;
            (s.positions[i] + Vec3::from(now[root]) - Vec3::from(self.skin[root]), s.colours[i])
        }
    }
}

impl Finished {
    /// For moving the face of the person this was made of.
    #[must_use]
    pub fn live_face(&self, person: &Person, looks: &FaceParams) -> LiveFace {
        LiveFace { still: self.face.clone(), eye_points: self.eye_points, roots: self.roots.clone(), skin: person.rest_skin(), globes: self.globes.clone(), looks: looks.clone() }
    }

    fn appearance(looks: &FaceParams) -> FaceParams {
        // A strip of a few hairs that is nearly black at its root looks like a gap.
        FaceParams { dark_roots: 0.35 * looks.dark_roots, ..looks.clone() }
    }

    /// Repaint and cut the skin under clothes on an already finished person.
    #[must_use]
    pub fn skin_only(person: &Person, looks: &FaceParams) -> Option<FinishedSkin> {
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        // The exact same openings as people_face, without modelling eyes, brows or lashes.
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let shown = face_rig().ok()?.visible_faces(&pos);
        Self::finish_skin(person, &Self::appearance(looks), &skin, &shown)
    }

    fn finish_skin(person: &Person, looks: &FaceParams, skin: &[[f32; 3]], shown: &[[u32; 3]]) -> Option<FinishedSkin> {
        let rest = person.mesh(skin);
        let (colours, _) = skin_near(person, looks, &rest)?;

        let bits = |p: &[f32; 3]| p.map(f32::to_bits);
        // The scan's flat triangles across the eye openings go.
        let place = |t: [usize; 3]| t.map(|i| bits(&skin[i]));
        let shown: HashSet<_> = shown.iter().map(|t| place(t.map(|i| i as usize))).collect();
        let closed: HashSet<_> = person.triangles().iter().map(|t| place(t.map(|i| i as usize))).filter(|t| !shown.contains(t)).collect();
        let indices = rest
            .indices
            .chunks_exact(3)
            .filter(|t| !closed.contains(&[0, 1, 2].map(|k| bits(&rest.positions[t[k] as usize]))))
            .flatten()
            .copied()
            .collect();
        Some(FinishedSkin { colours, triangles: indices, source: rest.source })
    }

    /// Tens of milliseconds: use a worker thread.
    #[must_use]
    pub fn new(person: &Person, looks: &FaceParams, strands: usize) -> Option<Self> {
        let looks = &Self::appearance(looks);
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let face = people_face(person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let FinishedSkin { colours, triangles: indices, .. } = Self::finish_skin(person, looks, &skin, &face.skin_triangles)?;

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
        let root = rooted(&skin, &face);
        let mut roots = Vec::new();
        let mut follow = |m: &Shape, at: Vec3| roots.resize(m.positions.len(), root(at));
        let eye_points = front.positions.len();
        follow(&front, Vec3::ZERO);
        let eyes = (face.eyes[0].centre + face.eyes[1].centre) * 0.5;
        let centre = eyes - Vec3::Z * 0.06;
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let normals = vertex_normals(&pos, person.triangles());
        let paint = looks.makeup.for_face(looks);
        for (l, c) in lashes(&paint, &face, &normals, looks.seed)? {
            ribbon(&mut front, &l.points, l.root_width * LASH, l.tip_width, c, centre);
            follow(&front, l.points[0]);
        }
        let brow = paint.brow_paint(brow_colour(looks.hair_colour));
        for l in face_rig().ok()?.brows(&pos, &normals, &paint.brow_params(looks), &face.eyes) {
            ribbon(&mut front, &l.points, l.root_width * 1.5, l.tip_width, brow, centre);
            follow(&front, l.points[0]);
        }
        roots.drain(..eye_points);
        let (hair, fall) = Self::grow_hair(person, looks, strands, &skin, &pos, eyes);
        Some(Self { colours, triangles: indices, face: front, eye_points, roots, globes: face.eyes, hair, fall, creases: CreaseTable::new(person, looks) })
    }

    /// Regrow only the hair for a different viewing distance. Use the same
    /// unmodified `looks` as [`Self::new`] and the midpoint of its resting [`Self::globes`].
    #[must_use]
    pub fn hair_only(person: &Person, looks: &FaceParams, strands: usize, eyes: Vec3) -> Option<(Shape, HairFall)> {
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        Some(Self::grow_hair(person, &Self::appearance(looks), strands, &skin, &pos, eyes))
    }

    fn grow_hair(person: &Person, looks: &FaceParams, strands: usize, skin: &[[f32; 3]], pos: &[Vec3], eyes: Vec3) -> (Shape, HairFall) {
        let centre = eyes - Vec3::Z * 0.06;
        let mut hair = Shape::default();
        let wide = (6_000.0 / strands.max(1) as f32).sqrt();
        // Their own cut, in the colour they wear now.
        let cut = FaceParams { hair_colour: person.outfit.hair_color.into(), ..looks.clone() };
        let mut fall = HairFall::new(centre, pos);
        // A few long hairs of the temples may be combed right across the face.
        let grown = people_hair_styled(person, skin, strands, &cut);
        let off = roughly(&grown, 0.0008 * wide);
        // Every second hair of a head of tight curls, and wider: they cover each other.
        let every = 1 + usize::from(grown.iter().step_by(61).map(|s| fewer(&s.strand.points, off).len()).sum::<usize>() > 2 * POINTS * grown.len().div_ceil(61));
        let wide = wide * (every as f32).sqrt();
        for s in grown.iter().step_by(every).filter(|s| !across(&s.strand.points, eyes)) {
            fall.starts.push(hair.positions.len() as u32);
            lock(&mut hair, s, wide, off, centre);
        }
        fall.starts.push(hair.positions.len() as u32);
        (hair, fall)
    }

    /// `makeup` as a layer of its own, to lay over a bare face that many share:
    /// the skin it colours, to be drawn a little off the face, and the lashes.
    /// Like [`Self::face`] it rides on the skull. `self` is the bare face of `person`
    /// with the same `looks`.
    #[must_use]
    pub fn layer(&self, person: &Person, looks: &FaceParams, makeup: Makeup) -> Option<Layer> {
        let skin = person.pose(&PoseSpec::rest()).ok()?;
        let rest = person.mesh(&skin);
        let looks = FaceParams { makeup, ..looks.clone() };
        let looks = FaceParams { dark_roots: 0.35 * looks.dark_roots, ..looks };
        let (made_up, _) = skin_near(person, &looks, &rest)?;
        let mut to = vec![u32::MAX; made_up.len()];
        let (mut on, mut lies) = (Shape::default(), Vec::new());
        let changed = |i: u32| Vec3::from(made_up[i as usize]).distance(self.colours[i as usize].into()) > 0.002;
        for t in self.triangles.chunks_exact(3).filter(|t| t.iter().any(|i| changed(*i))) {
            for &i in t {
                let k = i as usize;
                if to[k] == u32::MAX {
                    to[k] = on.positions.len() as u32;
                    on.push(rest.positions[k].into(), rest.normals[k].into(), made_up[k].into());
                    lies.push(i);
                }
                on.triangles.push(to[k]);
            }
        }
        let face = people_face(person, &skin, [0.0, person.height_m * 0.93, 6.0]).ok()?;
        let pos: Vec<Vec3> = skin.iter().map(|p| Vec3::from(*p)).collect();
        let centre = (face.eyes[0].centre + face.eyes[1].centre) * 0.5 - Vec3::Z * 0.06;
        let (mut hairs, mut roots, root) = (Shape::default(), Vec::new(), rooted(&skin, &face));
        for (l, c) in lashes(&looks.makeup.for_face(&looks), &face, &vertex_normals(&pos, person.triangles()), looks.seed)? {
            ribbon(&mut hairs, &l.points, l.root_width * LASH, l.tip_width, c, centre);
            roots.resize(hairs.positions.len(), root(l.points[0]));
        }
        Some(Layer { skin: on, on: lies, lashes: hairs, roots })
    }
}

/// Finds the skin vertex near the eyes that is closest to a place.
fn rooted<'a>(skin: &'a [[f32; 3]], face: &PeopleFace) -> impl Fn(Vec3) -> u32 + use<'a> {
    let eyes = face.eyes[0].centre.midpoint(face.eyes[1].centre);
    let near: Vec<u32> = (0..skin.len() as u32).filter(|&v| Vec3::from(skin[v as usize]).distance(eyes) < 0.09).collect();
    move |at| {
        let far = |v: u32| at.distance_squared(skin[v as usize].into());
        near.iter().copied().min_by(|&a, &b| far(a).total_cmp(&far(b))).unwrap_or(0)
    }
}

/// Makeup without the face under it: see [`Finished::layer`].
#[derive(Clone, Debug, Default)]
pub struct Layer {
    pub skin: Shape,
    /// The vertex of [`Person::mesh`] that each point of `skin` lies on.
    pub on: Vec<u32>,
    pub lashes: Shape,
    /// The skin vertex that each point of `lashes` moves with.
    pub roots: Vec<u32>,
}

/// How much wider than they are lashes are drawn, for a screen's few pixels.
const LASH: f32 = 2.3;

/// The lashes of a face with what is on them, and false ones.
fn lashes(paint: &Makeup, face: &PeopleFace, normals: &[Vec3], seed: u32) -> Option<Vec<(HairStrand, Vec3)>> {
    let own = face.hairs[..face.lash_count].to_vec();
    let mut all = paint.lashes(own, Vec3::new(0.012, 0.009, 0.007), seed);
    all.extend(paint.false_lashes(face_rig().ok()?, normals, &face.eyes, seed));
    Some(all)
}

/// Pupil, iris, then the white, darker toward the corners; the upper lid and
/// its lashes shade all of it, or people stare. `out` points from the middle of the eyeball.
#[must_use]
pub fn eye_colour(out: Vec3, g: &EyeGlobe, looks: &FaceParams) -> Vec3 {
    let s = g.radius * out.dot(g.gaze).clamp(-1.0, 1.0).acos();
    let up = ((out.y + 0.1) / 0.5).clamp(0.0, 1.0);
    let lid = 1.0 - 0.6 * up * up * (3.0 - 2.0 * up);
    if s < g.pupil_radius {
        return Vec3::splat(0.01);
    }
    if s < g.iris_radius {
        let rho = (s - g.pupil_radius) / (g.iris_radius - g.pupil_radius);
        return iris_colour(rho, out.y.atan2(out.x), looks.iris, looks.seed) * lid;
    }
    let corner = ((s - g.iris_radius) / (g.radius * 0.9)).clamp(0.0, 1.0);
    Vec3::new(0.36, 0.33, 0.31) * (1.0 - 0.45 * corner) * lid
}

impl Shape {
    /// The strands from point `from` on with no more points than they need to
    /// stay within `off` metres of where they were: which points are left, and
    /// the triangles between them, counted from 0. Long hair gets by with a
    /// fraction of its points.
    #[must_use]
    pub fn plainer(&self, from: usize, off: f32) -> (Vec<u32>, Vec<u32>) {
        let pairs = (self.positions.len() - from) / 2;
        let mid = |i: usize| self.positions[from + 2 * i].midpoint(self.positions[from + 2 * i + 1]);
        let mut goes_on = vec![false; pairs + 1];
        for t in self.triangles.chunks_exact(6).filter(|t| t[0] as usize >= from) {
            goes_on[(t[0] as usize - from) / 2 + 1] = true;
        }
        let (mut points, mut triangles, mut first) = (Vec::new(), Vec::new(), 0);
        while first < pairs {
            let last = (first + 1..=pairs).find(|&i| !goes_on[i]).unwrap_or(pairs) - 1;
            let mut keep = vec![first];
            let mut to = vec![last];
            // Whatever is furthest from the straight way stays.
            while let Some(&b) = to.last() {
                let a = keep[keep.len() - 1];
                let (start, way) = (mid(a), mid(b) - mid(a));
                let far = |i: usize| {
                    let d = mid(i) - start;
                    d.distance(way * (d.dot(way) / way.length_squared().max(1e-12)).clamp(0.0, 1.0))
                };
                match (a + 1..b).map(|i| (i, far(i))).max_by(|a, b| a.1.total_cmp(&b.1)) {
                    Some((i, d)) if d > off => to.push(i),
                    _ => {
                        to.pop();
                        if b > a {
                            keep.push(b);
                        }
                    }
                }
            }
            for (k, i) in keep.iter().enumerate() {
                if k > 0 {
                    let a = points.len() as u32 - 2;
                    triangles.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
                }
                points.extend([0, 1].map(|s| (from + 2 * i + s) as u32));
            }
            first = last + 1;
        }
        (points, triangles)
    }

    fn push(&mut self, position: Vec3, normal: Vec3, colour: Vec3) {
        self.positions.push(position);
        self.normals.push(normal);
        self.colours.push(colour);
    }
}

/// Whether a hair from one temple runs over the brow or the eyes to the other side.
fn across(hair: &[Vec3], eyes: Vec3) -> bool {
    let root = hair.first().map_or(Vec3::ZERO, |p| *p - eyes);
    root.x.abs() > 0.045
        && root.y < 0.05
        && hair.iter().map(|p| *p - eyes).any(|p| p.x * root.x.signum() < -0.01 && p.z > -0.03 && (-0.10..0.065).contains(&p.y))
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

/// On average no more points than this along a hair, or a head of curls costs as much as a town.
const POINTS: usize = 14;

/// How far strips may cut the corners of these hairs: `off`, or more where they curl so much
/// that they would take too many points.
fn roughly(hairs: &[GrownStrand], off: f32) -> f32 {
    let some = || hairs.iter().step_by(1 + hairs.len() / 200);
    [1.0, 1.4, 2.0].map(|k| k * off).into_iter().find(|&off| some().map(|s| fewer(&s.strand.points, off).len()).sum::<usize>() <= POINTS * some().count()).unwrap_or(2.0 * off)
}

/// The points of a strand that its shape needs: straight stretches get few, but
/// never so few that it could not bend with the head.
fn fewer(points: &[Vec3], off: f32) -> Vec<Vec3> {
    let mut out: Vec<Vec3> = points.first().copied().into_iter().collect();
    let mut from = 0;
    while from + 1 < points.len() {
        let a = points[from];
        let fits = |to: usize| {
            let way = points[to] - a;
            way.length() < 0.035 && points[from + 1..to].iter().all(|p| (*p - a).reject_from(way.normalize_or(Vec3::Y)).length() < off)
        };
        let to = (from + 2..points.len()).take_while(|&to| fits(to)).last().unwrap_or(from + 1);
        out.push(points[to]);
        from = to;
    }
    out
}

/// A few hairs side by side as one strip: fine at the root, wide enough to cover
/// in the middle, and running out to a point. Its normals are those of something round.
fn lock(m: &mut Shape, s: &GrownStrand, wide: f32, off: f32, centre: Vec3) {
    let points = fewer(&s.strand.points, off);
    let long: f32 = points.windows(2).map(|w| w[0].distance(w[1])).sum();
    if points.len() < 2 || long < 1e-4 {
        return;
    }
    // Two numbers of its own: how light it is, and how it is turned.
    let h = s.root.dot(Vec3::new(12.9898, 78.233, 37.719)).sin() * 43_758.547;
    let own = [h.rem_euclid(1.0) - 0.5, (h * 7.31).rem_euclid(1.0) - 0.5];
    // Cropped hair is finer, or it looks like curls from afar.
    let most = 0.0021 * wide * (0.35 + 0.65 * smooth01(long / 0.05));
    let first = m.positions.len() as u32;
    let last = points.len() - 1;
    let mut at = 0.0;
    for (i, &p) in points.iter().enumerate() {
        at += if i > 0 { p.distance(points[i - 1]) } else { 0.0 };
        let t = at / long;
        let along = (points[(i + 1).min(last)] - points[i.saturating_sub(1)]).normalize_or(Vec3::NEG_Y);
        // Off the skull above, off the neck below it.
        let mut out = p - centre;
        out.y = out.y.max(0.0);
        let out = out.reject_from(along).normalize_or(along.any_orthonormal_vector());
        let turn = Quat::from_axis_angle(along, own[1] * 0.9);
        let (out, side) = (turn * out, turn * along.cross(out));
        let root = 0.35 + 0.65 * smooth01(at / (0.2 * long).min(0.012));
        let tip = 1.0 - 0.9 * smooth01((t - 0.55) / 0.45);
        let colour = s.colour_at(at) * (1.0 + 0.3 * own[0]) * (0.85 + 0.2 * t);
        for k in [-1.0, 1.0] {
            m.push(p + side * (k * 0.5 * most * root * tip), (out + side * (0.55 * k)).normalize(), colour);
            m.along.push(if long < 0.015 { along * 0.5 } else { along });
        }
        if i > 0 {
            let a = first + 2 * i as u32 - 2;
            m.triangles.extend([a, a + 1, a + 2, a + 2, a + 1, a + 3]);
        }
    }
}

fn smooth01(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face_cast::{cast_member, cast_person};
    use crate::makeup::Style;

    /// No hair crosses the forehead from ear to ear, and hardly any is taken out for it.
    #[test]
    fn no_hair_lies_across_the_face() {
        for name in ["Selene", "Imani", "Hana", "Signe"] {
            let who = cast_member(name).unwrap();
            let (person, looks) = (cast_person(who).unwrap(), who.params());
            let one = Finished::new(&person, &looks, 3000).unwrap();
            let eyes = (one.globes[0].centre + one.globes[1].centre) * 0.5;
            for s in one.fall.starts.windows(2) {
                assert!(!across(&one.hair.positions[s[0] as usize..s[1] as usize], eyes), "{name}");
            }
            let all = people_hair_styled(&person, &person.rest_skin(), 3000, &looks);
            let out = all.iter().filter(|s| across(&s.strand.points, eyes)).count();
            assert!((out as f32) < 0.03 * all.len() as f32, "{name}: {out} of {}", all.len());
        }
    }

    /// Long hair and a jacket: what goes in at the collar does not come out through the back, and
    /// what lies on top stays there.
    #[test]
    fn hair_goes_in_at_the_collar_and_stays_inside() {
        let strand = |x: f32, z: f32| (0..24).flat_map(move |i| [-0.0004, 0.0004].map(|w| Vec3::new(x + w, -0.01 * i as f32, z)));
        // A sheet behind them from 5 cm under the roots on, leaning in; behind it is outside.
        let lean = |y: f32| -0.02 + 0.15 * (-0.05 - y);
        let cloth: Vec<_> = (0..40).flat_map(|i| (0..40).map(move |k| (i as f32 * 0.01 - 0.2, -0.05 - 0.006 * k as f32))).map(|(x, y)| (Vec3::new(x, y, lean(y)), Vec3::new(0.0, -0.15, -1.0).normalize())).collect();
        let mut hair: Vec<Vec3> = strand(0.0, 0.0).chain(strand(0.05, -0.0215)).collect();
        let fall = HairFall { starts: vec![0, 48, 96], ..HairFall::default() };
        assert!(fall.tuck(&mut hair, &cloth));
        let off = |p: Vec3| (p.z - lean(p.y)) * -1.0;
        let inside = &hair[..48];
        assert!(inside.iter().filter(|p| p.y < -0.06).all(|p| off(*p) < 0.0), "{inside:?}");
        let last = hair[47];
        assert!(last.y > -0.20 && hair[40..48].iter().all(|p| *p == last), "the rest of it is out of sight");
        assert!(hair[48..].iter().filter(|p| p.y < -0.06 && p.y > -0.15).all(|p| off(*p) > 0.0), "{:?}", &hair[48..]);
        assert!(!fall.tuck(&mut [Vec3::ZERO; 96], &[]));

        // A hood that hangs 5 cm behind the upper half: nothing comes out from under it.
        let hood: Vec<_> = cloth.iter().filter(|(p, _)| p.y > -0.17).map(|(p, out)| (*p + *out * 0.05, *out)).collect();
        let mut hair: Vec<Vec3> = strand(0.0, 0.0).chain(strand(0.05, -0.0215)).collect();
        assert!(fall.tuck(&mut hair, &[cloth.clone(), hood].concat()));
        assert!(hair.iter().all(|p| p.y > -0.17), "{:?}", &hair[48..]);
        // Nor where it hangs down close on the back.
        let hood: Vec<_> = cloth.iter().filter(|(p, _)| p.y > -0.17).map(|(p, out)| (*p + *out * 0.016, *out)).collect();
        let folded: Vec<_> = hood.iter().map(|(p, out)| (*p, -*out)).collect();
        for hood in [hood, folded] {
            let mut hair: Vec<Vec3> = strand(0.0, 0.0).chain(strand(0.05, -0.0215)).collect();
            assert!(fall.tuck(&mut hair, &[cloth.clone(), hood].concat()));
            assert!(hair.iter().all(|p| p.y > -0.17), "{:?}", &hair[48..]);
        }
    }

    /// Laid over a bare face, makeup covers what it colours and nothing else.
    #[test]
    fn a_layer_of_makeup_lies_on_the_face() {
        let who = cast_member("Selene").unwrap();
        let (person, looks) = (cast_person(who).unwrap(), who.params());
        let bare = Finished::new(&person, &looks, 50).unwrap();
        let top = person.rest_skin().iter().map(|p| p[1]).fold(0.0, f32::max);
        let layer = |name: &str| bare.layer(&person, &looks, Style::named(name).unwrap().on(looks.melanin)).unwrap();
        let (none, light, heavy) = (bare.layer(&person, &looks, Makeup::default()).unwrap(), layer("Barely there"), layer("Smoky"));
        assert!(none.skin.triangles.is_empty());
        assert!(!light.skin.triangles.is_empty() && !heavy.skin.triangles.is_empty());
        for p in light.skin.positions.iter().chain(&heavy.skin.positions) {
            assert!(p.y > top - 0.30 && p.z > -0.05, "makeup at {p}");
        }
        let dark = |l: &Layer| l.skin.colours.iter().map(|c| c.element_sum()).fold(f32::MAX, f32::min);
        assert!(dark(&heavy) < 0.5 * dark(&light));
        // Worn by one person alone it is the same without a layer.
        let own = Finished::new(&person, &FaceParams { makeup: Style::named("Smoky").unwrap().on(looks.melanin), ..looks.clone() }, 50).unwrap();
        assert_ne!(own.colours, bare.colours);
        assert_eq!(own.triangles, bare.triangles);
    }


    /// Calm eyes do not stare: the upper lid covers the top of the iris.
    #[test]
    fn lids_rest_on_the_iris() {
        for who in crate::face_cast::GENNY {
            let person = cast_person(&who).unwrap();
            for g in &Finished::new(&person, &who.params(), 1).unwrap().globes {
                let over = g.centre + g.gaze * g.radius;
                let lid = g.upper_margin.iter().filter(|p| (p.x - over.x).abs() < 0.004).map(|p| p.y - over.y).fold(0.0, f32::max);
                assert!((0.0022..0.0061).contains(&lid) && g.iris_radius > 0.0055, "{}: {lid}", who.name);
            }
        }
    }

    #[test]
    fn plainer_strands_keep_their_shape() {
        let mut s = Shape::default();
        s.push(Vec3::ZERO, Vec3::Y, Vec3::ONE);
        let straight: Vec<Vec3> = (0..40).map(|i| Vec3::new(0.0, 1.0, i as f32 * 0.01)).collect();
        let bent: Vec<Vec3> = (0..60).map(|i| Vec3::new((i as f32 * 0.1).sin() * 0.05, 1.0, i as f32 * 0.01)).collect();
        for p in [&straight, &bent] {
            ribbon(&mut s, p, 0.002, 0.001, Vec3::ONE, Vec3::ZERO);
        }
        let (points, triangles) = s.plainer(1, 0.002);
        let bends = points.len() / 2 - 2;
        assert!((6..20).contains(&bends), "{bends}");
        assert_eq!(triangles.len(), 6 * (1 + bends - 1));
        assert!(triangles.iter().all(|&i| (i as usize) < points.len()));
        // Every old point is near the new line.
        let new: Vec<Vec3> = points[4..4 + 2 * bends].chunks_exact(2).map(|p| s.positions[p[0] as usize].midpoint(s.positions[p[1] as usize])).collect();
        for q in &bent {
            let near = new.windows(2).map(|w| { let d = w[1] - w[0]; q.distance(w[0] + d * ((*q - w[0]).dot(d) / d.length_squared()).clamp(0.0, 1.0)) }).fold(f32::MAX, f32::min);
            assert!(near < 0.0021, "{near}");
        }
    }

    /// Game people wear few, wide hairs: one that lies across the forehead is a
    /// black stroke through the face.
    #[test]
    fn no_hair_crosses_the_face() {
        use crate::haircut::Haircut;
        use crate::scalp_hair::HairStyle;
        let mut bad = Vec::new();
        // A bob with a fringe and curtain layers are meant to fall there.
        let falls = |c: &crate::face_cast::CastMember| matches!(c.hair, HairStyle::Cut(Haircut::FringeBob | Haircut::CurtainLayers));
        for c in crate::face_cast::GENNY.iter().filter(|c| !falls(c)) {
            let person = crate::face_cast::cast_person(c).unwrap();
            let f = Finished::new(&person, &c.params(), FULL_HAIR).unwrap();
            let eye = f.globes[0].centre.midpoint(f.globes[1].centre);
            let across = f.fall.starts.windows(2).filter(|s| {
                f.hair.positions[s[0] as usize..s[1] as usize].iter().any(|p| {
                    let d = *p - eye;
                    d.x.abs() < 0.035 && (0.0..0.045).contains(&d.y) && d.z > -0.02
                })
            });
            bad.push((c.name, across.count()));
        }
        assert!(bad.iter().all(|b| b.1 <= FULL_HAIR / 100), "{bad:?}");
    }

    /// Everybody keeps their own cut and skin: Zuri has a close buzz cut and
    /// deep brown skin, Selene long hair and fair skin.
    #[test]
    fn the_cast_keep_their_own_hair_and_skin() {
        let look = |name: &str| {
            let c = cast_member(name).unwrap();
            let person = cast_person(c).unwrap();
            let one = Finished::new(&person, &c.params(), 1500).unwrap();
            let root = |i: usize| one.hair.positions[one.fall.starts[i] as usize];
            let long = (0..one.fall.starts.len() - 1).map(|i| root(i).distance(one.hair.positions[one.fall.starts[i + 1] as usize - 1])).fold(0.0, f32::max);
            // On the thighs, where nobody has hair, paint or blush.
            let rest = person.mesh(&person.pose(&PoseSpec::rest()).unwrap());
            let thigh: Vec<Vec3> = rest.positions.iter().zip(&one.colours).filter(|(p, _)| (0.58..0.68).contains(&(p[1] / person.height_m * 1.7))).map(|(_, c)| Vec3::from(*c)).collect();
            let skin = thigh.iter().sum::<Vec3>() / thigh.len() as f32;
            // As dark as in Persona's own portraits.
            use crate::face_detail::{RegionSample, SkinLook, skin_albedo};
            let looks = c.params();
            let tone = SkinLook { melanin: looks.melanin, seed: looks.seed, ..SkinLook::default() };
            let own = skin_albedo(Vec3::new(0.0, 120.0, 10.0), &RegionSample::default(), &tone);
            assert!((skin.element_sum() / own.element_sum() - 1.0).abs() < 0.2, "{name}: {skin} for {own}");
            (long, skin.element_sum() / 3.0)
        };
        let [zuri, tunde, selene] = ["Zuri", "Tunde", "Selene"].map(look);
        assert!(zuri.0 < 0.03 && selene.0 > 0.15, "{zuri:?} {selene:?}");
        assert!(zuri.1 < 0.5 * selene.1 && tunde.1 < 0.5 * selene.1, "{zuri:?} {tunde:?} {selene:?}");
    }

    /// With the head bowed, long hair hangs down, no strand gets longer and
    /// none goes through the head.
    #[test]
    fn hair_hangs_from_a_bowed_head() {
        let ball: Vec<Vec3> = (0..4000)
            .map(|i| {
                let (y, a) = (1.0 - (i as f32 + 0.5) / 2000.0, i as f32 * 2.4);
                Vec3::new(a.sin() * (1.0 - y * y).sqrt(), y, a.cos() * (1.0 - y * y).sqrt()) * 0.1
            })
            .collect();
        let mut fall = HairFall::new(Vec3::ZERO, &ball);
        // Down the back of an upright head, 45 cm long.
        let mut hair = Vec::new();
        for i in 0..=30 {
            let long = i as f32 * 0.015;
            let round = (long / 0.103).min(std::f32::consts::FRAC_PI_2);
            let mid = Vec3::new(0.0, round.cos(), -round.sin()) * 0.103 - Vec3::Y * (long - round * 0.103);
            hair.extend([mid - Vec3::X * 0.001, mid + Vec3::X * 0.001]);
        }
        fall.starts = vec![0, hair.len() as u32];
        assert!(fall.hang(&hair, Quat::IDENTITY).is_none());
        for bow in [0.6, 1.2, 1.9] {
            let turn = Quat::from_rotation_x(bow);
            let hung = fall.hang(&hair, turn).unwrap();
            let mid = |h: &[Vec3], i: usize| h[2 * i].midpoint(h[2 * i + 1]);
            for i in 1..=30 {
                let (was, now) = (mid(&hair, i).distance(mid(&hair, i - 1)), mid(&hung, i).distance(mid(&hung, i - 1)));
                assert!((was - now).abs() < 1e-4, "{bow} {i}: {was} {now}");
                assert!(mid(&hung, i).length() > 0.098, "{bow} {i}: in the head");
            }
            let tip = (turn * (mid(&hung, 30) - mid(&hung, 20))).normalize();
            assert!(tip.y < -0.95, "{bow}: hangs {tip}");
        }
    }

    /// How much of the painted scalp has no hair over it, with the head turned
    /// by `turn` from upright: the skin and the hair are laid on a sphere
    /// round the head in cells of about a millimetre.
    fn uncovered(name: &str, strands: usize, turns: &[Quat]) -> Vec<f32> {
        use crate::face_cast::{cast_member, cast_person};
        use crate::people_bridge::people_scalp_styled;
        use foreplay_people::basis::Basis;
        use std::collections::HashMap;
        let c = cast_member(name).unwrap();
        let person = cast_person(c).unwrap();
        let one = Finished::new(&person, &c.params(), strands).unwrap();
        let skin = person.pose(&PoseSpec::rest()).unwrap();
        let middle = one.fall.middle;
        let cell = |p: Vec3| ((p - middle).normalize() * 90.0).round().as_ivec3();
        let paint = people_scalp_styled(&person, &c.params());
        let base = &Basis::builtin().base;
        let painted: Vec<bool> = (0..skin.len()).map(|v| paint.at(Vec3::from(base[v]) * 100.0, 0.5).1 > 0.95).collect();
        let mut head: HashMap<_, f32> = HashMap::new();
        for t in person.triangles().iter().map(|t| t.map(|i| i as usize)).filter(|t| t.iter().all(|&i| painted[i])) {
            let [a, b, c] = t.map(|i| Vec3::from(skin[i]));
            let n = (a.distance(b).max(a.distance(c)) / 0.0006).ceil().max(1.0) as usize;
            for i in 0..=n {
                for j in 0..=n - i {
                    let p = a + (b - a) * (i as f32 / n as f32) + (c - a) * (j as f32 / n as f32);
                    let far = head.entry(cell(p)).or_insert(0.0);
                    *far = far.max(p.distance(middle));
                }
            }
        }
        turns
            .iter()
            .map(|&turn| {
                let hung = one.fall.hang(&one.hair.positions, turn);
                let hair = hung.as_ref().unwrap_or(&one.hair.positions);
                let mut over = HashSet::new();
                for s in one.fall.starts.windows(2) {
                    for i in (s[0] as usize..s[1] as usize - 2).step_by(2) {
                        let n = (hair[i].distance(hair[i + 2]) / 0.0006).ceil().max(1.0) as usize;
                        for k in 0..=n {
                            let x = k as f32 / n as f32;
                            for p in [hair[i].lerp(hair[i + 2], x), hair[i + 1].lerp(hair[i + 3], x)] {
                                let at = cell(p);
                                if head.get(&at).is_some_and(|far| p.distance(middle) > *far) {
                                    over.insert(at);
                                }
                            }
                        }
                    }
                }
                1.0 - over.len() as f32 / head.len() as f32
            })
            .collect()
    }

    /// Hair that hangs still covers the head.
    #[test]
    fn no_bare_patch_when_the_head_is_bowed() {
        let turns = [0.0, 0.12, 0.3, 0.6, 1.1].map(Quat::from_rotation_x);
        for name in ["Selene", "Thalia", "Cyrus"] {
            let bare = uncovered(name, FULL_HAIR, &turns);
            println!("{name} {bare:?}");
            assert!(bare.iter().all(|b| *b < bare[0] + 0.005), "{name}: {bare:?}");
            // Short sides are faded on purpose.
            assert!(name == "Cyrus" || bare[0] < 0.04, "{name}: {bare:?}");
        }
    }
}
