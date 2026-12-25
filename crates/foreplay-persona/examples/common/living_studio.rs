// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! CPU photo studio for living skin: draws a person's [`LivingSkin`] with
//! folds, sweat, goosebumps and veins as relief finer than a millimetre.

#![allow(dead_code)]

use bevy_math::{Mat3, Vec2, Vec3};
use foreplay_people::{LivingSkin, Person, basis::Basis, living::SkinVertex};
use foreplay_persona::face_detail::{RegionSample, SkinLook, fbm, skin_albedo, worley2};
use foreplay_persona::face_space::{EyeGlobe, vertex_normals};
use foreplay_persona::people_bridge::{PeopleFace, face_rig, people_face, people_face_styled, people_hair_styled, people_scalp_styled, people_params};
use foreplay_persona::scalp_hair::{GrownStrand, HairOpacityMap, HairPaint, HAIR_BIAS, brow_colour, shade_hair};
use foreplay_persona::skin_shading::{
    DepthMap, SkinLight, SkinPoint, aces, ambient_occlusion, encode_srgb, ggx, shade_eye, shade_skin,
};
use foreplay_skin::{SkinRegion, look};

#[derive(Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    basis: Mat3,
    /// Focal length over picture height.
    focal: f32,
}

impl Camera {
    /// `tall`: how many metres the picture height covers at the target.
    pub fn look(eye: Vec3, target: Vec3, tall: f32) -> Self {
        let back = (eye - target).normalize();
        let right = Vec3::Y.cross(back).normalize_or(Vec3::X);
        Self {
            eye,
            basis: Mat3::from_cols(right, back.cross(right), back),
            focal: (eye - target).length() / tall,
        }
    }
    fn project(&self, p: Vec3, w: usize, h: usize) -> Option<Vec3> {
        let v = self.basis.transpose() * (p - self.eye);
        let s = self.focal * h as f32 / -v.z;
        (v.z < -0.02).then(|| Vec3::new(w as f32 * 0.5 + v.x * s, h as f32 * 0.5 - v.y * s, -v.z))
    }
}

/// What to paint on the skin.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Paint {
    Skin,
    /// Plain grey, to see shape alone.
    Clay,
    /// A 1 cm grid printed on the skin, to see it slide.
    Grid,
    /// Blue where squeezed, red where stretched.
    Strain,
}

/// One person in one moment, ready to draw.
pub struct Subject<'a> {
    pub person: &'a Person,
    pub living: &'a LivingSkin,
    /// Where the skin is (from `settle`, or the glued body).
    pub skin: Vec<Vec3>,
    /// The skin has folds (false for the glued comparison).
    pub folded: bool,
    pub paint: Paint,
    /// Fitted sportswear: above 0 where cloth covers the rest skin.
    pub cloth: &'a [f32],
    pub cloth_colour: Vec3,
    pub hair_strands: usize,
    /// What the eyes look at; `None` is the camera.
    pub look_at: Option<Vec3>,
    /// A groomed look (brows, iris, lips, flush, hair colour), such as a
    /// cast member's; `None` is the person's natural one.
    pub look: Option<foreplay_persona::face_space::FaceParams>,
}

impl Subject<'_> {
    /// Cloth holds the skin smooth: 0 under it, 1 clear of it.
    fn uncovered(&self, t: [u32; 3], b: Vec3) -> f32 {
        let c: f32 = (0..3).map(|k| self.cloth[t[k] as usize] * b[k]).sum();
        (1.0 - c / 0.01).clamp(0.0, 1.0) * (0.35 - c / 0.03).clamp(0.0, 1.0)
    }
}

struct Fine {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    /// Weights in the parent triangle.
    bary: Vec<Vec3>,
    tris: Vec<[u32; 3]>,
    parent: Vec<u32>,
}

/// Splits every triangle `n` x `n` and rounds it (Phong tessellation).
fn refine(pos: &[Vec3], nrm: &[Vec3], tris: &[[u32; 3]], n: u32, lift: impl Fn(u32, Vec3) -> f32) -> Fine {
    let mut f = Fine {
        pos: Vec::new(),
        nrm: Vec::new(),
        bary: Vec::new(),
        tris: Vec::new(),
        parent: Vec::new(),
    };
    for (ti, t) in tris.iter().enumerate() {
        let (p, m) = (t.map(|v| pos[v as usize]), t.map(|v| nrm[v as usize]));
        let base = f.pos.len() as u32;
        for i in 0..=n {
            for j in 0..=n - i {
                let b = Vec3::new((n - i - j) as f32, i as f32, j as f32) / n as f32;
                let flat = p[0] * b.x + p[1] * b.y + p[2] * b.z;
                let round = (0..3).map(|k| (flat - m[k] * (flat - p[k]).dot(m[k])) * b[k]).sum::<Vec3>();
                let nn = (m[0] * b.x + m[1] * b.y + m[2] * b.z).normalize_or(Vec3::Y);
                f.pos.push(flat.lerp(round, 0.75) + nn * lift(ti as u32, b));
                f.nrm.push(nn);
                f.bary.push(b);
            }
        }
        let row = |i: u32| base + i * (n + 1) - i * (i.max(1) - 1) / 2;
        for i in 0..n {
            for j in 0..n - i {
                let (a, c) = (row(i) + j, row(i + 1) + j);
                f.tris.push([a, c, a + 1]);
                f.parent.push(ti as u32);
                if j + 1 < n - i {
                    f.tris.push([a + 1, c, c + 1]);
                    f.parent.push(ti as u32);
                }
            }
        }
    }
    f
}

#[derive(Clone, Copy)]
struct Hit {
    z: f32,
    /// 0 nothing, 1 skin, 2 + k eye k.
    kind: u16,
    tri: u32,
    b: Vec3,
}

fn raster(g: &mut [Hit], w: usize, y0: usize, y1: usize, pr: &[Option<Vec3>], tris: &[[u32; 3]], kind: u16) {
    for (ti, t) in tris.iter().enumerate() {
        let [Some(a), Some(b), Some(c)] = t.map(|v| pr[v as usize]) else {
            continue;
        };
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        // Back faces are skipped: skin is closed.
        if kind == 1 && area >= 0.0 || area.abs() < 1e-9 {
            continue;
        }
        let lo = a.min(b).min(c).floor().max(Vec3::ZERO);
        let hi = a.max(b).max(c).ceil();
        if hi.x < 0.0 || hi.y < y0 as f32 {
            continue;
        }
        let (maxx, maxy) = ((hi.x as usize).min(w - 1), (hi.y as usize).min(y1 - 1));
        for y in (lo.y as usize).max(y0)..=maxy {
            for x in lo.x as usize..=maxx {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
                let w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let i = Vec3::new(w0 / a.z, w1 / b.z, w2 / c.z);
                let s = i.element_sum();
                let hit = &mut g[(y - y0) * w + x];
                if 1.0 / s < hit.z {
                    *hit = Hit {
                        z: 1.0 / s,
                        kind,
                        tri: ti as u32,
                        b: i / s,
                    };
                }
            }
        }
    }
}

/// Softboxes and walls, for the reflections that make wet skin look wet.
fn room(d: Vec3) -> Vec3 {
    let panel = |c: Vec3, across: f32, up: f32, glow: Vec3| {
        let f = d.dot(c);
        if f <= 0.0 {
            return Vec3::ZERO;
        }
        let x = Vec3::Y.cross(c).normalize();
        let y = c.cross(x);
        let (u, v) = (d.dot(x) / f / across, d.dot(y) / f / up);
        let edge = |t: f32| (1.0 - (t.abs() - 0.8).max(0.0) / 0.25).clamp(0.0, 1.0);
        glow * edge(u) * edge(v)
    };
    let wall = Vec3::new(0.10, 0.10, 0.11).lerp(Vec3::new(0.24, 0.25, 0.28), 0.5 + 0.5 * d.y);
    wall + panel(Vec3::new(-0.62, 0.5, 0.6).normalize(), 0.45, 0.65, Vec3::new(5.2, 5.0, 4.7))
        + panel(Vec3::new(0.85, 0.15, 0.5).normalize(), 0.18, 0.8, Vec3::new(1.3, 1.45, 1.75))
        + panel(Vec3::new(0.6, 0.35, -0.72).normalize(), 0.3, 0.8, Vec3::new(3.4, 3.1, 2.8))
}

pub fn studio_lights() -> Vec<SkinLight> {
    let l = |d: Vec3, c: Vec3, soft| SkinLight {
        dir: d.normalize(),
        colour: c,
        soft,
        shadow: None,
    };
    vec![
        l(Vec3::new(-0.62, 0.55, 0.55), Vec3::new(1.0, 0.97, 0.92) * 1.35, 3),
        l(Vec3::new(0.85, 0.15, 0.5), Vec3::new(0.78, 0.86, 1.0) * 0.28, 3),
        l(Vec3::new(0.6, 0.35, -0.72), Vec3::new(1.0, 0.92, 0.84) * 0.75, 2),
    ]
}

pub struct Shot {
    pub width: usize,
    pub height: usize,
    pub camera: Camera,
    /// Samples per pixel along each side.
    pub samples: usize,
    /// Triangle splits per side.
    pub split: u32,
    /// Picture brightness.
    pub exposure: f32,
    /// Turns the lights about the person, radians, so that they can go with
    /// the camera.
    pub light_yaw: f32,
}

struct Mats<'a> {
    s: &'a Subject<'a>,
    look: Vec<SkinVertex>,
    skin_look: SkinLook,
    faces: &'static foreplay_persona::face_space::FaceRegions,
    mean: &'static [[f32; 3]],
    seed: u32,
    hair: HairPaint,
}

impl Mats<'_> {
    /// Relief of skin alone and of water on it, at weights `b` of triangle `t`.
    fn relief(&self, t: [u32; 3], b: Vec3, v: &SkinVertex, crease: f32, fine: f32) -> (f32, look::Beads, look::VeinHere) {
        let m = &self.s.living.mesh;
        let p = (0..3).map(|k| Vec3::from(m.rest[t[k] as usize]) * b[k]).sum::<Vec3>();
        let a = p.to_array();
        let mut h = 0.0;
        if self.s.folded {
            h += self.s.living.folds.relief(m, t, b.to_array(), a).height * self.s.uncovered(t, b);
        }
        // Skin's own net of fine furrows, and soft unevenness.
        let fine = fine * (1.0 - ((v.water - 4.0) / 40.0).clamp(0.0, 0.8));
        if fine > 0.0 {
            let q = p * 100.0;
            let (f1, f2) = worley2(q / 0.11, self.seed ^ 0x3c3c);
            h -= 0.000_035 * fine * (1.0 - (f2 - f1) / 0.16).max(0.0);
            h += fbm(q * 3.0, 3, self.seed ^ 0x6b1d) * 0.000_05;
        }
        h += look::goosebumps(a, v.goose, self.seed);
        let vein = self.s.living.veins.at(a, v.veins, crease);
        h += vein.height;
        (h, look::beads(a, v.water, self.seed), vein)
    }
}

/// What cloth is like at one spot, from whoever wove it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Woven {
    pub albedo: Vec3,
    /// How the relief rises along the weft and the warp, m per m.
    pub slope: Vec2,
    pub rough: f32,
    /// Fuzz that catches light from the side.
    pub sheen: f32,
    /// Share of the light that comes through.
    pub through: f32,
    /// How open to the sky.
    pub open: f32,
    /// Smooth threads that float along the warp shine across them, as satin does.
    pub shine: f32,
    /// How much is air: holes, nets, wide stitches.
    pub air: f32,
    /// Bare metal, 0 to 1.
    pub metal: f32,
    /// Standing pile, brushed down the warp, and the number of the piece.
    pub pile: Option<(matsynth::pile::Pile, u32)>,
}

/// Cloth worn over the skin.
pub struct Garb<'a> {
    pub at: &'a [Vec3],
    pub tris: &'a [[u32; 3]],
    /// Where the corners lie on the flat cloth, metres.
    pub flat: &'a [[Vec2; 3]],
    /// Triangle, weights in it, width of a pixel there.
    pub look: &'a (dyn Fn(usize, Vec3, f32) -> Woven + Sync),
    /// One can see through it, in places at least. Casts no shadow then.
    pub sheer: bool,
}

const GARB: u16 = 16;

fn garb_pixel(g: &Garb, f: &Fine, hit: &Hit, cam: &Camera, lights: &[SkinLight], ao: &[f32], px: f32) -> (Vec3, f32) {
    let (c, w) = garb_light(g, f, hit, cam, lights, ao, px);
    (c, 1.0 - w)
}

fn garb_light(g: &Garb, f: &Fine, hit: &Hit, cam: &Camera, lights: &[SkinLight], ao: &[f32], px: f32) -> (Vec3, f32) {
    let ft = f.tris[hit.tri as usize];
    let ti = f.parent[hit.tri as usize] as usize;
    let (t, q) = (g.tris[ti], g.flat[ti]);
    let mix = |a: &[Vec3]| (0..3).map(|k| a[ft[k] as usize] * hit.b[k]).sum::<Vec3>();
    let (p, b, n) = (mix(&f.pos), mix(&f.bary), mix(&f.nrm).normalize_or(Vec3::Y));
    let v = (cam.eye - p).normalize();
    let w = (g.look)(ti, b, px);
    if w.air >= 1.0 {
        return (Vec3::ZERO, 1.0);
    }
    // Directions of weft and warp on the worn cloth.
    let (e1, e2) = (g.at[t[1] as usize] - g.at[t[0] as usize], g.at[t[2] as usize] - g.at[t[0] as usize]);
    let (q1, q2) = (q[1] - q[0], q[2] - q[0]);
    let det = q1.perp_dot(q2);
    let weft = ((e1 * q2.y - e2 * q1.y) / det).normalize_or(Vec3::X);
    let warp = ((e2 * q1.x - e1 * q2.x) / det).normalize_or(Vec3::Y);
    // The inside is seen too, with its own side up.
    let side = if n.dot(v) < 0.0 { -1.0 } else { 1.0 };
    let n = n * side;
    let nd = (n - (weft * w.slope.x + warp * w.slope.y) * side).normalize_or(n);
    let ao = (0..3).map(|k| ao[t[k] as usize] * b[k]).sum::<f32>();
    if let Some((pile, seed)) = w.pile {
        let at = [q[0] * b.x + q[1] * b.y + q[2] * b.z].map(|u| [u.x, u.y, 0.0])[0];
        let stand = matsynth::pile::stand(&pile, at, [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], seed, px);
        let way = (weft * stand.way[0] + warp * stand.way[1] + nd * stand.way[2]).normalize_or(n).to_array();
        let dye = (w.albedo * stand.tone).to_array();
        let send = |l: Vec3| Vec3::from(matsynth::pile::glance(&pile, dye, way, nd.to_array(), v.to_array(), l.to_array()));
        let mut c = Vec3::ZERO;
        for l in lights {
            let (sharp, wide) = l.visibility(p, n);
            c += l.colour * send(l.dir) * (std::f32::consts::PI * (sharp * 0.6 + wide * 0.4));
        }
        // the room, from a few sides
        let round = [Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.8, 0.0, 0.6), Vec3::new(-0.8, 0.0, 0.6), Vec3::new(0.0, 0.8, 0.6), Vec3::new(0.0, -0.8, 0.6)];
        for r in round {
            let d = (weft * r.x + warp * r.y + nd * r.z).normalize_or(nd);
            c += room_soft(d) * send(d) * (std::f32::consts::PI / round.len() as f32 / d.dot(nd).max(0.3) * ao);
        }
        return (c * (0.35 + 0.65 * w.open), w.air);
    }
    let mut c = Vec3::ZERO;
    for l in lights {
        let (sharp, wide) = l.visibility(p, n);
        let nl = nd.dot(l.dir) * n.dot(l.dir).clamp(0.0, 0.08) / 0.08;
        c += l.colour * w.albedo * (nl.max(0.0) * (sharp * 0.6 + wide * 0.4));
        // Light through the threads takes their colour twice.
        c += l.colour * w.albedo * w.albedo.powf(0.5) * (w.through * (-n.dot(l.dir)).max(0.0) * wide);
        c += l.colour * (0.4 * ggx(nd, v, l.dir, w.rough, 0.04) * sharp);
        let edge = (1.0 - n.dot(v).abs()).powi(3);
        c += l.colour * w.albedo.powf(0.6) * (w.sheen * edge * (0.3 + 0.7 * n.dot(l.dir)).max(0.0) * wide);
    }
    if w.shine > 0.0 {
        // A round thread mirrors every light that lies in the cone about it.
        let along = (warp - nd * warp.dot(nd)).normalize_or(warp);
        let tint = w.albedo.powf(0.45) * w.shine;
        for l in lights {
            let h = (v + l.dir).normalize();
            let lobe = |wide: f32| (-(h.dot(along) / wide).powi(2)).exp() * h.dot(nd).max(0.0).powi(6);
            c += l.colour * tint * (nd.dot(l.dir).max(0.0) * l.visibility(p, n).0 * (0.75 * lobe(0.09) + 0.28 * lobe(0.28)));
        }
        let across = along.cross(nd);
        let sky = [-0.5, 0.0, 0.5].map(|a: f32| { let m = (nd + across * a).normalize(); room_soft(m * (2.0 * m.dot(v)) - v) }).iter().sum::<Vec3>() / 3.0;
        c += sky * tint * (0.28 * ao);
    }
    let c = (c + room_soft(nd) * w.albedo * ao) * (0.35 + 0.65 * w.open);
    if w.metal > 0.0 {
        let to = nd * (2.0 * nd.dot(v)) - v;
        let mut m = room(to).lerp(room_soft(to), (1.25 * w.rough).clamp(0.0, 0.92)) * ao;
        for l in lights {
            m += l.colour * (ggx(nd, v, l.dir, w.rough, 0.9) * l.visibility(p, n).0);
        }
        return (c.lerp(m * w.albedo.max(Vec3::splat(0.04)), w.metal), w.air);
    }
    (c, w.air)
}

/// Takes the picture: linear light per pixel.
pub fn shoot(s: &Subject, shot: &Shot) -> Vec<u8> {
    shoot_dressed(s, shot, &[])
}

/// The same, with clothes on.
pub fn shoot_dressed(s: &Subject, shot: &Shot, garb: &[Garb]) -> Vec<u8> {
    shoot_set(s, shot, garb, &Set::up(s, shot, garb, None, true))
}

/// Everything about a [`Subject`] in clothes that is the same from every side, so that
/// turning them round costs little. Eyes that look at the camera keep looking there.
pub struct Set {
    face: PeopleFace,
    fine: Fine,
    worn: Vec<Fine>,
    /// Light from all round, skin first, and where each garment begins in it.
    ao: Vec<f32>,
    first: Vec<usize>,
    params: foreplay_persona::face_space::FaceParams,
    pub hair: std::sync::Arc<Vec<GrownStrand>>,
    /// The middle of them all, and how far they reach.
    round: (Vec3, f32),
    /// Finished shadows, or quick ones.
    sharp: bool,
}

impl Set {
    /// `hair` as it was before, if it is known to lie the same.
    pub fn up(s: &Subject, shot: &Shot, garb: &[Garb], hair: Option<std::sync::Arc<Vec<GrownStrand>>>, sharp: bool) -> Self {
        let skin: Vec<[f32; 3]> = s.skin.iter().map(|p| p.to_array()).collect();
        let look_at = s.look_at.unwrap_or(shot.camera.eye).to_array();
        let face: PeopleFace = match &s.look {
            Some(p) => people_face_styled(s.person, &skin, look_at, p),
            None => people_face(s.person, &skin, look_at),
        }
        .expect("face");
        let tris = &face.skin_triangles;
        let nrm = vertex_normals(&s.skin, &s.living.mesh.triangles);
        let mesh = &s.living.mesh;
        let bulk = s.folded;
        let fine = refine(&s.skin, &nrm, tris, shot.split, |ti, b| {
            if !bulk {
                return 0.0;
            }
            let t = tris[ti as usize];
            let p = (0..3).map(|k| Vec3::from(mesh.rest[t[k] as usize]) * b[k]).sum::<Vec3>();
            s.living.folds.relief(mesh, t, b.to_array(), p.to_array()).height * s.uncovered(t, b)
        });
        let normals: Vec<Vec<Vec3>> = garb.iter().map(|g| vertex_normals(g.at, g.tris)).collect();
        let worn: Vec<Fine> = garb.iter().zip(&normals).map(|(g, n)| refine(g.at, n, g.tris, if g.tris.len() > 60_000 { 2 } else { 3 }, |_, _| 0.0)).collect();
        let (lo, hi) = s.skin.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p)));
        let (mid, half) = ((lo + hi) * 0.5, (hi - lo).max_element() * 0.56);
        let (mut all, mut all_n, mut all_t) = (s.skin.clone(), nrm, tris.clone());
        let mut first = vec![];
        for (g, n) in garb.iter().zip(&normals) {
            let k = all.len() as u32;
            first.push(k as usize);
            all.extend(g.at);
            all_n.extend(n);
            // light comes through a net
            if !g.sheer {
                all_t.extend(g.tris.iter().map(|t| t.map(|i| i + k)));
            }
        }
        let (rays, res) = if sharp { (40, 1024) } else { (14, 512) };
        let ao = ambient_occlusion(&all, &all_n, &all_t, mid, half, &vec![true; all.len()], rays, res);
        let params = s.look.clone().unwrap_or_else(|| people_params(s.person));
        let hair = hair.unwrap_or_else(|| {
            std::sync::Arc::new(if s.hair_strands > 0 { people_hair_styled(s.person, &skin, s.hair_strands, &params) } else { Vec::new() })
        });
        Self { face, fine, worn, ao, first, params, hair, round: (mid, half), sharp }
    }
}

/// `s` in `garb` as [`Set::up`] has them.
pub fn shoot_set(s: &Subject, shot: &Shot, garb: &[Garb], set: &Set) -> Vec<u8> {
    let (w, h) = (shot.width * shot.samples, shot.height * shot.samples);
    let cam = shot.camera;
    let Set { face, fine, worn, ao, first, params, hair, round: (mid, half), sharp } = set;
    let tris = &face.skin_triangles;
    // Lights and shade.
    let res = if *sharp { 3072 } else { 1536 };
    let mut lights = studio_lights();
    std::thread::scope(|sc| {
        for l in &mut lights {
            sc.spawn(|| {
                l.dir = bevy_math::Quat::from_rotation_y(shot.light_yaw) * l.dir;
                let mut map = DepthMap::build(&s.skin, tris, l.dir, *mid, *half, res);
                worn.iter().zip(garb).filter(|(_, g)| !g.sheer).for_each(|(f, _)| map.raster(&f.pos, &f.tris));
                l.shadow = Some(map);
            });
        }
    });
    // How much light the hair lets through, from the main light and from above.
    let hair_shade = (!hair.is_empty()).then(|| {
        let crown = (face.eyes[0].centre + face.eyes[1].centre) * 0.5 - Vec3::new(0.0, 0.1, 0.06);
        let (half, k) = (0.4, 100_000.0 / hair.len() as f32);
        let dense = |res: usize| 0.000_07 * 1.5 * k * res as f32 / (2.0 * half);
        let map = |d: Vec3, res: usize| HairOpacityMap::build(hair, d, crown, half, res, dense(res));
        let less = if *sharp { 1 } else { 2 };
        std::thread::scope(|sc| {
            let key = sc.spawn(|| map(lights[0].dir, 1024 / less));
            let sky = map(Vec3::new(0.15, 1.0, 0.35).normalize(), 512 / less);
            [key.join().expect("shade"), sky]
        })
    });
    let mats = Mats {
        s,
        look: s.living.look(),
        skin_look: SkinLook {
            age_years: s.living.vitals.who.age_years,
            sex_spectrum: params.sex_spectrum,
            melanin: params.melanin,
            seed: params.seed,
            flush: params.flush,
            lip_colour: params.lip_colour,
            bare: 1.0,
            uneven: params.uneven,
            makeup: params.makeup.for_face(&params),
            ..SkinLook::default()
        },
        faces: &face_rig().expect("face rig").regions,
        mean: &Basis::builtin().base,
        seed: params.seed,
        hair: people_scalp_styled(s.person, params),
    };
    let pr: Vec<_> = fine.pos.iter().map(|&p| cam.project(p, w, h)).collect();
    let eyes: Vec<(Vec<Option<Vec3>>, Vec<[u32; 3]>)> = face
        .eyes
        .iter()
        .map(|e| {
            (
                e.positions.iter().map(|&p| cam.project(p, w, h)).collect(),
                e.indices.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            )
        })
        .collect();
    let worn_pr: Vec<Vec<_>> = worn.iter().map(|f| f.pos.iter().map(|&p| cam.project(p, w, h)).collect()).collect();
    let band = h.div_ceil(16);
    let mut img = vec![Vec3::ZERO; w * h];
    let mut hits = vec![
        Hit {
            z: f32::INFINITY,
            kind: 0,
            tri: 0,
            b: Vec3::ZERO
        };
        w * h
    ];
    let jobs = std::sync::Mutex::new(img.chunks_mut(band * w).zip(hits.chunks_mut(band * w)).enumerate());
    std::thread::scope(|sc| {
        for _ in 0..std::thread::available_parallelism().map_or(4, usize::from) {
            sc.spawn(|| {
                loop {
                    let Some((k, (px, g))) = jobs.lock().expect("jobs").next() else {
                        break;
                    };
                    let y0 = k * band;
                    let y1 = (y0 + band).min(h);
                    raster(g, w, y0, y1, &pr, &fine.tris, 1);
                    for (k, (p, t)) in eyes.iter().enumerate() {
                        raster(g, w, y0, y1, p, t, 2 + k as u16);
                    }
                    for (k, (f, p)) in worn.iter().zip(&worn_pr).enumerate() {
                        if !garb[k].sheer {
                            raster(g, w, y0, y1, p, &f.tris, GARB + k as u16);
                        }
                    }
                    // What one sees through lies in front, a layer to each piece.
                    let mut over = Vec::new();
                    for (k, (f, p)) in worn.iter().zip(&worn_pr).enumerate() {
                        if garb[k].sheer {
                            let mut own: Vec<Hit> = g.iter().map(|h| Hit { kind: 0, ..*h }).collect();
                            raster(&mut own, w, y0, y1, p, &f.tris, GARB + k as u16);
                            over.push(own);
                        }
                    }
                    for (i, (c, hit)) in px.iter_mut().zip(g.iter()).enumerate() {
                        let (x, y) = (i % w, y0 + i / w);
                        *c = match hit.kind {
                            0 => backdrop(x as f32 / w as f32, y as f32 / h as f32),
                            1 => {
                                let c = skin_pixel(&mats, fine, tris, hit, &cam, &lights, ao, hit.z / (cam.focal * h as f32));
                                let p = (0..3).map(|k| fine.pos[fine.tris[hit.tri as usize][k] as usize] * hit.b[k]).sum::<Vec3>();
                                let [key, sky] = hair_shade.as_ref().map_or([1.0; 2], |m| [m[0].soft_transmittance(p, 0.35), m[1].soft_transmittance(p, 0.6)]);
                                c * (0.25 + 0.5 * key + 0.25 * sky)
                            }
                            k if k >= GARB => {
                                let k = (k - GARB) as usize;
                                garb_pixel(&garb[k], &worn[k], hit, &cam, &lights, &ao[first[k]..], hit.z / (cam.focal * h as f32)).0
                            }
                            k => eye_pixel(&face.eyes[k as usize - 2], &eyes[k as usize - 2].1, hit, &cam, &lights, params),
                        };
                        let mut front: Vec<Hit> = over.iter().map(|o| o[i]).filter(|h| h.kind != 0).collect();
                        front.sort_by(|a, b| b.z.total_cmp(&a.z));
                        for hit in front {
                            let k = (hit.kind - GARB) as usize;
                            let (own, cover) = garb_pixel(&garb[k], &worn[k], &hit, &cam, &lights, &ao[first[k]..], hit.z / (cam.focal * h as f32));
                            // what lies under a net is a little in its shade
                            *c = (*c * (0.80 + 0.20 * (1.0 - cover))).lerp(own, cover);
                        }
                    }
                }
            });
        }
    });
    let hairs = face.hairs.iter().enumerate().map(|(i, st)| {
        let c = if i < face.lash_count { Vec3::splat(0.012) } else { brow_colour(params.hair_colour) };
        (&st.points[..], st.root_width, st.tip_width, c)
    });
    // The hair furthest away first; brows and lashes lie over it.
    let mut order: Vec<(f32, u32, u32)> = Vec::new();
    for (i, g) in hair.iter().enumerate() {
        for (k, p) in g.strand.points.windows(2).enumerate() {
            order.push(((p[0] + p[1]).distance_squared(cam.eye * 2.0), i as u32, k as u32));
        }
    }
    order.sort_by(|a, b| b.0.total_cmp(&a.0));
    // What each piece looks like, then all of them in bands down the picture.
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let light = (&cam, &lights[..], (w, h));
    let shaded = |list: &[(f32, u32, u32)]| -> Vec<Option<Shaded>> {
        list.iter()
            .map(|&(_, i, k)| {
                let g = &hair[i as usize];
                let (pts, k) = (&g.strand.points, k as usize);
                // Real dye is never as pure as a light bulb.
                let c = g.colour_at(pts[k].distance(pts[0]));
                let c = c.lerp(Vec3::splat(c.element_sum() / 3.0), 0.12) * 0.5;
                // No two hairs lie quite alike, which breaks up the shine.
                let twist = (Vec3::new(rand(i * 3), rand(i * 3 + 1), rand(i * 3 + 2)) - 0.5) * 0.22;
                hair_piece(light, hair_shade.as_ref(), pts, k, [g.strand.root_width, g.strand.tip_width], c, twist)
            })
            .collect()
    };
    let mut pieces: Vec<Option<Shaded>> = std::thread::scope(|sc| {
        let jobs: Vec<_> = order.chunks(order.len().div_ceil(threads).max(1)).map(|c| sc.spawn(|| shaded(c))).collect();
        jobs.into_iter().flat_map(|j| j.join().expect("hair")).collect()
    });
    for (pts, wide, thin, c) in hairs {
        pieces.extend((0..pts.len().saturating_sub(1)).map(|k| hair_piece(light, None, pts, k, [wide, thin], c, Vec3::ZERO)));
    }
    let jobs = std::sync::Mutex::new(img.chunks_mut(band * w).zip(hits.chunks(band * w)).enumerate());
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                loop {
                    let Some((k, (px, g))) = jobs.lock().expect("jobs").next() else {
                        break;
                    };
                    pieces.iter().flatten().for_each(|p| p.draw(px, g, w, k * band));
                }
            });
        }
    });
    let n = shot.samples;
    let mut out = Vec::with_capacity(shot.width * shot.height * 3);
    for y in 0..shot.height {
        for x in 0..shot.width {
            let mut c = Vec3::ZERO;
            for sy in 0..n {
                for sx in 0..n {
                    // Tone map first, so a glint does not swallow its pixel.
                    c += aces(img[(y * n + sy) * w + x * n + sx] * shot.exposure);
                }
            }
            c /= (n * n) as f32;
            out.extend([encode_srgb(c.x), encode_srgb(c.y), encode_srgb(c.z)]);
        }
    }
    out
}

fn backdrop(x: f32, y: f32) -> Vec3 {
    let r = ((x - 0.5).powi(2) + (y - 0.45).powi(2)).sqrt();
    Vec3::new(0.075, 0.085, 0.11) * (1.25 - r).max(0.3)
}

fn eye_pixel(e: &EyeGlobe, tris: &[[u32; 3]], hit: &Hit, cam: &Camera, lights: &[SkinLight], params: &foreplay_persona::face_space::FaceParams) -> Vec3 {
    let t = tris[hit.tri as usize];
    let p = (0..3).map(|k| e.positions[t[k] as usize] * hit.b[k]).sum::<Vec3>();
    let v = (cam.eye - p).normalize();
    shade_eye(e, p, v, lights, foreplay_persona::skin_shading::studio_sky, params.iris, params.seed)
}

#[allow(clippy::too_many_arguments)]
fn skin_pixel(m: &Mats, fine: &Fine, tris: &[[u32; 3]], hit: &Hit, cam: &Camera, lights: &[SkinLight], ao: &[f32], px: f32) -> Vec3 {
    let ft = fine.tris[hit.tri as usize];
    let t = tris[fine.parent[hit.tri as usize] as usize];
    let mix3 = |f: &[Vec3]| (0..3).map(|k| f[ft[k] as usize] * hit.b[k]).sum::<Vec3>();
    let (p, b) = (mix3(&fine.pos), mix3(&fine.bary));
    let n = mix3(&fine.nrm).normalize_or(Vec3::Y);
    let v = (cam.eye - p).normalize();
    let at = |f: &dyn Fn(usize) -> f32| (0..3).map(|k| f(t[k] as usize) * b[k]).sum::<f32>();
    let s = m.s;
    let rest = |b: Vec3| (0..3).map(|k| Vec3::from(s.living.mesh.rest[t[k] as usize]) * b[k]).sum::<Vec3>();
    let ao = at(&|i| ao[i]);
    let cloth = at(&|i| s.cloth[i]);
    let covered = cloth > 0.0;
    let here = SkinVertex {
        flush: at(&|i| m.look[i].flush),
        nip: at(&|i| m.look[i].nip),
        water: at(&|i| m.look[i].water),
        goose: at(&|i| m.look[i].goose),
        veins: at(&|i| m.look[i].veins),
    };
    let fat = 0.35 * s.person.recipe.body_fat.max(0.04).powi(2) * 0.09;
    // Fine relief fades out where a pixel is bigger than it.
    let detail = if covered { 0.0 } else { (1.6 - px / 0.0005).clamp(0.0, 1.0) };
    let r0 = rest(b);
    let (h0, w0, vein) = m.relief(t, b, &here, fat, detail);
    // Slopes: two steps along the rest skin, carried to the posed skin.
    let corner = t.map(|i| Vec3::from(s.living.mesh.rest[i as usize]));
    let now = t.map(|i| s.skin[i as usize]);
    let (e1, e2) = (corner[1] - corner[0], corner[2] - corner[0]);
    let (f1, f2) = (now[1] - now[0], now[2] - now[0]);
    let step = (0.6 * px).clamp(0.000_05, 0.0015);
    let (s1, s2) = (step / e1.length().max(1e-6), step / e2.length().max(1e-6));
    let (h1, w1, _) = m.relief(t, b + Vec3::new(-s1, s1, 0.0), &here, fat, detail);
    let (h2, w2, _) = m.relief(t, b + Vec3::new(-s2, 0.0, s2), &here, fat, detail);
    let (g1, g2) = (f1 * s1, f2 * s2);
    let nf = g1.cross(g2);
    let det = nf.length_squared().max(1e-24);
    let tilt = |d1: f32, d2: f32| (g2.cross(nf) * d1 + nf.cross(g1) * d2) / det;
    let bend = |g: Vec3, most: f32| {
        let l = g.length();
        (n - g * (most / (most + l))).normalize_or(n)
    };
    let nd = bend(tilt(h1 - h0, h2 - h0), 2.5);
    let strain = |i: usize| s.living.strain[i];
    let most = if s.folded { at(&|i| strain(i).most) } else { 1.0 };
    let least = if s.folded { at(&|i| strain(i).least) } else { 1.0 };
    let q = Vec3::from((0..3).fold([0.0; 3], |a, k| {
        let r = m.mean[t[k] as usize];
        [0, 1, 2].map(|j| a[j] + r[j] * b[k] * 100.0)
    }));
    if covered {
        // Sweat darkens cloth.
        let wet = ((here.water - 8.0) / 60.0).clamp(0.0, 1.0);
        let edge = (cloth / 0.004).clamp(0.0, 1.0);
        let c = s.cloth_colour * (1.0 - 0.5 * wet) * (0.55 + 0.45 * edge);
        let knit = 1.0 + 0.10 * ((r0.y * 5200.0).sin() * (r0.x * 5200.0).sin()) * (1.0 - px / 0.0006).max(0.0);
        let pt = SkinPoint { p, n, nd: n, albedo: c * knit, roughness: 0.75 - 0.2 * wet, ao, cavity: 0.0, thin: 0.0, pearl: Vec3::ZERO, tilt: Vec3::ZERO };
        return shade_skin(&pt, v, lights, |n| room_soft(n));
    }
    match s.paint {
        Paint::Grid | Paint::Clay | Paint::Strain => {
            let mut c = Vec3::splat(0.42);
            if s.paint == Paint::Grid {
                c = grid(r0, px);
            } else if s.paint == Paint::Strain {
                let cold = ((1.0 - least) / 0.35).clamp(0.0, 1.0);
                let hot = ((most - 1.0) / 0.35).clamp(0.0, 1.0);
                c = Vec3::splat(0.55).lerp(Vec3::new(0.03, 0.18, 0.9), cold).lerp(Vec3::new(0.9, 0.08, 0.03), hot * (1.0 - 0.6 * cold));
            }
            let pt = SkinPoint { p, n, nd, albedo: c, roughness: 0.55, ao, cavity: 0.0, thin: 0.0, pearl: Vec3::ZERO, tilt: Vec3::ZERO };
            return shade_skin(&pt, v, lights, |n| room_soft(n));
        }
        Paint::Skin => {}
    }
    let f = m.faces;
    let r = RegionSample {
        lips: at(&|i| f.lips[i]),
        lids: at(&|i| f.lids[i]),
        nose: at(&|i| f.nose[i]),
        cheeks: at(&|i| f.cheeks[i]),
        forehead: at(&|i| f.forehead[i]),
        beard: at(&|i| f.beard[i]),
        ears: at(&|i| f.ears[i]),
        face: at(&|i| f.face[i]),
    };
    // Flushing is never even: it comes in blotches.
    let blotch = 1.0 + 0.55 * fbm(q * 0.28, 3, m.seed ^ 0xb107) + 0.25 * fbm(q * 1.3, 2, m.seed ^ 0xb108);
    let mut skin_look = m.skin_look;
    let trough = if s.folded && !covered { s.living.folds.relief(&s.living.mesh, t, b.to_array(), r0.to_array()).crease } else { 0.0 };
    let blanch = (most - 1.06).clamp(0.0, 0.25) * 2.0;
    let crowd = (1.0 - least - 0.05).clamp(0.0, 0.3) * 1.4;
    let raw = here.nip * (0.3 + 1.6 * r.nose + 1.2 * r.ears + 0.8 * r.cheeks);
    // Dark skin flushes as much, but its pigment hides most of it.
    let shows = 1.0 - 0.6 * m.skin_look.melanin;
    skin_look.flush += if here.flush > 0.0 { 1.75 * shows * here.flush * blotch } else { 0.9 * here.flush } + 1.6 * raw + 0.6 * crowd - blanch + 0.2 * trough;
    let mut albedo = skin_albedo(q, &r, &skin_look);
    // Drained, cold skin goes grey-violet and mottled.
    let drained = (-here.flush).clamp(0.0, 1.0);
    let net = fbm(q * 0.55, 3, m.seed ^ 0x3a3b);
    albedo *= Vec3::ONE.lerp(Vec3::new(0.86, 0.90, 1.0) * (1.0 + 0.14 * net), 0.75 * drained);
    // Veins: the skin over them takes the red out.
    albedo *= Vec3::ONE.lerp(Vec3::new(0.70, 0.86, 0.90), 0.55 * vein.tint);
    // More hair under the hair, where the strands let the skin through.
    let mut scalp = 0.0;
    if s.hair_strands > 0 {
        let (hair, hidden) = m.hair.at(q, px * 100.0);
        scalp = hidden;
        albedo = albedo.lerp(hair, scalp);
    }
    // Water between beads soaks and darkens the surface a little.
    let w = w0;
    albedo *= 1.0 - 0.10 * w.film;
    let nail = 0.0_f32;
    let rough = (0.50 - 0.05 * r.face - 0.05 * nail) * (1.0 - 0.45 * w.film);
    let made_up = skin_look.makeup.finish(q, &r, &skin_look, rough);
    let rough = made_up.rough + (0.85 - made_up.rough) * scalp;
    let pt = SkinPoint {
        p,
        n,
        nd,
        albedo,
        roughness: rough,
        ao: ao * (1.0 - 0.45 * trough),
        cavity: 0.08 * trough,
        thin: r.ears * 0.6 + r.nose * 0.1,
        pearl: made_up.pearl * (1.0 - scalp),
        tilt: made_up.tilt,
    };
    let mut c = shade_skin(&pt, v, lights, |n| room_soft(n));
    // Reflections: broad on dry skin, sharp on wet.
    let open = ao * (1.0 - 0.5 * trough);
    let sharp = |n: Vec3, k: f32| {
        let d = 2.0 * n.dot(v) * n - v;
        let f = 0.02 + 0.98 * (1.0 - n.dot(v).max(0.0)).powi(5);
        let (sn, _) = lights[0].visibility(p, pt.n);
        room(d) * f * k * (0.35 + 0.65 * sn)
    };
    if w.film > 0.0 {
        let coat = n.lerp(nd, 0.55).normalize_or(n);
        c += sharp(coat, 0.35 * w.film * open);
    }
    if w.inside > 0.0 {
        let nb = bend(tilt(h1 + w1.height - h0 - w0.height, h2 + w2.height - h0 - w0.height), 1.6);
        // The bead is a lens: light gathers on the side away from the lamp.
        let side = (nb - n).dot(lights[0].dir - n * n.dot(lights[0].dir));
        c *= 1.0 - w.inside * (0.06 + 0.30 * side).clamp(-0.4, 0.22);
        c += sharp(nb, 1.1 * w.inside * open);
        for l in lights {
            let (sn, _) = l.visibility(p, n);
            c += l.colour * ggx(nb, v, l.dir, 0.13, 0.03) * sn * w.inside * 1.6;
        }
    }
    c
}

fn room_soft(n: Vec3) -> Vec3 {
    foreplay_persona::skin_shading::studio_sky(n)
}

/// Rings every centimetre along the limb (red every five) and lines running
/// down it, printed on the rest skin.
fn grid(p: Vec3, px: f32) -> Vec3 {
    let line = |x: f32, step: f32, scale: f32| {
        let d = ((x / step) - (x / step).round()).abs() * step * scale;
        (1.0 - (d - 0.0005).max(0.0) / (0.0004 + px)).clamp(0.0, 1.0)
    };
    // Limbs lie along x in the rest pose, the trunk and legs along y.
    let (along, side, front, around) = if p.x.abs() > 0.2 && p.y > 1.1 {
        (p.x, p.y - 1.38, p.z + 0.03, 20.0)
    } else if p.y < 0.85 {
        (p.y, p.x.abs() - 0.09, p.z, 32.0)
    } else {
        (p.y, p.x, p.z, 72.0)
    };
    let r = (side * side + front * front).sqrt();
    let turn = side.atan2(front) / std::f32::consts::TAU;
    let l = line(along, 0.01, 1.0).max(line(turn, 1.0 / around, std::f32::consts::TAU * r));
    Vec3::new(0.62, 0.52, 0.46)
        .lerp(Vec3::new(0.02, 0.10, 0.30), 0.75 * l)
        .lerp(Vec3::new(0.85, 0.02, 0.12), line(along, 0.05, 1.0))
}

/// 0..1, the same every time for a number.
fn rand(x: u32) -> f32 {
    let mut x = x.wrapping_mul(0x9e37_79b9) ^ 0x85eb_ca6b;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2c1b_3c6d);
    (x ^ (x >> 12)) as f32 / u32::MAX as f32
}

/// Light left at `p` under the hair, from the main light and from above.
fn under_hair(shade: Option<&[HairOpacityMap; 2]>, p: Vec3) -> [f32; 2] {
    shade.map_or([1.0; 2], |m| [m[0].transmittance(p), m[1].transmittance(p)])
}

/// A piece of a hair on the picture.
struct Shaded {
    a: Vec3,
    b: Vec3,
    /// Width at both ends, pixels.
    wide: [f32; 2],
    colour: Vec3,
    /// Columns and rows it touches.
    x: [usize; 2],
    y: [usize; 2],
}

impl Shaded {
    /// Over what is already drawn on the rows from `top` on.
    fn draw(&self, img: &mut [Vec3], hits: &[Hit], w: usize, top: usize) {
        let (a, d, [wa, wb]) = (self.a, self.b - self.a, self.wide);
        let l2 = (d.x * d.x + d.y * d.y).max(1e-6);
        let rows = img.len() / w;
        for y in self.y[0].max(top)..(self.y[1] + 1).min(top + rows) {
            for x in self.x[0]..=self.x[1] {
                let (px, py) = (x as f32 + 0.5 - a.x, y as f32 + 0.5 - a.y);
                let t = ((px * d.x + py * d.y) / l2).clamp(0.0, 1.0);
                let dist = ((px - d.x * t).powi(2) + (py - d.y * t).powi(2)).sqrt();
                let hw = (wa + (wb - wa) * t) * 0.5;
                let cov = if hw < 0.5 { 2.0 * hw * (1.0 - dist.min(1.0)) } else { (hw + 0.5 - dist).clamp(0.0, 1.0) };
                let i = (y - top) * w + x;
                if cov > 0.0 && (a.z + d.z * t) < hits[i].z + 0.0012 {
                    img[i] = img[i].lerp(self.colour, (cov * 0.9).min(0.95));
                }
            }
        }
    }
}

/// Piece `k` of a hair; `None` if it is not on the picture.
#[allow(clippy::type_complexity)]
fn hair_piece((cam, lights, (w, h)): (&Camera, &[SkinLight], (usize, usize)), shade: Option<&[HairOpacityMap; 2]>, pts: &[Vec3], k: usize, [wide, thin]: [f32; 2], colour: Vec3, twist: Vec3) -> Option<Shaded> {
    let pxs = cam.focal * h as f32;
    let n = pts.len();
    let (a, b) = (cam.project(pts[k], w, h)?, cam.project(pts[k + 1], w, h)?);
    if a.x.max(b.x) < 0.0 || a.y.max(b.y) < 0.0 || a.x.min(b.x) > w as f32 || a.y.min(b.y) > h as f32 {
        return None;
    }
    let pm = (pts[k] + pts[k + 1]) * 0.5;
    let tang = ((pts[k + 1] - pts[k]).normalize_or(Vec3::Y) + twist).normalize_or(Vec3::Y);
    let v = (cam.eye - pm).normalize();
    let [key, sky] = under_hair(shade, pm);
    let mut c = colour.powf(0.8) * room_soft(Vec3::Y) * (0.25 + 0.75 * sky) * 0.6;
    for (i, l) in lights.iter().enumerate() {
        let head = l.shadow.as_ref().map_or(1.0, |m| m.visibility(pm, HAIR_BIAS, 1));
        let through = if i == 0 { key } else { 0.35 + 0.65 * sky };
        c += shade_hair(tang, v, l.dir, l.colour, head * through, colour);
    }
    let wd = |k: usize| (wide + (thin - wide) * k as f32 / (n - 1) as f32) * pxs / a.z;
    let (wa, wb) = (wd(k), wd(k + 1));
    let r = wa.max(wb) + 1.5;
    Some(Shaded {
        a,
        b,
        wide: [wa, wb],
        colour: c,
        x: [(a.x.min(b.x) - r).max(0.0) as usize, ((a.x.max(b.x) + r).max(0.0) as usize).min(w - 1)],
        y: [(a.y.min(b.y) - r).max(0.0) as usize, ((a.y.max(b.y) + r).max(0.0) as usize).min(h - 1)],
    })
}

/// Above 0 where fitted sportswear covers the rest skin: shorts for all, a
/// sports top for women.
pub fn sportswear(p: &Person) -> Vec<f32> {
    let k = p.rest_height() / 1.7;
    // Anyone with breast tissue gets the top too.
    let woman = p.recipe.sex < 0.5 || p.recipe.hormones().estrogen > 0.4;
    p.body
        .rest_positions
        .iter()
        .map(|q| {
            let (x, y) = (q[0].abs() / k, q[1] / k);
            let shorts = (y - 0.70).min(1.0 - y).min(0.30 - x);
            let neck = 1.335 + 0.1 * (x / 0.08).powi(4);
            let armhole = 0.135 + 1.6 * (1.345 - y).max(0.0);
            let top = (y - 1.085).min(neck - y).min(armhole - x);
            if woman { shorts.max(top) } else { shorts }
        })
        .collect()
}

/// Colours the skin by region, for checking the map.
pub fn region_name(l: &LivingSkin, v: usize) -> SkinRegion {
    l.region(v)
}

pub fn write_png(path: &std::path::Path, w: usize, h: usize, rgb: &[u8]) {
    image::save_buffer(path, rgb, w as u32, h as u32, image::ColorType::Rgb8).expect("write picture");
}
