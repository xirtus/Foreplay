//! What the snowcat looks like: [`foreplay_crumple::duffel`], our own machine, with somebody at its
//! controls. How it drives is in [`super::cat`].
use super::cat::Cat;
use crate::render::{Draw, Mat, MeshId, Paint, Renderer};
use crate::volume::Mesh;
use bevy_math::{Affine3A, Mat4, Quat, Vec3, Vec4};
use foreplay_crumple::duffel::{self, Duffel, Group, Pose};
use foreplay_crumple::kit::{Finish, Piece};
use foreplay_crumple::trace::{Bvh, smooth};
use foreplay_motion::cab::{Controls, Driver, Driving, Ride};
use foreplay_motion::duo::Build;
use std::collections::HashMap;
use std::f32::consts::TAU;
use std::sync::OnceLock;

/// Lacquer of hull and cab, of the roof, and of the blade; linear.
const RED: Vec3 = Vec3::new(0.52, 0.018, 0.012);
const WHITE: Vec3 = Vec3::new(0.74, 0.76, 0.76);
const YELLOW: Vec3 = Vec3::new(0.85, 0.36, 0.012);
/// The kind of a lit cell in a lamp, after all finishes.
const CELL: usize = Finish::ALL.len();

/// Where hands and feet go.
#[must_use]
pub fn controls() -> Controls {
    Controls {
        seat: duffel::SEAT,
        pedal: (duffel::PEDAL, duffel::PEDAL_LEANS),
        rest: (duffel::REST_AT, duffel::REST_LEANS),
        play: duffel::PEDAL_PLAY,
        helm: duffel::HELM,
        leans: duffel::HELM_LEANS,
        rim: duffel::RIM,
        stick: duffel::STICK,
        held: [duffel::STICK_LONG * 0.62, 0.017],
    }
}

/// Whoever drives, and what of the machine moves with them.
#[derive(Debug)]
pub struct Crew {
    driver: Driver,
    pub now: Driving,
    /// How far the wiper is on its way there and back, 0 to 1.
    wipes: f32,
}
impl Crew {
    #[must_use]
    pub fn new(build: Build) -> Crew {
        Crew { driver: Driver::new(build, controls(), 3), now: Driving::default(), wipes: 0.0 }
    }
    /// `dt` later, told the same as the machine.
    pub fn step(&mut self, cat: &Cat, gas: f32, steer: f32, dt: f32) {
        let ends = [1.05f32, -1.05].map(|x| Vec3::new(x, 0.75 + cat.lift * 0.5, 1.80));
        self.driver.step(dt, &Ride { at: cat.p, turn: cat.turn(), gas, steer, lift: cat.lift, tool: ends }, &mut self.now);
        // it goes while the blade throws snow, and always ends where it began
        if cat.pile > 2.0 || self.wipes > 0.0 {
            self.wipes += dt * 0.75;
            if self.wipes >= 1.0 {
                self.wipes = if cat.pile > 2.0 { self.wipes - 1.0 } else { 0.0 };
            }
        }
    }
}

#[derive(Debug)]
pub struct Machine(Vec<(Group, MeshId, Paint)>);

/// Its meshes take some seconds, so they are made once, ahead of time.
static BUILT: OnceLock<Vec<(Group, Mesh, Paint)>> = OnceLock::new();

impl Machine {
    /// Begins to build it, so that nobody waits when it is brought out.
    pub fn prepare() {
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(|| BUILT.get_or_init(built));
    }
    #[must_use]
    pub fn new(r: &mut Renderer) -> Machine {
        Machine(BUILT.get_or_init(built).iter().map(|(g, m, paint)| (*g, r.mesh(m), *paint)).collect())
    }
    /// Everything of it, where `cat` stands; `crew` is in the cab.
    pub fn draws(&self, cat: &Cat, crew: Option<&Crew>, time: f32, out: &mut Vec<Draw>) {
        let on = f32::from(u8::from(cat.on));
        let mut pose = Pose {
            travel: [cat.travel(); 2],
            blade: 0.02 + cat.lift * 0.5,
            beacon: on * time * TAU * 1.6,
            ..Pose::default()
        };
        if let Some(c) = crew {
            let n = &c.now;
            (pose.helm, pose.stick, pose.gas, pose.seat) = (n.helm, n.stick, n.gas, n.seat);
            pose.wiper = duffel::REST - 2.35 * (0.5 - 0.5 * (c.wipes * TAU).cos());
        }
        let to = Affine3A::from_rotation_translation(cat.turn(), cat.p);
        let (hinge, lies) = duffel::wiper_place();
        for (g, at) in duffel::stand(&pose) {
            for (_, mesh, paint) in self.0.iter().filter(|m| m.0 == g) {
                let mut mat = Mat::stuff(0.0, RED, WHITE);
                mat.model = Mat4::from(to * at);
                mat.snow = YELLOW.extend(on);
                // snow that lies on it, how high it is spattered, and how thickly
                let (lies_on, high, much) = match g {
                    Group::Hull => (1.0, 0.98, 0.55),
                    Group::Blade => (0.55, 0.45, 0.35),
                    Group::Frame | Group::Wheel | Group::Sprocket => (0.9, 9.0, 0.42),
                    Group::Cleat => (0.4, 9.0, 0.50),
                    Group::Barrel | Group::Ram => (0.3, 0.0, 0.0),
                    _ => (0.0, 0.0, 0.0),
                };
                mat.cake = Vec4::new(lies_on, high, f32::from(u8::from(g == Group::Hull)), much);
                // what the wiper keeps clear: its hinge and reach, and which way is up there
                mat.hit[0] = hinge.extend(0.54);
                mat.hit[1] = (lies * Vec3::Y).extend(0.0);
                // the lamp on the roof, and where it points
                mat.hit[2] = duffel::BEACON.extend(on);
                mat.hit[3] = Vec4::new(pose.beacon.sin(), 0.0, pose.beacon.cos(), 0.0);
                out.push(Draw { mesh: *mesh, paint: *paint, mat, cast: *paint == Paint::Machine, show: true });
            }
        }
    }
}

/// Seen through, and so drawn last.
fn clear(f: Finish) -> bool {
    matches!(f, Finish::Glass | Finish::Pane | Finish::Smoked | Finish::LampGlass | Finish::Fluted | Finish::RedLens | Finish::AmberLens | Finish::BlueLens)
}

/// The meshes of all groups, each solid or clear.
fn built() -> Vec<(Group, Mesh, Paint)> {
    let cat = Duffel::new();
    // what stands in the light's way: the whole machine once, without its panes
    let mut all: Vec<[Vec3; 3]> = vec![];
    let mut first: HashMap<Group, Affine3A> = HashMap::new();
    for (g, at) in duffel::stand(&Pose::default()) {
        first.entry(g).or_insert(at);
        for p in cat.group(g).iter().filter(|p| !clear(p.finish)) {
            all.extend(p.mesh.tris.iter().map(|t| t.map(|i| at.transform_point3(p.mesh.points[i as usize]))));
        }
    }
    let bvh = Bvh::new(&all);
    let mut out = vec![];
    for g in Group::ALL {
        for (see, paint) in [(false, Paint::Machine), (true, Paint::Glass)] {
            let m = joined(cat.group(g).iter().filter(|p| clear(p.finish) == see), &first[&g], &bvh);
            if !m.i.is_empty() {
                out.push((g, m, paint));
            }
        }
    }
    out
}

fn joined<'a>(pieces: impl Iterator<Item = &'a Piece>, at: &Affine3A, bvh: &Bvh) -> Mesh {
    let mut out = Mesh::default();
    for p in pieces {
        let m = p.mesh.clone().weld(1e-5);
        let kind = if p.name.contains("cells") { CELL } else { Finish::ALL.iter().position(|f| *f == p.finish).unwrap_or(0) };
        let corners = smooth(&m.points, &m.tris, &vec![0; m.tris.len()], 36.0);
        let light = if clear(p.finish) { from_rim(&m.points, &m.tris) } else { open(&m.points, &corners, &m.tris, at, bvh) };
        // one vertex for each way a point faces
        let mut known: HashMap<(u32, [i8; 3]), u32> = HashMap::new();
        for (t, n) in m.tris.iter().zip(&corners) {
            for (i, n) in t.iter().zip(n) {
                let key = (*i, n.to_array().map(|v| (v * 60.0) as i8));
                let id = *known.entry(key).or_insert_with(|| {
                    let q = m.points[*i as usize];
                    out.v.extend([q.x, q.y, q.z, n.x, n.y, n.z, kind as f32, light[*i as usize]]);
                    (out.v.len() / 8 - 1) as u32
                });
                out.i.push(id);
            }
        }
    }
    out
}

/// How much of the light around reaches each point, 0 to 1. Sheets are seen from their lighter side.
fn open(points: &[Vec3], corners: &[[Vec3; 3]], tris: &[[u32; 3]], at: &Affine3A, bvh: &Bvh) -> Vec<f32> {
    const RAYS: usize = 10;
    let mut n = vec![Vec3::ZERO; points.len()];
    for (t, c) in tris.iter().zip(corners) {
        for (i, c) in t.iter().zip(c) {
            n[*i as usize] += *c;
        }
    }
    let one = |i: usize| {
        let (p, n) = (at.transform_point3(points[i]), at.transform_vector3(n[i]).normalize_or(Vec3::Y));
        [n, -n].map(|n| {
            let q = Quat::from_rotation_arc(Vec3::Y, n);
            let mut sum = 0.0;
            for k in 0..RAYS {
                let r = ((k as f32 + 0.5) / RAYS as f32).sqrt();
                let (s, c) = (k as f32 * 2.399_963).sin_cos();
                let d = q * Vec3::new(r * c, (1.0 - r * r).sqrt(), r * s);
                if bvh.hit(p + n * 0.004, d, 0.0, 2.5, true).is_some() {
                    continue;
                }
                // under the machine even the snow is dark
                let g = p + d * (p.y / (-d.y).max(1e-3));
                sum += if d.y < 0.0 && g.x.abs() < 0.8 && g.z.abs() < 1.35 { 0.25 } else { 1.0 };
            }
            sum / RAYS as f32
        }).into_iter().fold(0.0, f32::max)
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        (0..points.len()).into_par_iter().map(one).collect()
    }
    #[cfg(not(feature = "parallel"))]
    (0..points.len()).map(one).collect()
}

/// How far each point of a pane is from its rim, 1 from 12 cm on.
fn from_rim(points: &[Vec3], tris: &[[u32; 3]]) -> Vec<f32> {
    let mut edges: HashMap<[u32; 2], u32> = HashMap::new();
    for t in tris {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            *edges.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    let rim: Vec<Vec3> = edges.iter().filter(|e| *e.1 == 1).flat_map(|e| e.0.map(|i| points[i as usize])).collect();
    points.iter().map(|p| rim.iter().map(|r| r.distance_squared(*p)).fold(1.0, f32::min).sqrt().min(0.12) / 0.12).collect()
}

/// Turns a heading into the machine's axes; for tests and cameras.
#[must_use]
pub fn inside(cat: &Cat, p: Vec3) -> Vec3 {
    cat.p + cat.turn() * p
}

/// The cab as [`crate::render::Frame::cab`] has it, a little below its floor since that tilts.
#[must_use]
pub fn cab(cat: &Cat) -> Vec4 {
    Vec4::new(cat.p.x, cat.p.z, cat.yaw, inside(cat, Vec3::Y * (duffel::FLOOR - 0.08)).y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_whole_and_the_cab_is_lit_through_its_panes() {
        let clock = std::time::Instant::now();
        let all = built();
        let bars = duffel::stand(&Pose::default());
        let tris: usize = all.iter().map(|(g, m, _)| bars.iter().filter(|b| b.0 == *g).count() * m.i.len() / 3).sum();
        println!("{tris} triangles in {:?}", clock.elapsed());
        assert!(tris < 900_000, "{tris}");
        assert_eq!(all.iter().filter(|a| a.2 == Paint::Glass).count(), 1);
        for (g, m, _) in &all {
            assert!(m.v.iter().all(|v| v.is_finite()) && m.i.iter().all(|i| (*i as usize) < m.v.len() / 8), "{g:?}");
        }
        // the wheel sees some sky and not all of it
        let helm = &all.iter().find(|a| a.0 == Group::Helm).unwrap().1;
        let light = helm.v.chunks_exact(8).map(|v| v[7]).sum::<f32>() / (helm.v.len() / 8) as f32;
        assert!(light > 0.1 && light < 0.85, "{light}");
    }
}
