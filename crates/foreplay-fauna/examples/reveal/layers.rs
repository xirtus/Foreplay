//! Every layer of one animal: coat, skin, flesh, organs and bones.

use crate::trace::{Corner, Tri};
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_fauna::unlace::{Layer, Opening, Point, Stuff};
use foreplay_fauna::{Plan, Pose, Tissue as Organ};
use matsynth::tissue::Tissue;
use std::io::{Read, Write};

/// What is made of a [`Tissue`] has its number in [`ALL`], from here on.
pub const FIRST: u16 = 100;

pub const ALL: [Tissue; 25] = [
    Tissue::Bone, Tissue::SawnBone, Tissue::Gristle, Tissue::Tooth, Tissue::Muscle, Tissue::CutMuscle, Tissue::Sinew, Tissue::Fat, Tissue::Gut, Tissue::Colon, Tissue::Veil, Tissue::Stomach, Tissue::Liver, Tissue::Lung,
    Tissue::Kidney, Tissue::Spleen, Tissue::Heart, Tissue::Lining, Tissue::Artery, Tissue::Vein, Tissue::Nerve, Tissue::Skin, Tissue::Brain, Tissue::Tongue, Tissue::Gullet,
];

pub fn kind(t: Tissue) -> u16 {
    FIRST + ALL.iter().position(|a| *a == t).expect("every tissue is listed") as u16
}

/// Points and faces of one tissue.
pub struct Part {
    pub what: Tissue,
    pub points: Vec<Point>,
    pub faces: Vec<u32>,
}

impl Part {
    /// Its faces in this pose, and at rest.
    pub fn tris(&self, rest: &[Vec3], pose: &Pose) -> (Vec<Tri>, Vec<Tri>) {
        let kind = kind(self.what);
        let now: Vec<(Vec3, Vec3)> = self
            .points
            .iter()
            .map(|p| {
                let (mut at, mut n) = (Vec3::ZERO, Vec3::ZERO);
                for (&b, w) in p.bones.iter().zip(p.weights) {
                    let (turn, start) = pose.joints[b as usize];
                    at += (start + turn * (p.pos - rest[b as usize])) * w;
                    n += turn * p.normal * w;
                }
                (at, n.normalize_or(Vec3::Y))
            })
            .collect();
        let tri = |t: &[u32], still: bool| Tri {
            kind,
            c: [t[0], t[1], t[2]].map(|i| {
                let p = &self.points[i as usize];
                let (q, n) = if still { (p.pos, p.normal) } else { now[i as usize] };
                Corner { p: q, n, colour: p.colour, uv: p.on }
            }),
        };
        (self.faces.chunks(3).map(|t| tri(t, false)).collect(), self.faces.chunks(3).map(|t| tri(t, true)).collect())
    }
}

/// All that lies under its skin, whole.
pub struct Inside {
    pub flesh: Vec<Part>,
    pub organs: Vec<Part>,
    pub bones: Vec<Part>,
    /// Where every bone starts at rest.
    pub rest: Vec<Vec3>,
}

fn put(to: &str, parts: &[Part]) {
    let mut out: Vec<u8> = Vec::new();
    out.extend((parts.len() as u32).to_le_bytes());
    for l in parts {
        out.extend(u32::from(kind(l.what)).to_le_bytes());
        out.extend((l.points.len() as u32).to_le_bytes());
        out.extend((l.faces.len() as u32).to_le_bytes());
        for p in &l.points {
            for x in p.pos.to_array().into_iter().chain(p.normal.to_array()).chain(p.colour.to_array()).chain(p.on.to_array()).chain(p.weights) {
                out.extend(x.to_le_bytes());
            }
            out.extend(p.bones);
        }
        l.faces.iter().for_each(|f| out.extend(f.to_le_bytes()));
    }
    std::fs::File::create(to).and_then(|mut f| f.write_all(&out)).expect("a file to keep layers in");
}

fn get(from: &str) -> Option<Vec<Part>> {
    let mut all = Vec::new();
    std::fs::File::open(from).ok()?.read_to_end(&mut all).ok()?;
    let mut at = 0;
    let mut four = || {
        at += 4;
        [all[at - 4], all[at - 3], all[at - 2], all[at - 1]]
    };
    let n = u32::from_le_bytes(four());
    Some(
        (0..n)
            .map(|_| {
                let [s, p, f] = [0; 3].map(|_| u32::from_le_bytes(four()));
                let points = (0..p)
                    .map(|_| {
                        let x = [0; 15].map(|_| f32::from_le_bytes(four()));
                        Point { pos: Vec3::from_slice(&x[0..]), normal: Vec3::from_slice(&x[3..]), colour: Vec3::from_slice(&x[6..]), on: Vec2::from_slice(&x[9..]), weights: [x[11], x[12], x[13], x[14]], bones: four() }
                    })
                    .collect();
                let faces = (0..f).map(|_| u32::from_le_bytes(four())).collect();
                Part { what: ALL[(s - u32::from(FIRST)) as usize], points, faces }
            })
            .collect(),
    )
}

/// Bones know which way they are long.
fn part(plan: &Plan, l: Layer) -> Part {
    let what = match l.stuff {
        Stuff::Bone => Tissue::Bone,
        Stuff::Gristle => Tissue::Gristle,
        Stuff::Tooth => Tissue::Tooth,
        Stuff::Fat => Tissue::Fat,
        Stuff::Lining | Stuff::Hide => Tissue::Lining,
        Stuff::Organ => Tissue::Stomach,
        Stuff::Gut => Tissue::Gut,
        Stuff::Colon => Tissue::Colon,
        Stuff::Veil => Tissue::Veil,
        Stuff::Meat => Tissue::Muscle,
    };
    let mut points = l.points;
    if matches!(l.stuff, Stuff::Bone | Stuff::Gristle | Stuff::Tooth) {
        for p in &mut points {
            let b = &plan.bones[p.bones[0] as usize];
            p.colour = (b.tail - b.head).normalize_or(Vec3::Z);
        }
    }
    Part { what, points, faces: l.faces }
}

/// Every closed piece faces outwards: the left one of a mirrored pair may not.
fn face_out(part: &mut Part) {
    let mut own: Vec<u32> = (0..part.points.len() as u32).collect();
    fn top(own: &mut [u32], mut i: u32) -> u32 {
        while own[i as usize] != i {
            own[i as usize] = own[own[i as usize] as usize];
            i = own[i as usize];
        }
        i
    }
    for t in part.faces.chunks(3) {
        let a = top(&mut own, t[0]);
        for &i in &t[1..] {
            let b = top(&mut own, i);
            own[b as usize] = a;
        }
    }
    let mut holds = vec![0.0_f32; own.len()];
    for t in part.faces.chunks(3) {
        let [a, b, c] = [t[0], t[1], t[2]].map(|i| part.points[i as usize].pos);
        let start = part.points[top(&mut own, t[0]) as usize].pos;
        holds[top(&mut own, t[0]) as usize] += (a - start).dot((b - start).cross(c - start));
    }
    for t in part.faces.chunks_mut(3) {
        if holds[top(&mut own, t[0]) as usize] < 0.0 {
            t.swap(1, 2);
        }
    }
}

impl Inside {
    /// Grown once and kept in the folder `KEEP` (or the one it runs in).
    pub fn of(plan: &Plan, name: &str, cell: f32) -> Self {
        let keep = std::env::var("KEEP").unwrap_or_else(|_| ".".into());
        let file = format!("{keep}/{name}-{:.1}.layers", cell * 1e3);
        let all = get(&file).unwrap_or_else(|| {
            let t0 = std::time::Instant::now();
            // Its guts settle in a whole belly.
            let how = Opening { bites: vec![], gone: vec![], dragged: vec![], down: Vec3::NEG_Y, scraps: 0.0, ribs: 0.0, age: 0.0, just: false, cell };
            let mut layers = plan.unlaced(&how, &|p: Vec3| p.y).layers;
            layers.retain(|l| matches!(l.stuff, Stuff::Gut | Stuff::Colon | Stuff::Veil));
            layers.extend(plan.flayed(cell));
            layers.extend(plan.bare_bones(cell.min(0.003)));
            let mut all: Vec<Part> = layers.into_iter().map(|l| part(plan, l)).collect();
            let roped = all.iter().any(|p| p.what == Tissue::Gut);
            let inn = plan.innards(cell);
            for o in &inn.organs {
                let what = match o.tissue {
                    Organ::Gut if roped => continue,
                    Organ::Colon if roped => continue,
                    Organ::Gut => Tissue::Gut,
                    Organ::Colon => Tissue::Colon,
                    Organ::Lung => Tissue::Lung,
                    Organ::Heart => Tissue::Heart,
                    Organ::Liver => Tissue::Liver,
                    Organ::Spleen => Tissue::Spleen,
                    Organ::Kidney => Tissue::Kidney,
                    Organ::Stomach | Organ::Bladder => Tissue::Stomach,
                    Organ::Pancreas => Tissue::Fat,
                    Organ::Airway => Tissue::Gristle,
                    Organ::Brain => Tissue::Brain,
                    Organ::Tongue => Tissue::Tongue,
                    Organ::Artery => Tissue::Artery,
                    Organ::Vein => Tissue::Vein,
                    Organ::Nerve => Tissue::Nerve,
                    Organ::Diaphragm => Tissue::Lining,
                    _ => Tissue::Gullet,
                };
                let mut ids = std::collections::HashMap::new();
                let (mut points, mut faces) = (Vec::new(), Vec::new());
                for &i in &inn.body.indices[o.indices.clone()] {
                    let id = *ids.entry(i).or_insert_with(|| {
                        let v = &inn.body.vertices[i as usize];
                        points.push(Point { pos: v.pos, normal: v.normal, colour: vec3(0.0, 0.94, 0.34), on: vec2(0.0, 0.0), bones: v.bones, weights: v.weights });
                        points.len() as u32 - 1
                    });
                    faces.push(id);
                }
                all.push(Part { what, points, faces });
            }
            put(&file, &all);
            println!("{name}: grown in {:.0} s", t0.elapsed().as_secs_f32());
            all
        });
        let mut me = Self { flesh: vec![], organs: vec![], bones: vec![], rest: plan.bones.iter().map(|b| b.head).collect() };
        for l in all {
            match l.what {
                // The lining is the inner face of the flesh; the diaphragm is an organ.
                Tissue::Muscle | Tissue::Sinew => me.flesh.push(l),
                Tissue::Lining if l.points.first().is_some_and(|p| p.on != Vec2::ZERO) => me.flesh.push(l),
                Tissue::Bone | Tissue::Gristle | Tissue::Tooth if l.points.first().is_some_and(|p| p.colour != vec3(0.0, 0.94, 0.34)) => me.bones.push(l),
                _ => me.organs.push(l),
            }
        }
        me.bones.iter_mut().chain(&mut me.organs).for_each(face_out);
        me
    }
}
