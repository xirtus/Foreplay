//! Four-legged animals: finds their legs in a skeleton and measures how they
//! go, in the terms our own animals move by (`foreplay-fauna`'s `Gait`): when
//! each hoof lands, how long it stands, how the back, neck and head ride.

use crate::read::{FPS, Take};
use bevy_math::{Quat, Vec3};
use std::f32::consts::TAU;
use std::path::Path;

/// The joints that matter. Legs come left front, right front, left hind,
/// right hind; each from shoulder or hip down to the hoof.
#[derive(Clone, Debug)]
pub struct Beast {
    pub pelvis: usize,
    pub chest: usize,
    /// From the withers to the head.
    pub neck: Vec<usize>,
    pub head: usize,
    pub legs: [[usize; 5]; 4],
    /// Where the height of the hips is measured.
    pub hips: [usize; 2],
}

impl Beast {
    /// `None` when it is no animal whose joints we know.
    pub fn of(t: &Take) -> Option<Self> {
        Self::auto_rig(t).or_else(|| Self::biped(t))
    }

    fn auto_rig(t: &Take) -> Option<Self> {
        let at = |n: &str| t.joints.iter().position(|j| j.eq_ignore_ascii_case(n));
        // Auto-Rig Pro: front legs are copies of the hind ones.
        let leg = |front: &str, side: &str| -> Option<[usize; 5]> {
            let j = |n: &str| at(&format!("{n}{front}{side}"));
            Some([j("c_thigh_b")?, j("thigh_stretch")?, j("leg_stretch")?, j("foot")?, j("toes_01")?])
        };
        let f = "_dupli_001";
        let neck = ["c_subneck_1_x", "c_subneck_2_x", "c_subneck_3_x", "neck_x"].iter().filter_map(|n| at(n)).collect();
        let legs = [leg(f, "_l")?, leg(f, "_r")?, leg("", "_l")?, leg("", "_r")?];
        Some(Self { pelvis: at("root_x")?, chest: at("spine_03_x")?, neck, head: at("head_x")?, legs, hips: [legs[2][1], legs[3][1]] })
    }

    /// 3ds Max's Biped on four feet: "wolf_-l-upperarm", "Bip01 L UpperArm".
    fn biped(t: &Take) -> Option<Self> {
        let plain: Vec<String> = t.joints.iter().map(|j| j.to_lowercase().replace([' ', '_'], "-")).collect();
        let at = |n: &str| plain.iter().position(|j| j.strip_suffix(n).is_some_and(|before| before.ends_with('-')));
        let leg = |s: &str, names: [&[&str]; 5]| -> Option<[usize; 5]> {
            let mut out = [0; 5];
            for (o, any) in out.iter_mut().zip(names) {
                *o = any.iter().find_map(|n| at(&format!("{s}-{n}")))?;
            }
            Some(out)
        };
        // An elephant has no toes to move, and no link above its foot.
        let front = |s| leg(s, [&["clavicle"], &["upperarm"], &["forearm"], &["hand"], &["finger0", "hand"]]);
        let hind = |s| leg(s, [&["thigh"], &["calf"], &["horselink", "foot"], &["foot"], &["toe0", "foot"]]);
        let legs = [front("l")?, front("r")?, hind("l")?, hind("r")?];
        // On two feet it is a person.
        let low = |j: usize| t.frames[0].pos[j].y;
        let (hand, foot, hip) = (low(legs[0][3]), low(legs[2][3]), low(legs[2][0]));
        if (hand - foot).abs() > 0.3 * (hip - foot).abs() {
            return None;
        }
        let neck = ["neck", "neck1", "neck2", "neck3"].iter().filter_map(|n| at(n)).collect();
        let chest = ["spine2", "spine1", "spine"].iter().find_map(|n| at(n))?;
        Some(Self { pelvis: at("pelvis")?, chest, neck, head: at("head")?, legs, hips: [legs[2][0], legs[3][0]] })
    }
}

/// One wave of a loop: `size`, times a stride `beats`, highest `when` (0..1).
#[derive(Clone, Copy, Debug, Default)]
pub struct Wave {
    pub size: f32,
    pub when: f32,
}

/// What a loop is made of, up to three beats a stride.
fn waves(v: &[f32]) -> [Wave; 3] {
    std::array::from_fn(|k| {
        let (mut a, mut b) = (0.0, 0.0);
        for (i, x) in v.iter().enumerate() {
            let w = TAU * (k + 1) as f32 * i as f32 / v.len() as f32;
            a += x * w.cos();
            b += x * w.sin();
        }
        let n = 2.0 / v.len() as f32;
        Wave { size: a.hypot(b) * n, when: (b.atan2(a) / TAU).rem_euclid(1.0) / (k + 1) as f32 }
    })
}

/// How an animal goes, sizes in hip heights, times in strides, angles in
/// radians. Time 0 is when the left hind foot lands.
#[derive(Clone, Debug)]
pub struct Way {
    pub seconds: f32,
    pub hip: f32,
    /// Hip heights a second.
    pub speed: f32,
    pub lands: [f32; 4],
    pub duty: [f32; 4],
    pub lift: [f32; 4],
    pub bob: [Wave; 3],
    pub pitch: [Wave; 3],
    pub arch: [Wave; 3],
    pub neck: [Wave; 3],
    pub head: [Wave; 3],
    /// How far each bone of the left front and the left hind leg leans from
    /// straight down, its lower end ahead, in radians: as the foot lands and
    /// in the middle of its stance. Papers that film limbs give these.
    pub bones: [[[f32; 2]; 4]; 2],
}

/// Measures one stride that loops. `None` if a foot never leaves the ground.
pub fn way(t: &Take, b: &Beast) -> Option<Way> {
    let n = t.frames.len() - 1;
    let g = &t.frames;
    let mean = |f: &dyn Fn(usize) -> Vec3| (0..n).map(f).sum::<Vec3>() / n as f32;
    let ahead = mean(&|i| g[i].pos[b.chest] - g[i].pos[b.pelvis]);
    let ahead = Vec3::new(ahead.x, 0.0, ahead.z).try_normalize()?;
    let up = Vec3::Y;
    let floor = b.legs.iter().map(|l| (0..n).map(|i| g[i].pos[l[4]].y).fold(f32::MAX, f32::min)).sum::<f32>() / 4.0;
    let hip = mean(&|i| (g[i].pos[b.hips[0]] + g[i].pos[b.hips[1]]) * 0.5).y - floor;
    let body = |i: usize| (g[i].pos[b.pelvis] + g[i].pos[b.chest]) * 0.5;
    // Where the feet go, seen from a body that keeps its pace.
    let home = mean(&body);
    let drift = (body(n) - body(0)).dot(ahead) / n as f32;
    let foot = |l: usize, i: usize| {
        let p = g[i % n].pos[b.legs[l][4]];
        ((p - home).dot(ahead) - drift * (i % n) as f32, p.y - floor)
    };
    let mut down = [const { Vec::new() }; 4];
    let mut lift = [0.0; 4];
    let mut speed = vec![];
    for l in 0..4 {
        let low = (0..n).map(|i| foot(l, i).1).fold(f32::MAX, f32::min);
        let high = (0..n).map(|i| foot(l, i).1).fold(0.0, f32::max);
        lift[l] = (high - low) / hip;
        if lift[l] < 0.03 {
            return None;
        }
        // On the ground it goes back under the body and stays low.
        let back: Vec<f32> = (0..n).map(|i| foot(l, i).0 - foot(l, i + 1).0).collect();
        down[l] = (0..n).map(|i| foot(l, i).1 - low < 0.22 * (high - low) && back[i].max(back[(i + n - 1) % n]) > 0.0).collect();
        speed.extend((0..n).filter(|i| down[l][*i] && down[l][(*i + 1) % n]).map(|i| back[i]));
    }
    speed.sort_by(f32::total_cmp);
    let speed = speed.get(speed.len() / 2)? * FPS / hip;
    // The longest stretch on the ground is the stance.
    let stance = |d: &Vec<bool>| {
        (0..n).filter(|i| d[*i] && !d[(*i + n - 1) % n]).map(|i| (i, (0..n).take_while(|k| d[(i + k) % n]).count())).max_by_key(|x| x.1)
    };
    let stand: Vec<(usize, usize)> = down.iter().map(stance).collect::<Option<_>>()?;
    let zero = stand[2].0;
    let loops = |f: &dyn Fn(usize) -> f32| waves(&(0..n).map(|i| f((i + zero) % n)).collect::<Vec<_>>());
    let steep = |a: usize, c: usize| move |i: usize| {
        let d: Vec3 = g[i].pos[c] - g[i].pos[a];
        d.dot(up).atan2(d.dot(ahead))
    };
    // How a joint nods, in its own turn.
    let nod = |j: usize| {
        let first: Quat = g[0].rot[j];
        move |i: usize| {
            let v = (g[i].rot[j] * first.inverse()) * ahead;
            v.dot(up).atan2(v.dot(ahead))
        }
    };
    let rump = nod(b.pelvis);
    let ribs = nod(b.chest);
    Some(Way {
        seconds: n as f32 / FPS,
        hip,
        speed,
        lands: std::array::from_fn(|l| (stand[l].0 + n - zero) as f32 / n as f32 % 1.0),
        duty: std::array::from_fn(|l| stand[l].1 as f32 / n as f32),
        lift,
        bob: loops(&|i| body(i).y / hip),
        pitch: loops(&steep(b.pelvis, b.chest)),
        arch: loops(&|i| ribs(i) - rump(i)),
        neck: loops(&steep(*b.neck.first()?, b.head)),
        head: loops(&nod(b.head)),
        bones: [0, 2].map(|l| {
            std::array::from_fn(|k| {
                [0, stand[l].1 / 2].map(|later| {
                    let p = &g[(stand[l].0 + later) % n].pos;
                    let d = p[b.legs[l][k + 1]] - p[b.legs[l][k]];
                    d.dot(ahead).atan2(-d.y)
                })
            })
        }),
    })
}

/// How the upper bone of a leg goes with the hoof: its lean from where it
/// stands is `half` of the lean of the whole leg, shoulder or hip to fetlock,
/// and `up` times how much shorter the leg is than standing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Share {
    pub half: f32,
    pub up: f32,
    /// What the rule leaves over, and how much there was, in radians.
    pub left: f32,
    pub all: f32,
}

/// Learns the share of the front and of the hind legs from any moves, against
/// one frame of the animal standing.
pub fn share(stand: (&Take, &Beast), moves: &[(Take, Beast)]) -> [Share; 2] {
    // Upper bone's lean, the leg's lean and its length.
    let see = |t: &Take, b: &Beast, i: usize, l: usize, ahead: Vec3| {
        let p = |k: usize| t.frames[i].pos[b.legs[l][k]];
        let lean = |d: Vec3| d.dot(ahead).atan2(-d.y);
        (lean(p(1) - p(0)), lean(p(3) - p(0)), p(3).distance(p(0)))
    };
    let ahead = |t: &Take, b: &Beast| {
        let d: Vec3 = t.frames.iter().map(|g| g.pos[b.chest] - g.pos[b.pelvis]).sum();
        Vec3::new(d.x, 0.0, d.z).normalize_or(Vec3::Z)
    };
    let still = std::array::from_fn::<_, 4, _>(|l| see(stand.0, stand.1, 0, l, ahead(stand.0, stand.1)));
    let wrap = |x: f32| (x + TAU / 2.0).rem_euclid(TAU) - TAU / 2.0;
    [0, 2].map(|first| {
        let mut rows = vec![];
        for (t, b) in moves {
            let a = ahead(t, b);
            for (i, l) in (0..t.frames.len()).flat_map(|i| [(i, first), (i, first + 1)]) {
                let (up, lean, long) = see(t, b, i, l, a);
                rows.push((wrap(up - still[l].0), wrap(lean - still[l].1), 1.0 - long / still[l].2));
            }
        }
        // Least squares for two numbers.
        let sum = |f: &dyn Fn(&(f32, f32, f32)) -> f32| rows.iter().map(f).sum::<f32>();
        let (xx, xy, yy) = (sum(&|r| r.1 * r.1), sum(&|r| r.1 * r.2), sum(&|r| r.2 * r.2));
        let (xz, yz) = (sum(&|r| r.1 * r.0), sum(&|r| r.2 * r.0));
        let det = xx * yy - xy * xy;
        if det.abs() < 1e-9 {
            return Share::default();
        }
        let (half, up) = ((xz * yy - yz * xy) / det, (yz * xx - xz * xy) / det);
        let n = rows.len() as f32;
        let left = (sum(&|r| (half * r.1 + up * r.2 - r.0).powi(2)) / n).sqrt();
        Share { half, up, left, all: (sum(&|r| r.0 * r.0) / n).sqrt() }
    })
}

/// Reads every animal move under a folder and says how the animals go.
pub fn study(folder: &Path) -> Result<(), String> {
    let mut files = vec![];
    let mut todo = vec![folder.to_path_buf()];
    while let Some(dir) = todo.pop() {
        for f in std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
            let p = f.path();
            if p.is_dir() { todo.push(p) } else { files.push(p) }
        }
    }
    files.sort();
    let mut stand = None;
    let mut moves = vec![];
    for f in &files {
        for t in crate::read::read(f).unwrap_or_default() {
            let Some(b) = Beast::of(&t) else { continue };
            let name = f.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            if let Some(w) = way(&t, &b).filter(|w| w.speed > 0.3) {
                println!("{name}: {:.2} s a stride, {:.1} hips/s, hip at {:.2} m", w.seconds, w.speed, w.hip);
                println!("  feet land {:.2?}, stand {:.2?}, lift {:.2?}", w.lands, w.duty, w.lift);
                for (what, v) in [("body", w.bob), ("pitch", w.pitch), ("back", w.arch), ("neck", w.neck), ("head", w.head)] {
                    println!("  {what:5} {}", v.map(|w| format!("{:.3} at {:.2}", w.size, w.when)).join(", "));
                }
                for (what, v) in ["front", "hind"].iter().zip(w.bones) {
                    println!("  {what} bones lean as it lands and stands: {}", v.map(|[a, b]| format!("{:.0} {:.0}", a.to_degrees(), b.to_degrees())).join(", "));
                }
                // A leap throws the whole body; the share is for going along.
                if w.pitch[0].size < 0.07 {
                    moves.push((t, b));
                }
            } else if stand.is_none() && name.to_lowercase().contains("idle") {
                stand = Some((t, b));
            }
        }
    }
    println!("{} moves along the ground, of {} files", moves.len(), files.len());
    let Some((t, b)) = &stand else { return Err("no idle to measure from".into()) };
    for (legs, s) in ["front", "hind"].iter().zip(share((t, b), &moves)) {
        println!("{legs} legs: upper bone takes {:.2} of the lean and {:.2} of the shortening, {:.3} rad left of {:.3}", s.half, s.up, s.left, s.all);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waves_come_back() {
        let v: Vec<f32> = (0..30).map(|i| 0.3 * (TAU * 2.0 * (i as f32 / 30.0 - 0.1)).cos() + 1.0).collect();
        let w = waves(&v);
        assert!((w[1].size - 0.3).abs() < 1e-4 && (w[1].when - 0.1).abs() < 1e-4 && w[0].size < 1e-4);
    }
}
